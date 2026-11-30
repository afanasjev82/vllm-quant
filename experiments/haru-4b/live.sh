#!/usr/bin/env bash
# THROWAWAY spike: serve one Haru checkpoint with vLLM-Omni, run three seeded 30 s sessions, stop it.
#   live.sh <label> <checkpoint dir>
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
S=${HARU_DIR:-$HERE/../../models/haru-4b}
label=$1 ckpt=$2 log=$S/logs/live-$label.log
cd "$S" || exit 1
PATH=$S/venv/bin:$PATH nohup "$S/venv/bin/vllm" serve "$ckpt" --omni --deploy-config "$HERE/deploy-spike.yaml" \
  --port 8100 --served-model-name haru > "$log" 2>&1 &
for _ in $(seq 1 120); do
  if curl -sf localhost:8100/health >/dev/null 2>&1 && grep -q "Duplex warmup finished" "$log"; then break; fi
  if grep -q "Traceback" "$log" && ! grep -q "registry.py" <(grep -A2 Traceback "$log" | tail -3); then break; fi
  sleep 5
done
if grep -q "Duplex warmup finished" "$log"; then
  echo "[$label] $(grep -o 'quantization=[a-zA-Z_-]*' "$log" | head -1) | $(grep -o 'Using [A-Za-z]*LinearKernel for [A-Za-z0-9]*' "$log" | sort -u | tr '\n' ';') | $(grep -o 'Model loading took [0-9.]* GiB' "$log" | head -1)"
  for seed in 1234 7 99; do
    "$S/venv/bin/python" "$HERE/session30.py" http://localhost:8100 audio/voice.wav audio/user_short.wav "$S/live-$label-s$seed" "$seed" >/dev/null 2>"$S/logs/live-$label-s$seed.err" \
      || { echo "[$label] seed $seed FAILED"; tail -3 "$S/logs/live-$label-s$seed.err"; }
  done
else
  echo "[$label] server did not come up"; grep -E "Error|Traceback" "$log" | grep -v "modelinfos\|mkstemp\|tempfile\|registry.py" | tail -5
fi
api=$(ss -ltnp 2>/dev/null | grep ":8100 " | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
engines=$(pgrep -f "^VLLM::StageEngine" | tr '\n' ' ')
[ -n "$api" ] && kill "$api"
[ -n "$engines" ] && kill $engines
for _ in $(seq 1 30); do (ss -ltn | grep -q ":8100 ") || pgrep -f "^VLLM::StageEngine" >/dev/null || break; sleep 2; done
