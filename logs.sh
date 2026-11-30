#!/usr/bin/env bash
# Show or follow the log of a vllm-quant job started with ./start.sh.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

usage() {
  cat <<'EOF'
usage: ./logs.sh [NAME] [-f]
  NAME  job container name or log file (default: the newest log in ./logs)
  -f    follow until the job ends (Ctrl+C stops following, not the job)
EOF
}

follow=0 name=
for a in "$@"; do
  case $a in
    -f|--follow) follow=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown option $a" >&2; exit 2 ;;
    *) name=$a ;;
  esac
done

if [ -z "$name" ]; then
  log="$(ls -t logs/*.log 2>/dev/null | head -n 1 || true)"
  [ -n "$log" ] || { echo "no logs in ./logs yet" >&2; exit 1; }
else
  name="$(basename "${name%.log}")"
  log="logs/$name.log"
  [ -f "$log" ] || { echo "no such log: $log" >&2; exit 1; }
fi
name="$(basename "$log" .log)"

echo "==> $log" >&2
# Progress bars rewrite one line with \r; show each update on its own line.
if [ "$follow" = 1 ] && [ "$(docker inspect --format '{{.State.Running}}' "$name" 2>/dev/null)" = true ]; then
  docker logs --tail 200 -f "$name" 2>&1 | tr '\r' '\n'
  echo "==> $name is no longer running ($(docker inspect --format 'exit code {{.State.ExitCode}}' "$name" 2>/dev/null || echo removed))" >&2
else
  tr '\r' '\n' <"$log"
fi
