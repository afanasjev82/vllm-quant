#!/usr/bin/env bash
# List hy-quant containers (running and exited) and the last lines of each job log.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
source docker/lib.sh

case "${1:-}" in
  -h|--help) echo "usage: ./status.sh [LINES]   containers of project hy-quant, plus the last LINES (default 3) log lines"; exit 0 ;;
esac
lines=${1:-3}

docker ps -a --filter "label=com.docker.compose.project=$HYQ_PROJECT" \
  --format 'table {{.Names}}\t{{.Status}}\t{{.RunningFor}}\t{{.Label "hy-quant.kind"}}'

for n in $(hyq_jobs -a); do
  log="logs/$n.log"
  [ -f "$log" ] || continue
  echo
  echo "--- $n: $(docker inspect --format '{{if .State.Running}}running{{else}}exit code {{.State.ExitCode}}{{end}}' "$n")"
  tail -c 20000 "$log" | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -n "$lines"
done
echo
echo "MemAvailable: $(awk '/^MemAvailable:/ {printf "%.0f GiB", $2 / 1048576}' /proc/meminfo)"
