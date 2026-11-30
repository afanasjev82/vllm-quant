#!/usr/bin/env bash
# Stop vllm-quant job containers gracefully (SIGINT, then up to 120 s to finish), or prune exited ones.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
source docker/lib.sh

usage() {
  cat <<'USAGE'
usage: ./stop.sh               stop the only running ./start.sh job
       ./stop.sh NAME...       stop these containers (./start.sh jobs or foreground ./vq ones)
       ./stop.sh --all         stop every running vllm-quant container
       ./stop.sh --prune       only remove exited vllm-quant containers (logs in ./logs stay);
                               combine with NAME or --all to stop and prune
Only containers of the compose project "vllm-quant" are touched.
USAGE
}

all=0 prune=0 names=()
while [ $# -gt 0 ]; do
  case $1 in
    --all) all=1 ;;
    --prune) prune=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) names+=("$1") ;;
  esac
  shift
done

running=($(vq_jobs))
if [ "$all" = 1 ]; then
  names=("${running[@]}")
elif [ ${#names[@]} -eq 0 ] && [ "$prune" = 0 ]; then
  started=($(vq_jobs --filter label=vllm-quant.kind=job))
  if [ ${#started[@]} -gt 1 ]; then
    printf 'several jobs are running; name one or use --all:\n'; printf '  %s\n' "${started[@]}"; exit 1
  fi
  names=("${started[@]}")
  if [ ${#names[@]} -eq 0 ]; then
    echo "no running ./start.sh job"
    [ ${#running[@]} -eq 0 ] || printf '  (foreground ./vq container, stop with Ctrl+C or ./stop.sh NAME: %s)\n' "${running[@]}"
  fi
fi

for n in "${names[@]}"; do
  [[ " ${running[*]} " == *" $n "* ]] || { echo "not a running vllm-quant container: $n" >&2; continue; }
  echo "stopping $n (SIGINT, up to 120 s)..."
  docker stop --signal SIGINT --timeout 120 "$n" >/dev/null
  # ./vq containers run with --rm and are gone by now; their exit code went to ./vq's terminal.
  code="$(docker inspect --format 'exit code {{.State.ExitCode}}' "$n" 2>/dev/null)" \
    || code='removed (foreground ./vq container; its exit code is in that terminal)'
  echo "  $code"
done
[ "$all" = 0 ] || [ ${#names[@]} -gt 0 ] || echo "no running vllm-quant container"

if [ "$prune" = 1 ]; then
  exited=($(docker ps -a --filter "label=com.docker.compose.project=$VQ_PROJECT" --filter status=exited \
    --filter status=created --format '{{.Names}}'))
  if [ ${#exited[@]} -gt 0 ]; then
    docker rm "${exited[@]}" >/dev/null
    printf 'removed %s\n' "${exited[@]}"
    [ -n "$(docker ps -aq --filter "label=com.docker.compose.project=$VQ_PROJECT")" ] \
      || docker network rm "${VQ_PROJECT}_default" >/dev/null 2>&1 || true
  else
    echo "nothing to prune"
  fi
fi
