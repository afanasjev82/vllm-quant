#!/usr/bin/env bash
# Start one hy-quant job detached in a named container; output is copied to ./logs/<name>.log.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
source docker/lib.sh

usage() {
  cat <<'USAGE'
usage: ./start.sh [--cpu] [--force] <hy-quant args...>
  e.g. ./start.sh convert hy-mt3-7b -s w4a16
       ./start.sh convert hy-mt3-30b-a3b -s nvfp4     (stop the smartech-translate stack first)

Runs the job in container hyq-<command>-<slug>-<timestamp> and copies its output to ./logs/.
convert preflight: no other hy-quant job, MemAvailable >= 40 GiB (>= 100 GiB and no vLLM
container for 30B recipes, --all or a recipe path; HYQ_MIN_GIB overrides the number); a
watchdog interrupts the job below 6 GiB. upload/publish get the token as a read-only file
that is deleted when the job ends; the kept container holds no secret.
  --cpu    no GPU in the container (also HYQ_CPU=1)
  --force  skip the memory / vLLM checks (must come before the hy-quant command)
Then: ./logs.sh -f   ./status.sh   ./stop.sh <name>
USAGE
}

force=0
while [ $# -gt 0 ]; do
  case $1 in
    --cpu) export HYQ_CPU=1; shift ;;
    --force) force=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { usage >&2; exit 2; }

hyq_parse_args "$@"
[ -n "$HYQ_CMD" ] || die "no hy-quant command in: $*"
hyq_init
slug=
hyq_has_opt --all 3 "${HYQ_REST[@]}" && slug=all
for a in "${HYQ_REST[@]}"; do
  [ -n "$slug" ] && break
  [[ $a != -* ]] && [ -d "$HYQ_CATALOG_DIR/$a" ] && slug=$a
done
name="hyq-${HYQ_CMD}${slug:+-$slug}-$(date +%Y%m%d-%H%M%S)"
name="$(echo "${name,,}" | tr -c 'a-z0-9.\n-' '-')"

HYQ_SECRET_DIR=
trap '[ -z "$HYQ_SECRET_DIR" ] || rm -rf -- "$HYQ_SECRET_DIR"' EXIT   # until the copier owns it
hyq_prepare_dirs
extra=()
if hyq_is_real_convert; then
  hyq_preflight_convert "$force" "${HYQ_REST[@]}"
  extra+=(-e HYQ_WATCHDOG_GIB=6)
elif [ "$HYQ_CMD" = upload ] || [ "$HYQ_CMD" = publish ]; then
  hyq_load_token
  extra+=("${HYQ_TOKEN_ARGS[@]}")
fi

hyq_ensure_image
hyq_compose --progress quiet run -d --name "$name" --label hy-quant.kind=job "${extra[@]}" \
  hy-quant hy-quant --no-color "$@" >/dev/null

# Copy the output to the host; the copier ends by itself when the container stops, then
# deletes the token file of an upload.
log="logs/$name.log"
nohup bash -c 'docker logs -f "$1"; docker wait "$1" >/dev/null 2>&1; [ -z "$2" ] || rm -rf -- "$2"' \
  hyq-copier "$name" "$HYQ_SECRET_DIR" >"$log" 2>&1 </dev/null &
disown
HYQ_SECRET_DIR=

echo "started $name"
echo "  log:    $log"
echo "  follow: ./logs.sh $name -f"
echo "  status: ./status.sh"
echo "  stop:   ./stop.sh $name"
