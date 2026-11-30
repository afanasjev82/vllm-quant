#!/usr/bin/env bash
# Container entrypoint (under tini). Runs the command; with HYQ_WATCHDOG_GIB set, a background
# watchdog interrupts it when MemAvailable drops below that many GiB. Usage: entrypoint.sh CMD [ARGS...]
set -euo pipefail

[ $# -gt 0 ] || set -- hy-quant --help

if [ -n "${HYQ_WATCHDOG_GIB:-}" ]; then
  target=$$          # becomes the command's PID after exec below
  (
    # /proc/meminfo shows the host's values (unified memory; the cgroup does not see GPU memory).
    while sleep 5 && kill -0 "$target" 2>/dev/null; do
      avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
      if [ "$avail" -lt "$HYQ_WATCHDOG_GIB" ]; then
        echo "WATCHDOG $(date -Is) MemAvailable ${avail} GiB < ${HYQ_WATCHDOG_GIB} GiB: sending SIGINT" >&2
        kill -INT "$target" 2>/dev/null || exit 0
        for _ in $(seq 60); do sleep 1; kill -0 "$target" 2>/dev/null || exit 0; done
        echo "WATCHDOG $(date -Is) still running after 60 s: sending SIGTERM" >&2
        kill -TERM "$target" 2>/dev/null || true
        exit 0
      fi
    done
  ) &
  echo "watchdog: interrupting at MemAvailable < ${HYQ_WATCHDOG_GIB} GiB" >&2
fi

# exec keeps the PID, so tini delivers SIGINT straight to the command and its exit code is the container's.
exec "$@"
