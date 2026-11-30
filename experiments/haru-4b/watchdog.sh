#!/usr/bin/env bash
# Stop the AWQ spike jobs if MemAvailable drops below 6 GiB (the machine has hung under memory exhaustion before).
while pgrep -f ".venv/bin/python .*awq.py" >/dev/null; do
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt 6 ]; then
    echo "$(date -Is) MemAvailable ${avail} GiB < 6: stopping awq.py"
    pkill -INT -f ".venv/bin/python .*awq.py"; sleep 20
    pkill -TERM -f ".venv/bin/python .*awq.py"
  fi
  sleep 10
done
echo "$(date -Is) awq.py no longer running; watchdog exits"
