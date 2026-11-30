#!/usr/bin/env bash
# (Re)build the hy-quant image. Extra arguments go to `docker compose build` (e.g. --no-cache).
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
source docker/lib.sh

case "${1:-}" in
  -h|--help) echo "usage: ./build.sh [docker compose build options, e.g. --no-cache]"; exit 0 ;;
esac

hyq_build "$@"
docker image inspect --format \
  'built {{index .RepoTags 0}}  {{.Id}}  {{.Size}} bytes  revision={{index .Config.Labels "org.opencontainers.image.revision"}}' \
  "$HYQ_IMAGE"
