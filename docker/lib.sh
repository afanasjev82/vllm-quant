# Shared helpers for ./hq, ./start.sh, ./stop.sh, ./logs.sh, ./status.sh, ./build.sh. Sourced, not run.
# The caller has already cd'ed to the repository root.

export HYQ_UID="${HYQ_UID:-$(id -u)}"
export HYQ_GID="${HYQ_GID:-$(id -g)}"
HYQ_IMAGE=hy-quant:latest
HYQ_PROJECT=hy-quant
export COMPOSE_IGNORE_ORPHANS=1   # exited job containers are kept on purpose (exit codes)
declare -A HYQ_DOTENV=()

die() { echo "error: $*" >&2; exit 1; }

# docker compose, without the GPU reservation when HYQ_CPU=1.
hyq_compose() {
  local files=(-f compose.yaml)
  [ "${HYQ_CPU:-0}" = 1 ] && files+=(-f docker/compose.cpu.yaml)
  docker compose "${files[@]}" "$@"
}

# Hash of everything baked into the image; a mismatch with the image label means "rebuild".
hyq_source_hash() {
  find pyproject.toml uv.lock .python-version README.md Dockerfile docker/entrypoint.sh src \
      -type f -not -path '*/__pycache__/*' -print0 \
    | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16
}

hyq_build() {
  HYQ_GIT_DESCRIBE="$(git describe --always --dirty --tags 2>/dev/null || echo unknown)"
  HYQ_SOURCE_HASH="$(hyq_source_hash)"
  export HYQ_GIT_DESCRIBE HYQ_SOURCE_HASH
  DOCKER_BUILDKIT=1 hyq_compose build "$@" hy-quant
}

# Build on first use, and again when src/, the lock file or the Dockerfile changed.
hyq_ensure_image() {
  local have
  have="$(docker image inspect --format '{{index .Config.Labels "hy-quant.source-hash"}}' "$HYQ_IMAGE" 2>/dev/null || true)"
  if [ -z "$have" ]; then
    echo "hy-quant: building the image (first build downloads ~5-6 GB of wheels)..." >&2
    hyq_build >&2
  elif [ "$have" != "$(hyq_source_hash)" ]; then
    echo "hy-quant: sources changed since the image was built; rebuilding..." >&2
    hyq_build >&2
  fi
}

# --------------------------------------------------------------------------- #
# Arguments
# --------------------------------------------------------------------------- #
# Split hy-quant arguments into HYQ_GLOBAL (options before the command), HYQ_CMD and HYQ_REST
# (everything after it); HYQ_ENV_FILE is the --env-file value, if any. --catalog-dir, --models-dir
# and --env-file take a value; argparse also accepts any unambiguous prefix (--models) and --opt=value.
hyq_parse_args() {
  HYQ_GLOBAL=() HYQ_CMD= HYQ_REST=() HYQ_ENV_FILE=
  while [ $# -gt 0 ]; do
    case $1 in
      --e*=*) HYQ_GLOBAL+=("$1"); HYQ_ENV_FILE=${1#*=} ;;
      --c*=*|--m*=*) HYQ_GLOBAL+=("$1") ;;
      --c*|--m*|--e*)
        HYQ_GLOBAL+=("$1" "${2-}")
        [[ $1 == --e* ]] && HYQ_ENV_FILE=${2-}
        if [ $# -ge 2 ]; then shift; fi ;;
      -*) HYQ_GLOBAL+=("$1") ;;
      *) HYQ_CMD=$1; shift; HYQ_REST=("$@"); return 0 ;;
    esac
    shift
  done
}

# True when an argument is FULL or an unambiguous argparse prefix of it at least MIN chars long.
hyq_has_opt() {
  local full=$1 min=$2 a; shift 2
  for a in "$@"; do
    a=${a%%=*}
    [ ${#a} -ge "$min" ] && [ "${full#"$a"}" != "$full" ] && return 0
  done
  return 1
}

# --------------------------------------------------------------------------- #
# .env and host directories
# --------------------------------------------------------------------------- #
hyq_trim() { if [[ $1 =~ ^[[:space:]]*(.*[^[:space:]])[[:space:]]*$ ]]; then REPLY=${BASH_REMATCH[1]}; else REPLY=; fi; }

# Parse FILE into HYQ_DOTENV the way hy-quant's env.parse_dotenv does (last line wins).
# Prints nothing: the file holds HF_TOKEN.
hyq_read_dotenv() {
  local line key value q
  HYQ_DOTENV=()
  [ -f "$1" ] && [ -r "$1" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    hyq_trim "$line"; line=$REPLY
    [ -n "$line" ] && [[ $line != '#'* ]] || continue
    if [[ $line == 'export '* ]]; then hyq_trim "${line#export }"; line=$REPLY; fi
    [[ $line == *=* ]] || continue
    hyq_trim "${line%%=*}"; key=$REPLY
    [[ $key =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    hyq_trim "${line#*=}"; value=$REPLY
    q=${value:0:1}
    if [ ${#value} -ge 2 ] && { [ "$q" = '"' ] || [ "$q" = "'" ]; } && [ "${value: -1}" = "$q" ]; then
      value=${value:1:${#value}-2}
    else
      hyq_trim "${value%%" #"*}"; value=$REPLY
    fi
    HYQ_DOTENV[$key]=$value
  done <"$1"
}

# $1 from the environment when set there, else from the env file (as hy-quant's load_dotenv).
hyq_setting() {
  if [ -n "${!1+x}" ]; then REPLY=${!1}; else REPLY=${HYQ_DOTENV[$1]:-}; fi
  [[ $REPLY == '~/'* ]] && REPLY=$HOME/${REPLY#'~/'}
  return 0
}

# Read the env file (--env-file, default ./.env) and pick the host directories to mount:
# HYQ_HF_HOME > HF_HOME > ~/.cache/huggingface, HYQ_MODELS_DIR > HY_QUANT_MODELS > ./models,
# HYQ_CATALOG_DIR > HY_QUANT_CATALOG > ./catalog (environment first, then the env file).
hyq_init() {
  hyq_read_dotenv "${HYQ_ENV_FILE:-.env}"
  hyq_setting HF_HOME;          export HYQ_HF_HOME="${HYQ_HF_HOME:-${REPLY:-$HOME/.cache/huggingface}}"
  hyq_setting HY_QUANT_MODELS;  export HYQ_MODELS_DIR="${HYQ_MODELS_DIR:-${REPLY:-./models}}"
  hyq_setting HY_QUANT_CATALOG; export HYQ_CATALOG_DIR="${HYQ_CATALOG_DIR:-${REPLY:-./catalog}}"
}

# Bind-mount sources must exist and belong to the user, or Docker creates them as root.
hyq_prepare_dirs() {
  mkdir -p "${HYQ_MODELS_DIR:-models}" "${HYQ_CATALOG_DIR:-catalog}" calibration tests .cache logs \
    "${HYQ_HF_HOME:-$HOME/.cache/huggingface}"
}

# For upload/publish only. Resolves the token as hy-quant does (environment first, then the env
# file; HF_TOKEN before HUGGING_FACE_HUB_TOKEN) and hands it over as a read-only file in a private
# directory (HYQ_SECRET_DIR; the caller deletes it when the container is gone), never through the
# container's environment or a command line, so `docker inspect` shows no secret.
# Sets HYQ_TOKEN_ARGS to the extra `docker compose run` arguments.
hyq_load_token() {
  local file=${HYQ_ENV_FILE:-.env} mode token
  HYQ_TOKEN_ARGS=(-e HF_TOKEN_PATH=/hf/token) HYQ_SECRET_DIR=   # no token: a previous `hf login`
  if [ -f "$file" ]; then
    mode="$(stat -c '%a' "$file")"
    case "$mode" in
      *00) ;;
      *) echo "warning: $file is readable by group/others (mode $mode); run: chmod 600 $file" >&2 ;;
    esac
  fi
  hyq_setting HF_TOKEN; token=$REPLY
  [ -n "$token" ] || { hyq_setting HUGGING_FACE_HUB_TOKEN; token=$REPLY; }
  hyq_trim "$token"; token=$REPLY
  if [ -n "$token" ]; then
    HYQ_SECRET_DIR="$(mktemp -d "${XDG_RUNTIME_DIR:-$PWD/.cache}/hyq-secret.XXXXXX")"
    (umask 077; printf '%s\n' "$token" >"$HYQ_SECRET_DIR/hf_token")
    HYQ_TOKEN_ARGS=(-v "$HYQ_SECRET_DIR/hf_token:/run/secrets/hf_token:ro" -e HF_TOKEN_PATH=/run/secrets/hf_token)
  fi
  hyq_setting HF_NAMESPACE
  if [ -n "$REPLY" ]; then export HF_NAMESPACE=$REPLY; HYQ_TOKEN_ARGS+=(-e HF_NAMESPACE); fi
  return 0
}

# --------------------------------------------------------------------------- #
# Jobs and the convert preflight
# --------------------------------------------------------------------------- #
hyq_jobs() {  # names of hy-quant containers; extra args go to docker ps (-a, --filter ...)
  docker ps "$@" --filter "label=com.docker.compose.project=$HYQ_PROJECT" --format '{{.Names}}'
}

# True when a convert must be treated as 30B-sized: --all (or a prefix), anything mentioning 30b,
# a recipe path or a --catalog-dir override (size unknown), or no catalog slug at all. Only a
# convert of catalog slugs whose recipes do not mention 30b counts as small. Args: HYQ_REST.
hyq_convert_is_big() {
  local a slug slugs=0 catalog=${HYQ_CATALOG_DIR:-catalog}
  hyq_has_opt --catalog-dir 3 "${HYQ_GLOBAL[@]}" && return 0
  hyq_has_opt --all 3 "$@" && return 0
  for a in "$@"; do
    case "${a,,}" in *30b*) return 0 ;; esac
    [[ $a == -* ]] && continue
    slug=${a#./}; slug=${slug%/recipe.toml}; slug=${slug%/}; slug=${slug#catalog/}
    if [[ $slug != */* ]] && [ -f "$catalog/$slug/recipe.toml" ]; then
      grep -qi 30b "$catalog/$slug/recipe.toml" && return 0
      slugs=$((slugs + 1))
    elif [[ $a == */* || $a == *.toml ]] || [ -e "$a" ]; then
      return 0
    fi
  done
  [ "$slugs" -eq 0 ]
}

# Refuse a conversion the machine cannot hold (see HANDOFF.md, "Memory"). $1=1 skips the memory
# and vLLM checks; a second conversion is always refused. Remaining args: HYQ_REST.
hyq_preflight_convert() {
  local force=$1; shift
  local others native avail need=${HYQ_MIN_GIB:-40} big=0 vllm
  others="$(hyq_jobs | paste -sd ' ')"
  [ -z "$others" ] || die "another hy-quant container is running: $others (see ./status.sh, stop with ./stop.sh)"
  native="$(pgrep -af '^([^ ]*python[^ ]* )?[^ ]*\.venv/bin/hy-quant( |$)' || true)"
  [ -z "$native" ] || die "a hy-quant process is running outside Docker: $native"

  if hyq_convert_is_big "$@"; then big=1; need=${HYQ_MIN_GIB:-100}; fi
  avail=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  vllm="$(docker ps --format '{{.Names}} ({{.Image}})' | grep -Ei 'vllm|ltengine' || true)"
  echo "preflight: MemAvailable ${avail} GiB (need >= ${need} GiB$([ "$big" = 1 ] && echo ', 30B-sized'))" >&2
  if [ "$force" = 1 ]; then
    echo "preflight: --force given, not enforcing memory or vLLM checks" >&2
    return 0
  fi
  if [ "$big" = 1 ] && [ -n "$vllm" ]; then
    echo "error: a 30B conversion (or --all, or a recipe path) needs the vLLM stack stopped (~40 GiB):" >&2
    echo "$vllm" | sed 's/^/  /' >&2
    echo "Stop it yourself, e.g.: (cd ~/projects/smartech-translate && ./stop.sh); start it again afterwards." >&2
    exit 1
  fi
  [ "$avail" -ge "$need" ] \
    || die "MemAvailable ${avail} GiB < ${need} GiB. Free memory, or override with --force before the command."
}

# The watchdog and preflight apply to a real convert, not to --dry-run (or its prefixes).
hyq_is_real_convert() { [ "$HYQ_CMD" = convert ] && ! hyq_has_opt --dry-run 4 "${HYQ_REST[@]}"; }
