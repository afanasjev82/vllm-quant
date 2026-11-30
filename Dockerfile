# syntax=docker/dockerfile:1
# vllm-quant in a container: the host needs only Docker + the NVIDIA container toolkit.
# Build through ./build.sh (or any ./vq / ./start.sh call, which builds on first use).

ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.21@sha256:a7aed3216253ee804de3e2d8afa5073baa1a177335345d43845cd4165e43b711

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE}

# tini: PID 1 that forwards SIGINT (docker stop) to the job.
# gcc/g++/libc6-dev: Triton (NVFP4 kernels) builds its launcher with the system C compiler,
# and torch.compile on CPU tensors needs a C++ compiler.
RUN apt-get update \
 && apt-get install -y --no-install-recommends tini procps ca-certificates gcc g++ libc6-dev \
 && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

# A real passwd entry: getpass.getuser() (torch inductor, triton) fails without one.
ARG UID=1000
ARG GID=1000
RUN groupadd --gid "${GID}" vq \
 && useradd --uid "${UID}" --gid "${GID}" --create-home --shell /bin/bash vq \
 && mkdir -p /cache /hf \
 && chown "${UID}:${GID}" /cache /hf

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first (the 5-6 GB layer), cached until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev

# Then the project itself, installed editable so PROJECT_ROOT is /app. uv 0.12 misreads the
# manylinux2014_sbsa tag of nvidia-cusparselt and would reinstall it here (a second 274 MB layer);
# --inexact + --no-install-package keeps the copy from the step above.
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    env -u UV_COMPILE_BYTECODE uv sync --locked --no-dev --inexact --no-install-package nvidia-cusparselt-cu13

ENV PATH=/app/.venv/bin:${PATH} \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/vq \
    HF_HOME=/hf \
    XDG_CACHE_HOME=/cache/xdg \
    TRITON_CACHE_DIR=/cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
    TOKENIZERS_PARALLELISM=false \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    VLLM_QUANT_MODELS=/app/models \
    VLLM_QUANT_CATALOG=/app/catalog \
    VLLM_QUANT_CALIBRATION=/app/calibration/profiles

COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/entrypoint.sh

USER vq

# CPU-only smoke test at build time: no GPU is attached while building.
RUN python -c "import torch, transformers, llmcompressor, vllm_quant; \
print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, \
'| llmcompressor', llmcompressor.__version__, '| vllm_quant', vllm_quant.__version__)"

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["vllm-quant", "--help"]

# Last, so a new commit only rebuilds this metadata layer.
ARG GIT_DESCRIBE=unknown
ARG SOURCE_HASH=unknown
LABEL org.opencontainers.image.title="vllm-quant" \
      org.opencontainers.image.revision="${GIT_DESCRIBE}" \
      vllm-quant.source-hash="${SOURCE_HASH}"
