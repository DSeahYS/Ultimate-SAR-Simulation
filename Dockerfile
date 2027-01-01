# syntax=docker/dockerfile:1.7

# Stage 1: build the React/TypeScript/Three.js frontend bundle (`apps/web/dist`)
FROM node:22-bookworm-slim AS web-builder
WORKDIR /web

COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci

COPY apps/web/ ./
RUN npm run build

# Stage 2: CUDA 12.9 runtime matching uv.lock Blackwell sm_120 wheels
# (cuda-toolkit==12.9.2.0, nvidia-cuda-runtime-cu12==12.9.79)
#
# NOTE: Optional `isce3-cuda` (Apache-2.0, US EAR99 NLR) intentionally stays in a
# separate conda-forge stage/environment (see scripts/bootstrap_isce3.sh) and is
# NOT baked into the default runtime image so HDF5/CUDA pins never conflict.
FROM nvidia/cuda:12.9.1-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libatomic1 \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Pinned uv matching the WSL2 development environment (uv 0.14.0)
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /usr/local/bin/

RUN groupadd --system --gid 10001 sarsim \
    && useradd --system --uid 10001 --gid sarsim --create-home --shell /bin/bash sarsim \
    && mkdir -p /app /opt/venv /opt/uv/python /home/sarsim/sarsim-runs \
    && chown -R sarsim:sarsim /app /opt/venv /opt/uv /home/sarsim

USER sarsim
WORKDIR /app

RUN uv python install 3.12

COPY --chown=sarsim:sarsim pyproject.toml uv.lock README.md ./
COPY --chown=sarsim:sarsim src ./src
COPY --chown=sarsim:sarsim scripts ./scripts
COPY --chown=sarsim:sarsim fixtures ./fixtures

RUN uv sync --frozen --extra physics --extra imaging --extra api --no-dev

# Pre-built UI bundle ready for static hosting / reverse proxy alongside the API
COPY --from=web-builder --chown=sarsim:sarsim /web/dist /app/apps/web/dist

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "sarsim.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
