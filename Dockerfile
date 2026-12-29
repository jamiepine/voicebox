# ============================================================
# Voicebox — Local TTS Server with Web UI
# 3-stage build: Frontend → Python deps → Runtime
#
# Build variants (PYTORCH_VARIANT):
#   cuda (default): docker compose up --build
#                   PyTorch from PyPI. On x86_64 that is the CUDA build, which
#                   also runs on CPU; on arm64 it is CPU-only.
#   cpu:            docker build --build-arg PYTORCH_VARIANT=cpu .
#                   CPU-only PyTorch wheels, a much smaller image.
#   rocm (AMD GPU): docker compose -f docker-compose.yml -f docker-compose.rocm.yml up --build
# ============================================================

# Top-level ARG so it is visible to all stages.
ARG PYTORCH_VARIANT=cuda

# === Stage 1: Build frontend ===
FROM oven/bun:1 AS frontend

WORKDIR /build

# Copy workspace config and frontend source
COPY package.json bun.lock CHANGELOG.md THIRD_PARTY_NOTICES.md ./
COPY legal/ ./legal/
COPY app/ ./app/
COPY web/ ./web/

# Normalize line endings first (a Windows CRLF checkout would otherwise
# defeat the `-z 's/,\n  ]/…/'` match below, since it's LF-anchored), then
# strip workspaces not needed for web build, and fix trailing comma
RUN sed -i 's/\r$//' package.json && \
    sed -i '/"tauri"/d' package.json && \
    sed -i -z 's/,\n  ]/\n  ]/' package.json
RUN bun install --no-save
# Build frontend (skip tsc — upstream has pre-existing type errors)
RUN cd web && bunx --bun vite build


# === Stage 2: Build Python dependencies ===
FROM python:3.12-slim AS backend-builder

# Re-declare ARG inside the stage (Docker scoping requirement).
ARG PYTORCH_VARIANT=cuda

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip

COPY backend/requirements.txt backend/requirements-nodeps.txt ./

# ROCm wheel index. 7.2 is the oldest PyTorch ROCm index with torch>=2.10
# (the CVE-2026-24747 floor in requirements.txt); the 6.x indexes stop at 2.9.1.
ARG ROCM_VERSION=7.2

# For ROCm and CPU, make the matching PyTorch index primary so every install
# below resolves torch to those wheels instead of the default CUDA build.
RUN case "$PYTORCH_VARIANT" in \
      cuda) ;; \
      cpu) \
        printf '[global]\nindex-url = https://download.pytorch.org/whl/cpu\nextra-index-url = https://pypi.org/simple\n' > /etc/pip.conf ;; \
      rocm) \
        pip install --no-cache-dir --prefix=/install \
          --index-url "https://download.pytorch.org/whl/rocm${ROCM_VERSION}" \
          "torch>=2.10.0" "torchaudio>=2.10.0" && \
        printf '[global]\nindex-url = https://download.pytorch.org/whl/rocm%s\nextra-index-url = https://pypi.org/simple\n' "$ROCM_VERSION" > /etc/pip.conf ;; \
      *) \
        echo "Unknown PYTORCH_VARIANT '$PYTORCH_VARIANT' (expected cuda, cpu or rocm)" >&2; exit 1 ;; \
    esac

RUN pip install --no-cache-dir --prefix=/install -r requirements.txt
RUN pip install --no-cache-dir --prefix=/install --no-deps -r requirements-nodeps.txt
RUN pip install --no-cache-dir --prefix=/install \
    git+https://github.com/QwenLM/Qwen3-TTS.git


# === Stage 3: Runtime ===
FROM python:3.12-slim

# Create non-root user; the entrypoint joins GPU device groups at runtime.
RUN groupadd -r voicebox && \
    useradd -r -g voicebox -m -s /bin/bash voicebox

# Create HuggingFace cache directory for the named volume
RUN mkdir -p /home/voicebox/.cache/huggingface \
    && chown -R voicebox:voicebox /home/voicebox/.cache/huggingface

# Create voice generations directory for the named volume
RUN mkdir -p /app/data/generations \
    && chown -R voicebox:voicebox /app/data/generations

WORKDIR /app

# Install only runtime system dependencies (gosu drops root in the entrypoint).
# sox is required by qwen-tts's speech_vq X-vector extractor, which shells
# out to it via the `sox` Python bindings for reference-audio normalization.
# gcc/g++ are required by Triton (used by some torch ops, e.g.
# bmm_outer_product) to JIT-compile its CUDA driver shim on first use --
# without them, PyTorch's CUDA-capable build crashes with "Failed to find
# C compiler" even when a GPU is actually present.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    sox \
    gcc \
    g++ \
    curl \
    gosu \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder stage
COPY --from=backend-builder /install /usr/local

# Copy backend application code
COPY --chown=voicebox:voicebox backend/ /app/backend/

# GPL-3.0 text, source offer and third-party notices
COPY legal/ /app/legal/
COPY THIRD_PARTY_NOTICES.md /app/legal/THIRD_PARTY_NOTICES.md

# Copy built frontend from frontend stage
COPY --from=frontend --chown=voicebox:voicebox /build/web/dist /app/frontend/

# Create data directories owned by non-root user
RUN mkdir -p /app/data/generations /app/data/profiles /app/data/cache \
    && chown -R voicebox:voicebox /app/data

# Expose the API port
EXPOSE 17493

# Health check — auto-restart if the server hangs
HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=60s \
    CMD curl -f http://localhost:17493/health || exit 1

# Entrypoint joins GPU groups then drops to the voicebox user.
# Normalize CRLF (a Windows checkout otherwise leaves the shebang as
# `#!/bin/sh\r`, which Linux can't resolve — reported as a misleading
# "no such file or directory" even though the file exists).
COPY --chmod=755 scripts/rocm-entrypoint.sh /usr/local/bin/entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "17493"]
