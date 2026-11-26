#!/usr/bin/env bash

# Run with bash scripts/serve_qwen38_27b.sh [additional vLLM arguments].
# Set QWEN_MODE to instruct (default) or thinking.
# The default port (8888) matches the pants_qc client.
# Use --llm-engine vllm-Qwen/Qwen3.8-27B to connect the client to this server.
set -eo pipefail

export QWEN_MODE="${QWEN_MODE:-instruct}"
case "$QWEN_MODE" in
    thinking|instruct) ;;
    *) printf 'QWEN_MODE must be thinking or instruct.\n' >&2; exit 2 ;;
esac
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Initialize Conda in this non-interactive shell and activate the llm environment.
conda_base="$(conda info --base)"
source "${conda_base}/etc/profile.d/conda.sh"
conda activate llm
set -u

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}"
# The request-defaults middleware runs in the Python frontend.
export VLLM_USE_RUST_FRONTEND=0
# Limit CPU threads per worker. Set OMP_NUM_THREADS to override the default.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
# Use the configured cache directory for both model configuration and weights.
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}}"
mkdir -p "${HF_HUB_CACHE}"

# Set MAX_MODEL_LEN to override the default context length of 32,768 tokens.
# The Conda compiler toolchain sets HOST, so use API_HOST for the bind address.
# The server listens on localhost by default. Set API_HOST=0.0.0.0 for remote access.
exec vllm serve Qwen/Qwen3.8-27B \
    --download-dir "${HF_HUB_CACHE}" \
    --tensor-parallel-size 4 \
    --host "${API_HOST:-127.0.0.1}" \
    --port "${PORT:-8888}" \
    --max-model-len "${MAX_MODEL_LEN:-32768}" \
    --reasoning-parser qwen3 \
    --middleware pants_qc.llm.qwen38_serving.Qwen38Defaults \
    "$@"
