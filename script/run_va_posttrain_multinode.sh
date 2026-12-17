#!/usr/bin/env bash
# Parameterized single-node (1x8) and multi-node (e.g., 4x8 = 32 GPU) torchrun launcher.
# Upstream wan_va/train.py already reads RANK/LOCAL_RANK/WORLD_SIZE with env:// rendezvous;
# this script generalizes the single-node upstream shell launcher to multi-node runs.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NNODES=${NNODES:-1}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29501}
RDZV_ID=${RDZV_ID:-lbva-train}
TRAIN_SCRIPT=${TRAIN_SCRIPT:-${REPO_DIR}/wan_va/train.py}
CONFIG_NAME=${CONFIG_NAME:-robotwin_train}
SAVE_ROOT=${SAVE_ROOT:-./train_out}
LOG_RANK=${LOG_RANK:-0}

export PYTHONPATH="${REPO_DIR}/wan_va:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
export PYTHONUNBUFFERED=1

if [[ "${NNODES}" -eq 1 ]]; then
  exec torchrun \
    --standalone \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --local-ranks-filter="${LOG_RANK}" \
    "${TRAIN_SCRIPT}" --config-name "${CONFIG_NAME}" --save-root "${SAVE_ROOT}" "$@"
else
  exec torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    --rdzv_id="${RDZV_ID}" \
    --local-ranks-filter="${LOG_RANK}" \
    "${TRAIN_SCRIPT}" --config-name "${CONFIG_NAME}" --save-root "${SAVE_ROOT}" "$@"
fi
