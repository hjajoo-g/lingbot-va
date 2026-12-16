#!/usr/bin/bash

set -x

umask 007
 
NGPU=${NGPU:-"8"}
NNODES=${NNODES:-"1"}
NODE_RANK=${NODE_RANK:-"${JOB_COMPLETION_INDEX:-0}"}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-"29501"}
PORT=${PORT:-"1106"}
LOG_RANK=${LOG_RANK:-"0"}
TORCHFT_LIGHTHOUSE=${TORCHFT_LIGHTHOUSE:-"http://localhost:29510"}
CONFIG_NAME=${CONFIG_NAME:-"robotwin_train"} # robotwin_train, libero_train

overrides=""
if [ $# -ne 0 ]; then
    overrides="$*"
fi

export WANDB_API_KEY="${WANDB_API_KEY:-your key}"
export WANDB_BASE_URL="${WANDB_BASE_URL:-your url}"
export WANDB_TEAM_NAME="${WANDB_TEAM_NAME:-your team name}"
export WANDB_PROJECT="${WANDB_PROJECT:-your project}"

## node setting
num_gpu=${NGPU}
master_port=${MASTER_PORT}
log_rank=${LOG_RANK}
torchft_lighthouse=${TORCHFT_LIGHTHOUSE}
config_name=${CONFIG_NAME}

## cmd setting
export TOKENIZERS_PARALLELISM=false
rank_filter_args=()
if [ "${log_rank}" != "all" ] && [ -n "${log_rank}" ]; then
    rank_filter_args=(--local-ranks-filter="${log_rank}")
fi
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" TORCHFT_LIGHTHOUSE=${torchft_lighthouse} \
python -m torch.distributed.run \
    --nnodes=${NNODES} \
    --node_rank=${NODE_RANK} \
    --nproc_per_node=${num_gpu} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${master_port} \
    "${rank_filter_args[@]}" \
    --tee 3 \
    -m wan_va.train --config-name ${config_name} $overrides
