#!/bin/bash

# MTP-RL baseline using slime at /aifs4su/guhao/MTP/slime

set -ex

# for rerun the task (avoid killing unrelated jobs)
pkill -f "sglang" 2>/dev/null || true
sleep 3
ray stop --force || true
pkill -9 ray 2>/dev/null || true
pkill -9 python 2>/dev/null || true
sleep 3
pkill -9 ray 2>/dev/null || true
pkill -9 python 2>/dev/null || true
export no_proxy="127.0.0.1,localhost"
export NO_PROXY="127.0.0.1,localhost"

# Use short per-run Ray temp dir to avoid AF_UNIX path length limit (107 bytes).
RUN_TAG="b${SLURM_JOB_ID:-0}_$$"
export RAY_TMPDIR="/tmp/ray_${RUN_TAG}"
mkdir -p "$RAY_TMPDIR"
export RAY_RUNTIME_ENV_TEMPORARY_REFERENCE_EXPIRATION_S=36000

# prevent python stdout/stderr buffering
export PYTHONUNBUFFERED=1

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SLIME_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/mimo-7B-rl.sh"

CKPT_ARGS=(
  --hf-checkpoint /aifs4su/guhao/Models/MiMo-7B-RL
  --ref-load /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL_torch_dist
  --load /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL-slime-mtp-klce-tp4/
  --save /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL-slime-mtp-klce-tp4/
  --save-interval 100
)

# Optional override for loading a specific checkpoint step.
# Default is empty: rely on latest_checkpointed_iteration.txt.
# Example manual override: export CKPT_STEP=799
CKPT_STEP=${CKPT_STEP:-}
if [ -n "${CKPT_STEP}" ]; then
  CKPT_ARGS+=(--ckpt-step "${CKPT_STEP}")
fi

ROLLOUT_ARGS=(
   --prompt-data /aifs4su/guhao/MTP/DATA/dapo-math-17k.jsonl
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type deepscaler
   --num-rollout 3000
   --rollout-batch-size 8
   --n-samples-per-prompt 8
   --rollout-max-response-len 8192
   --rollout-temperature 1
   --num-steps-per-rollout 1
   --global-batch-size 64
   --balance-data
)

EVAL_ARGS=(
   --eval-interval 100
   --eval-prompt-data aime /aifs4su/guhao/MTP/DATA/aime-2024.jsonl
   --n-samples-per-eval-prompt 1
   --eval-max-response-len 8192
   --eval-top-p 1
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 16384
)


GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

export WANDB_API_KEY="7e8a392119c0088e7ef937fb199e723cde5cb16b"
WANDB_ARGS=(
   --use-wandb
   --wandb-project MTP
   --wandb-key ${WANDB_API_KEY}
   --wandb-group slime-mtp-klce-tp4-init-perprompt8-responselen8192-mimo-7B
)

# Resume logging to the original W&B run.
# WANDB_RESUME_RUN_ID=${WANDB_RESUME_RUN_ID:-k0dv0xv8}
# if [ -n "${WANDB_RESUME_RUN_ID}" ]; then
#   WANDB_ARGS+=(
#     --wandb-run-id "${WANDB_RESUME_RUN_ID}"
#     --disable-wandb-random-suffix
#   )
# fi

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.25

   --sglang-speculative-algorithm EAGLE
   --sglang-speculative-num-steps 3
   --sglang-speculative-eagle-topk 1
   --sglang-speculative-num-draft-tokens 4

   --sglang-attention-backend fa3
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

MTP_CE_COEF=${MTP_CE_COEF:-0.2}
MTP_KL_COEF=${MTP_KL_COEF:-1.0}
MTP_TVD_COEF=${MTP_TVD_COEF:-0.0}
MTP_LOSS_SCALE=${MTP_LOSS_SCALE:-0.2}
MTP_INPUT_MODE=${MTP_INPUT_MODE:-teacher_forced}

SPEC_ARGS=(
   --mtp-num-layers 1
   --enable-mtp-training
   --mtp-loss-mode ce_kl
   --mtp-ce-coef ${MTP_CE_COEF}
   --mtp-kl-coef ${MTP_KL_COEF}
   --mtp-tvd-coef ${MTP_TVD_COEF}
   --mtp-input-mode ${MTP_INPUT_MODE}
   --mtp-loss-scaling-factor ${MTP_LOSS_SCALE}
)

# 1: use accepted-token mask in MTP loss; 0: ignore it (pure MTP-RL on full_loss_masks).
# Default is 0 for "no acc token mask" experiments.
MTP_USE_ACC_TOKEN_MASK=${MTP_USE_ACC_TOKEN_MASK:-0}
if [ "${MTP_USE_ACC_TOKEN_MASK}" = "1" ]; then
  SPEC_ARGS+=(--mtp-use-acc-token-mask)
else
  SPEC_ARGS+=(--no-mtp-use-acc-token-mask)
fi

# launch the master node of ray in container
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
# ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats
ray start --head --temp-dir "${RAY_TMPDIR}" --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats

# Build the runtime environment JSON - working_dir points to THIS slime folder
RUNTIME_ENV_JSON="{
  \"working_dir\": \"${SLIME_ROOT}\",
  \"excludes\": [\".git\", \"logs\", \"*.zip\", \"ray_logs\"],
  \"env_vars\": {
    \"PYTHONPATH\": \"${SLIME_ROOT}:/aifs4su/guhao/MTP/Megatron-LM\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\"
  }
}"

JOB_SUBMIT_OUTPUT=$(
  ray job submit --address="http://127.0.0.1:8265" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    -- python3 train.py \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node 8 \
    --colocate \
    ${MODEL_ARGS[@]} \
    ${CKPT_ARGS[@]} \
    ${ROLLOUT_ARGS[@]} \
    ${OPTIMIZER_ARGS[@]} \
    ${GRPO_ARGS[@]} \
    ${WANDB_ARGS[@]} \
    ${PERF_ARGS[@]} \
    ${EVAL_ARGS[@]} \
    ${SGLANG_ARGS[@]} \
    ${MISC_ARGS[@]} \
    ${SPEC_ARGS[@]}
)
#--actor-num-gpus-per-node 8 \
echo "${JOB_SUBMIT_OUTPUT}"

JOB_ID=$(echo "${JOB_SUBMIT_OUTPUT}" | grep -o 'raysubmit_[A-Za-z0-9]\+' | head -n 1)

if [ -n "${JOB_ID}" ]; then
  echo "Captured Ray job id: ${JOB_ID}"
  LOG_DIR="${SLIME_ROOT}/logs"
  mkdir -p "${LOG_DIR}"
  ray job logs "${JOB_ID}" --follow > "${LOG_DIR}/ray-${JOB_ID}.log" 2>&1
else
  echo "Warning: failed to parse Ray job id from submission output, skip log capture."
fi
