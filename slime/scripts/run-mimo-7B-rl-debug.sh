#!/bin/bash

set -ex

# -----------------------------
# Safer cleanup for a debug run
# -----------------------------
ray stop --force || true
pkill -f "sglang" 2>/dev/null || true
sleep 2
pkill -9 ray 2>/dev/null || true
pkill -9 python 2>/dev/null || true
sleep 3
pkill -9 ray 2>/dev/null || true
pkill -9 python 2>/dev/null || true

export RAY_TMPDIR=/aifs4su/guhao/MTP/ray_tmp
mkdir -p "$RAY_TMPDIR"
rm -rf "$RAY_TMPDIR"/ray/session_* 2>/dev/null || true

export no_proxy="127.0.0.1,localhost"
export NO_PROXY="127.0.0.1,localhost"
export RAY_RUNTIME_ENV_TEMPORARY_REFERENCE_EXPIRATION_S=36000

# prevent buffering
export PYTHONUNBUFFERED=1

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/mimo-7B-rl.sh"

# -----------------------------
# Signal-boost knobs (override via env)
# -----------------------------
ROLLOUT_MAX_RESPONSE_LEN=${ROLLOUT_MAX_RESPONSE_LEN:-8192}
ROLLOUT_TEMPERATURE=${ROLLOUT_TEMPERATURE:-1}
TRUNCATED_REWARD_SHAPING_COEF=${TRUNCATED_REWARD_SHAPING_COEF:-0.0}

# -----------------------------
# Checkpoints
# -----------------------------
CKPT_ARGS=(
  --hf-checkpoint /aifs4su/guhao/Models/MiMo-7B-RL
  --ref-load /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL_torch_dist
  --load /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL-slime-plain-grpo/
  --save /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL-slime-plain-grpo/
  --save-interval 100
)

# Force loading a specific checkpoint step (overrides latest_checkpointed_iteration.txt).
# Remove after the first successful resumed run (latest will be correct from then on).
CKPT_STEP=${CKPT_STEP:-}
if [ -n "${CKPT_STEP}" ]; then
  CKPT_ARGS+=(--ckpt-step "${CKPT_STEP}")
fi

# -----------------------------
# Medium-scale validation run
# -----------------------------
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
   --rollout-max-response-len ${ROLLOUT_MAX_RESPONSE_LEN}
   --rollout-temperature ${ROLLOUT_TEMPERATURE}
   --num-steps-per-rollout 1
   --global-batch-size 64

   --balance-data
)

# -----------------------------
# Disable eval for validation run
# -----------------------------
EVAL_ARGS=(
   --eval-interval 100
   --eval-prompt-data aime /aifs4su/guhao/MTP/DATA/aime-2024.jsonl
   --n-samples-per-eval-prompt 1
   --eval-max-response-len 8192
   --eval-top-p 1
)
# -----------------------------
# Performance / parallelism
# -----------------------------
PERF_ARGS=(
   --tensor-model-parallel-size 2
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

# -----------------------------
# GRPO settings
# -----------------------------
GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --truncated-reward-shaping-coef ${TRUNCATED_REWARD_SHAPING_COEF}
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
)

# -----------------------------
# Optimizer
# -----------------------------
OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
)

# -----------------------------
# Disable wandb for validation run
# -----------------------------
export WANDB_API_KEY="7e8a392119c0088e7ef937fb199e723cde5cb16b"
WANDB_ARGS=(
   --use-wandb
   --wandb-project MTP
   --wandb-key ${WANDB_API_KEY}
   --wandb-group GRPO-pgonly-perprompt8-responselen8192-mimo-7B-rl
)

# Resume logging to the original W&B run.
WANDB_RESUME_RUN_ID=${WANDB_RESUME_RUN_ID:-hqa09ewo}
if [ -n "${WANDB_RESUME_RUN_ID}" ]; then
  WANDB_ARGS+=(
    --wandb-run-id "${WANDB_RESUME_RUN_ID}"
    --disable-wandb-random-suffix
  )
fi

# -----------------------------
# SGLang / speculative decoding
# -----------------------------
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.25

   --sglang-speculative-algorithm EAGLE
   --sglang-speculative-num-steps 3
   --sglang-speculative-eagle-topk 1
   --sglang-speculative-num-draft-tokens 4

   --sglang-attention-backend fa3
)

# -----------------------------
# Misc
# -----------------------------
MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

# -----------------------------
# MTP training
# -----------------------------
SPEC_ARGS=(
   --enable-mtp-training
   --mtp-loss-mode pg_only
   --mtp-kl-coef 0.0
   --mtp-pg-coef 1.0
   --mtp-loss-scaling-factor 0.0
   --mtp-num-layers 1
)

# 1: use accepted-token mask in MTP loss; 0: ignore it.
MTP_USE_ACC_TOKEN_MASK=${MTP_USE_ACC_TOKEN_MASK:-0}
if [ "${MTP_USE_ACC_TOKEN_MASK}" = "1" ]; then
  SPEC_ARGS+=(--mtp-use-acc-token-mask)
else
  SPEC_ARGS+=(--no-mtp-use-acc-token-mask)
fi

# -----------------------------
# Start Ray head for 4 GPUs
# -----------------------------
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats

RUNTIME_ENV_JSON="{
  \"working_dir\": \"/aifs4su/guhao/MTP/slime\",
  \"excludes\": [\".git\", \"logs\", \"*.zip\", \"ray_logs\"],
  \"env_vars\": {
    \"PYTHONPATH\": \"/aifs4su/guhao/MTP/Megatron-LM\",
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

echo "${JOB_SUBMIT_OUTPUT}"

JOB_ID=$(echo "${JOB_SUBMIT_OUTPUT}" | grep -o 'raysubmit_[A-Za-z0-9]\+' | head -n 1)

if [ -n "${JOB_ID}" ]; then
  echo "Captured Ray job id: ${JOB_ID}"
  LOG_DIR="/aifs4su/guhao/MTP/slime/ray_logs"
  mkdir -p "${LOG_DIR}"
  ray job logs "${JOB_ID}" > "${LOG_DIR}/ray-${JOB_ID}.log" 2>&1
else
  echo "Warning: failed to parse Ray job id from submission output, skip log capture."
fi