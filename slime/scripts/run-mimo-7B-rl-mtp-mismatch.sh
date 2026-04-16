#!/bin/bash

# CE-only MTP experiment with an explicit step-mismatch-fix switch.
#
# Important:
# 1. Layer-wise MTP logic always stays teacher-forced.
# 2. The mismatch fix only changes inputs passed between speculative steps.
# 3. Set MTP_FIX_STEP_MISMATCH=0 to recover the CE baseline behavior.
# 4. CKPT_INIT_LOAD must point to a checkpoint built with the SAME --mtp-num-layers.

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
RUN_TAG="mismatch${SLURM_JOB_ID:-0}_$$"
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

# -----------------------------
# Step-mismatch-fix knobs
# -----------------------------
MTP_INPUT_MODE=${MTP_INPUT_MODE:-teacher_forced}  # legacy alias only; keep teacher_forced for clean A/B
MTP_FIX_STEP_MISMATCH=${MTP_FIX_STEP_MISMATCH:-1}
MTP_NUM_LAYERS=${MTP_NUM_LAYERS:-1}
SGLANG_SPECULATIVE_NUM_STEPS=${SGLANG_SPECULATIVE_NUM_STEPS:-3}
MTP_STEP_MISMATCH_NUM_STEPS=${MTP_STEP_MISMATCH_NUM_STEPS:-${SGLANG_SPECULATIVE_NUM_STEPS}}
MTP_CE_COEF=${MTP_CE_COEF:-1.0}
MTP_KL_COEF=${MTP_KL_COEF:-0.0}
MTP_TVD_COEF=${MTP_TVD_COEF:-0.0}
MTP_LOSS_SCALE=${MTP_LOSS_SCALE:-0.2}

if [ "${MTP_FIX_STEP_MISMATCH}" = "1" ]; then
  RUN_SUFFIX="stepfix-on-steps${MTP_STEP_MISMATCH_NUM_STEPS}"
else
  RUN_SUFFIX="stepfix-off"
  MTP_INPUT_MODE=teacher_forced
fi

CKPT_ARGS=(
  --hf-checkpoint /aifs4su/guhao/Models/MiMo-7B-RL
  --ref-load /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL_torch_dist
  --load /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL-slime-mtp-ceonly-${RUN_SUFFIX}-tp4-mtp${MTP_NUM_LAYERS}/
  --save /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL-slime-mtp-ceonly-${RUN_SUFFIX}-tp4-mtp${MTP_NUM_LAYERS}/
  --save-interval 100
)

# Optional override for loading a specific checkpoint step.
# Example: export CKPT_STEP=799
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
   --tensor-model-parallel-size 8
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
   --wandb-group slime-mtp-mismatch-${RUN_SUFFIX}-tp8-mtp${MTP_NUM_LAYERS}-perprompt8-responselen8192-mimo-7B
)

WANDB_RESUME_RUN_ID=${WANDB_RESUME_RUN_ID:-}
if [ -n "${WANDB_RESUME_RUN_ID}" ]; then
  WANDB_ARGS+=(
    --wandb-run-id "${WANDB_RESUME_RUN_ID}"
    --disable-wandb-random-suffix
  )
fi

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.25

   --sglang-speculative-algorithm EAGLE
   --sglang-speculative-num-steps ${SGLANG_SPECULATIVE_NUM_STEPS}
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

SPEC_ARGS=(
   --mtp-num-layers ${MTP_NUM_LAYERS}
   --enable-mtp-training
   --mtp-loss-mode ce_kl
   --mtp-ce-coef ${MTP_CE_COEF}
   --mtp-kl-coef ${MTP_KL_COEF}
   --mtp-tvd-coef ${MTP_TVD_COEF}
   --mtp-input-mode ${MTP_INPUT_MODE}
   --mtp-loss-scaling-factor ${MTP_LOSS_SCALE}
)

# Keep this fixed across baseline / mismatch-fix-on for a fair comparison.
MTP_USE_ACC_TOKEN_MASK=${MTP_USE_ACC_TOKEN_MASK:-0}
if [ "${MTP_USE_ACC_TOKEN_MASK}" = "1" ]; then
  SPEC_ARGS+=(--mtp-use-acc-token-mask)
else
  SPEC_ARGS+=(--no-mtp-use-acc-token-mask)
fi

if [ "${MTP_FIX_STEP_MISMATCH}" = "1" ]; then
  SPEC_ARGS+=(
    --mtp-fix-step-mismatch
    --mtp-step-mismatch-num-steps ${MTP_STEP_MISMATCH_NUM_STEPS}
  )
else
  SPEC_ARGS+=(--no-mtp-fix-step-mismatch)
fi

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --temp-dir "${RAY_TMPDIR}" --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats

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
