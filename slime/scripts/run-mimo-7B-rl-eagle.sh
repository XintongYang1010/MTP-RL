
#!/bin/bash

# for rerun the task
pkill -9 sglang
sleep 3
ray stop --force
export no_proxy="127.0.0.1,localhost"
export NO_PROXY="127.0.0.1,localhost"
export RAY_TMPDIR=/aifs4su/guhao/MTP/ray_tmp
mkdir -p "$RAY_TMPDIR"
export RAY_RUNTIME_ENV_TEMPORARY_REFERENCE_EXPIRATION_S=36000

pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python

set -ex

# will prevent ray from buffering stdout/stderr
export PYTHONBUFFERED=16

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/mimo-7B-rl.sh"

CKPT_ARGS=(
  --hf-checkpoint /aifs4su/guhao/Models/MiMo-7B-RL
  --ref-load /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL_torch_dist
  # --load /aifs4su/guhao/Models/MiMo-7B-RL_torch_dist
  --load /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL-slime-mtp-baseline/
  --save /aifs4su/guhao/MTP/CKPT/MiMo-7B-RL-slime-mtp-baseline/
  --save-interval 100
)
#  CKPT_ARGS=(
#   --hf-checkpoint /aifs4su/guhao/Models/MiMo-7B-RL
#   --ref-load /aifs4su/guhao/Models/MiMo-7B-RL_torch_dist
#   --load /aifs4su/guhao/Models/MiMo-7B-RL-mtp_slime/
#   --save /aifs4su/guhao/Models/MiMo-7B-RL-mtp_slime/
#   --save-interval 2000
# )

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
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   # --micro-batch-size 1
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
   --wandb-group slime-mtp-baseline-mimo-7B-rl

)

SGLANG_ARGS=(
   --rollout-num-gpus-per-engine 1
   --sglang-mem-fraction-static 0.4

   # for speculative decoding
   --sglang-speculative-algorithm EAGLE
   --sglang-speculative-num-steps 3
   --sglang-speculative-eagle-topk 1
   --sglang-speculative-num-draft-tokens 4

   # sometimes flashinfer has IMA bugs. Use fa3 as instead
   --sglang-attention-backend fa3
)

MISC_ARGS=(
   # default dropout in megatron is 0.1
   --attention-dropout 0.0
   --hidden-dropout 0.0
   # should be good for model performance
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # need to comment this when using model with MLA
   --attention-backend flash
)

SPEC_ARGS=(
   --enable-mtp-training
   --mtp-loss-scaling-factor 0.2
)

# launch the master node of ray in container
export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats

# Build the runtime environment JSON with proper variable substitution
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

# Extract Ray job ID (e.g., raysubmit_xxx) from submit output.
JOB_ID=$(echo "${JOB_SUBMIT_OUTPUT}" | grep -o 'raysubmit_[A-Za-z0-9]\+')

if [ -n "${JOB_ID}" ]; then
  echo "Captured Ray job id: ${JOB_ID}"
  LOG_DIR="/aifs4su/guhao/MTP/slime/ray_logs"
  mkdir -p "${LOG_DIR}"
  # Stream Ray job logs to a persistent file; this blocks until the job finishes.
  ray job logs "${JOB_ID}" --follow > "${LOG_DIR}/ray-${JOB_ID}.log" 2>&1
else
  echo "Warning: failed to parse Ray job id from submission output, skip log capture."
fi
