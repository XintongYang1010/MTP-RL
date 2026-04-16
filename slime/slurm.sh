#!/bin/bash
#SBATCH --job-name=mtp         # 作业名称
#SBATCH --partition=llm              # 使用 llm 分区（训练任务用这个更合适）
#SBATCH --qos=llm                    # 使用 llm QOS
#SBATCH --nodes=1                    # 1个节点
#SBATCH --gres=gpu:8                 # 2个GPU（脚本中指定了 n_gpus_per_node=2）
#SBATCH --ntasks-per-node=1          # 每个节点1个任务
#SBATCH --exclude=dgx-082                # 排除节点 dgx-082
#SBATCH --cpus-per-task=64           # 每个任务16个CPU核心（用于数据加载）
#SBATCH --time=2-00:00:00            # 时间限制：1天（根据需要调整）
#SBATCH --output=/aifs4su/guhao/MTP/slime/logs/slurm-%j.out  # 输出日志
#SBATCH --error=/aifs4su/guhao/MTP/slime/logs/slurm-%j.err   # 错误日志

# export PYTHONNOUSERSITE=1


module add cuda/12.8
eval "$(micromamba shell hook -s bash)"
micromamba activate /aifs4su/guhao/envs/slime

echo "Job ID: $SLURM_JOB_ID"

cd /aifs4su/guhao/MTP/slime


nvidia-smi
nvidia-smi pmon -s um -c 1
nvidia-smi --query-compute-apps=gpu_uuid,gpu_bus_id,pid,process_name,used_memory --format=csv

mkdir -p logs
export MTP_USE_ACC_TOKEN_MASK=0
# bash scripts/run-mimo-7B-rl-mtp-mismatch.sh
# bash scripts/run-mimo-7B-rl-mtp-ce-only.sh
# bash scripts/run-mimo-7B-rl-mtp-tvd.sh
bash scripts/run-mimo-7B-rl-mtp-baseline.sh
# bash scripts/run-mimo-7B-rl-plain-baseline.sh
# bash scripts/run-mimo-7B-rl-eagle.sh
