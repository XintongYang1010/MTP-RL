#!/bin/bash
#SBATCH --job-name=mtp         # 作业名称
#SBATCH --partition=llm-debug        # 使用 llm 分区（训练任务用这个更合适）
#SBATCH --qos=llm_debug              # 使用 llm QOS
#SBATCH --nodes=1                    # 1个节点
#SBATCH --gres=gpu:4                 # 与 run 脚本中 actor-num-gpus-per-node / ray --num-gpus 一致
#SBATCH --ntasks-per-node=1          # 每个节点1个任务
#SBATCH --cpus-per-task=64           # 每个任务16个CPU核心（用于数据加载）
#SBATCH --time=03:00:00             # 时间限制：3小时（根据需要调整）
#SBATCH --output=/aifs4su/guhao/MTP/slime/logs/debug-%j.out  # 输出日志
#SBATCH --error=/aifs4su/guhao/MTP/slime/logs/debug-%j.err   # 错误日志

export PIP_USER=false
export PYTHONNOUSERSITE=0


module add cuda/12.8
eval "$(micromamba shell hook -s bash)"
micromamba activate /aifs4su/guhao/envs/slime

echo "Job ID: $SLURM_JOB_ID"

cd /aifs4su/guhao/MTP/slime



mkdir -p logs
# bash scripts/run-mimo-7B-rl-mtp-mismatch.sh
bash scripts/run-mimo-7B-rl-mtp-baseline.sh
# bash scripts/run-mimo-7B-rl-debug.sh