JOBID=$(sbatch slurm_debug.sh | awk '{print $4}')

echo "Job ID: ${JOBID}"
sleep 3

tail -f logs/debug-${JOBID}.err