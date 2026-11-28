#!/bin/bash
# Generic single-GPU runner:  sbatch -J <name> -t 01:00:00 delta/run.sbatch <command ...>
#SBATCH -A bjvi-delta-gpu
#SBATCH -p gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -o /work/hdd/bjvi/xwang93/11777/logs/%x_%j.log
source /u/xwang93/11777/11777_project/delta/env.sh
cd /u/xwang93/11777/11777_project
echo "[$(TZ=America/New_York date '+%F %T ET')] $(hostname) job $SLURM_JOB_ID: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$@"
rc=$?
echo "[$(TZ=America/New_York date '+%F %T ET')] exit $rc"
exit $rc
