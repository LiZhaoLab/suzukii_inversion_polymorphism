#!/bin/bash
#SBATCH -J dsuzinv_d1age
#SBATCH -p zhao_a
#SBATCH -A zhao_condo_bank
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/47_d1age.%j.out
# DsuzINV script 47: plan D1, divergence-based age of the derived arrangements (US homokaryotypes).
set -euo pipefail
cd /lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
unset LD_LIBRARY_PATH
echo "start $(date) on $(hostname), CPUs $SLURM_CPUS_PER_TASK"
# STAGES can be set at submission, for example STAGES="saf stats"
~/anaconda3/envs/jupyter-ml/bin/python scripts/47_d1_divergence_age.py ${STAGES:-dsub clip saf stats}
echo "end $(date)"
