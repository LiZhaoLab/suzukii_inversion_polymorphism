#!/bin/bash
#SBATCH -J dsuzinv_contam
#SBATCH -p zhao_a
#SBATCH -A zhao_condo_bank
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -o /lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/46_contam.%j.out
# DsuzINV script 46: identify the species contaminating CN-Nin and JP-Tok; cleaned inversion-region BAMs.
# All stages; each stage skips work already done (restartable).
set -euo pipefail
cd /lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
unset LD_LIBRARY_PATH
echo "start $(date) on $(hostname), CPUs $SLURM_CPUS_PER_TASK"
~/anaconda3/envs/jupyter-ml/bin/python scripts/46_contaminant_id.py mito sample smito nuclear clean
echo "end $(date)"
