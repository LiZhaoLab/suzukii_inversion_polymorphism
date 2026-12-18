#!/bin/bash
#SBATCH -J dsuzinv_phase1
#SBATCH -p zhao_a
#SBATCH -A zhao_condo_bank
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 12:00:00
#SBATCH -o /lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/45_phase1.%j.out
# DsuzINV script 45: phase 1 follow-up of campaign dsuzinv_gl225 (A2 local PCA in inversions, A4 NgsRelate,
# G1 recheck, F1 genome-wide local PCA, C5 genome-wide PCA). Stages skip finished work only for PCAngsd/NgsRelate outputs.
set -euo pipefail
cd /lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
unset LD_LIBRARY_PATH
echo "start $(date) on $(hostname), CPUs $SLURM_CPUS_PER_TASK"
~/anaconda3/envs/jupyter-ml/bin/python scripts/45_phase1_followup.py extract pcangsd ngsrelate analyse
echo "end $(date)"
