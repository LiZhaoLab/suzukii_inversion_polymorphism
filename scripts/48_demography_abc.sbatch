#!/bin/bash
#SBATCH -J dsuzinv_demog
#SBATCH -p zhao_a
#SBATCH -A zhao_condo_bank
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o /lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/48_demog.%j.out
# DsuzINV script 48: plan D6 demographic comparison (ABC; specification in the analysis plan, D6).
set -euo pipefail
cd /lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
unset LD_LIBRARY_PATH
PY=/lustre/fs8/home/lzhao/vscode_projects/suzukii/envs/inv_popgen/bin/python
echo "start $(date) on $(hostname), CPUs $SLURM_CPUS_PER_TASK"
$PY scripts/48_demography_abc.py obs
for m in M0 M1 M2 M3; do $PY scripts/48_demography_abc.py sim $m 10000; done
$PY scripts/48_demography_abc.py abc
echo "end $(date)"
