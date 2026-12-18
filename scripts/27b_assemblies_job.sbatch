#!/bin/bash
#SBATCH -J dsuzinv_asm
#SBATCH -p zhao_a
#SBATCH -A zhao_condo_bank
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/27b_asm.%j.out
#SBATCH -e /ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/27b_asm.%j.err
# DsuzINV: minimap2 alignments of IsoJpt1.0 to the public assemblies (script 27a), then
# the arrangement classification (script 27).
set -euo pipefail
cd /ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
rm -f asm/IsoJpt_vs_UKpri.paf.tmp
CPUS=8 scripts/27a_align_assemblies.sh
~/anaconda3/envs/jupyter-ml/bin/python scripts/27_assembly_arrangements.py
