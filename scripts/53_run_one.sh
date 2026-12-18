#!/bin/bash
# DsuzINV script 53 wrapper: one input line = one stage call.
# Usage: 53_run_one.sh region CHROM:START-END     |   53_run_one.sh sf2 "GROUP CHROM START END"
set -euo pipefail
unset LD_LIBRARY_PATH
cd /lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
STAGE=$1; shift
exec /ru-auth/local/home/lzhao/anaconda3/envs/jupyter-ml/bin/python scripts/53_arrangement_diversity.py "$STAGE" "$*"
