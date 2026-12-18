#!/bin/bash
# DsuzINV script 89b, one part (one inversion and exchange mode) for a Slurm campaign.
# Usage: scripts/89b_run_part.sh TAG_MODE   (e.g. In2RA_W). Output: results/geneflux_null_parts/TAG_MODE.*
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $1 =~ ^(In2RA|In3RA|In3RB|InXA)_[WL]$ ]] || exit 2
tag=${1%_*}; mode=${1#*_}
out=${GF_OUT:-results/geneflux_sim_us}
# Start after 89_run_local_us.sh. Require all ten simulation files.
for k in {2..11}; do
    f="$out/${tag}_${mode}_${k}.npz"
    [[ -s $f ]] || { echo "Missing simulation: $f" >&2; exit 1; }
done
mkdir -p results/geneflux_null_parts
GF_TAGS=$tag GF_MODES=$mode GF_NULL_OUT=results/geneflux_null_parts/$1 \
  "${PYTHON:-$HOME/anaconda3/envs/jupyter-ml/bin/python}" scripts/89b_geneflux_null.py
