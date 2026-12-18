#!/bin/bash
# DsuzINV script 89 calibration of the US founder size N_U. 30 windows per setting, mode W.
# Run from Dsuz_inversions/ with the output folder as argument; then python scripts/89c_calibration_summary.py OUTDIR.
set -euo pipefail
OUT=${1:?output folder}
run() { GF_OUT=$OUT/nu$3 nice ../envs/inv_popgen/bin/python scripts/89_geneflux_sim.py $1 W $2 30 $4 $3; }
for tag in In2RA In3RA In3RB; do
  c=0.2; [ $tag = In2RA ] && c=0.25
  for nu in 300 1000 3000; do for k in 5 7 9; do run $tag $k $nu $c; done; done
  for nu in 1500 2000; do for k in 7 8 9 10 11; do run $tag $k $nu $c; done; done
  for k in 10 11; do run $tag $k 1000 $c; done
done
for nu in 300 1000 3000; do for k in 1 3 5; do run InXA $k $nu 0.1; done; done
for nu in 1000 1500; do for k in 4 6 7; do run InXA $k $nu 0.1; done; done
