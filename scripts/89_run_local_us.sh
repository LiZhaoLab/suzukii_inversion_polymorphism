#!/bin/bash
# DsuzINV script 89 driver, model with the US founder step: 4 inversions x 2 exchange modes x
# gene-flux rates k = 2-11 x 400 windows, run locally with nice. Skips files that exist. Run from Dsuz_inversions/.
set -euo pipefail
out=${GF_OUT:-results/geneflux_sim_us}
for tag in In2RA In3RA In3RB InXA; do for mode in W L; do for k in 2 3 4 5 6 7 8 9 10 11; do
  [ -s "$out/${tag}_${mode}_${k}.npz" ] && continue
  nice "${PYTHON:-../envs/inv_popgen/bin/python}" scripts/89_geneflux_sim.py $tag $mode $k 400
done; done; done
