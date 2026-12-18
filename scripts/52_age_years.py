#!/usr/bin/env python3
"""DsuzINV script 52: conversion of the D1 age ratios to years. Split time from
the Suvorov et al. 2022 data set (figshare 13264697, file 25545059).

Split time: in the dated trees of that data set (MCMCTree; tree/scheme*.tre)
the D. suzukii - D. subpulchrella node has a posterior mean of 3.960 million years (My) and a 95% interval of 2.834-5.177
My in calibration scheme A (other schemes: B 3.69, C 3.97, D 3.63, Russo 4.70; 100-locus 3.58, 10-locus 4.15 My).
2.83 My is therefore the LOWER bound of the 95% interval of scheme A, not its point estimate. This script uses the 5,001
posterior samples of that node (data/Suvorov2022_schemeA_suzukii_subpulchrella_node_age.tsv) and also reports
the ages for a fixed 2.83 My for comparison.

Conversion. A = (d_XY - pi_anc) / K (script 47; A_corr = A minus the collinear-control value) is the age of the derived
arrangement as a fraction of the time to the common ancestor of D. suzukii and D. subpulchrella sequences. The node ages
of Suvorov et al. come from sequence divergence of one genome per species, so they include the coalescence time in the
ancestral species, as K does; age = A x T_node is then consistent. If T_node were instead a speciation time that excludes
ancestral polymorphism, K would be larger than 2 mu T_node and the ages below would be too young (sensitivity line in the
log: K / (K - pi_anc), with the present-day pi_anc as a proxy for ancestral diversity).
Uncertainty: A_corr ~ Normal(estimate, jackknife SE of script 47), T ~ the posterior samples; 200,000 Monte Carlo draws,
seed 20261116. Invaded-range (US) estimate, with the caveats of script 47 (bottleneck, gene flux).
Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/52_age_years.py
Outputs: results/DsuzINV_age_years{.log,.tsv}
"""
import os

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
OUT = os.path.join(RES, 'DsuzINV_age_years')
SEED = 20261116
NDRAW = 200_000
T_USER = 2.83
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def main():
    D = pd.read_csv(os.path.join(RES, 'DsuzINV_D1_age.tsv'), sep='\t')
    T = pd.read_csv(os.path.join(P, 'data', 'Suvorov2022_schemeA_suzukii_subpulchrella_node_age.tsv'),
                    sep='\t', comment='#').t_n294.values
    assert len(T) == 5001 and abs(T.mean() - 3.9598) < 1e-3
    q = np.percentile(T, [2.5, 97.5])
    assert abs(q[0] - 2.834) < 0.002 and abs(q[1] - 5.177) < 0.002
    rng = np.random.default_rng(SEED)
    log('DsuzINV script 52: D1 age ratios converted to years')
    log(f'T (D. suzukii - D. subpulchrella node, Suvorov et al. 2022 scheme A): mean {T.mean():.3f} My, median '
        f'{np.median(T):.3f}, 95% interval {q[0]:.3f}-{q[1]:.3f} My ({len(T)} posterior samples)')
    log(f'Monte Carlo draws {NDRAW:,}; seed {SEED}; numpy {np.__version__}')
    rows = []
    for x in D[D.part.isin(['breakpoints', 'middle'])].itertuples():
        a, se = x.age_ratio_corr, x.age_ratio_corr_se
        assert np.isfinite(a) and np.isfinite(se)
        draws = rng.normal(a, se, NDRAW) * rng.choice(T, NDRAW, replace=True)
        lo, med, hi = np.percentile(draws, [2.5, 50, 97.5])
        sens = x.K / (x.K - x.pi_anc)
        rows.append(dict(inversion=x.inversion, part=x.part, A_corr=a, A_corr_se=se, age_My_mean_T=a * T.mean(),
                         age_My_median=med, age_My_lo95=lo, age_My_hi95=hi, age_My_T2p83=a * T_USER,
                         age_My_T2p83_lo95=(a - 1.96 * se) * T_USER, age_My_T2p83_hi95=(a + 1.96 * se) * T_USER,
                         K=x.K, pi_anc=x.pi_anc, factor_if_T_is_speciation=sens))
    R = pd.DataFrame(rows)
    R.to_csv(OUT + '.tsv', sep='\t', index=False, float_format='%.5g')
    log('\n== Age of each derived arrangement (thousand years; US flies; breakpoints = 100 kb inside each breakpoint,')
    log('   middle = central 200 kb). Main: A_corr x T with both uncertainties; T2.83: A_corr x 2.83 My (95% interval from')
    log('   the SE of A only). factor: multiply the ages by this if T excluded ancestral polymorphism (see header).')
    for x in R.itertuples():
        log(f'  {x.inversion:6s} {x.part:11s} A_corr {x.A_corr:.4f} (SE {x.A_corr_se:.4f}): '
            f'{1000 * x.age_My_median:.0f} ky (95% {1000 * x.age_My_lo95:.0f}-{1000 * x.age_My_hi95:.0f}); '
            f'with T = 2.83 My: {1000 * x.age_My_T2p83:.0f} ky ({1000 * x.age_My_T2p83_lo95:.0f}-'
            f'{1000 * x.age_My_T2p83_hi95:.0f}); factor {x.factor_if_T_is_speciation:.2f}')
    b = R[R.part == 'breakpoints'].set_index('inversion')
    d = rng.normal(b.loc['In3RB', 'A_corr'] - b.loc['In3RA', 'A_corr'],
                   np.hypot(b.loc['In3RB', 'A_corr_se'], b.loc['In3RA', 'A_corr_se']), NDRAW) * \
        rng.choice(T, NDRAW, replace=True)
    log(f'\nIn(3R)B minus In(3R)A (breakpoints): median {1000 * np.median(d):.0f} ky (95% '
        f'{1000 * np.percentile(d, 2.5):.0f}-{1000 * np.percentile(d, 97.5):.0f})')
    with open(OUT + '.log', 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
