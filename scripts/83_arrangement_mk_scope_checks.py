#!/usr/bin/env python3
"""DsuzINV script 83: what the arrangement MK test of script 82 could and could not detect.

The inversions are unlikely to have spread by drift (China-Japan test, script 42), yet the MK
tests find no positive selection. Two checks, from the outputs of script 82 (no new data):
 1. Power: alpha of the derived branch after adding k adaptive nonsynonymous changes, and the smallest k for which a
    one-sided Fisher test (branch vs own-arrangement polymorphism) gives P < 0.05.
 2. Classes that the branch definition (x >= 0.9 in one arrangement group, <= 0.1 in the other) excludes: alleles fixed
    in one arrangement but still segregating in the other, and strongly differentiated alleles. Under the
    local-adaptation model of inversion spread, captured alleles are standing variants and fall in these classes; script
    82 counted them as polymorphism.
Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/83_arrangement_mk_scope_checks.py
Output: results/DsuzINV_arrangement_mk_scope.log
"""
import os
import pandas as pd
from scipy.stats import fisher_exact

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(P, 'results')
out = []
say = lambda s='': (print(s), out.append(s))
r = pd.read_csv(f'{R}/DsuzINV_arrangement_mk_summary.tsv', sep='\t')
r = r[(r.HI == 0.9) & (r.set == 'inside')].set_index('inversion')
say('== 1. Power: adaptive nonsynonymous changes k added to the derived branch (primary thresholds 0.9/0.1)')
for inv, x in r.iterrows():
    N, S, pN, pS = x.Dbr_N, x.Dbr_S, x.polyD_N, x.polyD_S
    a = lambda k: 1 - (pN / pS) / ((N + k) / S)
    kmin = next(k for k in range(0, 5000) if fisher_exact([[N + k, S], [pN, pS]], alternative='greater')[1] < 0.05)
    say(f'{inv}: N={N} S={S}; alpha(k=0) {a(0):+.3f}; one adaptive change shifts alpha by {a(1) - a(0):+.3f}; '
        f'k for one-sided P<0.05: {kmin} ({kmin / (N + kmin):.0%} of all nonsynonymous branch changes)')
s = pd.read_csv(f'{R}/DsuzINV_arrangement_mk_sites.tsv.gz', sep='\t')
inv_map = {'In(2R)A': 'In2RA', 'In(3R)A': 'In3RA', 'In(3R)B': 'In3RB', 'In(X)A': 'InXA'}
say('\n== 2. Variant classes inside each inversion (>= 15 of 20 flies with data in both groups)')
for name, g in inv_map.items():
    t = s[s.region == name]
    t = t[(t[f'nd_{g}_der'] >= 15) & (t[f'nd_{g}_anc'] >= 15)]
    xd, xa = t[f'x_{g}_der'], t[f'x_{g}_anc']
    br = ((xd >= .9) & (xa <= .1)) | ((xa >= .9) & (xd <= .1))
    cls = {'derived-branch change (xD>=0.9, xA<=0.1)': (xd >= .9) & (xa <= .1),
           'fixed in derived, segregating in ancestral (xD>=0.9, 0.1<xA<0.9)': (xd >= .9) & (xa > .1) & (xa < .9),
           'fixed in ancestral, segregating in derived (xA>=0.9, 0.1<xD<0.9)': (xa >= .9) & (xd > .1) & (xd < .9),
           'differentiated |xD-xA|>=0.5, not a branch change': ((xd - xa).abs() >= .5) & ~br}
    say(name)
    for k, m in cls.items():
        n, sy = int((m & (t.effect == 'N')).sum()), int((m & (t.effect == 'S')).sum())
        say(f'   {k:66s} N {n:5d} S {sy:5d} N/S {n / sy:.3f}')
open(f'{R}/DsuzINV_arrangement_mk_scope.log', 'w').write('\n'.join(out) + '\n')
