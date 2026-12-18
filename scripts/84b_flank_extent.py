#!/usr/bin/env python3
"""DsuzINV script 84b: how far does the differentiation between arrangements extend outside the
breakpoints? Added after script 84 found FST 0.20-0.25 up to 1 Mb outside every inversion, against 0.005-0.015
between the same groups in unlinked regions.

Same groups, GLs, filters and Hudson FST as script 84. Regions (IsoJpt1.0), each read with the groups of the inversion
named first:
- In(2R)A: 2R 3.41-6.41 Mb (left, 1-4 Mb outside) and 18.59-21.59 Mb (right);
- In(X)A: X 13.94-16.94 Mb and 22.88-25.88 Mb;
- In(3R)A: 3R 66.69-69.69 Mb (left);
- In(3R)B: 3R 88.75-91.75 Mb (right);
- the region between In(3R)A and In(3R)B (78.06-82.51 Mb), with the In(3R)A groups and with the In(3R)B groups. In the
  US groups the two inversions are almost completely associated (In3RA_der: 17 of 20 flies In(3R)B derived
  homokaryotypes; In3RA_anc: 18 of 20 In(3R)B ancestral), so this region lies between two linked arrangements.
FST is reported per 500-kb bin of distance from the nearer breakpoint, combined with the 0-1 Mb flank windows of
script 84 (results/DsuzINV_arrangement_profile_windows.tsv).
Run from Dsuz_inversions/: nice ~/anaconda3/envs/jupyter-ml/bin/python scripts/84b_flank_extent.py
Outputs: results/DsuzINV_flank_extent.{log,tsv}; cache results/cache/DsuzINV_flank_glsnps_<n>.tsv.gz
"""
import importlib.util
import os

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('s84', os.path.join(P, 'scripts', '84_arrangement_differentiation_profile.py'))
s84 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s84)
OUT = os.path.join(s84.RES, 'DsuzINV_flank_extent')
REG = [('In(2R)A', 'left', 'NC_092081.1', 3_407_027, 6_407_026), ('In(2R)A', 'right', 'NC_092081.1', 18_594_901, 21_594_900),
       ('In(X)A', 'left', 'NC_092084.1', 13_939_532, 16_939_531), ('In(X)A', 'right', 'NC_092084.1', 22_883_066, 25_883_065),
       ('In(3R)A', 'left', 'NC_092082.1', 66_692_434, 69_692_433), ('In(3R)B', 'right', 'NC_092082.1', 88_745_916, 91_745_915),
       ('In(3R)A', 'between', 'NC_092082.1', 78_059_512, 82_509_328), ('In(3R)B', 'between', 'NC_092082.1', 78_059_512, 82_509_328)]
LOG = []


def say(s=''):
    print(s, flush=True)
    LOG.append(str(s))


def main():
    say(f'DsuzINV script 84b, {pd.Timestamp.now():%Y-%m-%d %H:%M}; groups, filters and FST as script 84; no random numbers')
    inv = s84.inv_table().set_index('inv')
    rows = []
    for k, (name, side, chrom, a, b) in enumerate(REG):
        s84.BCACHE = os.path.join(s84.RES, 'cache', f'DsuzINV_flank_glsnps_{k}.tsv.gz')
        s84.BASE = {n: (chrom, a, b) for n in s84.TAG}
        t = s84.read_gl(inv.reset_index()[inv.reset_index().inv == name], baseline=True)
        t = s84.fst_parts(t[(t.nd_der >= s84.MIN_IND) & (t.nd_anc >= s84.MIN_IND)].copy())
        v = inv.loc[name]
        if side == 'between':
            d = np.minimum(np.abs(t.pos - inv.loc['In(3R)A', 'br']), np.abs(t.pos - inv.loc['In(3R)B', 'bl']))
        else:
            d = np.where(t.pos < v.bl, v.bl - t.pos, t.pos - v.br)
        t['bin'] = (d // 500_000).astype(int)
        for bi, g in t.groupby('bin'):
            rows.append(dict(inv=name, side=side, from_kb=bi * 500, to_kb=(bi + 1) * 500, snps=len(g),
                             fst=g.num.sum() / g.den.sum()))
    # 0-1 Mb windows of script 84
    w = pd.read_csv(s84.OUT + '_windows.tsv', sep='\t')
    for name, g in w[~w.interior & (w.snps >= s84.MIN_SNP) & (w.flank_dist >= 0)].groupby('inv'):
        g = g.copy()
        g['side'] = np.where(g.w < 0, 'left', 'right')
        g['bin'] = (g.flank_dist // 500_000).astype(int)
        for (side, bi), h in g.groupby(['side', 'bin']):
            if bi > 1:
                continue
            rows.append(dict(inv=name, side=side + ' (script 84)', from_kb=bi * 500, to_kb=(bi + 1) * 500,
                             snps=int(h.snps.sum()), fst=h.num.sum() / h.den.sum()))
    R = pd.DataFrame(rows).sort_values(['inv', 'side', 'from_kb'])
    for (name, side), g in R.groupby(['inv', 'side'], sort=False):
        say(f'{name} {side:20s} ' + '; '.join(f'{r.from_kb / 1000:g}-{r.to_kb / 1000:g} Mb {r.fst:.3f}'
                                              for _, r in g.iterrows()))
    R.to_csv(OUT + '.tsv', sep='\t', index=False, float_format='%.4g')
    open(OUT + '.log', 'w').write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
