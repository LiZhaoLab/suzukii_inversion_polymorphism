#!/usr/bin/env python3
"""DsuzINV script 16: both arrangements of the chromosome 3 inversion at IsoJpt1.0 83.51-87.75 Mb
(RU_1.0 3R 5.45-9.70 Mb) in the 216 Lewald et al. flies, counted in RU_1.0 coordinates (labref_renamed/ BAMs).

Why RU_1.0 coordinates: in IsoJpt1.0 coordinates the other (RU_1.0) arrangement has about 3.5 kb of repeat-like
sequence at its junction (HiFi junction reads, script 03), so short-read pairs cannot join the two breakpoints
(script 15 finds 0 such pairs in all flies). In RU_1.0 the IsoJpt1.0 arrangement joins unique sequence.

Structure (minimap2 asm5 IsoJpt1.0 vs RU_1.0, sv_dsuz/asm/IsoJpt_vs_RU1.paf): RU 3,838-5,452,837 = IsoJpt 87,745,915-
93,252,305 (-); RU 5,452,837-5,460,974 (8.1 kb) has no IsoJpt1.0 alignment; RU 5,460,974-9,701,264 = IsoJpt
83,509,410-87,745,823 (+); RU 9,701,291-9,707,363 (6.1 kb) aligns to IsoJpt NW_027255938.1, 2R 7.41 Mb and
NW_027255927.1 (multi-copy); RU 9,707,525-19,714,333 = IsoJpt 73,682,423-83,509,329 (-).

Per fly (primary, not duplicate, anchor MAPQ >= 20; the 2024 BAMs have no MQ tag, so mate MAPQ is not filtered):
  J3 = same-strand (++) pairs, anchor in RU 5,437,837-5,475,974 and mate in RU 9,686,264-9,722,525; J5 = (--) pairs.
       These join RU positions that are adjacent in IsoJpt1.0: evidence for the IsoJpt1.0 arrangement.
  S1, S2 = FR pairs (fragment <= 1 kb) crossing RU 5,452,837 and 5,460,974 (into the 8.1-kb RU-only segment):
       evidence for the RU_1.0 arrangement, provided that the segment lies there only on RU_1.0-arrangement chromosomes.
  C1, C2 = the same count at RU 5,432,837 and 5,480,974 (20 kb away; coverage control).
  seg, flank = MAPQ >= 20 reads starting in RU 5,453,837-5,459,974 (inside the 8.1-kb segment) and in two 6.1-kb flanks.
Test of arrangement specificity: if J and S come from different arrangements, flies with more J (per control
coverage) have less S: Spearman r(J/C, S/C) < 0. The same test with Delly DV/DR at the three known inversions
(IsoJpt1.0 coordinates, script 13) gives the size of this relation for real polymorphic inversions.

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/16_inv83_RU1_pairs.py
Outputs: results/DsuzINV_inv83_RU1_counts.tsv, results/DsuzINV_inv83_RU1.log
"""
import glob
import os

import pandas as pd
import pysam
from scipy.stats import spearmanr

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(P, 'results')
C = 'NC_089022.1'
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def ok(r):
    return not (r.is_secondary or r.is_supplementary or r.is_duplicate or r.is_qcfail or r.is_unmapped
                or r.mate_is_unmapped) and r.mapping_quality >= 20


def span(b, x, W=1000):
    n = 0
    for r in b.fetch(C, x - W, x):
        if not ok(r) or r.next_reference_name != C or r.is_reverse or not r.mate_is_reverse:
            continue
        tl = r.template_length
        if 0 < tl <= W and x - W <= r.reference_start <= x - 20 and r.reference_start + tl >= x + 20:
            n += 1
    return n


def depth(b, s, e):
    return sum(1 for r in b.fetch(C, s, e) if ok(r) and s <= r.reference_start < e)


q = pd.read_csv(os.path.join(OUT, 'DsuzINV_realignment_qc.tsv'), sep='\t')
rows = []
for fly in q.run:
    b = pysam.AlignmentFile(os.path.join(P, 'labref_renamed', f'{fly}.bam'))
    j3 = j5 = 0
    for r in b.fetch(C, 5_437_837, 5_475_974):
        if not ok(r) or r.next_reference_name != C or not (9_686_264 <= r.next_reference_start <= 9_722_525):
            continue
        if not r.is_reverse and not r.mate_is_reverse:
            j3 += 1
        elif r.is_reverse and r.mate_is_reverse:
            j5 += 1
    rows.append(dict(run=fly, J3=j3, J5=j5, S1=span(b, 5_452_837), S2=span(b, 5_460_974), C1=span(b, 5_432_837),
                     C2=span(b, 5_480_974), seg=depth(b, 5_453_837, 5_459_974),
                     flank=depth(b, 5_440_000, 5_446_137) + depth(b, 5_467_000, 5_473_137)))
    b.close()
T = pd.DataFrame(rows).merge(q[['run', 'population', 'reads_iso', 'xa_iso']], on='run')
T['J'] = T.J3 + T.J5
T['S'] = T.S1 + T.S2
T['Cn'] = T.C1 + T.C2
T['seg_ratio'] = T.seg / (T.flank / 2).clip(lower=1)
T.to_csv(os.path.join(OUT, 'DsuzINV_inv83_RU1_counts.tsv'), sep='\t', index=False, float_format='%.4g')

log(f'DsuzINV script 16, {pd.Timestamp.now():%Y-%m-%d %H:%M}; {len(T)} flies; pysam {pysam.__version__}')
log(f'Totals: J3 {T.J3.sum()}, J5 {T.J5.sum()} (IsoJpt1.0 adjacency); S1 {T.S1.sum()}, S2 {T.S2.sum()} (into the '
    f'RU-only segment); controls C1 {T.C1.sum()}, C2 {T.C2.sum()}')
log(f'S / control: {T.S.sum() / T.Cn.sum():.3f}. S / (S + J) over all flies: {T.S.sum() / (T.S.sum() + T.J.sum()):.3f} '
    '(not calibrated: J and S pairs need not be detected with equal efficiency)')
log(f'MAPQ >= 20 read depth inside the 8.1-kb RU-only segment / mean flank: median {T.seg_ratio.median():.3f}, '
    f'range {T.seg_ratio.min():.3f}-{T.seg_ratio.max():.3f} (low: the segment is probably multi-copy)')
log(f'Flies: J > 0: {(T.J > 0).sum()}; both J3 > 0 and J5 > 0: {((T.J3 > 0) & (T.J5 > 0)).sum()}; S > 0: '
    f'{(T.S > 0).sum()}; J > 0 and S > 0: {((T.J > 0) & (T.S > 0)).sum()}; J >= 4 and S = 0: '
    f'{((T.J >= 4) & (T.S == 0)).sum()}; S >= 4 and J = 0: {((T.S >= 4) & (T.J == 0)).sum()}; J + S = 0: '
    f'{((T.J + T.S) == 0).sum()}')
x = T[T.Cn >= 10]
r, p = spearmanr(x.J / x.Cn, x.S / x.Cn)
log(f'\nArrangement-specificity test, 83.5 Mb ({len(x)} flies with C1 + C2 >= 10): Spearman r(J/C, S/C) = {r:.3f}, '
    f'P = {p:.2g}')

cols = ['run', 'chrom', 'pos', 'end', 'ct', 'gt', 'gq', 'ft', 'dr', 'dv', 'rr', 'rv']
files = glob.glob(os.path.join(P, 'genotypes', 'IsoJpt1.0', 'SRR*.inv3.tsv'))
D = pd.concat([pd.read_csv(f, sep='\t', header=None, names=cols) for f in files])
g = D.groupby(['run', 'chrom'])[['dr', 'dv']].sum().reset_index().merge(q[['run', 'reads_iso', 'xa_iso']], on='run')
g['cv'] = g.reads_iso / 1e7
log(f'Same test at the known inversions (Delly DV vs DR per 10 M reads, flies with >= 10 M reads; {D.run.nunique()} '
    'flies genotyped by script 13):')
for c, n in [('NC_092081.1', '2R 7.41-17.59'), ('NC_092082.1', '3 70.69-77.06'), ('NC_092084.1', 'X 17.94-21.88, females')]:
    y = g[(g.chrom == c) & (g.cv >= 1)]
    if c == 'NC_092084.1':
        y = y[y.xa_iso >= 0.9]
    r, p = spearmanr(y.dv / y.cv, y.dr / y.cv)
    log(f'  {n}: {len(y)} flies, Spearman r = {r:.3f}, P = {p:.2g}')
with open(os.path.join(OUT, 'DsuzINV_inv83_RU1.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
