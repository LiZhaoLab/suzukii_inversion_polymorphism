#!/usr/bin/env python3
"""DsuzINV script 15: direct count of inversion-junction read pairs per fly (IsoJpt1.0 alignments of the
Lewald et al. flies), to test the unresolved chromosome 3 83.51-87.75 Mb inversion, for which no pool site exists. The three known inversions serve as positive control against the Delly counts of script 13.

Geometry (reference A |bp1| B |bp2| C; other arrangement A B' C):
  3to3 junction: read on + strand in [bp1 - W, bp1 + S] and its mate on + strand in [bp2 - W, bp2 + S]
  5to5 junction: read on - strand in [bp1 - S, bp1 + W] and its mate on - strand in [bp2 - S, bp2 + W]
  reference-spanning pair at a breakpoint x: FR pair, leftmost read starts in [x - W, x - 20], fragment ends > x + 20,
  fragment length <= W.
Filters: primary, not duplicate, not QC-fail, both mates MAPQ >= 20 (MQ tag), same sequence. Each pair counted once.
W = 1,000 bp (about the 99th percentile of insert sizes), S = 300 bp (imprecise breakpoints); 83.5-Mb 5to5 junction: W =
2,000 bp, because only its 3to3 junction is known (HiFi reads; the RU_1.0 junction has a 522-bp inverted piece and
about 1.1 kb missing).

Junction coordinates: Delly PASS sites of the joint pool genotyping (script 12) for the known inversions; 83.5 Mb:
3to3 from the 10 HiFi junction reads (83,509,335 / 87,745,825), 5to5 searched near the assembly-comparison
breakpoints (83,509,369 / 87,745,869).

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/15_count_junction_pairs.py
Outputs: results/DsuzINV_junction_pairs.tsv, results/DsuzINV_junction_pairs.log
"""
import glob
import os

import numpy as np
import pandas as pd
import pysam

P_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(P_, 'results')
MINQ = 20
LOG = []

# name: (chrom, ct, bp1, bp2, W, S)
JUNCTIONS = {
    '2R 7.41-17.59 3to3': ('NC_092081.1', '3to3', 7407027, 17589103, 1000, 300),
    '2R 7.41-17.59 5to5': ('NC_092081.1', '5to5', 7412630, 17594900, 1000, 300),
    '3 70.69-77.06 3to3': ('NC_092082.1', '3to3', 70692434, 77056632, 1000, 300),
    '3 70.69-77.06 5to5': ('NC_092082.1', '5to5', 70695775, 77059511, 1000, 300),
    'X 17.94-21.88 3to3': ('NC_092084.1', '3to3', 17939532, 21880435, 1000, 300),
    'X 17.94-21.88 5to5': ('NC_092084.1', '5to5', 17942409, 21883065, 1000, 300),
    '3 83.51-87.75 3to3': ('NC_092082.1', '3to3', 83509335, 87745825, 1000, 300),
    '3 83.51-87.75 5to5': ('NC_092082.1', '5to5', 83509369, 87745869, 2000, 300),
}


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def good(r):
    return not (r.is_secondary or r.is_supplementary or r.is_duplicate or r.is_qcfail or r.is_unmapped
                or r.mate_is_unmapped) and r.mapping_quality >= MINQ and r.has_tag('MQ') and r.get_tag('MQ') >= MINQ


def count(bam, chrom, ct, b1, b2, W, S):
    var = 0
    if ct == '3to3':
        lo, hi, mlo, mhi, rev = b1 - W, b1 + S, b2 - W, b2 + S, False
    else:
        lo, hi, mlo, mhi, rev = b1 - S, b1 + W, b2 - S, b2 + W, True
    for r in bam.fetch(chrom, max(0, lo - 200), hi + 200):
        if not good(r) or r.next_reference_name != chrom:
            continue
        if r.is_reverse != rev or r.mate_is_reverse != rev:
            continue
        if lo <= r.reference_start <= hi and mlo <= r.next_reference_start <= mhi:
            var += 1
    spans = []
    for x in (b1, b2):
        n = 0
        for r in bam.fetch(chrom, max(0, x - W), x):
            if not good(r) or r.next_reference_name != chrom or r.is_reverse or not r.mate_is_reverse:
                continue
            tl = r.template_length
            if 0 < tl <= W and x - W <= r.reference_start <= x - 20 and r.reference_start + tl > x + 20:
                n += 1
        spans.append(n)
    return var, spans[0], spans[1]


q = pd.read_csv(os.path.join(OUT, 'DsuzINV_realignment_qc.tsv'), sep='\t')
rows = []
for fly in q.run:
    bam = pysam.AlignmentFile(os.path.join(P_, 'realigned', 'IsoJpt1.0', f'{fly}.bam'))
    for name, (chrom, ct, b1, b2, W, S) in JUNCTIONS.items():
        v, s1, s2 = count(bam, chrom, ct, b1, b2, W, S)
        rows.append(dict(run=fly, junction=name, chrom=chrom, ct=ct, bp1=b1, bp2=b2, variant_pairs=v,
                         span_bp1=s1, span_bp2=s2))
    bam.close()
C = pd.DataFrame(rows).merge(q[['run', 'population', 'xa_iso', 'reads_iso', 'insert_median']], on='run')
C.to_csv(os.path.join(OUT, 'DsuzINV_junction_pairs.tsv'), sep='\t', index=False)
log(f'DsuzINV script 15, {pd.Timestamp.now():%Y-%m-%d %H:%M}; {C.run.nunique()} flies; pysam {pysam.__version__}; '
    f'MAPQ >= {MINQ} for both mates.')

# ---- positive control: compare with Delly DV (script 13) where available ----
cols = ['run', 'chrom', 'pos', 'end', 'ct', 'gt', 'gq', 'ft', 'dr', 'dv', 'rr', 'rv']
files = glob.glob(os.path.join(P_, 'genotypes', 'IsoJpt1.0', 'SRR*.inv3.tsv'))
if files:
    D = pd.concat([pd.read_csv(f, sep='\t', header=None, names=cols) for f in files])
    m = C.merge(D[['run', 'chrom', 'pos', 'ct', 'dv', 'dr']], left_on=['run', 'chrom', 'bp1', 'ct'],
                right_on=['run', 'chrom', 'pos', 'ct'])
    log(f'\nPositive control: this count vs Delly DV at the six known junctions ({m.run.nunique()} flies with Delly output):')
    for j, g in m.groupby('junction'):
        r = np.corrcoef(g.variant_pairs, g.dv)[0, 1] if g.dv.std() > 0 else np.nan
        log(f'  {j}: Pearson r {r:.3f}; total this count {g.variant_pairs.sum()}, Delly DV {g.dv.sum()}; '
            f'flies with variant pairs: this count {(g.variant_pairs > 0).sum()}, Delly {(g.dv > 0).sum()}; '
            f'disagree on presence (>0): {((g.variant_pairs > 0) != (g.dv > 0)).sum()}')

log('\nPer junction over all flies: variant pairs, reference-spanning pairs, flies with >= 1 and >= 2 variant pairs')
for j, g in C.groupby('junction', sort=False):
    log(f'  {j}: variant {g.variant_pairs.sum()} (flies >= 1: {(g.variant_pairs >= 1).sum()}, >= 2: '
        f'{(g.variant_pairs >= 2).sum()}); spanning bp1 {g.span_bp1.sum()}, bp2 {g.span_bp2.sum()}')

w = C[C.junction.str.startswith('3 83.51')].pivot_table(index='run', columns='ct', values='variant_pairs')
both = w[(w['3to3'] >= 1) & (w['5to5'] >= 1)]
log(f'\n3 83.51-87.75: flies with >= 1 variant pair at 3to3: {(w["3to3"] >= 1).sum()}; at 5to5: '
    f'{(w["5to5"] >= 1).sum()}; at both: {len(both)}'
    + (f' ({", ".join(both.index)})' if len(both) else ''))
top = C[C.junction.str.startswith('3 83.51') & (C.variant_pairs >= 1)].sort_values('variant_pairs', ascending=False)
if len(top):
    log('  flies with variant pairs (junction, variant, spanning bp1/bp2, population):')
    for r in top.itertuples():
        log(f'    {r.run} {r.ct}: {r.variant_pairs}; spanning {r.span_bp1}/{r.span_bp2}; {r.population}')
# ---- calibration: reference-spanning pairs at each breakpoint vs control positions ----
# Control: the same count at bp - 20 kb and bp + 20 kb. ratio = span(bp) / mean(span(control)). If the breakpoint is as
# mappable as its surroundings, 1 - ratio estimates the frequency of chromosomes WITHOUT the IsoJpt1.0 structure at bp.
# At the known inversions this is compared with the junction-pair estimate v / (v + s) (v = variant pairs of the
# junction, s = spanning pairs at its bp1 and bp2, averaged). Anchors: MAPQ >= 20 reads starting within 1 kb on the
# junction side; distant: mate on another sequence or > 10 kb away (any mate MAPQ).
def spanning(bam, chrom, x, W=1000):
    n = 0
    for r in bam.fetch(chrom, max(0, x - W), x):
        if not good(r) or r.next_reference_name != chrom or r.is_reverse or not r.mate_is_reverse:
            continue
        tl = r.template_length
        if 0 < tl <= W and x - W <= r.reference_start <= x - 20 and r.reference_start + tl > x + 20:
            n += 1
    return n


def anchors(bam, chrom, lo, hi):
    a = far = 0
    for r in bam.fetch(chrom, lo, hi):
        if r.is_secondary or r.is_supplementary or r.is_duplicate or r.mapping_quality < MINQ or r.mate_is_unmapped:
            continue
        if lo <= r.reference_start <= hi:
            a += 1
            if r.next_reference_name != chrom or abs(r.next_reference_start - r.reference_start) > 10_000:
                far += 1
    return a, far


BPS = {}
for name, (chrom, ct, b1, b2, W, S) in JUNCTIONS.items():
    inv = name.rsplit(' ', 1)[0]
    for side, x in (('bp1', b1), ('bp2', b2)):
        BPS[(inv, ct, side)] = (chrom, x, ct)
cal = {k: dict(span=0, c1=0, c2=0, anc=0, far=0, anc_c=0, far_c=0) for k in BPS}
for fly in q.run:
    bam = pysam.AlignmentFile(os.path.join(P_, 'realigned', 'IsoJpt1.0', f'{fly}.bam'))
    for k, (chrom, x, ct) in BPS.items():
        d = cal[k]
        d['span'] += spanning(bam, chrom, x)
        d['c1'] += spanning(bam, chrom, x - 20_000)
        d['c2'] += spanning(bam, chrom, x + 20_000)
        lo, hi = (x - 1000, x) if ct == '3to3' else (x, x + 1000)
        a, f = anchors(bam, chrom, lo, hi)
        d['anc'] += a; d['far'] += f
        a, f = anchors(bam, chrom, lo - 20_000, hi - 20_000)
        d['anc_c'] += a; d['far_c'] += f
    bam.close()
K = pd.DataFrame([dict(inversion=k[0], ct=k[1], side=k[2], chrom=v[0], bp=v[1], **cal[k]) for k, v in BPS.items()])
K['ratio_span'] = K.span / ((K.c1 + K.c2) / 2)
K['f_other_from_span'] = 1 - K.ratio_span
K['ratio_anchor'] = K.anc / K.anc_c
K['far_fold'] = (K.far / K.anc) / (K.far_c / K.anc_c).clip(lower=1e-9)
tot = C.groupby('junction').agg(v=('variant_pairs', 'sum'), s1=('span_bp1', 'sum'), s2=('span_bp2', 'sum'))
K['f_other_from_junction'] = [tot.loc[f'{i} {c}', 'v'] / (tot.loc[f'{i} {c}', 'v'] + (tot.loc[f'{i} {c}', 's1']
                              + tot.loc[f'{i} {c}', 's2']) / 2) for i, c in zip(K.inversion, K.ct)]
K.to_csv(os.path.join(OUT, 'DsuzINV_breakpoint_spanning_calibration.tsv'), sep='\t', index=False,
         float_format='%.4g')
log('\nCalibration: reference-spanning pairs at each breakpoint vs controls at +-20 kb (sums over 216 flies).')
log('f_other = frequency of chromosomes without the IsoJpt1.0 structure; from spanning = 1 - span/control; from '
    'junction = v / (v + mean spanning of bp1, bp2). anchors = MAPQ >= 20 reads in the 1-kb flank / control flank; '
    'distant-mate fold = (distant/anchors at bp) / (distant/anchors in the control flank 20 kb away).')
log('inversion\tjunction\tbp\tspan\tcontrol(-20kb,+20kb)\tf_other_from_span\tf_other_from_junction\t'
    'anchor_ratio\tdistant_mate_fold')
for r in K.itertuples():
    log(f'{r.inversion}\t{r.ct}\t{r.side} {r.bp:,}\t{r.span}\t{r.c1},{r.c2}\t{r.f_other_from_span:.3f}\t'
        f'{r.f_other_from_junction:.3f}\t{r.ratio_anchor:.2f}\t{r.far_fold:.1f}')

with open(os.path.join(OUT, 'DsuzINV_junction_pairs.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
