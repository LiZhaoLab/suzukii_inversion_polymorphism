#!/usr/bin/env python3
"""DsuzINV script 12: pool support at the known inversions from the JOINT genotyping of all four pools
(job 6594159, script 01 stage C: sites.inv.bcf = merged Delly discovery sites of JP-Kan, JP-Sap, JP-Sap2, JP-Tok;
geno.inv.tsv = `delly call -v` in the four pool BAMs). Same loci and matching rule as script 03 (both ends of a site
within 10 kb of the two breakpoints), which used per-pool discovery calls without JP-Kan.

Per site and pool: DR/DV = reference/variant read pairs; RR/RV = reference/variant split reads (PRECISE sites only).
f_pe = DV / (DR + DV); f_sr = RV / (RR + RV). f = frequency of the arrangement NOT carried by the IsoJpt1.0 assembly.
CT 3to3 and 5to5 are the two junctions of an inversion.

Library artefact test: JP-Kan and JP-Sap2 have 12.5% and 4.1% read pairs with both reads on the same strand.
Such pairs have the orientation that Delly counts as inversion support. If they are ordinary short-insert pairs
with a wrong strand, they should create short inversion calls (insert-size scale), not junctions that join points
Mb apart. Test: length distribution of the discovery calls per pool, and f(JP-Kan), f(JP-Sap2) compared with
f(JP-Sap), f(JP-Tok) at the long inversions.

Run from anywhere: ~/anaconda3/envs/jupyter-ml/bin/python scripts/12_pool_support_joint.py
Outputs: results/DsuzINV_pool_support_joint.{tsv,log}
"""
import os
import re
import subprocess

import numpy as np
import pandas as pd

PRJ = '/ru-auth/local/home/lzhao/vscode_projects/suzukii'
OUT = f'{PRJ}/Dsuz_inversions/results'
O = '/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/sv_dsuz'
BCF = f'{PRJ}/envs/sv/bin/bcftools'
POOLS = ['JP-Kan', 'JP-Sap', 'JP-Sap2', 'JP-Tok']
TOL = 10_000
os.environ.pop('LD_LIBRARY_PATH', None)
LOG = []

# same loci as script 03
LOCI = {
    '2R 7.41-17.59': ('NC_092081.1', 7409839, 17592005),
    '2R 3.94-13.46': ('NC_092081.1', 3940000, 13456540),
    '2R 9.21-17.78': ('NC_092081.1', 9208700, 17777525),
    '3 70.69-77.06': ('NC_092082.1', 70694000, 77058000),
    '3 83.51-87.75': ('NC_092082.1', 83509369, 87745869),
    'X 17.94-21.88': ('NC_092084.1', 17940962, 21881681),
}
MAJOR = ['NC_092080.1', 'NC_092081.1', 'NC_092082.1', 'NC_092084.1']


def P(*a):
    s = ' '.join(str(x) for x in a)
    LOG.append(s)
    print(s, flush=True)


# ---- joint genotypes ----
g = pd.read_csv(f'{O}/geno.inv.tsv', sep='\t')
names = [re.sub(r'^#?\s*\[\d+\]', '', c) for c in g.columns]
fixed = ['chrom', 'pos', 'end', 'id', 'filter', 'ct', 'pe', 'sr', 'precise', 'qual']
samp = [s.split(':')[0].replace('.rmdup', '') for s in names[len(fixed):][::4]]
assert samp == POOLS, samp
assert [s.split(':')[1] for s in names[len(fixed):len(fixed) + 4]] == ['DR', 'DV', 'RR', 'RV'], names
g.columns = fixed + [f'{p}_{k}' for p in POOLS for k in ('dr', 'dv', 'rr', 'rv')]
for c in g.columns[10:]:
    g[c] = pd.to_numeric(g[c], errors='coerce').fillna(0).astype(int)
g['precise'] = g['precise'].astype(str).isin(['1', 'True'])
for p in POOLS:
    g[f'{p}_f_pe'] = g[f'{p}_dv'] / (g[f'{p}_dr'] + g[f'{p}_dv']).clip(lower=1)
    g[f'{p}_f_sr'] = np.where(g.precise, g[f'{p}_rv'] / (g[f'{p}_rr'] + g[f'{p}_rv']).clip(lower=1), np.nan)
P(f'joint genotype table: {O}/geno.inv.tsv; {len(g)} sites; PASS {(g["filter"] == "PASS").sum()}')

# ---- artefact test 1: length of discovery calls per pool ----
P('\n== Length of Delly inversion discovery calls per pool (major chromosomes; all FILTER values)')
bins = [0, 1_000, 10_000, 100_000, 1_000_000, 1e9]
labels = ['<1 kb', '1-10 kb', '10-100 kb', '0.1-1 Mb', '>=1 Mb']
P('pool\tcalls\t' + '\t'.join(labels) + '\tPASS >= 1 Mb')
for p in POOLS:
    out = subprocess.run([BCF, 'query', '-f', '%CHROM\t%POS\t%INFO/END\t%FILTER\n', f'{O}/{p}.inv.bcf'],
                         capture_output=True, text=True, check=True).stdout
    d = pd.DataFrame([x.split('\t') for x in out.splitlines()], columns=['chrom', 'pos', 'end', 'filter'])
    d = d[d.chrom.isin(MAJOR)]
    ln = d.end.astype(int) - d.pos.astype(int)
    h = pd.cut(ln, bins, right=False, labels=labels).value_counts().reindex(labels)
    npass = ((ln >= 1_000_000) & (d['filter'] == 'PASS')).sum()
    P(f'{p}\t{len(d)}\t' + '\t'.join(str(v) for v in h.values) + f'\t{npass}')

# ---- support at the known loci ----
rows = []
for k, (c, s, e) in LOCI.items():
    x = g[(g.chrom == c) & ((g.pos - s).abs() <= TOL) & ((g.end - e).abs() <= TOL)]
    P(f'\n== {k}: {len(x)} jointly genotyped sites with both ends within {TOL // 1000} kb '
      f'(PASS {(x["filter"] == "PASS").sum()})')
    for _, r in x.sort_values(['ct', 'pos']).iterrows():
        d = dict(locus=k, chrom=r.chrom, pos=r.pos, end=r.end, id=r.id, filter=r['filter'], ct=r.ct,
                 precise=r.precise)
        txt = []
        for p in POOLS:
            dr, dv, rr, rv = (int(r[f'{p}_{z}']) for z in ('dr', 'dv', 'rr', 'rv'))
            d.update({f'{p}_dr': dr, f'{p}_dv': dv, f'{p}_rr': rr, f'{p}_rv': rv,
                      f'{p}_f_pe': round(dv / max(1, dr + dv), 3),
                      f'{p}_f_sr': round(rv / max(1, rr + rv), 3) if r.precise else np.nan})
            txt.append(f'{p} {dv}/{dr + dv}={d[f"{p}_f_pe"]:.3f}'
                       + (f' sr {rv}/{rr + rv}={d[f"{p}_f_sr"]:.3f}' if r.precise else ''))
        rows.append(d)
        P(f'  {r.id} {r.ct} {r.pos:,}-{r.end:,} {r["filter"]} {"PRECISE" if r.precise else "IMPRECISE"}: '
          + '; '.join(txt))
R = pd.DataFrame(rows)
R.to_csv(f'{OUT}/DsuzINV_pool_support_joint.tsv', sep='\t', index=False)

# ---- per locus and junction: the PASS site with most variant pairs in the two clean pools ----
P('\n== Summary per junction: PASS site with the most variant pairs in JP-Sap + JP-Tok (chosen without JP-Kan, '
  'JP-Sap2). f_pe (variant pairs / all pairs)')
P('locus\tjunction\tsite\t' + '\t'.join(POOLS))
summ = []
for k in LOCI:
    for ct in ['3to3', '5to5']:
        y = R[(R.locus == k) & (R.ct == ct) & (R['filter'] == 'PASS')] if len(R) else R
        if not len(y):
            P(f'{k}\t{ct}\tnone')
            continue
        b = y.loc[(y['JP-Sap_dv'] + y['JP-Tok_dv']).idxmax()]
        P(f'{k}\t{ct}\t{b.id} {b.pos:,}-{b.end:,}\t' + '\t'.join(
            f'{b[f"{p}_f_pe"]:.3f} ({b[f"{p}_dv"]}/{b[f"{p}_dr"] + b[f"{p}_dv"]})' for p in POOLS))
        summ.append(b)
if summ:
    S = pd.DataFrame(summ)
    clean = S[['JP-Sap_f_pe', 'JP-Tok_f_pe']].mean(1)
    P('\nRatio f(pool) / mean f(JP-Sap, JP-Tok) per junction above (artefact test 2; ~1 if no inflation):')
    for p in ['JP-Kan', 'JP-Sap2']:
        r = S[f'{p}_f_pe'] / clean.clip(lower=1e-9)
        P(f'  {p}: ' + ', '.join(f'{a} {b}: {v:.2f}' for a, b, v in zip(S.locus, S.ct, r))
          + f'; median {r.median():.2f}')
open(f'{OUT}/DsuzINV_pool_support_joint.log', 'w').write('\n'.join(LOG) + '\n')

# ---- uncertainty and junction agreement ----
# Wilson 95% interval for f_pe of each junction and of both junctions together (read pairs at the two junctions are
# different reads, so their counts are added). Assumption: each pair is an independent draw of a chromosome. In a
# pool, reads come from a limited number of flies, so the true uncertainty is larger than these intervals.
# Agreement of the two junctions: Fisher's exact test of variant/reference pairs, 3to3 vs 5to5, per inversion and
# pool; Benjamini-Hochberg FDR over all tests in this table.
from scipy.stats import fisher_exact


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


if summ:
    P('\n== f with Wilson 95% intervals (read pairs; see assumption in the code) and junction agreement')
    rows2 = []
    for k in S.locus.unique():
        a = S[(S.locus == k) & (S.ct == '3to3')]
        b = S[(S.locus == k) & (S.ct == '5to5')]
        if not (len(a) and len(b)):
            continue
        a, b = a.iloc[0], b.iloc[0]
        for p in POOLS:
            ka, na = a[f'{p}_dv'], a[f'{p}_dv'] + a[f'{p}_dr']
            kb, nb = b[f'{p}_dv'], b[f'{p}_dv'] + b[f'{p}_dr']
            pf = fisher_exact([[ka, na - ka], [kb, nb - kb]])[1]
            lo, hi = wilson(ka + kb, na + nb)
            rows2.append(dict(locus=k, pool=p, f_3to3=ka / na, ci_3to3=wilson(ka, na), f_5to5=kb / nb,
                              ci_5to5=wilson(kb, nb), f_both=(ka + kb) / (na + nb), ci_both_lo=lo, ci_both_hi=hi,
                              n_pairs=na + nb, p_junctions=pf))
    T = pd.DataFrame(rows2)
    T['q_junctions_BH'] = bh(T.p_junctions)
    P('locus\tpool\tf 3to3 [95% CI]\tf 5to5 [95% CI]\tf both [95% CI]\tpairs\tFisher P (3to3 vs 5to5)\tBH q')
    for r in T.itertuples():
        P(f'{r.locus}\t{r.pool}\t{r.f_3to3:.3f} [{r.ci_3to3[0]:.3f}-{r.ci_3to3[1]:.3f}]\t'
          f'{r.f_5to5:.3f} [{r.ci_5to5[0]:.3f}-{r.ci_5to5[1]:.3f}]\t{r.f_both:.3f} [{r.ci_both_lo:.3f}-'
          f'{r.ci_both_hi:.3f}]\t{r.n_pairs}\t{r.p_junctions:.3g}\t{r.q_junctions_BH:.3g}')
    T.drop(columns=['ci_3to3', 'ci_5to5']).to_csv(f'{OUT}/DsuzINV_pool_f_joint.tsv', sep='\t', index=False)
    open(f'{OUT}/DsuzINV_pool_support_joint.log', 'w').write('\n'.join(LOG) + '\n')
