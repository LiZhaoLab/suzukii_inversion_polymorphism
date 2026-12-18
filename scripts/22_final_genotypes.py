#!/usr/bin/env python3
"""DsuzINV script 22: final inversion genotypes of the 216 Lewald et al. 2021 flies, from junction read
pairs (script 13/14) and arrangement-diagnostic SNPs (script 19 dosages), with a stated rule for disagreements.

Inversions: 2R 7.41-17.59, 3 70.69-77.06, X 17.94-21.88 Mb (IsoJpt1.0). "alt" = arrangement not carried by IsoJpt1.0
= ancestral for all three. The chromosome 3 83.5-Mb candidate has no junction calls and is not included.

Steps
1. Junction-specific error rates. Script 14 used one error rate e (0.005, from males' X) for both junctions. Here each
   junction j has two rates, estimated from flies that the SNPs classify as clear homozygotes (script 20 score > 0.85 or
   < 0.15; X: females only): e_r|a(j) = fraction of pairs supporting the IsoJpt1.0 (ref) arrangement in alt/alt flies,
   e_a|r(j) = fraction supporting alt in ref/ref flies. Estimate (x + 0.5) / (n + 1), floor 0.005. A heterozygote
   mistaken for a homozygote would raise both junctions equally; a difference between the two junctions of one
   inversion in the same flies is therefore a junction-specific error.
2. Junction genotype likelihoods with these rates: P(alt pair | g) = e_a|r (g = 0), h (g = 1), 1 - e_r|a (g = 2);
   product of binomials over the two junctions. h = alt-pair fraction in heterozygotes, estimated per junction and
   insert class (< 200 / >= 200 bp) from flies that the SNPs classify as heterozygous (script 20 score 0.35-0.65),
   because Delly detects alt-junction pairs less efficiently than reference pairs (first run of this script used
   h = 0.5; changed the same day after the test in step 1). Males' X: g = 0 or 1 copy. Call if the best
   likelihood is >= 10 times the second (as script 14), otherwise uncertain.
3. Leave-one-out (LOO) SNP score. Training flies = confident junction homozygotes from step 2 (X: females). For each
   fly, diagnostic SNPs (|p_alt - p_ref| >= 0.8, >= 3 training flies with data per class) are chosen without that fly;
   score = mean oriented dosage / 2 (0 ref/ref, 0.5 ref/alt, 1 alt/alt; males' X: 0 or 1). Class as script 20: < 0.2
   ref/ref, 0.3-0.7 ref/alt, > 0.8 alt/alt, else unclear (males: < 0.2 ref, > 0.8 alt). Scores also in 1-Mb windows
   inside the inversion and in the 0.5 Mb next to each breakpoint (edge windows).
4. Final call (rule fixed before the final calls were tabulated):
   a. junction confident, SNP class agrees, is unclear, or has < 100 diagnostic SNPs with data -> junction call;
   b. junction uncertain, SNP class definite -> SNP class;
   c. junction confident and SNP class definite but different -> SNP class if both edge windows (each with >= 20
      diagnostic SNPs with data) give the same class as the whole inversion; otherwise uncertain ("conflict").
      Reason: an exchange tract (double crossover or gene conversion) changes the SNP score inside the inversion but
      not next to the breakpoints, while a wrong junction call changes it everywhere.
   d. otherwise uncertain; the fly then enters frequency estimates only through its junction likelihoods.
   Final genotype likelihoods: called flies 0.98 for the call and 0.01 for each other genotype (0.99 / 0.01 for males'
   X); uncertain flies the step-2 junction likelihoods.

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/22_final_genotypes.py
Outputs: results/DsuzINV_final_genotypes.{tsv,log}, results/DsuzINV_snp_window_scores.tsv
"""
import gzip
import os

import numpy as np
import pandas as pd
from scipy.stats import binom, binom_test, fisher_exact

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
SNP = os.path.join(P, 'genotypes', 'snp')
TAG = 'DsuzINV_'
LOG = []
INV = {  # junction label: (SNP dosage file, RU_1.0 inversion start, end)
    '2R 7.41-17.59': ('inv_2R', 6_669_704, 16_933_057),
    # In(3R)A RU_1.0 interval: between the junction primer sites (script 59)
    '3 70.69-77.06': ('inv_3R70', 16_302_150, 23_046_243),
    'X 17.94-21.88': ('inv_X', 17_971_194, 21_907_563),
}
LR_MIN = 10
DIAG_DELTA, DIAG_MIN_FLIES = 0.8, 3
EDGE = 500_000
EDGE_MIN_SNPS = 20
WHOLE_MIN_SNPS = 100


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def load(name):
    pos, rows = [], []
    with gzip.open(os.path.join(SNP, f'{name}.dos.gz'), 'rt') as fh:
        for line in fh:
            a, b = line.rstrip('\n').split('\t')
            pos.append(int(a))
            rows.append(b)
    G = np.frombuffer(''.join(rows).encode(), dtype=np.uint8).reshape(len(rows), -1) - 48
    return np.array(pos), G.astype(np.int8)


def snp_class(s, haploid):
    if not np.isfinite(s):
        return 'no data'
    if haploid:
        return 'ref' if s < 0.2 else ('alt' if s > 0.8 else 'unclear')
    return 'ref/ref' if s < 0.2 else ('ref/alt' if 0.3 <= s <= 0.7 else ('alt/alt' if s > 0.8 else 'unclear'))


# ---------------- inputs ----------------
samples = [s.strip() for s in open(os.path.join(SNP, 'samples.txt'))]
q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run')
assert set(samples) == set(q.index) and len(samples) == 216
q = q.loc[samples]
q['sex'] = np.where(q.xa_iso < 0.70, 'male', np.where(q.xa_iso >= 0.90, 'female', 'unclear'))
q['coverage'] = q.reads_iso * 150 / 282.3e6
REGION = {'Japan': 'Japan (Ehime lab strain)', 'SouthKorea': 'South Korea', 'Ireland': 'Europe', 'Italy': 'Europe',
          'Brazil': 'Brazil'}
q['region'] = [('USA' if p.startswith('USA') else REGION[p]) for p in q.population]
G14 = pd.read_csv(os.path.join(RES, 'DsuzINV_lewald_genotypes.tsv'), sep='\t')
S20 = pd.read_csv(os.path.join(RES, 'DsuzINV_snp_scores.tsv'), sep='\t')
assert len(G14) == 3 * 216 and G14.groupby('inversion').run.nunique().eq(216).all()
log(f'DsuzINV script 22, {pd.Timestamp.now():%Y-%m-%d %H:%M}; numpy {np.__version__}, pandas {pd.__version__}. '
    f'216 flies; sex from X/autosome ratio: {dict(q.sex.value_counts())}.')

# ---------------- step 1: junction-specific error rates ----------------
log('\n== Step 1. Junction-specific error rates, from flies that the SNPs (script 20) classify as clear homozygotes')
m = G14.merge(S20[['inversion', 'run', 'snp_score']], on=['inversion', 'run'], how='left')
ERR = {}
for inv in INV:
    d = m[(m.inversion == inv)]
    if inv.startswith('X'):
        d = d[d.sex == 'female']
    a, r = d[d.snp_score > 0.85], d[d.snp_score < 0.15]
    for j in ['3to3', '5to5']:
        x_ra, n_ra = int(a[f'dr_{j}'].sum()), int((a[f'dr_{j}'] + a[f'dv_{j}']).sum())
        x_ar, n_ar = int(r[f'dv_{j}'].sum()), int((r[f'dr_{j}'] + r[f'dv_{j}']).sum())
        e_ra = max((x_ra + 0.5) / (n_ra + 1), 0.005)
        e_ar = max((x_ar + 0.5) / (n_ar + 1), 0.005)
        ERR[(inv, j)] = (e_ra, e_ar)
        log(f'  {inv} junction {j}: ref pairs in {len(a)} SNP-alt/alt flies {x_ra} of {n_ra} -> e_r|a {e_ra:.4f}; '
            f'alt pairs in {len(r)} SNP-ref/ref flies {x_ar} of {n_ar} -> e_a|r {e_ar:.4f}')
    # junction asymmetry test in the same flies (Fisher exact, two-sided)
    t = [[int(a.dr_3to3.sum()), int(a.dv_3to3.sum())], [int(a.dr_5to5.sum()), int(a.dv_5to5.sum())]]
    log(f'    same alt/alt flies, ref pairs 3to3 vs 5to5: {t[0][0]}/{sum(t[0])} vs {t[1][0]}/{sum(t[1])}; '
        f'Fisher P = {fisher_exact(t)[1]:.2g}')

# heterozygote pair fraction (added after the first run): in flies that the SNPs call heterozygous
# (script 20 score 0.35-0.65), the fraction of alt pairs is below 0.5 and depends on insert size, because Delly detects
# alt-junction pairs less efficiently than reference pairs (a read that crosses the alt junction is clipped). Estimated
# per junction and insert class (median insert < 200 bp or >= 200 bp), (x + 0.5) / (n + 1).
log('\n  Heterozygote alt-pair fraction h, from flies that the SNPs (script 20) classify as heterozygous (score '
    '0.35-0.65), by junction and insert class; binomial test against 0.5:')
m['short'] = m.run.map(q.insert_median) < 200
HET = {}
for inv in INV:
    d = m[(m.inversion == inv) & m.snp_score.between(0.35, 0.65)]
    if inv.startswith('X'):
        d = d[d.sex == 'female']
    for j in ['3to3', '5to5']:
        for short, x in d.groupby('short'):
            k, n = int(x[f'dv_{j}'].sum()), int((x[f'dv_{j}'] + x[f'dr_{j}']).sum())
            HET[(inv, j, bool(short))] = (k + 0.5) / (n + 1)
            log(f'    {inv} {j} insert {"< 200" if short else ">= 200"} bp: {k} of {n} -> h {HET[(inv, j, bool(short))]:.3f}'
                f' ({len(x)} flies; P = {binom_test(k, n, 0.5):.2g})')

# ---------------- step 2: junction likelihoods with calibrated rates ----------------
log('\n== Step 2. Junction calls with junction-specific error rates (call if best/second likelihood >= 10)')


def junction_lik(row, inv, haploid):
    L = np.ones(2 if haploid else 3)
    short = bool(q.loc[row['run'], 'insert_median'] < 200)
    for j in ['3to3', '5to5']:
        k, n = int(row[f'dv_{j}']), int(row[f'dr_{j}'] + row[f'dv_{j}'])
        e_ra, e_ar = ERR[(inv, j)]
        pa = [e_ar, 1 - e_ra] if haploid else [e_ar, HET[(inv, j, short)], 1 - e_ra]
        L = L * binom.pmf(k, n, pa)
    return L


rows = []
for r in G14.itertuples(index=False):
    r = r._asdict()
    inv = r['inversion']
    hap = inv.startswith('X') and r['sex'] == 'male'
    excl = inv.startswith('X') and r['sex'] == 'unclear'
    L = junction_lik(r, inv, hap)
    o = np.sort(L)[::-1]
    lr = o[0] / o[1] if o[1] > 0 else np.inf
    labs = ('ref', 'alt') if hap else ('ref/ref', 'ref/alt', 'alt/alt')
    call = 'uncertain' if (excl or r['n'] == 0 or lr < LR_MIN) else labs[int(np.argmax(L))]
    rows.append(dict(run=r['run'], inversion=inv, population=r['population'], region=r['region'], sex=r['sex'],
                     haploid=hap, exclude=excl, dr_3to3=r['dr_3to3'], dv_3to3=r['dv_3to3'], dr_5to5=r['dr_5to5'],
                     dv_5to5=r['dv_5to5'], k=r['k'], n=r['n'], insert_median=r['insert_median'],
                     call_script14=r['call'], jL0=L[0], jL1=L[1], jL2=(L[2] if not hap else np.nan),
                     junction_lr=lr, junction_call=call))
F = pd.DataFrame(rows)
F['coverage'] = F.run.map(q.coverage)
for inv, g in F.groupby('inversion'):
    ch = g[g.junction_call != g.call_script14]
    log(f'  {inv}: ' + ', '.join(f'{k} {v}' for k, v in g.junction_call.value_counts().items())
        + f'; changed from script 14: {len(ch)}'
        + (' (' + '; '.join(f'{x.run} {x.call_script14}->{x.junction_call}' for x in ch.itertuples()) + ')'
           if 0 < len(ch) <= 12 else ''))

# ---------------- step 3: LOO SNP scores, windows ----------------
log('\n== Step 3. Leave-one-out SNP scores (training = confident junction homozygotes of step 2; X: females)')
F['snp_score'] = np.nan; F['snp_n'] = 0; F['snp_class'] = 'no data'
F['edge_left_score'] = np.nan; F['edge_left_n'] = 0; F['edge_right_score'] = np.nan; F['edge_right_n'] = 0
F['n_diag_snps'] = 0
WROWS = []
fidx = {s: i for i, s in enumerate(samples)}
for inv, (name, a, b) in INV.items():
    pos, G = load(name)
    inside = (pos >= a) & (pos <= b)
    pos = pos[inside]
    gi = G[inside].astype(np.float32)
    gi[gi == 9] = np.nan
    fin = np.isfinite(gi)
    g0 = np.nan_to_num(gi, nan=0.0)
    sub = F[F.inversion == inv].set_index('run').loc[samples]
    is_x = inv.startswith('X')
    train_ok = (sub.sex == 'female').values if is_x else np.ones(216, bool)
    cls = np.where(train_ok & (sub.junction_call == 'ref/ref').values, 0,
                   np.where(train_ok & (sub.junction_call == 'alt/alt').values, 2, -1))
    c0, c2 = cls == 0, cls == 2
    S0, N0 = g0[:, c0].sum(1), fin[:, c0].sum(1)
    S2, N2 = g0[:, c2].sum(1), fin[:, c2].sum(1)
    # windows: 1-Mb windows from the left breakpoint; edge windows 0.5 Mb at each end
    wstarts = np.arange(a, b, 1_000_000)
    widx = np.searchsorted(wstarts, pos, side='right') - 1
    left_edge, right_edge = pos <= a + EDGE, pos >= b - EDGE
    log(f'  {inv}: {inside.sum():,} SNPs inside; training flies ref/ref {c0.sum()}, alt/alt {c2.sum()}; '
        f'{len(wstarts)} windows of 1 Mb')
    ndiag = []
    for i, run in enumerate(samples):
        s0, n0, s2, n2 = S0, N0, S2, N2
        if c0[i]:
            s0, n0 = S0 - g0[:, i], N0 - fin[:, i]
        elif c2[i]:
            s2, n2 = S2 - g0[:, i], N2 - fin[:, i]
        p0 = s0 / (2 * np.maximum(n0, 1)); p2 = s2 / (2 * np.maximum(n2, 1))
        dl = p2 - p0
        sel = (np.abs(dl) >= DIAG_DELTA) & (n0 >= DIAG_MIN_FLIES) & (n2 >= DIAG_MIN_FLIES)
        ndiag.append(int(sel.sum()))
        x = gi[sel, i]
        o = np.where(dl[sel] > 0, x, 2 - x) / 2
        ok = np.isfinite(o)
        hap = is_x and sub.sex.iloc[i] == 'male'
        key = (F.run == run) & (F.inversion == inv)
        sc = np.nanmean(o) if ok.any() else np.nan
        F.loc[key, ['snp_score', 'snp_n', 'n_diag_snps']] = [sc, int(ok.sum()), int(sel.sum())]
        F.loc[key, 'snp_class'] = snp_class(sc, hap)
        for side, msk in (('left', left_edge[sel]), ('right', right_edge[sel])):
            mm = msk & ok
            F.loc[key, [f'edge_{side}_score', f'edge_{side}_n']] = [o[mm].mean() if mm.any() else np.nan,
                                                                    int(mm.sum())]
        wi = widx[sel]
        for w in range(len(wstarts)):
            mm = (wi == w) & ok
            WROWS.append(dict(inversion=inv, run=run, window_start=int(wstarts[w]),
                              window_end=int(min(wstarts[w] + 1_000_000, b)), n_snps=int(mm.sum()),
                              score=(o[mm].mean() if mm.any() else np.nan)))
    log(f'    diagnostic SNPs per LOO set: median {np.median(ndiag):,.0f} (range {min(ndiag):,}-{max(ndiag):,})')
    # calibration of the score by region: confident junction homozygotes
    t = F[(F.inversion == inv) & F.junction_call.isin(['ref/ref', 'alt/alt', 'ref', 'alt'])]
    t = t.assign(region=t.run.map(q.region))
    for (call, reg), x in t.groupby(['junction_call', 'region']):
        if len(x) >= 2:
            log(f'    LOO score of confident junction {call:<7} flies, {reg:<26}: median {x.snp_score.median():.3f} '
                f'(range {x.snp_score.min():.3f}-{x.snp_score.max():.3f}; {len(x)} flies)')
    h = F[(F.inversion == inv) & (F.junction_call == 'ref/alt')]
    log(f'    LOO score of confident junction ref/alt flies: median {h.snp_score.median():.3f}; in 0.3-0.7: '
        f'{((h.snp_score >= 0.3) & (h.snp_score <= 0.7)).mean():.3f} ({len(h)} flies)')
    del gi, g0, fin, G

W = pd.DataFrame(WROWS)

# ---------------- step 4: final rule ----------------
log('\n== Step 4. Final calls (rule in the docstring)')


def final(r):
    hap = r.haploid
    jc, sc = r.junction_call, r.snp_class
    definite_snp = sc not in ('unclear', 'no data') and r.snp_n >= WHOLE_MIN_SNPS
    if r.exclude:
        return 'uncertain', 'excluded (sex unclear)'
    if jc != 'uncertain' and (not definite_snp or sc == jc):
        return jc, ('junction+snp' if sc == jc else 'junction')
    if jc == 'uncertain' and definite_snp:
        return sc, 'snp'
    if jc != 'uncertain' and definite_snp and sc != jc:
        el = snp_class(r.edge_left_score, hap) if r.edge_left_n >= EDGE_MIN_SNPS else 'few'
        er = snp_class(r.edge_right_score, hap) if r.edge_right_n >= EDGE_MIN_SNPS else 'few'
        if el == sc and er == sc:
            return sc, 'snp over junction'
        return 'uncertain', f'conflict (edges {el}, {er})'
    return 'uncertain', 'neither'


res = F.apply(final, axis=1, result_type='expand')
F['final_call'], F['final_source'] = res[0], res[1]

for inv, g in F.groupby('inversion'):
    log(f'  {inv}: final calls ' + ', '.join(f'{k} {v}' for k, v in g.final_call.value_counts().items()))
    log('    source: ' + ', '.join(f'{k} {v}' for k, v in g.final_source.value_counts().items()))
    tab = pd.crosstab(g.junction_call, g.snp_class)
    for line in tab.to_string().split('\n'):
        log('      ' + line)
log('\n  Disagreements (junction confident, SNP class definite and different):')
D = F[(F.junction_call != 'uncertain') & ~F.snp_class.isin(['unclear', 'no data']) & (F.junction_call != F.snp_class)]
for r in D.itertuples():
    log(f'    {r.run} {r.inversion:<14} {r.population:<18} pairs 3to3 ref {r.dr_3to3} alt {r.dv_3to3}, 5to5 ref '
        f'{r.dr_5to5} alt {r.dv_5to5}; junction {r.junction_call} (LR {r.junction_lr:.1f}); SNP {r.snp_class} '
        f'{r.snp_score:.3f} (n {r.snp_n}); edges {r.edge_left_score:.3f} (n {r.edge_left_n}), '
        f'{r.edge_right_score:.3f} (n {r.edge_right_n}); final {r.final_call} [{r.final_source}]')
    w = W[(W.run == r.run) & (W.inversion == r.inversion)]
    log('      1-Mb windows: ' + ' '.join(f'{s:.2f}' if np.isfinite(s) else 'na' for s in w.score))

# exchange-tract screen in all confident homozygotes: windows departing from the call
log('\n  Window screen in final homozygotes (possible exchange tracts or local errors): windows with >= 20 SNPs '
    'whose score differs from the call by > 0.4')
for inv, g in F.groupby('inversion'):
    hom = g[g.final_call.isin(['ref/ref', 'alt/alt', 'ref', 'alt'])]
    exp = hom.final_call.map({'ref/ref': 0.0, 'ref': 0.0, 'alt/alt': 1.0, 'alt': 1.0})
    w = W[(W.inversion == inv) & W.run.isin(hom.run) & (W.n_snps >= 20)].copy()
    w['expected'] = w.run.map(dict(zip(hom.run, exp)))
    w['dev'] = (w.score - w.expected).abs()
    bad = w[w.dev > 0.4]
    log(f'    {inv}: {len(bad)} of {len(w)} windows in {bad.run.nunique()} of {len(hom)} homozygous flies'
        + (': ' + '; '.join(f'{x.run} {x.window_start / 1e6:.2f} Mb score {x.score:.2f}' for x in bad.itertuples())
           if 0 < len(bad) <= 15 else ''))

# final genotype likelihoods for frequency estimation
lik = []
for r in F.itertuples():
    labs = ('ref', 'alt') if r.haploid else ('ref/ref', 'ref/alt', 'alt/alt')
    if r.final_call in labs:
        v = np.full(len(labs), 0.01)
        v[labs.index(r.final_call)] = 1 - 0.01 * (len(labs) - 1)
    else:
        v = np.array([r.jL0, r.jL1] if r.haploid else [r.jL0, r.jL1, r.jL2])
    lik.append(list(v) + ([np.nan] if r.haploid else []))
F[['fL0', 'fL1', 'fL2']] = np.array(lik)
F.to_csv(os.path.join(RES, TAG + 'final_genotypes.tsv'), sep='\t', index=False, float_format='%.5g')
W.to_csv(os.path.join(RES, TAG + 'snp_window_scores.tsv'), sep='\t', index=False, float_format='%.4g')
with open(os.path.join(RES, TAG + 'final_genotypes.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
