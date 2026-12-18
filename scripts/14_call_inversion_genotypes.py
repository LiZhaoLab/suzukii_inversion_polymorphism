#!/usr/bin/env python3
"""DsuzINV script 14: inversion genotypes and arrangement frequencies of the 216 Lewald et al. 2021 flies
from the Delly junction counts of script 13 (IsoJpt1.0 alignments).

Inversions (IsoJpt1.0): 2R 7.41-17.59 Mb, 3 70.69-77.06 Mb, X 17.94-21.88 Mb. "Alt" = the arrangement not carried by
IsoJpt1.0 = the ancestral arrangement for all three (polarity from D. subpulchrella and D. biarmipes, script 02).

Data per fly and inversion: read pairs of both junctions added, k = variant pairs (DV), n = DR + DV. Split reads
(RR/RV) are reported but not used, because a fragment can be counted both as a pair and as a split read.

Genotype likelihoods: binomial, P(k | n, g) with P(alt read) = e (g = 0 alt copies), 0.5 (g = 1), 1 - e (g = 2);
for X in males (one X): e (0) or 1 - e (1). e is estimated from the males' X (MLE of the minority-read fraction
over males with n >= 4, assuming each male is hemizygous); range checked with e = 0.01 and 0.05.
Sex: X/autosome read ratio from script 10 (< 0.70 male, >= 0.90 female; SRR13964075, 0.84, excluded from X).
Call: the genotype with the highest likelihood if it is >= 10 times the second highest; otherwise "uncertain".

Frequencies: maximum likelihood estimate of the alt-arrangement frequency per group by EM over the genotype
likelihoods of all flies (uncertain flies included through their likelihoods), assuming Hardy-Weinberg proportions
in females and that flies are unrelated (not tested). 95% intervals: profile likelihood (log-likelihood within
1.92 of the maximum; includes read-sampling uncertainty within flies) and 2,000 bootstrap resamples of flies within the
group (seed 20261111; females and males resampled separately). Groups: each population with >= 5 flies; regions (USA, Japan = Ehime laboratory strain,
South Korea, Europe = Ireland + Italy, Brazil).

Consistency check of the two junctions: per fly and inversion, flies whose two junctions give conflicting
homozygous evidence (one junction k = 0 with n >= 4, the other k = n with n >= 4).

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/14_call_inversion_genotypes.py [--reads pairs+split]
Outputs: results/DsuzINV_lewald_genotypes.tsv, results/DsuzINV_lewald_frequencies.tsv,
         results/DsuzINV_lewald_genotypes.log (suffix _pairs_split for the sensitivity analysis)
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import binom

ap = argparse.ArgumentParser()
ap.add_argument('--reads', default='pairs', choices=['pairs', 'pairs+split'],
                help='pairs (main analysis) or pairs + split reads (sensitivity: a fragment can be counted twice)')
ARGS = ap.parse_args()
SUFFIX = '' if ARGS.reads == 'pairs' else '_pairs_split'
P_ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(P_, 'results')
SEED = 20261111
NBOOT = 2000
INV = {'NC_092081.1': '2R 7.41-17.59', 'NC_092082.1': '3 70.69-77.06', 'NC_092084.1': 'X 17.94-21.88'}
REGION = {'Japan': 'Japan (Ehime lab strain)', 'SouthKorea': 'South Korea', 'Ireland': 'Europe', 'Italy': 'Europe',
          'Brazil': 'Brazil'}
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


# ---- inputs ----
files = sorted(glob.glob(os.path.join(P_, 'genotypes', 'IsoJpt1.0', 'SRR*.inv3.tsv')))
cols = ['run', 'chrom', 'pos', 'end', 'ct', 'gt', 'gq', 'ft', 'dr', 'dv', 'rr', 'rv']
J = pd.concat([pd.read_csv(f, sep='\t', header=None, names=cols) for f in files], ignore_index=True)
q = pd.read_csv(os.path.join(OUT, 'DsuzINV_realignment_qc.tsv'), sep='\t')
assert len(q) == 216 and q.run.is_unique
assert set(J.run) <= set(q.run)
assert (J.groupby('run').size() == 6).all(), 'each fly must have 6 junction sites'
missing = sorted(set(q.run) - set(J.run))
log(f'DsuzINV script 14, {pd.Timestamp.now():%Y-%m-%d %H:%M}. Flies with junction counts: {J.run.nunique()} of 216.'
    + (f' Missing: {len(missing)} ({", ".join(missing[:5])}{" ..." if len(missing) > 5 else ""})' if missing else ''))
q['sex'] = np.where(q.xa_iso < 0.70, 'male', np.where(q.xa_iso >= 0.90, 'female', 'unclear'))
q['region'] = q.population.map(lambda p: 'USA' if p.startswith('USA') else REGION[p])
J['inversion'] = J.chrom.map(INV)

# ---- junction consistency ----
w = J.pivot_table(index=['run', 'inversion'], columns='ct', values=['dr', 'dv', 'rr', 'rv'], aggfunc='sum')
w.columns = [f'{a}_{b}' for a, b in w.columns]
w = w.reset_index()
for ct in ['3to3', '5to5']:
    w[f'n_{ct}'] = w[f'dr_{ct}'] + w[f'dv_{ct}']
conf = (((w.dv_3to3 == 0) & (w.n_3to3 >= 4) & (w.dv_5to5 == w.n_5to5) & (w.n_5to5 >= 4)) |
        ((w.dv_5to5 == 0) & (w.n_5to5 >= 4) & (w.dv_3to3 == w.n_3to3) & (w.n_3to3 >= 4)))
w['junction_conflict'] = conf
log('\nJunction consistency (one junction all reference pairs, the other all variant pairs, n >= 4 each):')
for inv, g in w.groupby('inversion'):
    log(f'  {inv}: {int(g.junction_conflict.sum())} of {len(g)} flies'
        + (': ' + ', '.join(g[g.junction_conflict].run) if g.junction_conflict.any() else ''))

G = w.merge(q[['run', 'population', 'region', 'sex', 'reads_iso', 'insert_median']], on='run')
G['k'] = G.dv_3to3 + G.dv_5to5
G['n'] = G.k + G.dr_3to3 + G.dr_5to5
if ARGS.reads == 'pairs+split':
    G['k'] += G.rv_3to3 + G.rv_5to5
    G['n'] += G.rv_3to3 + G.rv_5to5 + G.rr_3to3 + G.rr_5to5
log(f'Reads used: {ARGS.reads}.')
G['haploid'] = G.inversion.str.startswith('X') & (G.sex == 'male')
G['exclude'] = G.inversion.str.startswith('X') & (G.sex == 'unclear')

# ---- error rate from males' X ----
mx = G[G.haploid & (G.n >= 4)]
minority = np.minimum(mx.k, mx.n - mx.k)
e_hat = minority.sum() / mx.n.sum()
log(f'\nRead error rate e from X in {len(mx)} males with n >= 4 pairs: {minority.sum()} minority pairs of '
    f'{mx.n.sum()} = {e_hat:.4f}. Males with any minority pair: {(minority > 0).sum()}; '
    f'with minority fraction >= 0.2: {((minority / mx.n) >= 0.2).sum()} '
    + (f'({", ".join(f"{r} {a}/{b}" for r, a, b in zip(mx.run, mx.k, mx.n) if min(a, b - a) / b >= 0.2)})'
       if ((minority / mx.n) >= 0.2).any() else ''))
log('  (assumes all these males are hemizygous for X; a minority fraction near 0.5 would instead indicate a female, '
    'an XXY fly or a mixed sample)')
E_USED = min(max(e_hat, 0.005), 0.10)


def likelihoods(k, n, haploid, e):
    if haploid:
        return np.array([binom.pmf(k, n, e), binom.pmf(k, n, 1 - e)])
    return np.array([binom.pmf(k, n, e), binom.pmf(k, n, 0.5), binom.pmf(k, n, 1 - e)])


def call(G, e):
    calls, lrs = [], []
    for r in G.itertuples():
        L = likelihoods(r.k, r.n, r.haploid, e)
        o = np.sort(L)[::-1]
        lr = o[0] / o[1] if o[1] > 0 else np.inf
        best = int(np.argmax(L))
        if r.exclude or r.n == 0 or lr < 10:
            calls.append('uncertain')
        else:
            calls.append(('ref', 'alt')[best] if r.haploid else ('ref/ref', 'ref/alt', 'alt/alt')[best])
        lrs.append(lr)
    return calls, lrs


for e in sorted({0.01, round(E_USED, 4), 0.05}):
    c, _ = call(G, e)
    G[f'call_e{e}'] = c
G['call'], G['lr_best_vs_second'] = call(G, E_USED)
log(f'Genotypes called with e = {E_USED:.4f}.')

log('\nCalls per inversion (sensitivity to e in brackets: e = 0.01 / 0.05):')
for inv, g in G.groupby('inversion'):
    vc = g.call.value_counts()
    s01 = (g['call_e0.01'] == 'uncertain').sum()
    s05 = (g['call_e0.05'] == 'uncertain').sum()
    log(f'  {inv}: ' + ', '.join(f'{k} {v}' for k, v in vc.items())
        + f'; uncertain with e = 0.01: {s01}, with e = 0.05: {s05}; median pairs per fly {g.n.median():.0f} '
          f'(range {g.n.min()}-{g.n.max()})')
    ch = (g['call_e0.01'] != g['call_e0.05']).sum()
    log(f'    calls that differ between e = 0.01 and e = 0.05: {ch}')

# heterozygote-like X calls in males are impossible by construction (haploid model); report raw evidence instead
log('\nPairs per fly vs coverage: Spearman r between primary reads and n (pairs over both junctions):')
for inv, g in G.groupby('inversion'):
    log(f'  {inv}: r = {g.reads_iso.rank().corr(g.n.rank()):.2f}; flies with n < 4: {(g.n < 4).sum()}')


# ---- frequencies by EM ----
def lik_arrays(sub, e):
    """Diploid likelihood matrix (n x 3) and haploid matrix (m x 2) of the flies in sub (excluded flies dropped)."""
    x = sub[~sub.exclude]
    d, h = x[~x.haploid], x[x.haploid]
    Ld = np.column_stack([binom.pmf(d.k, d.n, e), binom.pmf(d.k, d.n, 0.5), binom.pmf(d.k, d.n, 1 - e)])
    Lh = np.column_stack([binom.pmf(h.k, h.n, e), binom.pmf(h.k, h.n, 1 - e)])
    return Ld.reshape(-1, 3), Lh.reshape(-1, 2)


def em_freq(Ld, Lh, iters=1000, tol=1e-8):
    if len(Ld) + len(Lh) == 0:
        return np.nan
    p = 0.3
    for _ in range(iters):
        num = den = 0.0
        if len(Ld):
            post = Ld * np.array([(1 - p) ** 2, 2 * p * (1 - p), p ** 2])
            post /= post.sum(1, keepdims=True)
            num += (post[:, 1] + 2 * post[:, 2]).sum(); den += 2 * len(Ld)
        if len(Lh):
            post = Lh * np.array([1 - p, p])
            post /= post.sum(1, keepdims=True)
            num += post[:, 1].sum(); den += len(Lh)
        p_new = num / den
        if abs(p_new - p) < tol:
            return p_new
        p = p_new
    return p


def loglik_grid(Ld, Lh, grid=np.linspace(0, 1, 2001)):
    ll = np.zeros_like(grid)
    if len(Ld):
        pr = np.stack([(1 - grid) ** 2, 2 * grid * (1 - grid), grid ** 2])      # 3 x G
        ll += np.log(np.clip(Ld @ pr, 1e-300, None)).sum(0)
    if len(Lh):
        pr = np.stack([1 - grid, grid])
        ll += np.log(np.clip(Lh @ pr, 1e-300, None)).sum(0)
    return grid, ll


def profile_ci(Ld, Lh, drop=1.920729):   # chi-square 1 df, 95%
    g, ll = loglik_grid(Ld, Lh)
    ok = g[ll >= ll.max() - drop]
    return g[np.argmax(ll)], ok.min(), ok.max()


rng = np.random.default_rng(SEED)
groups = []
for inv, g in G.groupby('inversion'):
    sets = [('region', r, x) for r, x in g.groupby('region')]
    sets += [('population', p, x) for p, x in g.groupby('population') if len(x) >= 5]
    sets += [('all', 'all flies', g)]
    for level, name, x in sets:
        Ld, Lh = lik_arrays(x, E_USED)
        p, nfl = em_freq(Ld, Lh), len(Ld) + len(Lh)
        boots = []
        for _ in range(NBOOT):   # resample flies (diploid and haploid separately keeps the sex composition)
            bd = Ld[rng.integers(0, len(Ld), len(Ld))] if len(Ld) else Ld
            bh = Lh[rng.integers(0, len(Lh), len(Lh))] if len(Lh) else Lh
            boots.append(em_freq(bd, bh))
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        p_grid, plo, phi = profile_ci(Ld, Lh)
        nchr = int(sum(1 if h else 2 for h, ex in zip(x.haploid, x.exclude) if not ex))
        vc = x.call.value_counts()
        groups.append(dict(inversion=inv, level=level, group=name, flies=nfl, chromosomes=nchr, f_alt=p,
                           pl_lo=plo, pl_hi=phi, boot_lo=lo, boot_hi=hi, n_uncertain=int(vc.get('uncertain', 0)),
                           calls='; '.join(f'{k} {v}' for k, v in vc.items())))
F = pd.DataFrame(groups)
log('\nAlt (ancestral, not-IsoJpt1.0) arrangement frequency, EM over genotype likelihoods; 95% profile-likelihood '
    'interval (PL) and 95% bootstrap interval over flies (boot):')
for inv, f in F.groupby('inversion'):
    log(f'  {inv}')
    for r in f.sort_values(['level', 'group']).itertuples():
        log(f'    {r.level:<10} {r.group:<26} flies {r.flies:>3}, chromosomes {r.chromosomes:>3}: f_alt {r.f_alt:.3f} '
            f'PL [{r.pl_lo:.3f}-{r.pl_hi:.3f}] boot [{r.boot_lo:.3f}-{r.boot_hi:.3f}]; calls: {r.calls}')

G.to_csv(os.path.join(OUT, 'DsuzINV_lewald_genotypes' + SUFFIX + '.tsv'), sep='\t', index=False, float_format='%.4g')
F.to_csv(os.path.join(OUT, 'DsuzINV_lewald_frequencies' + SUFFIX + '.tsv'), sep='\t', index=False, float_format='%.4g')
with open(os.path.join(OUT, 'DsuzINV_lewald_genotypes' + SUFFIX + '.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
