#!/usr/bin/env python3
"""DsuzINV script 24: set of unrelated wild flies, arrangement frequencies with the final genotypes of
script 22, and the gate G1 table of the analysis plan (homokaryotypes and hemizygous males per arrangement x region).

Fly sets:
- Laboratory populations, reported separately and never in wild totals: Japan (Ehime stock, collected 2002) and
  USA_Hawaii ("small laboratory population maintained in vials", established 2009 on Oahu; Lewald et al. 2021 Methods).
- SRR13964075 (USA_Georgia, AL2): quality outlier (X/autosome ratio 0.84 on IsoJpt1.0 but 0.68 on RU_1.0; 79% of control
  SNPs called vs >= 95% in the other flies); excluded from the main set, included in a sensitivity set.
- Same genome in two runs (script 23): SRR13964120 (USA_California, WV2) = SRR13964115 (USA_Washington, BL2): counted
  once in USA totals (SRR13964120, more reads); both excluded from the California and Washington estimates, because the
  site is unknown. SRR13964227 = SRR13964228 (USA_Washington, NV3/NV2): one kept (SRR13964228, more reads).
- Alma Research Farm, Georgia (AR1-5: SRR13964077, -224, -235, -246, -257): excluded by Lewald et al. because they
  cluster with western US flies (also seen here); kept in USA totals, excluded from the Georgia estimate.
- Relatedness: KING-robust phi of script 20 (2L + 3L SNPs). Main rule (plan A4): remove one fly of every pair with
  phi >= 0.0884 (second degree or closer), within or between populations; greedy: repeatedly remove the fly with the
  most related partners, ties broken by removing the fly with fewer reads. Sensitivity: phi >= 0.177 (first degree).

Frequencies: EM over the final genotype likelihoods of script 22 (Hardy-Weinberg proportions within a group; males' X
haploid), 95% profile-likelihood interval; and, for comparison, counts of final calls (uncertain flies dropped) with a
Wilson 95% interval. Groups: wild regions (USA without Hawaii, Europe = Ireland + Italy, South Korea, Brazil), all wild
flies, US states with >= 5 flies after the exclusions above, and the two laboratory populations (all their flies).

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/24_unrelated_frequencies.py
Outputs: results/DsuzINV_fly_sets.tsv, _frequencies_unrelated.tsv, _gate_G1.tsv, _frequencies_unrelated.log
"""
import os

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
TAG = 'DsuzINV_'
LOG = []
LAB = {'Japan': 'Japan (Ehime lab strain)', 'USA_Hawaii': 'USA_Hawaii (lab population)'}
QC_OUT = ['SRR13964075']
DUP_SITE_UNKNOWN = ('SRR13964120', 'SRR13964115')     # keep first in USA totals
DUP_SAME_SITE = ('SRR13964228', 'SRR13964227')        # keep first
AR = ['SRR13964077', 'SRR13964224', 'SRR13964235', 'SRR13964246', 'SRR13964257']


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


F = pd.read_csv(os.path.join(RES, TAG + 'final_genotypes.tsv'), sep='\t')
q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run')
K = pd.read_csv(os.path.join(RES, 'DsuzINV_king_pairs.tsv'), sep='\t')
assert F.run.nunique() == 216 and len(F) == 648
log(f'DsuzINV script 24, {pd.Timestamp.now():%Y-%m-%d %H:%M}; numpy {np.__version__}, pandas {pd.__version__}')


def prune(cands, thr):
    """Greedy removal of related flies among cands; returns (kept set, removed list)."""
    E = K[(K.phi >= thr) & K.run1.isin(cands) & K.run2.isin(cands)][['run1', 'run2']].values.tolist()
    kept, removed = set(cands), []
    while True:
        E = [e for e in E if e[0] in kept and e[1] in kept]
        if not E:
            return kept, removed
        deg = pd.Series([x for e in E for x in e]).value_counts()
        top = deg[deg == deg.max()].index
        victim = min(top, key=lambda r: q.loc[r, 'reads_iso'])
        kept.discard(victim)
        removed.append(victim)


runs = sorted(F.run.unique())
pop = q.population
wild = [r for r in runs if pop[r] not in LAB]
log(f'\nFlies: 216; laboratory populations {sum(pop[r] in LAB for r in runs)} (Japan 5, USA_Hawaii 5); wild {len(wild)}')
base = [r for r in wild if r not in QC_OUT and r != DUP_SITE_UNKNOWN[1] and r != DUP_SAME_SITE[1]]
log(f'  after removing the quality outlier {QC_OUT} and one run of each same-genome pair '
    f'({DUP_SITE_UNKNOWN[1]}, {DUP_SAME_SITE[1]}): {len(base)}')
SETS = {}
for name, thr, cands in (('main', 0.0884, base), ('first_degree_only', 0.177, base),
                         ('with_SRR13964075', 0.0884, base + QC_OUT)):
    kept, removed = prune(cands, thr)
    SETS[name] = kept
    log(f'  set "{name}" (phi >= {thr}): removed {len(removed)} related flies -> {len(kept)} unrelated wild flies')
    if name == 'main':
        log('    removed: ' + ', '.join(f'{r} ({pop[r]})' for r in removed))
        rem = pd.Series([pop[r] for r in removed]).value_counts()
        log('    removed per population: ' + ', '.join(f'{k} {v}' for k, v in rem.items()))

rows = []
for r in runs:
    rows.append(dict(run=r, population=pop[r], lab=pop[r] in LAB, qc_outlier=r in QC_OUT,
                     same_genome_partner={DUP_SITE_UNKNOWN[0]: DUP_SITE_UNKNOWN[1], DUP_SITE_UNKNOWN[1]: DUP_SITE_UNKNOWN[0],
                                          DUP_SAME_SITE[0]: DUP_SAME_SITE[1], DUP_SAME_SITE[1]: DUP_SAME_SITE[0]}.get(r, ''),
                     site_uncertain=(r in AR or r in DUP_SITE_UNKNOWN), alma_research_farm=r in AR,
                     **{f'in_{k}': r in v for k, v in SETS.items()}))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(RES, TAG + 'fly_sets.tsv'), sep='\t', index=False)


# ---------------- EM ----------------
def arrays(sub):
    d = sub[~sub.haploid & ~sub.exclude]
    h = sub[sub.haploid & ~sub.exclude]
    return d[['fL0', 'fL1', 'fL2']].values.reshape(-1, 3), h[['fL0', 'fL1']].values.reshape(-1, 2)


def loglik(Ld, Lh, grid):
    ll = np.zeros_like(grid)
    if len(Ld):
        ll += np.log(np.clip(Ld @ np.stack([(1 - grid) ** 2, 2 * grid * (1 - grid), grid ** 2]), 1e-300, None)).sum(0)
    if len(Lh):
        ll += np.log(np.clip(Lh @ np.stack([1 - grid, grid]), 1e-300, None)).sum(0)
    return ll


def estimate(Ld, Lh):
    grid = np.linspace(0, 1, 4001)
    ll = loglik(Ld, Lh, grid)
    ok = grid[ll >= ll.max() - 1.920729]
    return grid[np.argmax(ll)], ok.min(), ok.max()


def wilson(x, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


ALT = {'ref/ref': 0, 'ref/alt': 1, 'alt/alt': 2, 'ref': 0, 'alt': 1}


def group_rows(setname, keep):
    out = []
    W = F[F.run.isin(keep)].copy()
    W['region'] = W.population.map(lambda p: 'USA' if p.startswith('USA') else
                                   {'Ireland': 'Europe', 'Italy': 'Europe', 'SouthKorea': 'South Korea',
                                    'Brazil': 'Brazil'}[p])
    site_ok = ~W.run.isin(AR + list(DUP_SITE_UNKNOWN))
    defs = [('all wild', W)] + [(r, x) for r, x in W.groupby('region')]
    defs += [(p, x) for p, x in W[site_ok].groupby('population') if p.startswith('USA') and x.run.nunique() >= 5]
    for gname, x in defs:
        for inv, g in x.groupby('inversion'):
            Ld, Lh = arrays(g)
            p, lo, hi = estimate(Ld, Lh)
            c = g[g.final_call != 'uncertain']
            na = int(sum(ALT[v] for v in c.final_call))
            nc = int(sum(1 if h else 2 for h in c.haploid))
            pw, wlo, whi = wilson(na, nc)
            out.append(dict(set=setname, group=gname, inversion=inv, flies=int((~g.exclude).sum()),
                            chromosomes=int(sum(1 if h else 2 for h, e in zip(g.haploid, g.exclude) if not e)),
                            f_alt_em=p, pl_lo=lo, pl_hi=hi, called_flies=len(c), called_chromosomes=nc,
                            f_alt_counts=pw, wilson_lo=wlo, wilson_hi=whi,
                            uncertain=int((g.final_call == 'uncertain').sum())))
    return out


rows = []
for name, keep in SETS.items():
    rows += group_rows(name, keep)
for lp in LAB:   # laboratory populations, all flies
    g0 = F[F.population == lp]
    for inv, g in g0.groupby('inversion'):
        Ld, Lh = arrays(g)
        p, lo, hi = estimate(Ld, Lh)
        rows.append(dict(set='laboratory (all flies)', group=LAB[lp], inversion=inv, flies=len(g),
                         chromosomes=int(sum(1 if h else 2 for h in g.haploid)), f_alt_em=p, pl_lo=lo, pl_hi=hi,
                         called_flies=int((g.final_call != 'uncertain').sum()),
                         uncertain=int((g.final_call == 'uncertain').sum())))
R = pd.DataFrame(rows)
old = pd.read_csv(os.path.join(RES, 'DsuzINV_lewald_frequencies.tsv'), sep='\t')
log('\nAlt (ancestral) arrangement frequency. EM = maximum likelihood over final genotype likelihoods, 95% '
    'profile-likelihood interval; counts = final calls only, Wilson 95% interval. Script 14 (all 216 flies, junction '
    'pairs only) in the last column for comparison.')
for (st, inv), g in R.groupby(['set', 'inversion'], sort=False):
    if st not in ('main', 'laboratory (all flies)'):
        continue
    log(f'\n  [{st}] {inv}')
    for r in g.itertuples():
        o = old[(old.inversion == inv) & (old.group == {'all wild': 'all flies', 'Europe': 'Europe',
                                                           'South Korea': 'South Korea', 'Brazil': 'Brazil', 'USA': 'USA',
                                                           LAB['Japan']: 'Japan (Ehime lab strain)'}.get(r.group, r.group))]
        os_ = f'{o.f_alt.iloc[0]:.3f} ({int(o.flies.iloc[0])} flies)' if len(o) else '-'
        cnt = (f'; counts {r.f_alt_counts:.3f} [{r.wilson_lo:.3f}-{r.wilson_hi:.3f}] ({r.called_chromosomes} chr)'
               if pd.notna(r.f_alt_counts) else '')
        log(f'    {r.group:<30} flies {r.flies:>3} (uncertain {r.uncertain:>2}): EM {r.f_alt_em:.3f} '
            f'[{r.pl_lo:.3f}-{r.pl_hi:.3f}]{cnt}; script 14: {os_}')
log('\n  Sensitivity (EM estimates): main / first-degree-only pruning / main + SRR13964075')
piv = R[R.set.isin(SETS)].pivot_table(index=['inversion', 'group'], columns='set', values='f_alt_em')
for (inv, gname), r in piv.iterrows():
    if gname in ('all wild', 'USA', 'Europe', 'South Korea', 'Brazil'):
        log(f'    {inv:<14} {gname:<12} {r["main"]:.3f} / {r["first_degree_only"]:.3f} / {r["with_SRR13964075"]:.3f}')
R.to_csv(os.path.join(RES, TAG + 'frequencies_unrelated.tsv'), sep='\t', index=False, float_format='%.4g')

# ---------------- gate G1 ----------------
log('\nGate G1 (main set, final calls): homokaryotypic flies per arrangement x region; X: females homokaryotypic and '
    'hemizygous males. Threshold: primary >= 3 unrelated flies per arrangement x region, '
    'secondary >= 5.')
keep = SETS['main']
W = F[F.run.isin(keep)].copy()
W['region'] = W.population.map(lambda p: 'USA' if p.startswith('USA') else
                               {'Ireland': 'Europe', 'Italy': 'Europe', 'SouthKorea': 'South Korea', 'Brazil': 'Brazil'}[p])
g1 = []
for (inv, reg), g in W.groupby(['inversion', 'region']):
    vc = g.final_call.value_counts()
    rec = dict(inversion=inv, region=reg, flies=g.run.nunique(), ref_ref=int(vc.get('ref/ref', 0)),
               alt_alt=int(vc.get('alt/alt', 0)), ref_alt=int(vc.get('ref/alt', 0)),
               male_ref=int(vc.get('ref', 0)), male_alt=int(vc.get('alt', 0)), uncertain=int(vc.get('uncertain', 0)))
    rec['derived_haplotypes_hom'] = rec['ref_ref'] + rec['male_ref']   # flies carrying only the derived arrangement
    rec['ancestral_haplotypes_hom'] = rec['alt_alt'] + rec['male_alt']
    # thresholds: primary 3 unrelated flies, secondary 5
    rec['passes_3_derived'] = rec['derived_haplotypes_hom'] >= 3
    rec['passes_3_ancestral'] = rec['ancestral_haplotypes_hom'] >= 3
    rec['passes_5_derived'] = rec['derived_haplotypes_hom'] >= 5
    rec['passes_5_ancestral'] = rec['ancestral_haplotypes_hom'] >= 5
    g1.append(rec)
G1 = pd.DataFrame(g1)
for line in G1.to_string(index=False).split('\n'):
    log('  ' + line)
log('  ref = IsoJpt1.0 = derived arrangement; alt = ancestral. derived/ancestral_haplotypes_hom = homokaryotypic flies + '
    'hemizygous males of that arrangement.')
G1.to_csv(os.path.join(RES, TAG + 'gate_G1.tsv'), sep='\t', index=False)
with open(os.path.join(RES, TAG + 'frequencies_unrelated.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
