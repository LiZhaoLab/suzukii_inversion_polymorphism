#!/usr/bin/env python3
"""DsuzINV script 70: is the association between In(3R)A and In(3R)B present within sampling sites?

Question: across 167 flies from many sites, In(3R)A and In(3R)B are in strong linkage disequilibrium (LD; r2 0.76,
script 35). Differences in arrangement frequencies between sites alone can create such an association. A test within
sites removes that component.

Data: the 173 unrelated wild flies of the main set (script 24). Site = letters of the Lewald et al. sample alias
(for example CH = Castle Hayne, NC; 2-8 flies per site).
- In(3R)A: final call of script 22 (junction reads + SNP classes). IsoJpt1.0 carries the derived arrangement, so
  derived dosage x = 2 (ref/ref), 1 (ref/alt), 0 (alt/alt).
- In(3R)B, primary measure: J = read pairs that join the two RU_1.0 positions that are adjacent in the ancestral
  arrangement (support for ANCESTRAL In(3R)B), C = control pairs at the same positions (script 16/35). J does not
  depend on In(3R)A. Expected J/C: about 0.54 for ancestral homozygotes, 0 for derived homozygotes.
- In(3R)B, secondary measure: SNP call of script 35. These calls were trained within In(3R)A genotype classes and
  assume that ancestral In(3R)A chromosomes carry ancestral In(3R)B, so LD measured with them is partly built into
  the calls. Reported only for comparison.

Tests
1. Primary: Poisson model J ~ Poisson(C * exp(a_site + b * x)), flies with C >= 1. Score statistic for b with site
   effects, T = sum_i x_i (J_i - C_i * J_site / C_site). P value from 20,000 permutations of x within sites
   (seed 20261210). Effect: b from the Poisson GLM with site fixed effects (statsmodels 0.12.1), reported as the
   ratio of J/C per derived In(3R)A copy, with a 95% interval from 2,000 bootstrap samples of flies within sites.
   The same statistic without site effects (one common rate) gives the total association for comparison.
2. Secondary: correlation of derived dosages (SNP calls), within sites (site-centred) and total; within-site
   permutation P (20,000).
Run: ~/anaconda3/envs/jupyter-ml/bin/python scripts/70_inv3R_pair_within_site_ld.py
Output: results/DsuzINV_inv3R_pair_within_site.tsv (per fly), log on stdout.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings('ignore')
P = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions'
SEED, NPERM, NBOOT = 20261210, 20000, 2000
rng = np.random.default_rng(SEED)

g = pd.read_csv(f'{P}/results/DsuzINV_inv3RB_genotypes.tsv', sep='\t')
f = pd.read_csv(f'{P}/results/DsuzINV_final_genotypes.tsv', sep='\t')
meta = pd.read_csv(f'{P}/data/Lewald2021_PRJNA705744_ENA_runs.tsv', sep='\t')
a = f[f.inversion == '3 70.69-77.06'][['run', 'final_call']]
d = g.merge(a, on='run').merge(meta[['run_accession', 'sample_alias', 'country']], left_on='run',
                               right_on='run_accession')
assert (d.inv3RA_call == d.final_call).all()
d = d[d.in_main & ~d.lab].copy()
assert len(d) == 173, len(d)
d['site'] = d.sample_alias.str.extract(r'^([A-Za-z]+)')[0]
assert d.site.notna().all()
d['xA'] = d.final_call.map({'ref/ref': 2, 'ref/alt': 1, 'alt/alt': 0})
d['xB_snp'] = d.inv3RB_call.map({'alt/alt': 2, 'ref/alt': 1, 'ref/ref': 0})
print(f'main-set flies: {len(d)}; sites: {d.site.nunique()} (flies per site {d.site.value_counts().min()}-'
      f'{d.site.value_counts().max()}); In(3R)A uncertain: {d.xA.isna().sum()}; In(3R)B SNP unclear: '
      f'{d.xB_snp.isna().sum()}')


def perm_within(x, groups):
    """Permute x within groups (numpy arrays)."""
    out = x.copy()
    for idx in groups:
        out[idx] = x[rng.permutation(idx)]
    return out


# ---------- 1. primary: J/C read evidence for ancestral In(3R)B
p = d[d.xA.notna() & (d.C >= 1)].copy()
p['xA'] = p.xA.astype(int)
print(f'\n1. Read-pair test: flies with In(3R)A call and C >= 1: {len(p)} (excluded C = 0: '
      f'{int((d.xA.notna() & (d.C < 1)).sum())}); sites {p.site.nunique()}; '
      f'sites with variable In(3R)A: {int((p.groupby("site").xA.nunique() > 1).sum())}')
J, C, x = p.J.to_numpy(float), p.C.to_numpy(float), p.xA.to_numpy(float)
site_codes = pd.factorize(p.site)[0]
groups = [np.where(site_codes == k)[0] for k in range(site_codes.max() + 1)]
rate_site = np.array([J[g_].sum() / C[g_].sum() for g_ in groups])[site_codes]
rate_all = J.sum() / C.sum()
T_w = np.sum(x * (J - C * rate_site))
T_t = np.sum(x * (J - C * rate_all))
null_w = np.array([np.sum(perm_within(x, groups) * (J - C * rate_site)) for _ in range(NPERM)])
null_t = np.array([np.sum(rng.permutation(x) * (J - C * rate_all)) for _ in range(NPERM)])
p_w = (1 + np.sum(null_w <= T_w)) / (NPERM + 1)  # one-sided: derived In(3R)A -> fewer ancestral-In(3R)B pairs
p_t = (1 + np.sum(null_t <= T_t)) / (NPERM + 1)
p_w2 = (1 + np.sum(np.abs(null_w) >= abs(T_w))) / (NPERM + 1)


def glm_b(df, site_effects=True):
    X = pd.get_dummies(df.site, drop_first=False).astype(float) if site_effects else pd.DataFrame(
        {'const': np.ones(len(df))}, index=df.index)
    X = X.assign(xA=df.xA.astype(float).to_numpy())
    m = sm.GLM(df.J.to_numpy(float), X, family=sm.families.Poisson(), offset=np.log(df.C.to_numpy(float)))
    r = m.fit()
    return r.params['xA'], r


b_w, r_w = glm_b(p, True)
b_t, r_t = glm_b(p, False)
disp = r_w.pearson_chi2 / r_w.df_resid
boots = []
site_rows = [p.index[p.site == s] for s in p.site.unique()]
for _ in range(NBOOT):
    idx = np.concatenate([rng.choice(rows, size=len(rows), replace=True) for rows in site_rows])
    bb = p.loc[idx].reset_index(drop=True)
    if bb.groupby('site').xA.nunique().max() < 2:
        continue
    try:
        boots.append(glm_b(bb, True)[0])
    except Exception:
        pass
boots = np.array(boots)
boots = boots[np.isfinite(boots)]
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f'   within sites: b = {b_w:.3f}; J/C ratio per derived In(3R)A copy = {np.exp(b_w):.3f} '
      f'(95% bootstrap interval {np.exp(lo):.3f}-{np.exp(hi):.3f}; {len(boots)} bootstrap fits); '
      f'Pearson dispersion {disp:.2f}')
print(f'   within-site permutation P (one-sided, derived In(3R)A -> fewer ancestral-In(3R)B pairs) = {p_w:.2e}; '
      f'two-sided {p_w2:.2e}')
print(f'   total (no site effects): b = {b_t:.3f}; ratio {np.exp(b_t):.3f}; permutation P = {p_t:.2e}')
tab = p.groupby('xA').agg(flies=('J', 'size'), J=('J', 'sum'), C=('C', 'sum'))
tab['J_per_C'] = (tab.J / tab.C).round(3)
print('   pooled J/C by derived In(3R)A dosage (expected about 0.54 if all In(3R)B ancestral, 0 if all derived):')
for k, r in tab.iterrows():
    print(f'     dosage {k}: {r.flies} flies, J {r.J}, C {r.C}, J/C {r.J_per_C}')

# per state (sites within state), same within-site statistic
print('   by state (within-site permutation, 20,000):')
p['state'] = p.population
for st, q in p.groupby('state'):
    if q.groupby('site').xA.nunique().max() < 2:
        continue
    Jq, Cq, xq = q.J.to_numpy(float), q.C.to_numpy(float), q.xA.to_numpy(float)
    sc = pd.factorize(q.site)[0]
    gq = [np.where(sc == k)[0] for k in range(sc.max() + 1)]
    rq = np.array([Jq[i].sum() / Cq[i].sum() if Cq[i].sum() else 0 for i in gq])[sc]
    Tq = np.sum(xq * (Jq - Cq * rq))
    nq = np.array([np.sum(perm_within(xq, gq) * (Jq - Cq * rq)) for _ in range(NPERM)])
    print(f'     {st}: {len(q)} flies, {q.site.nunique()} sites, T = {Tq:.1f}, one-sided P = '
          f'{(1 + np.sum(nq <= Tq)) / (NPERM + 1):.3g}')

# ---------- 2. secondary: SNP calls (partly definitional)
s = d[d.xA.notna() & d.xB_snp.notna()].copy()
xa, xb = s.xA.to_numpy(float), s.xB_snp.to_numpy(float)
sc = pd.factorize(s.site)[0]
gs = [np.where(sc == k)[0] for k in range(sc.max() + 1)]


def centred(v):
    out = v.copy()
    for i in gs:
        out[i] = v[i] - v[i].mean()
    return out


ca, cb = centred(xa), centred(xb)
r_within = np.sum(ca * cb) / np.sqrt(np.sum(ca ** 2) * np.sum(cb ** 2))
r_total = np.corrcoef(xa, xb)[0, 1]
null = np.array([np.sum(centred(perm_within(xa, gs)) * cb) for _ in range(NPERM)])
p_s = (1 + np.sum(null >= np.sum(ca * cb))) / (NPERM + 1)
print(f'\n2. SNP calls (partly definitional, see header): {len(s)} flies; correlation of derived dosages: total '
      f'r = {r_total:.3f} (r2 {r_total ** 2:.3f}); within sites r = {r_within:.3f} (r2 {r_within ** 2:.3f}); '
      f'within-site permutation P (one-sided) = {p_s:.2e}')
print('   cross-table (rows In(3R)A derived dosage, columns In(3R)B derived dosage):')
print(pd.crosstab(s.xA.astype(int), s.xB_snp.astype(int)).to_string())

d[['run', 'sample_alias', 'site', 'population', 'final_call', 'xA', 'J', 'C', 'inv3RB_call', 'xB_snp']].to_csv(
    f'{P}/results/DsuzINV_inv3R_pair_within_site.tsv', sep='\t', index=False)
print('\nwrote results/DsuzINV_inv3R_pair_within_site.tsv')
