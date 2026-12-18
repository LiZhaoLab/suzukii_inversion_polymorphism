#!/usr/bin/env python3
"""DsuzINV script 35: genotypes of In(3R)B (IsoJpt1.0 3: 83.51-87.75 Mb = RU_1.0 3R 5.46-9.70 Mb) in the
216 Lewald et al. flies from SNPs, and its haplotype structure with In(3R)A (3: 70.69-77.06 Mb). Plan F4.

Why SNPs only: the derived junctions of In(3R)B contain 3.1-11.9 kb of multi-copy sequence (script 29a), so read pairs
cannot detect the derived arrangement. Read pairs CAN detect the ancestral arrangement in RU_1.0 coordinates (script 16:
J = same-strand pairs joining RU positions adjacent in IsoJpt1.0; C = control pairs). J is not used for training here
and serves as the independent check.
Polarity: IsoJpt1.0 carries the ancestral and RU_1.0 the derived arrangement (outgroups). Labels follow
the other inversions: ref = IsoJpt1.0 arrangement (here ancestral), alt = the other (here DERIVED).

Exploration (same data; reproduced in step 0): PC1 of the In(3R)B region follows the In(3R)A genotype,
because the two are in strong linkage disequilibrium. Within flies homozygous for ancestral In(3R)A, J/C is high
(0.57) with no structure; within flies homozygous for derived In(3R)A, PC1 splits a cluster with J/C 0.03 from one with
J/C about 0.3. Training sets are therefore defined within one In(3R)A genotype each:
- derived/derived (alt/alt) training: wild flies homozygous for derived In(3R)A (final call ref/ref of script 22)
  in the PC1 cluster (2-means on PC1 of a PCA of these flies only) whose mean ALT dosage relative to RU_1.0 is lower
  (more similar to RU_1.0, which carries the derived arrangement). J is not used.
- ancestral/ancestral (ref/ref) training: wild flies homozygous for ancestral In(3R)A (final call alt/alt). This
  assumes that ancestral In(3R)A chromosomes carry ancestral In(3R)B; it is checked with J (Poisson expectation of
  flies with J = 0) and with the cross-validated scores of these flies.
Scoring (as script 20): diagnostic SNPs |p_der - p_anc| >= 0.8 with >= 5 training flies with data per class; score =
mean oriented dosage / 2 (0 = anc/anc, 0.5 = het, 1 = der/der); classes < 0.2 ref/ref, 0.3-0.7 ref/alt, > 0.8 alt/alt,
otherwise unclear. Training flies are scored by two-fold cross-validation (halves within each class, seed 20261113);
all other flies by SNPs from all training flies.
Checks: (1) J/C by class in non-training flies and in training flies (expected: anc/anc highest, het about half,
der/der at the background of the der/der training flies); (2) window profile: |r| of the score with PC1 of 500-kb
windows over RU 3.46-11.70 Mb (high inside, lower outside).
Two-locus structure (wild flies of the main unrelated set, script 24): cross-table of In(3R)A and In(3R)B calls;
haplotype frequencies by EM from two-locus genotypes (Hardy-Weinberg within the set), D' and r2; flies whose
genotype combination requires an (A ancestral, B derived) chromosome are listed with the evidence for both calls.
(A likelihood-ratio test of h(A ancestral, B derived) = 0 was planned, but such flies make the constrained likelihood
zero, so the test is not defined without a genotype-error model; replaced by the list.)
Frequencies: derived In(3R)B in the main set per region; counts of calls with Wilson 95% intervals (unclear dropped).

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/35_inv3RB_snp_genotypes.py
Outputs: results/DsuzINV_inv3RB_genotypes.tsv, _inv3RB.log, _inv3RB_diagnostic_snps.tsv.gz
"""
import gzip
import os

import numpy as np
import pandas as pd
from scipy import stats

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
SNP = os.path.join(P, 'genotypes', 'snp')
OUT = os.path.join(RES, 'DsuzINV_')
SEED = 20261113
A_LAB = '3 70.69-77.06'
B0, B1 = 5_460_974, 9_701_264   # RU_1.0 3R
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def load(name):
    pos, rows = [], []
    with gzip.open(os.path.join(SNP, f'{name}.dos.gz'), 'rt') as fh:
        for line in fh:
            a, b = line.rstrip('\n').split('\t')
            pos.append(int(a)); rows.append(b)
    G = np.frombuffer(''.join(rows).encode(), dtype=np.uint8).reshape(len(rows), -1) - 48
    return np.array(pos), G.astype(np.int8)


def pca(G, cols, rng, maxsnp=50_000, npc=3):
    g = G[:, cols].astype(np.float32)
    miss = g == 9
    g[miss] = np.nan
    nm = (~miss).sum(1)
    p = np.nansum(g, 1) / (2 * np.maximum(nm, 1))
    keep = (miss.mean(1) <= 0.10) & (p >= 0.05) & (p <= 0.95)
    idx = np.where(keep)[0]
    if len(idx) < 50:
        return None, None, len(idx)
    if len(idx) > maxsnp:
        idx = np.sort(rng.choice(idx, maxsnp, replace=False))
    x = (g[idx] - 2 * p[idx, None]) / np.sqrt(2 * p[idx, None] * (1 - p[idx, None]))
    x = np.nan_to_num(x, nan=0.0)
    u, s, vt = np.linalg.svd(x.T, full_matrices=False)
    return u[:, :npc] * s[:npc], (s[:npc] ** 2) / (s ** 2).sum(), len(idx)


def kmeans1d(x, k=2, it=100):
    c = np.percentile(x, np.linspace(10, 90, k))
    for _ in range(it):
        lab = np.argmin(np.abs(x[:, None] - c[None, :]), 1)
        c2 = np.array([x[lab == j].mean() for j in range(k)])
        if np.allclose(c, c2):
            break
        c = c2
    return lab, c


def freq(G, cols):
    g = G[:, cols].astype(np.int16)
    miss = g == 9
    x = np.where(miss, 0, g).sum(1)
    n = 2 * (~miss).sum(1)
    return np.divide(x, n, out=np.full(len(g), np.nan), where=n > 0), (~miss).sum(1)


def diagnostic(G, anc_cols, der_cols):
    pa, na = freq(G, anc_cols)
    pd_, nd = freq(G, der_cols)
    sel = (na >= 5) & (nd >= 5) & (np.abs(pd_ - pa) >= 0.8)
    return sel, pa, pd_


def score(G, sel, pa, pd_, cols):
    g = G[sel][:, cols].astype(float)
    g[g == 9] = np.nan
    flip = pd_[sel] < pa[sel]
    g[flip] = 2 - g[flip]
    n = np.isfinite(g).sum(0)
    return np.nanmean(g, 0) / 2, n


def klass(s):
    return np.where(s < 0.2, 'ref/ref', np.where((s >= 0.3) & (s <= 0.7), 'ref/alt', np.where(s > 0.8, 'alt/alt', 'unclear')))


def wilson(x, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def hap_em(ga, gb, forbid=None, it=2000):
    """Two-locus haplotype frequencies from genotypes (alt-allele counts 0/1/2). Haplotypes ordered (a, b) in
    {00, 01, 10, 11}; forbid = index of a haplotype fixed at 0. Returns frequencies and log-likelihood."""
    H = [(0, 0), (0, 1), (1, 0), (1, 1)]
    pairs = {}
    for i in range(4):
        for j in range(i, 4):
            key = (H[i][0] + H[j][0], H[i][1] + H[j][1])
            pairs.setdefault(key, []).append((i, j))
    h = np.full(4, 0.25)
    if forbid is not None:
        h[forbid] = 0
        h /= h.sum()
    obs = list(zip(ga, gb))
    for _ in range(it):
        cnt = np.zeros(4)
        ll = 0.0
        for o in obs:
            ps = [(h[i] * h[j] * (1 if i == j else 2), i, j) for i, j in pairs[o]]
            tot = sum(p for p, _, _ in ps)
            ll += np.log(tot)
            for p, i, j in ps:
                cnt[i] += p / tot; cnt[j] += p / tot
        h2 = cnt / cnt.sum()
        if np.allclose(h, h2, atol=1e-10):
            break
        h = h2
    ll = 0.0
    for o in obs:
        ll += np.log(sum(h[i] * h[j] * (1 if i == j else 2) for i, j in pairs[o]))
    return h, ll


# ---------------- inputs ----------------
samples = [s.strip() for s in open(os.path.join(SNP, 'samples.txt'))]
q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run').loc[samples]
S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run').loc[samples]
F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
gA = F[F.inversion == A_LAB].set_index('run').loc[samples].final_call.values
c16 = pd.read_csv(os.path.join(RES, 'DsuzINV_inv83_RU1_counts.tsv'), sep='\t').set_index('run').loc[samples]
J, C = c16.J.values, c16.Cn.values
wild = ~S.lab.values
main = S.in_main.values
pos_all, G_all = load('inv_3R83')
ins = (pos_all >= B0) & (pos_all <= B1)
pos, G = pos_all[ins], G_all[ins]
rng = np.random.default_rng(SEED)
log(f'DsuzINV script 35, {pd.Timestamp.now():%Y-%m-%d %H:%M}; numpy {np.__version__}; seed {SEED}; 216 flies '
    f'({wild.sum()} wild); In(3R)B RU_1.0 3R {B0:,}-{B1:,}: {ins.sum():,} SNPs')

# ---- step 0: J/C by In(3R)A genotype (wild flies) ----
log('\n== Step 0. Ancestral-junction pairs J per control pairs C by In(3R)A genotype (wild flies; In(3R)A: ref = '
    'IsoJpt1.0 = derived)')
for g in ['ref/ref', 'ref/alt', 'alt/alt', 'uncertain']:
    m = wild & (gA == g)
    if m.sum():
        log(f'  In(3R)A {g:<9}: {m.sum():>3} flies, J {J[m].sum():>4}, C {C[m].sum():>5}, J/C {J[m].sum() / max(C[m].sum(), 1):.3f}; '
            f'flies with J = 0: {(J[m] == 0).sum()}')

# ---- step 1: training sets ----
colsA_der = np.where(wild & (gA == 'ref/ref'))[0]
pcs, ve, nsnp = pca(G, colsA_der, rng)
lab, cen = kmeans1d(pcs[:, 0], 2)
mean_alt = [np.nanmean(np.where(G[:, colsA_der[lab == k]] == 9, np.nan, G[:, colsA_der[lab == k]])) for k in range(2)]
der_k = int(np.argmin(mean_alt))
der_cols = colsA_der[lab == der_k]
other_cols = colsA_der[lab != der_k]
anc_cols = np.where(wild & (gA == 'alt/alt'))[0]
log(f'\n== Step 1. PCA of {len(colsA_der)} wild flies homozygous for derived In(3R)A ({nsnp:,} SNPs; variance explained '
    f'{", ".join(f"{v:.3f}" for v in ve)}). 2-means on PC1: centres {cen[0]:.1f}, {cen[1]:.1f}; mean ALT dosage relative to '
    f'RU_1.0 {mean_alt[0]:.4f} / {mean_alt[1]:.4f}')
log(f'  derived/derived training cluster: {len(der_cols)} flies, J/C {J[der_cols].sum() / C[der_cols].sum():.3f} '
    f'(J {J[der_cols].sum()}, C {C[der_cols].sum()}); other cluster: {len(other_cols)} flies, J/C '
    f'{J[other_cols].sum() / C[other_cols].sum():.3f} (J {J[other_cols].sum()}, C {C[other_cols].sum()})')
lam = J[anc_cols].sum() / C[anc_cols].sum()
exp0 = np.exp(-lam * C[anc_cols]).sum()
log(f'  ancestral/ancestral training (ancestral In(3R)A homozygotes): {len(anc_cols)} flies, J/C {lam:.3f}; flies with '
    f'J = 0: observed {(J[anc_cols] == 0).sum()}, expected {exp0:.1f} if all carry two ancestral In(3R)B (Poisson)')

# ---- step 2: diagnostic SNPs and scores ----
sel, pa, pd_ = diagnostic(G, anc_cols, der_cols)
log(f'\n== Step 2. Diagnostic SNPs (|p_der - p_anc| >= 0.8): {sel.sum():,} of {len(pos):,}')
sc = np.full(216, np.nan)
nused = np.zeros(216, int)
cv = np.zeros(216, bool)
halves = {}
for name, cols in [('anc', anc_cols), ('der', der_cols)]:
    perm = rng.permutation(cols)
    halves[name] = (perm[: len(perm) // 2], perm[len(perm) // 2:])
for h in (0, 1):
    tr_a, te_a = halves['anc'][1 - h], halves['anc'][h]
    tr_d, te_d = halves['der'][1 - h], halves['der'][h]
    s2, pa2, pd2 = diagnostic(G, tr_a, tr_d)
    te = np.concatenate([te_a, te_d])
    s_, n_ = score(G, s2, pa2, pd2, te)
    sc[te], nused[te], cv[te] = s_, n_, True
    log(f'  fold {h + 1}: {s2.sum():,} diagnostic SNPs from {len(tr_a)} + {len(tr_d)} training flies')
rest = np.where(~cv)[0]
s_, n_ = score(G, sel, pa, pd_, rest)
sc[rest], nused[rest] = s_, n_
cls = klass(sc)
train = np.full(216, '', dtype=object)
train[anc_cols], train[der_cols] = 'anc/anc', 'der/der'
for name, m in [('training anc/anc (cross-validated)', train == 'anc/anc'), ('training der/der (cross-validated)', train == 'der/der')]:
    vc = pd.Series(cls[m]).value_counts().to_dict()
    log(f'  {name}: {vc}')

# ---- step 3: checks ----
log('\n== Step 3a. J/C by SNP class (In(3R)B: ref = ancestral, alt = derived)')
for setname, m0 in [('non-training flies', train == ''), ('training flies (cross-validated)', train != '')]:
    for c_ in ['ref/ref', 'ref/alt', 'alt/alt', 'unclear']:
        m = m0 & (cls == c_)
        if m.sum():
            log(f'  {setname:<33} {c_:<8}: {m.sum():>3} flies, J/C {J[m].sum() / max(C[m].sum(), 1):.3f} '
                f'(J {J[m].sum()}, C {C[m].sum()}); flies with J = 0: {(J[m] == 0).sum()}')
log('\n== Step 3b. Window profile: |Spearman r| of the score with PC1 of 500-kb windows (all 216 flies)')
ok = np.isfinite(sc)
prof = []
for ws in range(3_500_000, 11_700_000, 500_000):
    m = (pos_all >= ws) & (pos_all < ws + 500_000)
    if m.sum() < 200:
        continue
    pcw, _, n = pca(G_all[m], np.arange(216), rng, maxsnp=20_000, npc=1)
    if pcw is None:
        continue
    r = abs(stats.spearmanr(pcw[ok, 0], sc[ok])[0])
    loc = 'inside' if (ws >= B0 and ws + 500_000 <= B1) else ('edge' if (ws < B1 and ws + 500_000 > B0) else 'outside')
    prof.append((ws, loc, r))
    log(f'  {ws / 1e6:5.1f}-{(ws + 500_000) / 1e6:5.1f} Mb {loc:<7}: |r| {r:.3f} ({n:,} SNPs)')
pr = pd.DataFrame(prof, columns=['start', 'loc', 'r'])
log(f'  median |r|: inside {pr[pr["loc"] == "inside"].r.median():.3f}, outside {pr[pr["loc"] == "outside"].r.median():.3f}')

# ---- step 4: two-locus structure ----
log('\n== Step 4. In(3R)A x In(3R)B, wild flies of the main unrelated set (alt counts: In(3R)A alt = ancestral, '
    'In(3R)B alt = derived)')
mm = main & np.isin(gA, ['ref/ref', 'ref/alt', 'alt/alt']) & np.isin(cls, ['ref/ref', 'ref/alt', 'alt/alt'])
ct = pd.crosstab(pd.Series(gA[mm], name='In(3R)A'), pd.Series(cls[mm], name='In(3R)B'))
for line in ct.to_string().split('\n'):
    log('  ' + line)
dose = {'ref/ref': 0, 'ref/alt': 1, 'alt/alt': 2}
a_anc = np.array([dose[x] for x in gA[mm]])        # copies of ancestral In(3R)A
b_der = np.array([dose[x] for x in cls[mm]])       # copies of derived In(3R)B
h, ll1 = hap_em(a_anc, b_der)
names = ['A derived + B ancestral', 'A derived + B derived', 'A ancestral + B ancestral', 'A ancestral + B derived']
log(f'  {mm.sum()} flies ({2 * mm.sum()} chromosomes). Haplotype frequencies (EM):')
for nm_, v in zip(names, h):
    log(f'    {nm_:<26} {v:.4f} (about {v * 2 * mm.sum():.1f} chromosomes)')
pA, pB = h[2] + h[3], h[1] + h[3]
D = h[3] - pA * pB
Dmax = min(pA * (1 - pB), (1 - pA) * pB) if D > 0 else min(pA * pB, (1 - pA) * (1 - pB))
r2 = D ** 2 / (pA * (1 - pA) * pB * (1 - pB))
log(f"  f(ancestral A) {pA:.3f}, f(derived B) {pB:.3f}; D {D:+.4f}, D' {D / Dmax:+.3f}, r2 {r2:.3f}")
log(f'  share of derived-B chromosomes that carry derived A: {h[1] / (h[1] + h[3]):.3f}; share of derived-A chromosomes '
    f'that carry derived B: {h[1] / (h[0] + h[1]):.3f}')
FA = F[F.inversion == A_LAB].set_index('run').loc[samples]
idx = np.where(mm)[0]
need = idx[((a_anc == 2) & (b_der >= 1)) | ((a_anc >= 1) & (b_der == 2))]
log(f'  flies whose two-locus genotype requires an (A ancestral, B derived) chromosome: {len(need)}')
for i in need:
    a_ = FA.iloc[i]
    lamA = J[anc_cols].sum() / C[anc_cols].sum()
    log(f'    {samples[i]} {q.population.values[i]}: In(3R)A {gA[i]} (source {a_.final_source}; junction LR '
        f'{a_.junction_lr:.3g}; SNP score {a_.snp_score:.3f}; coverage {a_.coverage:.1f}x); In(3R)B {cls[i]} (score '
        f'{sc[i]:.3f} from {nused[i]:,} SNPs{", cross-validated" if cv[i] else ""}); J {J[i]}, C {C[i]} (expected J '
        f'{lamA * C[i]:.1f} for two ancestral In(3R)B, {lamA * C[i] / 2:.1f} for one)')

# ---- step 5: frequencies ----
log('\n== Step 5. Frequency of derived In(3R)B, main unrelated set, counts of calls (unclear dropped), Wilson 95% interval')
region = np.array(['USA' if p_.startswith('USA') else {'Ireland': 'Europe', 'Italy': 'Europe', 'SouthKorea': 'South Korea',
                   'Brazil': 'Brazil'}.get(p_, p_) for p_ in q.population.values])
fr = []
for grp, m0 in [('all wild', main)] + [(g, main & (region == g)) for g in ['USA', 'Europe', 'South Korea', 'Brazil']] + \
        [('Japan (Ehime lab strain, all)', q.population.values == 'Japan'), ('USA_Hawaii (lab, all)', q.population.values == 'USA_Hawaii')]:
    m = m0 & np.isin(cls, ['ref/ref', 'ref/alt', 'alt/alt'])
    x = sum(dose[c_] for c_ in cls[m]); n = 2 * m.sum()
    p_, lo, hi = wilson(x, n)
    fr.append(dict(group=grp, flies=int(m.sum()), unclear=int((m0 & (cls == 'unclear')).sum()), f_derived=p_, lo=lo, hi=hi))
    log(f'  {grp:<30}: {p_:.3f} [{lo:.3f}-{hi:.3f}] ({m.sum()} flies, {n} chromosomes; unclear {(m0 & (cls == "unclear")).sum()})')

out = pd.DataFrame({'run': samples, 'population': q.population.values, 'lab': S.lab.values, 'in_main': main,
                    'inv3RA_call': gA, 'score': sc, 'n_snps': nused, 'cross_validated': cv, 'training': train,
                    'inv3RB_call': cls, 'J': J, 'C': C})
out.to_csv(OUT + 'inv3RB_genotypes.tsv', sep='\t', index=False, float_format='%.4f')
pd.DataFrame({'ru_pos': pos[sel], 'p_anc': pa[sel], 'p_der': pd_[sel]}).to_csv(OUT + 'inv3RB_diagnostic_snps.tsv.gz', sep='\t',
                                                                               index=False, float_format='%.4f')
pd.DataFrame(fr).to_csv(OUT + 'inv3RB_frequencies.tsv', sep='\t', index=False, float_format='%.4f')
with open(OUT + 'inv3RB.log', 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
