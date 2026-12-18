#!/usr/bin/env python3
"""DsuzINV script 20: independent SNP-based check of the junction-based inversion genotypes of the 216
Lewald et al. flies (script 14), arrangement-diagnostic SNPs, the chromosome 3 83.5-Mb region, and relatedness.

Input: SNP dosages from script 19 (genotypes/snp/*.dos.gz; LabRef SNP calls, bcftools 1.19, RU_1.0 coordinates with ptg
names); junction-based calls (results/DsuzINV_lewald_genotypes.tsv, script 14, read pairs); per-fly pair counts
at 83.5 Mb (results/DsuzINV_inv83_RU1_counts.tsv, script 16); per-fly QC (script 10).

Junction dosage (alt = arrangement not carried by IsoJpt1.0 = ancestral): ref/ref 0, ref/alt 1, alt/alt 2; uncertain =
missing. X: females only (male X SNP calls are hemizygous and would add sex structure to the PCs).

1. PCA of SNPs inside each inversion (Patterson scaling; SNPs with <= 10% missing and MAF >= 0.05 in the analysed flies;
   at most 50,000 SNPs drawn at random, seed 20261111). Spearman r of PC1-PC3 with the junction dosage (confident calls)
   and with the per-fly junction variant fraction k/n (flies with n >= 4; the same kind of noisy per-fly measure as at
   83.5 Mb). Within USA_NorthCarolina (63 flies, one site) as well, to separate the inversion from geographic structure.
   Window profile: 500-kb windows over the inversion +- 2 Mb, |r| of PC1 with the junction dosage. If the junction calls
   are right, |r| is high inside the inversion and falls outside the breakpoints.
2. Diagnostic SNPs: flies with confident homozygous calls (0 or 2) split at random into two halves within each class
   (seed 20261111). SNPs with |p(alt flies) - p(ref flies)| >= 0.8 (>= 3 flies with data per class) in one half score the
   other half and all heterozygous flies: score = mean oriented dosage / 2 (0 = ref/ref, 0.5 = ref/alt, 1 = alt/alt).
   Then diagnostic SNPs from all homozygous flies score every fly; SNP class: < 0.2 ref/ref, 0.3-0.7 ref/alt, > 0.8 alt/alt,
   otherwise unclear. Concordance with junction calls (optimistic for the training flies), and classes of uncertain flies.
3. 83.5 Mb (RU_1.0 3R 5.46-9.70 Mb): no junction calls. PCA inside; Spearman r of PC1-PC3 with J/(J + S) of script 16
   (flies with J + S >= 4; J = IsoJpt1.0-adjacency pairs, S = pairs into the RU-only segment); window profile.
4. Controls 2L and 3L (2-22 Mb, every 5th SNP): PCs and their r with each inversion dosage (population structure check).
5. Relatedness: KING-robust kinship phi = (N_AaAa - 2 N_AAaa) / (N_Aa,i + N_Aa,j) over SNPs called in both flies (2L + 3L).
   phi >= 0.354 duplicate or identical twin, 0.177-0.354 first degree, 0.0884-0.177 second degree. Heterozygotes are
   under-called at low coverage, which biases phi; pairs are reported with the lower coverage of the two flies.

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/20_snp_inversion_check.py
Outputs: results/DsuzINV_snp_check.log, _snp_windows.tsv, _snp_pcs.tsv, _snp_scores.tsv, _king_pairs.tsv
"""
import gzip
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')                                  # inputs
OUT = os.environ.get('OUTDIR', RES)                               # outputs (OUTDIR only for tests)
SNP = os.environ.get('SNPDIR', os.path.join(P, 'genotypes', 'snp'))
SEED = 20261111
MAXSNP = 50_000
LOG = []
REG = {  # name: (junction-call label or None, inversion start, end) in RU_1.0 coordinates
    'inv_2R': ('2R 7.41-17.59', 6_669_704, 16_933_057),
    # In(3R)A RU_1.0 interval: between the junction primer sites (script 59)
    'inv_3R70': ('3 70.69-77.06', 16_302_150, 23_046_243),
    'inv_X': ('X 17.94-21.88', 17_971_194, 21_907_563),
    'inv_3R83': (None, 5_460_974, 9_701_264),
}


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


def pca(G, cols, rng, maxsnp=MAXSNP, npc=3):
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
    pcs = u[:, :npc] * s[:npc]
    return pcs, (s[:npc] ** 2) / (s ** 2).sum(), len(idx)


def r_s(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return np.nan, np.nan, int(m.sum())
    r, pv = spearmanr(a[m], b[m])
    return r, pv, int(m.sum())


# ---- inputs ----
samples = [s.strip() for s in open(os.path.join(SNP, 'samples.txt'))]
q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run')
assert set(samples) == set(q.index) and len(samples) == 216
q = q.loc[samples]
cov = (q.reads_iso * 150 / 282.3e6).values
sex = np.where(q.xa_iso < 0.70, 'male', np.where(q.xa_iso >= 0.90, 'female', 'unclear'))
popl = q.population.values
G14 = pd.read_csv(os.path.join(RES, 'DsuzINV_lewald_genotypes.tsv'), sep='\t')
DOS = {'ref/ref': 0, 'ref/alt': 1, 'alt/alt': 2, 'ref': 0, 'alt': 2}
c16 = pd.read_csv(os.path.join(RES, 'DsuzINV_inv83_RU1_counts.tsv'), sep='\t').set_index('run').loc[samples]
frac83 = np.where((c16.J + c16.S) >= 4, c16.J / (c16.J + c16.S).clip(lower=1), np.nan)
rng = np.random.default_rng(SEED)
log(f'DsuzINV script 20, {pd.Timestamp.now():%Y-%m-%d %H:%M}; 216 flies; seed {SEED}; numpy {np.__version__}')

dosage, kfrac = {}, {}
for lab in {v[0] for v in REG.values() if v[0]}:
    g = G14[G14.inversion == lab].set_index('run').loc[samples]
    d = g.call.map(DOS).astype(float).values
    kf = np.where(g.n >= 4, g.k / g.n.clip(lower=1), np.nan)
    if lab.startswith('X'):
        d = np.where(sex == 'female', d, np.nan)
        kf = np.where(sex == 'female', kf, np.nan)
    dosage[lab], kfrac[lab] = d, kf

win_rows, pc_rows, score_rows = [], [], []
nc = popl == 'USA_NorthCarolina'
for name, (lab, a, b) in REG.items():
    pos, G = load(name)
    inside = (pos >= a) & (pos <= b)
    cols = np.where(sex == 'female')[0] if name == 'inv_X' else np.arange(216)
    log(f'\n== {name} (RU_1.0 {a:,}-{b:,}, {(b - a) / 1e6:.2f} Mb): {len(pos):,} SNPs extracted, {inside.sum():,} inside; '
        f'{len(cols)} flies analysed')
    pcs, ve, ns = pca(G[inside], cols, rng)
    if pcs is None:
        log('  too few SNPs for PCA'); continue
    log(f'  PCA inside: {ns:,} SNPs; variance explained PC1-3: ' + ', '.join(f'{v:.3f}' for v in ve))
    full = np.full((216, 3), np.nan); full[cols] = pcs
    for i in range(216):
        pc_rows.append(dict(region=name, run=samples[i], PC1=full[i, 0], PC2=full[i, 1], PC3=full[i, 2]))
    targets = ({'junction dosage': dosage[lab], 'junction fraction k/n': kfrac[lab]} if lab else
               {'J/(J+S) at 83.5 Mb': frac83})
    if name != 'inv_3R83':   # the 83.5-Mb measure at the known inversions is k/n above; also report 83.5 J/(J+S) on them
        targets['J/(J+S) at 83.5 Mb (control)'] = frac83
    for tn, t in targets.items():
        res = [r_s(full[:, k], t) for k in range(3)]
        log(f'  Spearman r with {tn}: ' + '; '.join(f'PC{k + 1} {r:.3f} (P {p:.2g}, n {n})' for k, (r, p, n) in enumerate(res)))
        if tn == 'junction dosage' or (lab is None and tn.startswith('J/')):
            # within one site
            pcs_nc, _, _ = pca(G[inside], np.intersect1d(cols, np.where(nc)[0]), rng)
            if pcs_nc is not None:
                ff = np.full((216, 3), np.nan); ff[np.intersect1d(cols, np.where(nc)[0])] = pcs_nc
                res = [r_s(ff[:, k], t) for k in range(3)]
                log(f'    within USA_NorthCarolina: ' + '; '.join(f'PC{k + 1} {r:.3f} (P {p:.2g}, n {n})'
                                                             for k, (r, p, n) in enumerate(res)))
    # window profile
    t = dosage[lab] if lab else frac83
    for w0 in range(int(pos.min() // 500_000 * 500_000), int(pos.max()) + 1, 500_000):
        m = (pos >= w0) & (pos < w0 + 500_000)
        if m.sum() < 200:
            continue
        pw, vw, nw = pca(G[m], cols, rng, maxsnp=20_000, npc=1)
        if pw is None:
            continue
        f1 = np.full(216, np.nan); f1[cols] = pw[:, 0]
        r, pv, n = r_s(f1, t)
        win_rows.append(dict(region=name, start=w0, end=w0 + 500_000, mid_Mb=(w0 + 250_000) / 1e6,
                             location='inside' if (w0 + 250_000 >= a and w0 + 250_000 <= b) else 'flank',
                             n_snps=nw, var_pc1=vw[0], abs_r_pc1=abs(r), n_flies=n))
    W = pd.DataFrame([w for w in win_rows if w['region'] == name])
    if len(W):
        for loc, g in W.groupby('location'):
            log(f'  500-kb windows {loc}: {len(g)}; |r| of PC1 with {"junction dosage" if lab else "J/(J+S)"}: '
                f'median {g.abs_r_pc1.median():.3f}, range {g.abs_r_pc1.min():.3f}-{g.abs_r_pc1.max():.3f}')
    if not lab:
        continue
    # ---- diagnostic SNPs with two-fold cross-validation ----
    d = dosage[lab]
    gi = G[inside].astype(np.float32); gi[gi == 9] = np.nan
    hom0 = np.where(d == 0)[0]; hom2 = np.where(d == 2)[0]; het = np.where(d == 1)[0]
    log(f'  diagnostic SNPs: homozygous flies ref/ref {len(hom0)}, alt/alt {len(hom2)}; heterozygous {len(het)}')
    if min(len(hom0), len(hom2)) < 6:
        log('  too few homozygous flies of one class for cross-validation'); continue

    def diag(tr0, tr2):
        n0 = np.isfinite(gi[:, tr0]).sum(1); n2 = np.isfinite(gi[:, tr2]).sum(1)
        p0 = np.nansum(gi[:, tr0], 1) / (2 * np.maximum(n0, 1)); p2 = np.nansum(gi[:, tr2], 1) / (2 * np.maximum(n2, 1))
        dl = p2 - p0
        sel = (np.abs(dl) >= 0.8) & (n0 >= 3) & (n2 >= 3)
        return sel, np.sign(dl)

    def score(sel, sgn, flies):
        x = gi[np.ix_(sel, flies)]
        o = np.where(sgn[sel, None] > 0, x, 2 - x)
        return np.nanmean(o, 0) / 2, np.isfinite(x).sum(0)

    p0s, p2s = rng.permutation(hom0), rng.permutation(hom2)
    halves = [(p0s[:len(p0s) // 2], p2s[:len(p2s) // 2]), (p0s[len(p0s) // 2:], p2s[len(p2s) // 2:])]
    for f in range(2):
        tr0, tr2 = halves[f]; te0, te2 = halves[1 - f]
        sel, sgn = diag(tr0, tr2)
        if sel.sum() == 0:
            log(f'  fold {f + 1}: 0 diagnostic SNPs'); continue
        s0, _ = score(sel, sgn, te0); s2, _ = score(sel, sgn, te2); sh, _ = score(sel, sgn, het)
        acc = (np.sum(s0 < 0.5) + np.sum(s2 > 0.5)) / (len(s0) + len(s2))
        log(f'  fold {f + 1}: {sel.sum():,} diagnostic SNPs from {len(tr0)}+{len(tr2)} flies; held-out homozygotes '
            f'correct {acc:.3f} ({len(s0) + len(s2)} flies; score medians ref/ref {np.nanmedian(s0):.3f}, alt/alt '
            f'{np.nanmedian(s2):.3f}); heterozygotes score median {np.nanmedian(sh):.3f}, in 0.3-0.7: '
            f'{np.mean((sh >= 0.3) & (sh <= 0.7)):.3f} ({len(sh)} flies)')
    sel, sgn = diag(hom0, hom2)
    ps = pos[inside][sel]
    edge = np.minimum(ps - a, b - ps)
    log(f'  all homozygous flies: {sel.sum():,} diagnostic SNPs of {inside.sum():,} inside; within 0.5 Mb of a '
        f'breakpoint {np.mean(edge <= 500_000):.3f} (expected if uniform {min(1.0, 2 * 500_000 / (b - a)):.3f})')
    allf = cols
    sc, nused = score(sel, sgn, allf)
    cls = np.where(sc < 0.2, 'ref/ref', np.where((sc >= 0.3) & (sc <= 0.7), 'ref/alt', np.where(sc > 0.8, 'alt/alt',
                   'unclear')))
    cls = np.where(nused == 0, 'no data', cls)
    jc = G14[G14.inversion == lab].set_index('run').loc[[samples[i] for i in allf], 'call'].values
    for i, fi in enumerate(allf):
        score_rows.append(dict(inversion=lab, run=samples[fi], population=popl[fi], sex=sex[fi], junction_call=jc[i],
                               snp_score=sc[i], snp_class=cls[i], n_diag_snps_with_data=int(nused[i]),
                               training_fly=bool(d[fi] in (0, 2))))
    tab = pd.crosstab(pd.Series(jc, name='junction call'), pd.Series(cls, name='SNP class'))
    log('  junction call (rows) vs SNP class (columns), all analysed flies (training flies included):')
    for line in tab.to_string().split('\n'):
        log('    ' + line)

# ---- controls ----
log('\n== Controls: PCs of 2L and 3L (2-22 Mb, every 5th SNP) vs inversion dosages (population structure)')
ctl = {}
for name in ['ctl_2L', 'ctl_3L']:
    pos, G = load(name)
    ctl[name] = G
    pcs, ve, ns = pca(G, np.arange(216), rng)
    log(f'  {name}: {ns:,} SNPs in PCA; variance explained PC1-3: ' + ', '.join(f'{v:.3f}' for v in ve))
    for i in range(216):
        pc_rows.append(dict(region=name, run=samples[i], PC1=pcs[i, 0], PC2=pcs[i, 1], PC3=pcs[i, 2]))
    for lab, d in dosage.items():
        res = [r_s(pcs[:, k], d) for k in range(3)]
        log(f'    vs {lab} dosage: ' + '; '.join(f'PC{k + 1} {r:.3f} (P {p:.2g})' for k, (r, p, n) in enumerate(res)))

# ---- relatedness (KING-robust) ----
log('\n== Relatedness: KING-robust kinship from 2L + 3L SNPs (every 5th SNP, MAF >= 0.05)')
G = np.vstack([ctl['ctl_2L'], ctl['ctl_3L']])
M = (G != 9).astype(np.float32); H = (G == 1).astype(np.float32)
A0 = (G == 0).astype(np.float32); A2 = (G == 2).astype(np.float32)
NAaAa = H.T @ H
NAAaa = A0.T @ A2 + A2.T @ A0
Hm = H.T @ M                      # Hm[i, j] = hets of i at SNPs called in j
phi = (NAaAa - 2 * NAAaa) / np.maximum(Hm + Hm.T, 1)
nboth = M.T @ M
het_rate = H.sum(0) / M.sum(0)
log(f'  SNPs: {G.shape[0]:,}; per-fly heterozygosity: median {np.median(het_rate):.4f}, range {het_rate.min():.4f}-'
    f'{het_rate.max():.4f}; Spearman r(heterozygosity, coverage) {spearmanr(het_rate, cov)[0]:.3f}')
iu = np.triu_indices(216, 1)
K = pd.DataFrame(dict(run1=np.array(samples)[iu[0]], run2=np.array(samples)[iu[1]], pop1=popl[iu[0]], pop2=popl[iu[1]],
                      phi=phi[iu], snps_both=nboth[iu].astype(int), min_cov=np.minimum(cov[iu[0]], cov[iu[1]])))
K['same_pop'] = K.pop1 == K.pop2
K['degree'] = pd.cut(K.phi, [-np.inf, 0.0884, 0.177, 0.354, np.inf],
                     labels=['unrelated', 'second', 'first', 'duplicate/MZ'], right=False)
for sp, g in K.groupby('same_pop'):
    log(f'  {"within" if sp else "between"} populations: {len(g):,} pairs; phi median {g.phi.median():.4f}; '
        + ', '.join(f'{k} {v}' for k, v in g.degree.value_counts().reindex(['second', 'first', 'duplicate/MZ']).items()))
# empirical null: flies from different populations are not expected to be close relatives, so the upper tail of
# between-population phi measures noise and coverage bias of phi with these genotype calls
nullq = K.loc[~K.same_pop, 'phi'].quantile([0.99, 0.999]).values
within = K[K.same_pop]
log(f'  calibration: between-population phi 99th percentile {nullq[0]:.3f}, 99.9th {nullq[1]:.3f}. Within-population '
    f'pairs above the 99.9th percentile: {(within.phi > nullq[1]).sum()} of {len(within)} (expected by chance '
    f'{0.001 * len(within):.1f}); above the 99th: {(within.phi > nullq[0]).sum()} (expected {0.01 * len(within):.1f})')
for r in within[within.phi > nullq[1]].sort_values('phi', ascending=False).itertuples():
    log(f'    within {r.pop1}: {r.run1} - {r.run2} phi {r.phi:.3f}; lower coverage {r.min_cov:.1f}x')
top = K[K.phi >= 0.0884].sort_values('phi', ascending=False)
log(f'  pairs with phi >= 0.0884 (second degree or closer): {len(top)}')
for r in top.head(40).itertuples():
    log(f'    {r.run1} - {r.run2} ({r.pop1}{"" if r.pop1 == r.pop2 else " / " + r.pop2}): phi {r.phi:.3f} ({r.degree}); '
        f'lower coverage {r.min_cov:.1f}x; SNPs {r.snps_both:,}')
K[(K.phi >= 0.0884) | K.same_pop].to_csv(os.path.join(OUT, 'DsuzINV_king_pairs.tsv'), sep='\t', index=False,
                                         float_format='%.4g')

pd.DataFrame(win_rows).to_csv(os.path.join(OUT, 'DsuzINV_snp_windows.tsv'), sep='\t', index=False,
                              float_format='%.4g')
pd.DataFrame(pc_rows).to_csv(os.path.join(OUT, 'DsuzINV_snp_pcs.tsv'), sep='\t', index=False, float_format='%.5g')
pd.DataFrame(score_rows).to_csv(os.path.join(OUT, 'DsuzINV_snp_scores.tsv'), sep='\t', index=False,
                                float_format='%.4g')
with open(os.path.join(OUT, 'DsuzINV_snp_check.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
