#!/usr/bin/env python3
"""DsuzINV script 101d: are the inversions associated with invasion success, latitude or season?

Data: allele counts at the target regions in the 13 invaded-range pools of Olazcuaga et al. 2020 not used before, the
six invaded-range pools of Feng et al. 2024 and four pools from one orchard in Virginia, USA (Carter Mountain;
PRJNA728471; July and September, 2017 and 2018), from script 101b (8 million read pairs per pool, about 7x), and the
full-depth counts of the nine pools of scripts 28, 36 and 42.

Specification (written before any invaded-range frequency from script 101b was computed).
0. Arrangement frequency per pool: f_A = sum(x - n p_D) / sum(n (p_A - p_D)) over diagnostic SNPs, x = reads with the
   allele of the ancestral arrangement among n reads, p_A and p_D = allele frequencies in US flies homozygous for each
   arrangement; signs aligned. This ratio estimator is unbiased at low depth; the median over SNPs of scripts 28/36 is
   not. 95% interval: 1,000 bootstrap samples of 250-kb blocks. Validation: (a) ratio against median estimator in the nine
   full-depth pools; (b) 8 million pairs against full depth in ES-Bar, CN-Bei and JP-Sap. Reported before the tests.
1. Invasion. If an arrangement helped the species to invade, its frequency in invaded regions should differ, in the same
   direction in independent invasions, from the value expected from the mixture of Asian sources that founded them.
   Expected value: e = p_C + alpha (p_J - p_C); p_J = mean of the four Japanese pools, p_C = mean of CN-Bei, CN-Lia and
   CN-Shi (CN-Nin contains reads of another species). alpha = Japan-like ancestry of the invaded-range group from
   collinear SNPs (f4 ratio): sum (p_K - p_C1)(p_J2 - p_C2) / sum (p_J1 - p_C1)(p_J2 - p_C2), with J1 = JP-Sap and
   JP-Tok, J2 = JP-Sap2 and JP-Kan, C1 = CN-Bei, C2 = CN-Lia, averaged over the exchanges of J1/J2 and C1/C2; independent
   samples in the two factors keep sampling error out of the products. Block jackknife over the 100-kb windows.
   Groups: EU (DE-Dos, DE-Jen, ES-Bar, FR-Cor, FR-Lez, FR-Par, IT-Tre) and AM (US-Wat, US-Sok, US-Sdi, US-Col, US-Wis,
   US-Nca, BR-Pal), the two invasion routes of Fraimout et al. 2017; US-Haw and FR-Run are reported separately.
   Statistic: |r| = |p_group - e|, p_group = mean over pools. Null: |r| at collinear SNPs (autosomes for 2R and 3R, X for
   In(X)A) whose e, folded, is within 0.05 of that of the inversion. P = (k + 1)/(n + 1); BH over 4 inversions x 2
   groups. The test is repeated for alpha +- 1.96 SE (largest P reported). Assumptions: the sampled Japanese and Chinese
   pools represent the sources; drift in the founders affects collinear SNPs and inversions alike. EU and AM share some
   ancestry, so they are not fully independent; pools within a group are not independent.
   RESULT OF TEST 1: UNINFORMATIVE. Japan and China differ so little at collinear sites that the standard
   error of alpha is 1.2-4.1 on the autosomes and above 10 on the X, so every value between the Chinese and the Japanese frequency is compatible with the
   ancestry estimate. The P values at the point estimate of alpha must not be interpreted; P_largest (largest P over a
   grid of alpha within its 95% interval, limited to 0-1; the first run used only the ends of the interval) is valid.
1b. Added after test 1 proved uninformative. Contrast of invaded and native frequencies without an ancestry estimate,
   as in the C2 scan of Olazcuaga et al. 2020: d = p_group - (p_J + p_C) / 2. An arrangement that favors invasion should
   change in the same direction in EU and AM. Null: |d| at collinear SNPs with (p_J + p_C) / 2, folded, within 0.05 of
   that of the inversion; BH over 8 tests. The inversions differ far more between Japan and China than any such SNP, so
   their frequency outside Asia depends more on the sources; this makes false positives more likely, not less.
2. Latitude. Slope of the arrangement frequency on absolute latitude, mainland North America (US-Wat, US-Sok, US-Sdi,
   US-Col, US-Wis, US-Nca, US-CAOx, US-Wis2, VA mean; CA-Sum excluded, see below) and Europe (the seven EU pools; second samples of three sites
   averaged with the first). z = slope / sd, sd^2 = variance of the slope at collinear SNPs minus the part due to read
   sampling, rescaled by p(1-p). BH over 8 tests. Exploratory.
3. Season. Mean July-September change in Virginia over two years, and FR-Lez2 (February 2016) - FR-Lez (July 2014).
   z as in 2. BH over 8 tests. Exploratory; the pool sizes of the Virginia samples are not published, but the collinear SNPs
   contain the same pool-sampling variance.
Collinear SNPs: windows of script 42; biallelic in the nine full-depth pools with minor allele frequency >= 0.05 in the
mean of the Asian pools or of all pools; depth >= 10 in the nine pools; alleles fixed from those pools.
Reads: base quality >= 20, MAPQ >= 20, flags 0xF00 excluded (as before). Seed 20261218.
Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/101d_invaded_range_tests.py counts|stats
Outputs: results/DsuzINV_invaded_{pool_freq,ancestry,invasion_test,native_contrast,latitude,season}.tsv, _invaded_range.log
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pysam
from statsmodels.stats.multitest import multipletests

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
TMP = os.path.join(RES, 'tmp_101')
OUT = os.path.join(RES, 'DsuzINV_invaded_')
FULL = ['CN-Bei', 'CN-Lia', 'CN-Nin', 'CN-Shi', 'JP-Sap', 'JP-Tok', 'ES-Bar', 'JP-Sap2', 'JP-Kan']  # order of script 42
VALID = ['ES-Bar', 'CN-Bei', 'JP-Sap']
NEW = ['US-Haw', 'US-Wat', 'US-Sdi', 'US-Sok', 'US-Col', 'US-Wis', 'US-Nca', 'BR-Pal', 'DE-Dos', 'DE-Jen', 'IT-Tre', 'FR-Par',
       'FR-Lez', 'FR-Cor', 'FR-Run', 'US-CAOx', 'FR-Lez2', 'US-Wis2', 'DE-Jen2', 'IT-Tre2', 'VA-2017Jul',
       'VA-2017Sep', 'VA-2018Jul', 'VA-2018Sep']
# DE-Jen (PRJNA576997): 5.8% of raw and about 0.3% of mapped reads are D. immigrans (Gautier 2023; Feng et al. 2024); replaced by
# DE-Jen2 (same place and month, PRJNA973110) in all groups before latitude and season were computed. CA-Sum
# (Summerland, Canada; PRJNA973110) is not used: only 2.1% of its read pairs match the target regions (other pools 3.6-7.0%), and the
# paper does not include it; excluded before any arrangement frequency was computed.
JP, CN = ['JP-Sap', 'JP-Tok', 'JP-Sap2', 'JP-Kan'], ['CN-Bei', 'CN-Lia', 'CN-Shi']
EU = ['DE-Dos', 'DE-Jen2', 'ES-Bar', 'FR-Cor', 'FR-Lez', 'FR-Par', 'IT-Tre']
AM = ['US-Wat', 'US-Sok', 'US-Sdi', 'US-Col', 'US-Wis', 'US-Nca', 'BR-Pal']
LAT = {'US-Wat': 36.90, 'US-Sok': 45.22, 'US-Sdi': 32.72, 'US-Col': 40.57, 'US-Wis': 42.97, 'US-Nca': 35.70, 'US-CAOx': 34.15,
       'US-Wis2': 42.91, 'VA': 38.0, 'DE-Dos': 49.45, 'DE-Jen2': 50.93, 'ES-Bar': 41.36, 'FR-Cor': 42.35,
       'FR-Lez': 43.70, 'FR-Par': 48.84, 'IT-Tre': 46.04}
INVS = ['In(2R)A', 'In(3R)A', 'In(3R)B', 'In(X)A']
OLD = {'2R 7.41-17.59': ('In(2R)A', 'NC_092081.1'), '3 70.69-77.06': ('In(3R)A', 'NC_092082.1'), 'X 17.94-21.88': ('In(X)A', 'NC_092084.1')}
BASES = 'ACGT'
rng = np.random.default_rng(20261218)
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(str(s))


def cb(r):
    return (not r.is_unmapped) and r.mapping_quality >= 20 and not (r.flag & 0xF00)


def diagnostic():
    """Diagnostic SNPs: allele of the ancestral arrangement, p in ancestral (pA) and derived (pD) homozygotes."""
    a = pd.read_csv(os.path.join(RES, 'DsuzINV_diagnostic_snps.tsv.gz'), sep='\t')      # alt = ancestral
    a = pd.DataFrame(dict(inv=[OLD[i][0] for i in a.inversion], chrom=[OLD[i][1] for i in a.inversion], pos=a.iso_pos,
                          ref=a.ref_base, alt=a.alt_base, pA=a.p_alt_arr, pD=a.p_ref_arr))
    b = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_pool_diagnostic_snps.tsv.gz'), sep='\t')
    b = pd.DataFrame(dict(inv='In(3R)B', chrom='NC_092082.1', pos=b.iso_pos, ref=b.ref_base, alt=b.alt_base, pA=b.p_anc, pD=b.p_der))
    d = pd.concat([a, b], ignore_index=True)
    assert ((d.pA - d.pD).abs() >= 0.79).all()
    return d


def windows():
    return sorted((os.path.basename(f)[:-4].rsplit('_', 1) for f in glob.glob(os.path.join(RES, 'tmp_42', '*.npz'))
                   if '.tmp' not in f), key=lambda x: (x[0], int(x[1])))


def counts(name, kind):
    f = os.path.join(TMP, f'{name}.{kind}.npz')
    return f


def stage_counts():
    """New pools: counts at diagnostic SNPs and in the collinear windows. Full-depth pools: diagnostic SNPs only."""
    sys.path.insert(0, os.path.join(P, 'scripts'))
    d = diagnostic()
    import importlib.util
    sp = importlib.util.spec_from_file_location('s42', os.path.join(P, 'scripts', '42_origin_pool_tests.py'))
    s42 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s42)
    assert s42.NAMES == FULL
    todo = [(n, os.path.join(TMP, n + '.bam'), 'low') for n in VALID + NEW] + [(n, s42.POOLS[n], 'full') for n in FULL]
    for n, bam, kind in todo:
        out = counts(n, kind)
        if os.path.exists(out) or not os.path.exists(bam) or (kind == 'low' and not os.path.exists(bam + '.bai')):
            continue
        b = pysam.AlignmentFile(bam)
        D = np.zeros((4, len(d)), np.int64)
        for k, (c, p) in enumerate(zip(d.chrom, d.pos)):
            D[:, k] = [x[0] for x in b.count_coverage(c, p - 1, p, quality_threshold=20, read_callback=cb)]
        arr = dict(diag=D)
        if kind == 'low':
            arr['win'] = np.stack([np.array(b.count_coverage(c, int(w), int(w) + 100_000, quality_threshold=20, read_callback=cb),
                                            dtype=np.int64).astype(np.int32) for c, w in windows()])
        np.savez_compressed(out, **arr)
        print(n, kind, 'mean depth at diagnostic SNPs', D.sum(0).mean().round(1), flush=True)


def bh(p):
    return multipletests(np.asarray(p, float), method='fdr_bh')[1]


def ratio_est(x, n, pA, pD):
    s = np.sign(pA - pD)
    return (s * (x - n * pD)).sum(-1) / (s * n * (pA - pD)).sum(-1)


def stage_stats():
    log(f'DsuzINV script 101d, {pd.Timestamp.now():%Y-%m-%d %H:%M}; numpy {np.__version__}, pandas {pd.__version__}, pysam {pysam.__version__}')
    d = diagnostic()
    ri, ai = d.ref.map(BASES.index).values, d.alt.map(BASES.index).values
    k = np.arange(len(d))
    names = [(n, 'full') for n in FULL] + [(n, 'low') for n in VALID + NEW]
    missing = [n for n, kd in names if not os.path.exists(counts(n, kd))]
    log('pools without counts: ' + (', '.join(missing) or 'none'))
    rows = []
    for n, kd in names:
        if n in missing:
            continue
        D = np.load(counts(n, kd))['diag']
        x, t = D[ai, k], D[ai, k] + D[ri, k]
        for inv in INVS:
            m = (d.inv == inv).values & (t <= 500)
            xx, tt, pA, pD, pos = x[m], t[m], d.pA.values[m], d.pD.values[m], d.pos.values[m]
            est = ratio_est(xx, tt, pA, pD)
            blk = pos // 250_000
            ub = np.unique(blk)
            s = np.sign(pA - pD)
            num = np.array([(s * (xx - tt * pD))[blk == u].sum() for u in ub]); den = np.array([(s * tt * (pA - pD))[blk == u].sum() for u in ub])
            pick = rng.integers(0, len(ub), (1000, len(ub)))
            bt = num[pick].sum(1) / den[pick].sum(1)
            ok = tt >= 10
            med = np.median((xx[ok] / tt[ok] - pD[ok]) / (pA[ok] - pD[ok])) if ok.sum() >= 20 else np.nan
            rows.append(dict(pool=n, depth=kd, inversion=inv, f_derived=1 - est, lo=1 - np.percentile(bt, 97.5), hi=1 - np.percentile(bt, 2.5),
                             f_derived_median=1 - med, snps=int((tt > 0).sum()), mean_depth=tt.mean()))
    F = pd.DataFrame(rows)
    F.to_csv(OUT + 'pool_freq.tsv', sep='\t', index=False, float_format='%.4f')
    pv = lambda x, v='f_derived': x.pivot(index='pool', columns='inversion', values=v)[INVS]
    ff = F[F.depth == 'full']
    log('\n0. Validation. Full-depth pools, ratio estimator minus median estimator (frequency of the derived arrangement):')
    log((pv(ff) - pv(ff, 'f_derived_median')).loc[FULL].round(3).to_string())
    low = F[F.depth == 'low']
    log('  8 million read pairs minus full depth, ratio estimator:')
    v = [n for n in VALID if n in set(low.pool)]
    log((pv(low).loc[v] - pv(ff).loc[v]).round(3).to_string())
    allp = pd.concat([pv(ff), pv(low[~low.pool.isin(VALID)])])
    log('\nFrequency of the derived arrangement, all pools (ratio estimator, full depth where available):')
    order = [n for n in JP + CN + ['CN-Nin'] + ['US-Haw'] + AM + ['US-CAOx', 'US-Wis2', 'VA-2017Jul', 'VA-2017Sep', 'VA-2018Jul', 'VA-2018Sep'] +
             EU + ['DE-Jen', 'FR-Lez2', 'IT-Tre2', 'FR-Run'] if n in allp.index]
    allp = allp.loc[order]
    log(allp.round(3).to_string())

    # -------------------------------------------------------------- collinear SNPs
    W = windows()
    lows = [n for n in NEW if n not in missing]
    LC = {n: np.load(counts(n, 'low'))['win'] for n in lows + v}
    S = []
    for wi, (c, w) in enumerate(W):
        A = np.load(os.path.join(RES, 'tmp_42', f'{c}_{w}.npz'))['cnt'].astype(np.int64)                       # pools x 4 x bp
        tot = A.sum(0)
        o = np.argsort(-tot, axis=0, kind='stable')
        ii = np.arange(tot.shape[1])
        m1, m2 = tot[o[0], ii], tot[o[1], ii]
        dep = A.sum(1)
        sel = (dep.min(0) >= 10) & (m2 >= 4) & (tot.sum(0) - m1 - m2 <= 0.01 * tot.sum(0))
        j = np.where(sel)[0]
        rec = dict(w=np.full(len(j), wi), X=np.full(len(j), c == 'NC_092084.1'))
        for q, n in enumerate(FULL):
            rec['x_' + n], rec['n_' + n] = A[q, o[1][j], j], A[q, o[1][j], j] + A[q, o[0][j], j]
        for n in lows + v:
            a = LC[n][wi]
            tag = n if n in lows else n + '#low'
            rec['x_' + tag], rec['n_' + tag] = a[o[1][j], j], a[o[1][j], j] + a[o[0][j], j]
        S.append(pd.DataFrame(rec))
    S = pd.concat(S, ignore_index=True)
    p = {n: S['x_' + n].values / S['n_' + n].where(S['n_' + n] > 0).values for n in FULL + lows + [q + '#low' for q in v]}
    nn = {n: S['n_' + n].values for n in p}
    pj, pc = np.mean([p[n] for n in JP], 0), np.mean([p[n] for n in CN], 0)
    poly = np.abs((pj + pc) / 2 - 0.5) <= 0.45
    prim = [n for n in NEW[:15] if n in p]                       # pools of test 1; later pools do not change its SNP set
    keep = poly & np.all([nn[n] >= 3 for n in prim + [n for n in EU if n in p and n not in prim]], 0)
    log(f'\nCollinear SNPs: {len(S):,} biallelic; used {keep.sum():,} ({(keep & ~S.X.values).sum():,} autosomal, {(keep & S.X.values).sum():,} X)'
        f' with Asian minor allele frequency >= 0.05 and depth >= 3 in the {len(prim)} invaded-range pools of Olazcuaga et al.; mean depth of these pools '
        f'{np.mean([nn[n][keep].mean() for n in prim]):.1f}')
    w, isx = S.w.values, S.X.values

    def alpha(pk, mask):
        """f4 ratio with block jackknife over windows; pk = allele frequency of the invaded-range pool or group."""
        num = den = 0
        for J1, J2 in ((JP[:2], JP[2:]), (JP[2:], JP[:2])):
            for C1, C2 in (('CN-Bei', 'CN-Lia'), ('CN-Lia', 'CN-Bei')):
                a, b, c1, c2 = np.mean([p[n] for n in J1], 0), np.mean([p[n] for n in J2], 0), p[C1], p[C2]
                num = num + (pk - c1) * (b - c2); den = den + (a - c1) * (b - c2)
        ok = mask & np.isfinite(num) & np.isfinite(den)
        uw = np.unique(w[ok])
        N, D_ = np.bincount(w[ok], num[ok], len(W))[uw], np.bincount(w[ok], den[ok], len(W))[uw]
        rep = (N.sum() - N) / (D_.sum() - D_)
        G = len(uw)
        return N.sum() / D_.sum(), np.sqrt((G - 1) / G * ((rep - rep.mean()) ** 2).sum()), D_.sum() / ok.sum() / 4

    rows = []
    GR = {'EU': [n for n in EU if n in p], 'AM': [n for n in AM if n in p], 'US-Haw': ['US-Haw'], 'FR-Run': ['FR-Run']}
    GR = {g: x for g, x in GR.items() if all(n in p for n in x)}
    for lab, pk in [*((g, np.mean([p[n] for n in x], 0)) for g, x in GR.items()), *((n, p[n]) for n in lows + ['ES-Bar', 'ES-Bar#low'] if n in p and n not in GR)]:
        for cl, m in (('autosome', ~isx), ('X', isx)):
            a, se, den = alpha(pk, keep & m)
            rows.append(dict(sample=lab, cls=cl, alpha=a, se=se, f4_japan_china=den))
    AN = pd.DataFrame(rows)
    AN.to_csv(OUT + 'ancestry.tsv', sep='\t', index=False, float_format='%.5g')
    log('\n1. Japan-like ancestry alpha (f4 ratio +- jackknife SE)')
    log(AN.pivot(index='sample', columns='cls', values=['alpha', 'se']).round(3).to_string())

    fj, fc = allp.loc[JP].mean(), allp.loc[CN].mean()
    log('  arrangement frequencies used: Japan ' + ', '.join(f'{i} {fj[i]:.3f}' for i in INVS) + '; China ' + ', '.join(f'{i} {fc[i]:.3f}' for i in INVS))
    rows = []
    for g, pools in GR.items():
        pg = np.mean([p[n] for n in pools], 0)
        fg = allp.loc[pools].mean()
        for inv in INVS:
            cl = 'X' if inv == 'In(X)A' else 'autosome'
            a0, se = AN[(AN['sample'] == g) & (AN.cls == cl)][['alpha', 'se']].values[0]
            res = {}
            grid = np.linspace(max(0, min(1, a0 - 1.96 * se)), max(0, min(1, a0 + 1.96 * se)), 21)
            for lab, a in (('main', a0), ('low', a0 - 1.96 * se), ('high', a0 + 1.96 * se), *((f'g{k}', x) for k, x in enumerate(grid))):
                a = min(max(a, 0), 1)
                e = fc[inv] + a * (fj[inv] - fc[inv])
                es = pc + a * (pj - pc)
                m = keep & (isx if cl == 'X' else ~isx) & (np.abs(np.minimum(es, 1 - es) - min(e, 1 - e)) <= 0.05)
                rr = np.abs(pg - es)[m]
                r = fg[inv] - e
                res[lab] = (e, r, m.sum(), (np.sum(rr >= abs(r)) + 1) / (m.sum() + 1), np.percentile(rr, 95))
            rows.append(dict(group=g, pools=len(pools), inversion=inv, observed=fg[inv], alpha=a0, expected=res['main'][0], residual=res['main'][1],
                             matched_snps=res['main'][2], null_95=res['main'][4], P=res['main'][3], expected_low=res['low'][0], expected_high=res['high'][0],
                             P_largest=max(x[3] for x in res.values())))
    R = pd.DataFrame(rows)
    m = R.group.isin(['EU', 'AM'])
    R.loc[m, 'q'] = bh(R.P[m])
    R.to_csv(OUT + 'invasion_test.tsv', sep='\t', index=False, float_format='%.4g')
    log('\n   Observed frequency against the value expected from Japan-like ancestry (q: BH over the 8 tests of EU and AM)\n   NOT INFORMATIVE: alpha is not estimated with useful precision. Do not interpret P and q at the point estimate; see P_largest.')
    log(R.round(4).to_string(index=False))

    rows = []
    mid, fm = (pj + pc) / 2, (fj + fc) / 2
    for g in ('EU', 'AM'):
        dg = np.mean([p[n] for n in GR[g]], 0) - mid
        for inv in INVS:
            m = keep & (isx if inv == 'In(X)A' else ~isx) & (np.abs(np.minimum(mid, 1 - mid) - min(fm[inv], 1 - fm[inv])) <= 0.05)
            d0 = allp.loc[GR[g], inv].mean() - fm[inv]
            rows.append(dict(group=g, inversion=inv, native_mid=fm[inv], invaded=allp.loc[GR[g], inv].mean(), lowest_pool=allp.loc[GR[g], inv].min(),
                             highest_pool=allp.loc[GR[g], inv].max(), difference=d0, matched_snps=m.sum(), null_95=np.percentile(np.abs(dg[m]), 95),
                             P=(np.sum(np.abs(dg[m]) >= abs(d0)) + 1) / (m.sum() + 1)))
    Q = pd.DataFrame(rows)
    Q['q'] = bh(Q.P)
    Q.to_csv(OUT + 'native_contrast.tsv', sep='\t', index=False, float_format='%.4g')
    log('\n1b. Invaded minus native midpoint of Japan and China (added after test 1)')
    log(Q.round(4).to_string(index=False))
    log('   position between China (0) and Japan (1): ' + '; '.join(f'{g} ' + ', '.join(
        f'{i} {(allp.loc[GR[g], i].mean() - fc[i]) / (fj[i] - fc[i]):.2f}' for i in INVS) for g in GR))

    # -------------------------------------------------------------- contrasts with a variance from collinear SNPs
    def contrast(weights, label):
        """weights: {pool: weight}, sum 0. z of the arrangement contrast; variance from collinear SNPs, read noise removed."""
        out = []
        c = sum(wt * p[n] for n, wt in weights.items())
        pm = np.mean([p[n] for n in weights], 0)
        noise = sum(wt ** 2 * p[n] * (1 - p[n]) / (nn[n] - 1) for n, wt in weights.items())
        for inv in INVS:
            x = isx if inv == 'In(X)A' else ~isx
            m = poly & x & (np.minimum(pm, 1 - pm) >= 0.1) & np.all([nn[n] >= 3 for n in weights], 0)
            V = (c[m] ** 2 - noise[m]).sum() / (pm[m] * (1 - pm[m])).sum()
            fm = np.mean([allp.loc[n, inv] for n in weights])
            est = sum(wt * allp.loc[n, inv] for n, wt in weights.items())
            sd = np.sqrt(V * fm * (1 - fm))
            out.append(dict(test=label, inversion=inv, mean_frequency=fm, contrast=est, sd_neutral=sd, z=est / sd))
        return out

    from scipy.stats import norm
    miss = lambda q: [n for n in q if n not in p]
    va = [n for n in NEW if n.startswith('VA')]
    na = {n: LAT[n] for n in ['US-Wat', 'US-Sok', 'US-Sdi', 'US-Col', 'US-Wis', 'US-Nca', 'US-CAOx', 'US-Wis2']}
    if not miss(list(na) + va):
        lat = np.array([*na.values(), LAT['VA']]); ws = (lat - lat.mean()) / ((lat - lat.mean()) ** 2).sum()
        wn = dict(zip(na, ws[:-1])); wn.update({n: ws[-1] / 4 for n in va})
        le = np.array([LAT[n] for n in EU]); we = (le - le.mean()) / ((le - le.mean()) ** 2).sum()
        wd = {}
        for n, x in zip(EU, we):
            tw = {'FR-Lez': 'FR-Lez2', 'IT-Tre': 'IT-Tre2'}.get(n)
            wd.update({n: x / 2, tw: x / 2} if tw else {n: x})
        L = pd.DataFrame(contrast({n: 10 * x for n, x in wn.items()}, 'North America, change per 10 degrees of latitude') +
                         contrast({n: 10 * x for n, x in wd.items()}, 'Europe, change per 10 degrees of latitude'))
        L['P'] = 2 * norm.sf(L.z.abs()); L['q'] = bh(L.P)
        log('\n2. Latitude (exploratory)'); log(L.round(3).to_string(index=False))
        L.to_csv(OUT + 'latitude.tsv', sep='\t', index=False, float_format='%.4g')
        T = pd.DataFrame(contrast({'VA-2017Sep': .5, 'VA-2017Jul': -.5, 'VA-2018Sep': .5, 'VA-2018Jul': -.5}, 'Virginia, September minus July, mean of 2017 and 2018') +
                         contrast({'FR-Lez2': 1., 'FR-Lez': -1.}, 'Montpellier, February 2016 minus July 2014'))
        T['P'] = 2 * norm.sf(T.z.abs()); T['q'] = bh(T.P)
        log('\n3. Season (exploratory)'); log(T.round(3).to_string(index=False))
        T.to_csv(OUT + 'season.tsv', sep='\t', index=False, float_format='%.4g')
    open(OUT + 'range.log', 'w').write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    {'counts': stage_counts, 'stats': stage_stats}[sys.argv[1]]()
