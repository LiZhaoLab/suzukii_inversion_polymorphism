#!/usr/bin/env python3
"""DsuzINV script 42: plan D6, pool statistics S1-S5. Is China closer to the ancestral population than
Japan? The specification (sites, filters, statistics, rule for the conclusion) was written into the analysis plan,
section D6, before this script was run.

Pools (IsoJpt1.0 BAMs):
- Primary set (Olazcuaga et al. 2020, HiSeq 2500 2 x 125 bp, thoraxes; haploid sizes from their Table S2):
  CN-Bei, CN-Lia, CN-Nin, CN-Shi, JP-Sap, JP-Tok, ES-Bar (invaded-range control).
- Secondary set (Feng et al. 2024, NovaSeq 2 x 151 bp): JP-Sap2, JP-Kan.
Sites: windows of script 34 (100 kb every 500 kb; 2L 2-24 Mb and chromosome 3 2-22 Mb = autosomes; X 2.0-15.94 and
23.88-30.72 Mb). Reads: base quality >= 20, MAPQ >= 20, flags 0xF00 excluded. Overlapping mates are both counted
(pysam count_coverage), as in scripts 33-34. Depth per pool and class: max(10, P5) to P99 of covered sites in the
windows; a site must pass in all 9 pools. SNPs: biallelic in the summed counts (minor >= 4 reads; third allele <= 1%).
Ancestral allele (S4): D. subpulchrella base = D. biarmipes base = one of the two alleles (script 41b arrays).
Uncertainty: delete-one-window jackknife.

Added after the specification (labelled in the log): outgroup-base QC per pool (contamination test); unpolarised psi;
a POST HOC section after the first full run (CN-Nin contamination): S1, S2, S4, S5 without CN-Nin (and JP-Tok), and
the part of psi due to the ancestral state with jackknife SE.

Stages: `counts` (allele counts per window, cached in results/tmp_42/; restartable), `stats` (S1-S5).
Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/42_origin_pool_tests.py counts|stats
Outputs: results/DsuzINV_origin_pools.log; ..._origin_pools_{pi,fst,f3,psi,invdiff}.tsv
"""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
import pysam
import scipy

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
TMP = os.path.join(RES, 'tmp_42')
OUT = os.path.join(RES, 'DsuzINV_origin_pools')
SEED = 20261113
G = 10  # chromosomes per population sample for psi (hypergeometric draw of reads)
JPDIR = '/ru-auth/local/home/asato/scratch/population_polymorphism/reanalysis_20260821/bam_rmdup'
POOLS = {'CN-Bei': f'{P}/realigned_public/IsoJpt1.0/SRR10260017.bam',
         'CN-Lia': f'{P}/realigned_public/IsoJpt1.0/SRR10260016.bam',
         'CN-Nin': f'{P}/realigned_public/IsoJpt1.0/SRR10260027.bam',
         'CN-Shi': f'{P}/realigned_public/IsoJpt1.0/SRR10260024.bam',
         'JP-Sap': f'{JPDIR}/JP-Sap.rmdup.bam', 'JP-Tok': f'{JPDIR}/JP-Tok.rmdup.bam',
         'ES-Bar': f'{P}/realigned_public/IsoJpt1.0/SRR10260019.bam',
         'JP-Sap2': f'{JPDIR}/JP-Sap2.rmdup.bam', 'JP-Kan': f'{JPDIR}/JP-Kan.rmdup.bam'}
NAMES = list(POOLS)
# haploid pool sizes (autosome, X): Olazcuaga et al. 2020 Table S2; Feng et al. 2024 Table S1 (A. Sato's config)
NHAP = {'CN-Bei': (100, 89), 'CN-Lia': (100, 42), 'CN-Nin': (100, 86), 'CN-Shi': (100, 53), 'JP-Sap': (100, 54),
        'JP-Tok': (100, 90), 'ES-Bar': (100, 50), 'JP-Sap2': (302, 175), 'JP-Kan': (424, 241)}
CN = ['CN-Bei', 'CN-Lia', 'CN-Nin', 'CN-Shi']
JPO = ['JP-Sap', 'JP-Tok']
JPF = ['JP-Sap2', 'JP-Kan']
REGIONS = {'autosome': [('2L', 'NC_092080.1', 2_000_000, 24_000_000), ('3 (left)', 'NC_092082.1', 2_000_000, 22_000_000)],
           'X': [('X left', 'NC_092084.1', 2_000_000, 15_940_000), ('X right', 'NC_092084.1', 23_880_000, 30_720_000)]}
WIN, STEP = 100_000, 500_000
WINDOWS = [(cls, chrom, ws) for cls, regs in REGIONS.items() for _, chrom, start, end in regs
           for ws in range(start, end - WIN + 1, STEP)]
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def cb(r):
    return (not r.is_unmapped) and r.mapping_quality >= 20 and not (r.flag & 0xF00)


def wfile(chrom, ws):
    return os.path.join(TMP, f'{chrom}_{ws}.npz')


def stage_counts():
    os.makedirs(TMP, exist_ok=True)
    bams = {p: pysam.AlignmentFile(f, 'rb') for p, f in POOLS.items()}
    t0 = time.time()
    for i, (cls, chrom, ws) in enumerate(WINDOWS):
        f = wfile(chrom, ws)
        if os.path.exists(f):
            continue
        cnt = np.stack([np.array(bams[p].count_coverage(chrom, ws, ws + WIN, quality_threshold=20, read_callback=cb),
                                 dtype=np.int64) for p in NAMES])  # signed (pysam counts are unsigned)
        assert cnt.shape == (len(NAMES), 4, WIN) and cnt.max() < 65535
        np.savez_compressed(f + '.tmp.npz', cnt=cnt.astype(np.uint16))
        os.replace(f + '.tmp.npz', f)
        print(f'{i + 1}/{len(WINDOWS)} {chrom}:{ws} {time.time() - t0:.0f} s', flush=True)


def jk_ratio(num, den):
    """num, den: arrays (windows,) or (windows, k). Returns estimate and delete-one-window jackknife SE."""
    tn, td = num.sum(0), den.sum(0)
    est = tn / td
    g = num.shape[0]
    reps = (tn - num) / (td - den)
    se = np.sqrt((g - 1) / g * ((reps - reps.mean(0)) ** 2).sum(0))
    return est, se, reps


def jk_se(reps):
    g = reps.shape[0]
    return np.sqrt((g - 1) / g * ((reps - reps.mean(0)) ** 2).sum(0))


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    r = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(r)
    q[o] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1)
    return q


def stage_stats():
    log(f'DsuzINV script 42 (plan D6), {pd.Timestamp.now():%Y-%m-%d %H:%M}; pysam {pysam.__version__}; numpy '
        f'{np.__version__}; pandas {pd.__version__}; scipy {scipy.__version__}; g = {G}')
    log('Pools: ' + ', '.join(f'{p} (n {NHAP[p][0]}/{NHAP[p][1]})' for p in NAMES))
    sato = pd.read_csv('/ru-auth/local/home/asato/scratch/population_polymorphism/reanalysis_20260821/config/samples.tsv',
                       sep='\t').set_index('sample')
    for p in JPO + JPF:
        assert (sato.loc[p, 'autosomal_pool_size'], sato.loc[p, 'X_pool_size']) == NHAP[p], p
    anc = np.load(os.path.join(P, 'asm', 'outgroup', 'ancestral_windows.npz'))  # script 41b
    # ---- pass 1: depth thresholds
    dep = {cls: [[] for _ in NAMES] for cls in REGIONS}
    for cls, chrom, ws in WINDOWS:
        d = np.load(wfile(chrom, ws))['cnt'].astype(np.int64).sum(1)
        for j in range(len(NAMES)):
            dep[cls][j].append(d[j])
    lim = {}
    for cls in REGIONS:
        log(f'\nDepth limits, {cls} (max(10, P5) to P99 of covered sites):')
        for j, p in enumerate(NAMES):
            d = np.concatenate(dep[cls][j])
            cov = d[d > 0]
            lo, hi = max(10, int(np.percentile(cov, 5))), int(np.percentile(cov, 99))
            lim[(cls, j)] = (lo, hi)
            log(f'  {p}: {lo}-{hi}; median {np.median(cov):.0f}; covered {cov.size / d.size:.3f} of window sites')
    del dep
    # ---- pass 2: sites and SNPs
    rows, nsites = [], {}
    # QC added after the specification (after a test run on 40 windows showed an excess of pool-private
    # low-frequency alleles in CN-Nin): at depth-passing sites where an outgroup base differs from the D. suzukii
    # consensus (major base of all pools), the fraction of reads with the outgroup base, against the fraction with one
    # of the two other bases (error baseline). Contamination with the outgroup would raise the first in one pool.
    qc = {(og, cls): np.zeros((len(NAMES), 3)) for og in ['sub', 'anc'] for cls in REGIONS}
    qcw = []  # per window, both-outgroup sites: (window, class, outgroup-base reads per pool, reads per pool)
    for wi, (cls, chrom, ws) in enumerate(WINDOWS):
        cnt = np.load(wfile(chrom, ws))['cnt'].astype(np.int64)  # pools x 4 x WIN
        d = cnt.sum(1)
        ok = np.ones(WIN, bool)
        for j in range(len(NAMES)):
            lo, hi = lim[(cls, j)]
            ok &= (d[j] >= lo) & (d[j] <= hi)
        nsites[wi] = int(ok.sum())
        tot = cnt.sum(0)  # 4 x WIN
        order = np.argsort(-tot, axis=0, kind='stable')
        a1, a2 = order[0], order[1]
        idx = np.arange(WIN)
        for og in ['sub', 'anc']:
            key = f'{og}_{chrom}'
            if key not in anc:
                continue
            ob = anc[key][ws:ws + WIN].astype(np.int64) - 1  # -1 unknown, else 0-3
            m = ok & (ob >= 0) & (ob != a1)
            if not m.any():
                continue
            ii = np.where(m)[0]
            o_reads = cnt[:, ob[ii], ii]  # pools x sites
            other = cnt[:, :, ii].sum(1) - cnt[:, a1[ii], ii] - o_reads  # reads of the two remaining bases
            qc[(og, cls)] += np.stack([o_reads.sum(1), other.sum(1) / 2, cnt[:, :, ii].sum(1).sum(1)], 1)
            if og == 'anc':
                qcw.append((wi, cls, o_reads.sum(1), cnt[:, :, ii].sum(1).sum(1)))
        m1, m2 = tot[a1, idx], tot[a2, idx]
        third = tot.sum(0) - m1 - m2
        sel = ok & (m2 >= 4) & (third <= 0.01 * tot.sum(0))
        ii = np.where(sel)[0]
        if ii.size == 0:
            continue
        minor = cnt[:, a2[ii], ii]  # pools x snps
        major = cnt[:, a1[ii], ii]
        ab = anc['anc_' + chrom][ws + ii] if ('anc_' + chrom) in anc else np.zeros(ii.size, np.uint8)
        abs_ = anc['sub_' + chrom][ws + ii] if ('sub_' + chrom) in anc else np.zeros(ii.size, np.uint8)
        # ancestral state: 1 = major allele ancestral, 2 = minor allele ancestral, 0 = unknown
        st = np.where(ab == a1[ii] + 1, 1, np.where(ab == a2[ii] + 1, 2, 0))
        st_sub = np.where(abs_ == a1[ii] + 1, 1, np.where(abs_ == a2[ii] + 1, 2, 0))
        for k in range(ii.size):
            rows.append((wi, cls, chrom, ws + ii[k] + 1, st[k], st_sub[k], *minor[:, k], *major[:, k]))
    cols = ['w', 'cls', 'chrom', 'pos', 'anc', 'anc_sub'] + [f'mi_{p}' for p in NAMES] + [f'ma_{p}' for p in NAMES]
    S = pd.DataFrame(rows, columns=cols)
    nsites = pd.Series(nsites)
    X = np.stack([S[f'mi_{p}'].values for p in NAMES], 1).astype(float)
    C = X + np.stack([S[f'ma_{p}'].values for p in NAMES], 1)
    x = X / C
    nh = np.array([[NHAP[p][0] if c == 'autosome' else NHAP[p][1] for p in NAMES] for c in ['autosome', 'X']])
    N = np.where((S.cls.values == 'autosome')[:, None], nh[0][None, :], nh[1][None, :]).astype(float)
    het = x * (1 - x) * N / (N - 1) * C / (C - 1)          # unbiased P(1-P)
    varx = x * (1 - x) * (1 / (C - 1) + C / ((C - 1) * (N - 1)))  # sampling variance of x (reads + pool)
    log('\n== QC (added after the specification): reads with the outgroup base at sites where the outgroup base differs '
        'from the D. suzukii consensus (per 1,000 reads), and reads of one other base (error baseline)')
    qrows = []
    for (og, cls), a in qc.items():
        lab = 'D. subpulchrella' if og == 'sub' else 'both outgroups agree'
        log(f'  {lab}, {cls}: ' + '; '.join(f'{p} {1000 * a[j, 0] / a[j, 2]:.2f} vs {1000 * a[j, 1] / a[j, 2]:.2f}'
                                          for j, p in enumerate(NAMES)))
        for j, p in enumerate(NAMES):
            qrows.append(dict(outgroup=og, cls=cls, pool=p, outgroup_base_per_1000=1000 * a[j, 0] / a[j, 2],
                              other_base_per_1000=1000 * a[j, 1] / a[j, 2], reads=a[j, 2]))
    pd.DataFrame(qrows).to_csv(OUT + '_outgroup_qc.tsv', sep='\t', index=False, float_format='%.5g')
    for cls in REGIONS:
        s = S.cls == cls
        log(f'\n{cls}: {s.sum():,} SNPs;{nsites[[i for i, w in enumerate(WINDOWS) if w[0] == cls]].sum():,} '
            f'depth-passing sites in {sum(w[0] == cls for w in WINDOWS)} windows; ancestral state known for '
            f'{(S.anc[s] > 0).mean():.3f} of SNPs (D. subpulchrella alone {(S.anc_sub[s] > 0).mean():.3f})')

    def per_window(vals, s):
        """Sum per window over all windows of the class of the selected SNPs (windows without SNPs give 0)."""
        cls_ = S.cls.values[s][0]
        wl = [i for i, w in enumerate(WINDOWS) if w[0] == cls_]
        pos = {w: k for k, w in enumerate(wl)}
        idx = np.array([pos[w] for w in S.w.values[s]])
        arr = np.zeros((len(wl),) + vals.shape[1:])
        np.add.at(arr, idx, vals)
        return arr

    # ---- S1 pi
    out = []
    pi_win, fst_res, psi_res = {}, {}, {}
    log('\n== S1. Nucleotide diversity pi per site (Ferretti et al. 2013 estimator; jackknife SE)')
    for cls in REGIONS:
        wl = [i for i, w in enumerate(WINDOWS) if w[0] == cls]
        s = (S.cls == cls).values
        num = per_window(2 * het[s], s)
        den = np.repeat(nsites[wl].values[:, None], len(NAMES), 1).astype(float)
        est, se, reps = jk_ratio(num, den)
        pi_win[cls] = (num, den)
        for j, p in enumerate(NAMES):
            out.append(dict(cls=cls, pool=p, pi=est[j], se=se[j]))
        log(f'  {cls}: ' + '; '.join(f'{p} {est[j]:.5f} ({se[j]:.5f})' for j, p in enumerate(NAMES)))
        ix = {p: j for j, p in enumerate(NAMES)}

        def contrast(a, b, lab):
            full = est[[ix[q] for q in a]].mean() - est[[ix[q] for q in b]].mean()
            r = reps[:, [ix[q] for q in a]].mean(1) - reps[:, [ix[q] for q in b]].mean(1)
            se_ = jk_se(r[:, None])[0]
            rel = full / est[[ix[q] for q in b]].mean()
            log(f'    {lab}: {full:+.5f} (SE {se_:.5f}; z {full / se_:+.1f}; relative {rel:+.3f})')
            out.append(dict(cls=cls, pool=lab, pi=full, se=se_))
        contrast(CN, JPO, 'China mean - Japan (Olazcuaga) mean')
        contrast(CN, JPF, 'China mean - Japan (Feng) mean')
        for p in CN + JPO + JPF:
            contrast([p], ['ES-Bar'], f'{p} - ES-Bar')
    pd.DataFrame(out).to_csv(OUT + '_pi.tsv', sep='\t', index=False, float_format='%.6g')

    # ---- S2 Fst
    log('\n== S2. Pairwise Hudson F_ST (read and pool sampling removed from the numerator; jackknife SE)')
    out = []
    for cls in REGIONS:
        s = (S.cls == cls).values
        pairs = list(itertools.combinations(range(len(NAMES)), 2))
        num = np.stack([(x[s, a] - x[s, b]) ** 2 - varx[s, a] - varx[s, b] for a, b in pairs], 1)
        den = np.stack([x[s, a] * (1 - x[s, b]) + x[s, b] * (1 - x[s, a]) for a, b in pairs], 1)
        est, se, reps = jk_ratio(per_window(num, s), per_window(den, s))
        fst_res[cls] = (pairs, est, reps)
        M = pd.DataFrame(np.nan, index=NAMES, columns=NAMES)
        for k, (a, b) in enumerate(pairs):
            M.iloc[a, b] = M.iloc[b, a] = est[k]
            out.append(dict(cls=cls, pop1=NAMES[a], pop2=NAMES[b], fst=est[k], se=se[k]))
        log(f'  {cls}:\n' + M.round(4).to_string())
        grp = {'within China': [(a, b) for a, b in pairs if NAMES[a] in CN and NAMES[b] in CN],
               'China-Japan (Olazcuaga)': [(a, b) for a, b in pairs if {NAMES[a], NAMES[b]} & set(CN) and {NAMES[a], NAMES[b]} & set(JPO)],
               'China-Japan (Feng)': [(a, b) for a, b in pairs if {NAMES[a], NAMES[b]} & set(CN) and {NAMES[a], NAMES[b]} & set(JPF)],
               'within Japan, Olazcuaga': [(a, b) for a, b in pairs if NAMES[a] in JPO and NAMES[b] in JPO],
               'within Japan, Feng': [(a, b) for a, b in pairs if NAMES[a] in JPF and NAMES[b] in JPF],
               'ES-Bar-China': [(a, b) for a, b in pairs if 'ES-Bar' in (NAMES[a], NAMES[b]) and {NAMES[a], NAMES[b]} & set(CN)],
               'ES-Bar-Japan (Olazcuaga)': [(a, b) for a, b in pairs if 'ES-Bar' in (NAMES[a], NAMES[b]) and {NAMES[a], NAMES[b]} & set(JPO)]}
        for lab, pl in grp.items():
            kk = [pairs.index(q) for q in pl]
            log(f'    mean {lab}: {est[kk].mean():.4f} (range {est[kk].min():.4f}-{est[kk].max():.4f}; {len(kk)} pairs)')
            out.append(dict(cls=cls, pop1=lab, pop2='mean', fst=est[kk].mean(), se=jk_se(reps[:, kk].mean(1)[:, None])[0]))
        kw = [pairs.index(q) for q in grp['within China']]
        kb = [pairs.index(q) for q in grp['China-Japan (Olazcuaga)']]
        r = reps[:, kb].mean(1) - reps[:, kw].mean(1)
        dd = est[kb].mean() - est[kw].mean()
        log(f'    China-Japan (Olazcuaga) minus within China: {dd:+.4f} (SE {jk_se(r[:, None])[0]:.4f})')
    pd.DataFrame(out).to_csv(OUT + '_fst.tsv', sep='\t', index=False, float_format='%.6g')

    # ---- S3 f3
    log('\n== S3. f3(T; A, B), normalised by the heterozygosity of T; Z from the jackknife; admixture if Z <= -3')
    out = []
    for cls in REGIONS:
        s = (S.cls == cls).values
        for t in range(len(NAMES)):
            others = [j for j in range(len(NAMES)) if j != t]
            prs = list(itertools.combinations(others, 2))
            num = np.stack([(x[s, t] - x[s, a]) * (x[s, t] - x[s, b]) - varx[s, t] for a, b in prs], 1)
            den = np.repeat((2 * het[s, t])[:, None], len(prs), 1)
            est, se, _ = jk_ratio(per_window(num, s), per_window(den, s))
            z = est / se
            for k, (a, b) in enumerate(prs):
                out.append(dict(cls=cls, target=NAMES[t], A=NAMES[a], B=NAMES[b], f3=est[k], se=se[k], z=z[k]))
            k = int(np.argmin(z))
            log(f'  {cls} T={NAMES[t]}: min Z {z[k]:+.1f} (A={NAMES[prs[k][0]]}, B={NAMES[prs[k][1]]}, f3 {est[k]:+.4f}); '
                f'{(z <= -3).sum()} of {len(prs)} pairs with Z <= -3')
    pd.DataFrame(out).to_csv(OUT + '_f3.tsv', sep='\t', index=False, float_format='%.6g')

    # ---- S4 psi (autosomes)
    log(f'\n== S4. Directionality index psi(A,B) (autosomes; g = {G}; positive = A has higher derived frequencies = A '
        'downstream of B)')
    out = []
    # 'unpolarised' (added after the specification): the mean of psi with the minor allele and with the major allele
    # taken as "derived", at the same SNPs as the primary set. It measures the part of psi that does not depend on the
    # ancestral state (asymmetric drift and loss of rare alleles); primary minus unpolarised is the part due to polarity.
    for lab, col in [('primary (D. subpulchrella = D. biarmipes)', 'anc'), ('sensitivity (D. subpulchrella only)', 'anc_sub'),
                     ('unpolarised, minor allele as derived (added after the specification)', 'minor'),
                     ('unpolarised, major allele as derived (added after the specification)', 'major')]:
        if col in ('minor', 'major'):
            s = ((S.cls == 'autosome') & (S['anc'] > 0)).values
            der_is_minor = np.full(s.sum(), col == 'minor')
        else:
            s = ((S.cls == 'autosome') & (S[col] > 0)).values
            der_is_minor = (S[col].values[s] == 1)
        Xd = np.where(der_is_minor[:, None], X[s], C[s] - X[s])
        Cs = C[s]
        xd = Xd / Cs
        # P(derived seen in G reads drawn without replacement)
        p0 = np.ones_like(xd)
        for i in range(G):
            p0 *= np.clip((Cs - Xd - i) / (Cs - i), 0, None)
        pres = 1 - p0
        pairs = list(itertools.permutations(range(len(NAMES)), 2))
        num = np.stack([xd[:, a] * pres[:, b] - xd[:, b] * pres[:, a] for a, b in pairs], 1)
        den = np.stack([pres[:, a] * pres[:, b] for a, b in pairs], 1)
        est, se, reps_psi = jk_ratio(per_window(num, s), per_window(den, s))
        psi_res[col] = (pairs, est, reps_psi)
        M = pd.DataFrame(np.nan, index=NAMES, columns=NAMES)
        for k, (a, b) in enumerate(pairs):
            M.iloc[a, b] = est[k]
            out.append(dict(set=col, A=NAMES[a], B=NAMES[b], psi=est[k], se=se[k], z=est[k] / se[k]))
        log(f'  {lab}: {s.sum():,} SNPs. Matrix psi(row, column):\n' + M.round(4).to_string())
        Z = pd.DataFrame(np.nan, index=NAMES, columns=NAMES)
        for k, (a, b) in enumerate(pairs):
            Z.iloc[a, b] = est[k] / se[k]
        log('  Z:\n' + Z.round(1).to_string())
        ctrl = [est[pairs.index((NAMES.index('ES-Bar'), NAMES.index(q)))] for q in CN + JPO + JPF]
        log(f'  control psi(ES-Bar, Asian pool) > 0: {sum(c > 0 for c in ctrl)} of {len(ctrl)} (min {min(ctrl):+.4f})')
        for jset, jl in [('Olazcuaga', JPO), ('Feng', JPF)]:
            v = [est[pairs.index((NAMES.index(j), NAMES.index(c)))] for j in jl for c in CN]
            log(f'  H1 prediction psi(JP {jset}, CN) > 0: {sum(c > 0 for c in v)} of {len(v)} (range {min(v):+.4f} to {max(v):+.4f})')
    P_ = pd.DataFrame(out)
    pm = P_[P_.set == 'anc'].set_index(['A', 'B']).psi
    un = (P_[P_.set == 'minor'].set_index(['A', 'B']).psi + P_[P_.set == 'major'].set_index(['A', 'B']).psi) / 2
    M = pd.DataFrame(np.nan, index=NAMES, columns=NAMES)
    M2 = M.copy()
    for (a, b), v in un.items():
        M.loc[a, b] = v
        M2.loc[a, b] = pm.loc[(a, b)] - v
    log('  unpolarised psi (mean of minor and major allele as derived; added after the specification):\n'
        + M.round(4).to_string())
    log('  primary minus unpolarised (part of psi due to the ancestral state):\n' + M2.round(4).to_string())
    P_.to_csv(OUT + '_psi.tsv', sep='\t', index=False, float_format='%.6g')

    # ---- S5 arrangement frequency differences
    log('\n== S5. China-Japan difference in derived-arrangement frequency against frequency-matched collinear SNPs')
    F = pd.read_csv(os.path.join(RES, 'DsuzINV_snp_freq_by_distance.tsv'), sep='\t')
    F = F[(F.kind == 'pool') & (F.distance == 'all')]
    fd = {}
    for inv, lab in [('2R 7.41-17.59', 'In(2R)A'), ('3 70.69-77.06', 'In(3R)A'), ('X 17.94-21.88', 'In(X)A')]:
        fd[lab] = {r.sample: 1 - r.f_snp for r in F[F.inversion == inv].itertuples()}  # script 33 gives ancestral
    B = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_pool_freq.tsv'), sep='\t')
    fd['In(3R)B'] = {r.sample: r.f_derived for r in B[B.kind == 'pool'].itertuples()}
    out = []
    for setlab, jl in [('primary: JP-Sap, JP-Tok', JPO), ('all four Japanese pools', JPO + JPF), ('Feng pools', JPF)]:
        res = []
        for inv in ['In(2R)A', 'In(3R)A', 'In(3R)B', 'In(X)A']:
            cls = 'X' if inv == 'In(X)A' else 'autosome'
            fj, fc = np.mean([fd[inv][p] for p in jl]), np.mean([fd[inv][p] for p in CN])
            Dinv, m = abs(fj - fc), (fj + fc) / 2
            mf = min(m, 1 - m)
            s = (S.cls == cls).values
            xj = x[s][:, [NAMES.index(p) for p in jl]].mean(1)
            xc = x[s][:, [NAMES.index(p) for p in CN]].mean(1)
            ms = (xj + xc) / 2
            mfs = np.minimum(ms, 1 - ms)
            mt = np.abs(mfs - mf) <= 0.05
            Ds = np.abs(xj - xc)[mt]
            pe = (1 + (Ds >= Dinv).sum()) / (1 + Ds.size)
            res.append(dict(set=setlab, inversion=inv, f_japan=fj, f_china=fc, D=Dinv, folded_mean=mf,
                            n_matched=int(mt.sum()), snp_D_median=np.median(Ds), snp_D_q99=np.quantile(Ds, 0.99),
                            snp_D_max=Ds.max(), P=pe))
        q = bh([r['P'] for r in res])
        for r, qq in zip(res, q):
            r['q_BH'] = qq
            log(f'  {setlab}: {r["inversion"]}: Japan {r["f_japan"]:.3f}, China {r["f_china"]:.3f}, D {r["D"]:.3f}; '
                f'{r["n_matched"]:,} matched SNPs: median D {r["snp_D_median"]:.3f}, 99th percentile {r["snp_D_q99"]:.3f}, '
                f'max {r["snp_D_max"]:.3f}; P {r["P"]:.2e}, q {qq:.2e}')
        out += res
    pd.DataFrame(out).to_csv(OUT + '_invdiff.tsv', sep='\t', index=False, float_format='%.6g')

    # ================= POST HOC (added after the first full run, because the QC showed contamination of
    # CN-Nin, and to a smaller extent JP-Tok, with reads that carry outgroup bases). Not part of the specification.
    log('\n==== POST HOC (added after the first full run; not pre-specified)')
    ia = NAMES.index
    log('Contamination estimate c = (fraction of outgroup-base reads - median over pools) / (1 - median), both-outgroup '
        'sites; a lower bound, because reads of a more divergent contaminant map less often:')
    for cls in REGIONS:
        a = qc[('anc', cls)]
        fr = a[:, 0] / a[:, 2]
        med = np.median(fr)
        log(f'  {cls}: ' + '; '.join(f'{p} {(fr[j] - med) / (1 - med):+.4f}' for j, p in enumerate(NAMES)))
    W_ = [w for w in qcw if w[1] == 'autosome']
    fr_w = np.array([w[2] / np.maximum(w[3], 1) for w in W_])  # windows x pools
    ex = fr_w - np.median(fr_w, axis=1, keepdims=True)
    for p in ['CN-Nin', 'JP-Tok']:
        q = np.percentile(ex[:, ia(p)], [0, 25, 50, 75, 100])
        log(f'  {p}, excess of outgroup-base reads per autosomal window over the median pool ({len(W_)} windows): '
            f'min {q[0]:+.4f}, quartiles {q[1]:+.4f} {q[2]:+.4f} {q[3]:+.4f}, max {q[4]:+.4f}; windows with excess > 0: '
            f'{(ex[:, ia(p)] > 0).sum()}')
    CN3, JPO1 = ['CN-Bei', 'CN-Lia', 'CN-Shi'], ['JP-Sap']
    log('\nS1 without the contaminated pools (China = CN-Bei, CN-Lia, CN-Shi):')
    for cls in REGIONS:
        num, den = pi_win[cls]
        est, se, reps = jk_ratio(num, den)
        for a_, b_, lab in [(CN3, JPO, 'China (3) - Japan Olazcuaga (JP-Sap, JP-Tok)'), (CN3, JPO1, 'China (3) - JP-Sap'),
                            (CN3, JPF, 'China (3) - Japan Feng')]:
            full = est[[ia(q) for q in a_]].mean() - est[[ia(q) for q in b_]].mean()
            r = reps[:, [ia(q) for q in a_]].mean(1) - reps[:, [ia(q) for q in b_]].mean(1)
            se_ = jk_se(r[:, None])[0]
            log(f'  {cls}: {lab}: {full:+.5f} (SE {se_:.5f}; z {full / se_:+.1f}; relative '
                f'{full / est[[ia(q) for q in b_]].mean():+.3f})')
    log('\nS2 without CN-Nin: mean F_ST')
    for cls in REGIONS:
        pairs, est, reps = fst_res[cls]
        def gm(cond):
            kk = [k for k, (a, b) in enumerate(pairs) if cond(NAMES[a], NAMES[b])]
            return est[kk].mean(), jk_se(reps[:, kk].mean(1)[:, None])[0], kk
        w, wse, kw = gm(lambda a, b: a in CN3 and b in CN3)
        n_, nse, kn = gm(lambda a, b: {a, b} & {'CN-Bei', 'CN-Lia'} and {a, b} & set(JPO + JPF))
        sh, sse, ks = gm(lambda a, b: 'CN-Shi' in (a, b) and {a, b} & set(JPO + JPF))
        nn, nnse, knn = gm(lambda a, b: {a, b} == {'CN-Bei', 'CN-Lia'})
        log(f'  {cls}: within China (Bei, Lia, Shi) {w:.4f} (SE {wse:.4f}); Beijing-Liaoyuan {nn:.4f}; northern China '
            f'(Bei, Lia) - Japan (4 pools) {n_:.4f} (SE {nse:.4f}); Shiping - Japan {sh:.4f} (SE {sse:.4f})')
    log('\nS4 without the contaminated pools: polarised psi, unpolarised psi and their difference (part due to the '
        'ancestral state), with jackknife SE; positive = row pool has higher derived frequencies')
    pairs, e_p, r_p = psi_res['anc']
    _, e_mi, r_mi = psi_res['minor']
    _, e_ma, r_ma = psi_res['major']
    e_u, r_u = (e_mi + e_ma) / 2, (r_mi + r_ma) / 2
    rows_ph = []
    for jp in ['JP-Sap', 'JP-Sap2', 'JP-Kan']:
        for cn in CN3:
            k = pairs.index((ia(jp), ia(cn)))
            d, rd = e_p[k] - e_u[k], r_p[:, k] - r_u[:, k]
            sp, su, sd = jk_se(r_p[:, [k]])[0], jk_se(r_u[:, [k]])[0], jk_se(rd[:, None])[0]
            log(f'  psi({jp}, {cn}): polarised {e_p[k]:+.4f} (z {e_p[k] / sp:+.1f}); unpolarised {e_u[k]:+.4f} '
                f'(z {e_u[k] / su:+.1f}); polarised - unpolarised {d:+.4f} (z {d / sd:+.1f})')
            rows_ph.append(dict(A=jp, B=cn, psi=e_p[k], psi_unpolarised=e_u[k], difference=d, z_difference=d / sd))
    for asian in CN3 + ['JP-Sap', 'JP-Sap2', 'JP-Kan']:
        k = pairs.index((ia('ES-Bar'), ia(asian)))
        d, rd = e_p[k] - e_u[k], r_p[:, k] - r_u[:, k]
        log(f'  control psi(ES-Bar, {asian}): polarised {e_p[k]:+.4f}; unpolarised {e_u[k]:+.4f}; polarised - '
            f'unpolarised {d:+.4f} (z {d / jk_se(rd[:, None])[0]:+.1f})')
    pd.DataFrame(rows_ph).to_csv(OUT + '_psi_posthoc.tsv', sep='\t', index=False, float_format='%.6g')
    log('\nS5 with China = CN-Bei, CN-Lia, CN-Shi (CN-Nin excluded); Japan = JP-Sap (JP-Tok excluded):')
    for inv in ['In(2R)A', 'In(3R)A', 'In(3R)B', 'In(X)A']:
        cls = 'X' if inv == 'In(X)A' else 'autosome'
        fj, fc = np.mean([fd[inv][q] for q in JPO1]), np.mean([fd[inv][q] for q in CN3])
        Dinv, m = abs(fj - fc), (fj + fc) / 2
        mf = min(m, 1 - m)
        s = (S.cls == cls).values
        xj = x[s][:, [ia(q) for q in JPO1]].mean(1)
        xc = x[s][:, [ia(q) for q in CN3]].mean(1)
        ms = (xj + xc) / 2
        mt = np.abs(np.minimum(ms, 1 - ms) - mf) <= 0.05
        Ds = np.abs(xj - xc)[mt]
        log(f'  {inv}: Japan {fj:.3f}, China {fc:.3f}, D {Dinv:.3f}; {mt.sum():,} matched SNPs, max D {Ds.max():.3f}; '
            f'P {(1 + (Ds >= Dinv).sum()) / (1 + Ds.size):.2e}')
    log('\nDescriptive: arrangement F_ST (Hudson, from frequencies, no sampling correction) against genome-wide F_ST, '
        'for Liaoyuan versus each Japanese pool:')
    for jp in JPO + JPF:
        g = fst_res['autosome'][1][[k for k, (a, b) in enumerate(fst_res['autosome'][0])
                                    if {NAMES[a], NAMES[b]} == {'CN-Lia', jp}][0]]
        vals = []
        for inv in ['In(2R)A', 'In(3R)A', 'In(3R)B']:
            p1, p2 = fd[inv]['CN-Lia'], fd[inv][jp]
            vals.append(f'{inv} {(p1 - p2) ** 2 / (p1 * (1 - p2) + p2 * (1 - p1)):.3f}')
        log(f'  CN-Lia vs {jp}: genome-wide autosomal F_ST {g:.4f}; ' + ', '.join(vals))
    with open(OUT + '.log', 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    {'counts': stage_counts, 'stats': stage_stats}[sys.argv[1]]()
