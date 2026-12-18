#!/usr/bin/env python3
"""DsuzINV script 85: test 2 of the follow-up to the MK results. China-Japan allele-frequency
differences inside the inversions beyond what the arrangement frequencies predict.

Question: the derived arrangements are at 0.68-0.90 in Japan and 0.01-0.11 in China (S5). If the inversions spread
because they carry locally adapted alleles, those alleles should differ between China and Japan more than the
arrangement frequencies alone predict: selection also acts on them on ancestral chromosomes, where they recombine
freely. Neutral alleles carried by the arrangements should follow the arrangement prediction.

Specification (written before the run):
- SNPs: the GL SNPs of script 84 (results/cache/DsuzINV_inv_glsnps.tsv.gz; inversions and 1-Mb flanks) with
  >= 15 of 20 flies with data in the derived and in the ancestral US group; allele = GL minor allele;
  delta = x_derived - x_ancestral (US flies) = association of the allele with the derived arrangement.
- Pools (IsoJpt1.0 BAMs of script 42): China = mean of CN-Bei, CN-Lia, CN-Shi (CN-Nin excluded: >= 9.7% reads of
  another species); Japan A = JP-Sap (Olazcuaga et al. 2020); Japan B = mean of JP-Sap2 and JP-Kan (Feng et al.
  2024). JP-Tok excluded (1.4% contaminant reads). Allele counts: pysam count_coverage, base quality >= 20, MAPQ >= 20,
  flags 0xF00 excluded (as scripts 28/33/42); a SNP is used if depth is 10-500 in all six pools.
- dP = P_Japan - P_China per SNP. Arrangement prediction: dP = a + beta x delta, fitted by least squares separately
  for each distance class (interior: < 0.25, 0.25-0.5, 0.5-1, 1-2, >= 2 Mb from the nearer breakpoint; flank:
  < 0.25 and 0.25-1 Mb outside). If the within-arrangement frequencies were the same in the US and in Asia, beta
  would equal dF = f_derived(Japan) - f_derived(China) (pool estimates of scripts 33, 36, 49, all SNPs). beta / dF is
  reported.
- Residual r = dP - a - beta x delta. Per 50-kb window (grid of script 84): (i) aligned residual = mean of
  r x sign(delta) over SNPs with |delta| >= 0.3 (>= 10 such SNPs): positive = alleles carried by the derived
  arrangement are more common in Japan than the arrangement frequencies predict (the direction expected for locally
  adapted alleles, because the derived arrangement is common in Japan); (ii) mean squared residual of all SNPs
  (>= 20 SNPs): extra China-Japan differentiation in any direction. Both as robust z among the interior windows of
  each inversion (median and 1.4826 x MAD).
- Replication of test 1: Spearman correlation, over interior windows, between the test-1 residual z (script 84) and
  the aligned-residual z, and the mean aligned-residual z of the test-1 candidate peaks. Null: 10,000 circular shifts
  of the test-1 values along the interior windows (keeps the autocorrelation; seed 20261211). One-sided (positive).
- Windows with aligned-residual z >= 3 or squared-residual z >= 3 in Japan A and in Japan B are listed with their
  genes. Japan A and B share the Chinese pools, so their agreement is not fully independent.
- Known confound (stated before the run): gene flux moves alleles between arrangements at a rate that depends on the
  frequency of the other arrangement, so in Japan (derived common) ancestral chromosomes acquire derived-associated
  alleles faster than in China. This gives positive aligned residuals that rise smoothly toward the centre of the
  inversion; locally adapted alleles give local peaks. The distance-class fit absorbs the smooth part.

Run from Dsuz_inversions/: nice ~/anaconda3/envs/jupyter-ml/bin/python scripts/85_pool_residual_china_japan.py
Outputs: results/DsuzINV_pool_residual{.log,_windows.tsv,_classes.tsv}; pool counts cached in
results/cache/DsuzINV_pool_counts_<inversion>.npz.
"""
import importlib.util
import os
import time

import numpy as np
import pandas as pd
import pysam
from scipy import stats

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
CDIR = os.path.join(RES, 'cache')
OUT = os.path.join(RES, 'DsuzINV_pool_residual')
SEED = 20261211
NPERM = 10_000
CHUNK = 100_000
DMIN, DMAX = 10, 500
DELTA_MIN = 0.3
MIN_ALIGNED = 10
JPDIR = '/ru-auth/local/home/asato/scratch/population_polymorphism/reanalysis_20260821/bam_rmdup'
POOLS = {'CN-Bei': f'{P}/realigned_public/IsoJpt1.0/SRR10260017.bam',
         'CN-Lia': f'{P}/realigned_public/IsoJpt1.0/SRR10260016.bam',
         'CN-Shi': f'{P}/realigned_public/IsoJpt1.0/SRR10260024.bam',
         'JP-Sap': f'{JPDIR}/JP-Sap.rmdup.bam', 'JP-Sap2': f'{JPDIR}/JP-Sap2.rmdup.bam', 'JP-Kan': f'{JPDIR}/JP-Kan.rmdup.bam'}
CN = ['CN-Bei', 'CN-Lia', 'CN-Shi']
JAPAN = {'A': ['JP-Sap'], 'B': ['JP-Sap2', 'JP-Kan']}
LAB33 = {'In(2R)A': '2R 7.41-17.59', 'In(3R)A': '3 70.69-77.06', 'In(X)A': 'X 17.94-21.88'}

spec = importlib.util.spec_from_file_location('s84', os.path.join(P, 'scripts', '84_arrangement_differentiation_profile.py'))
s84 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s84)
LOG = []


def say(s=''):
    print(s, flush=True)
    LOG.append(str(s))


def cb(r):
    return (not r.is_unmapped) and r.mapping_quality >= 20 and not (r.flag & 0xF00)


def pool_counts(v, s):
    """Counts of the GL major and minor allele per pool at the SNP positions of one inversion region."""
    f = os.path.join(CDIR, f"DsuzINV_pool_counts_{v.tag}.npz")
    pos = s.pos.values
    if os.path.exists(f):
        z = np.load(f)
        assert np.array_equal(z['pos'], pos)
        return z['major'], z['minor']
    bams = {p: pysam.AlignmentFile(b, 'rb') for p, b in POOLS.items()}
    maj = np.zeros((len(pos), len(POOLS)), np.int64)
    mnr = np.zeros((len(pos), len(POOLS)), np.int64)
    a1, a2 = s.major.values.astype(int), s.minor.values.astype(int)   # beagle codes 0-3 = A C G T
    t0 = time.time()
    for c0 in range(v.start - 1, v.end, CHUNK):
        ii = np.where((pos - 1 >= c0) & (pos - 1 < c0 + CHUNK))[0]
        if not ii.size:
            continue
        off = pos[ii] - 1 - c0
        for j, p in enumerate(POOLS):
            cnt = np.array(bams[p].count_coverage(v.chrom, c0, c0 + CHUNK, quality_threshold=20, read_callback=cb),
                           dtype=np.int64)                         # 4 x CHUNK, A C G T; cast: pysam counts are unsigned
            maj[ii, j] = cnt[a1[ii], off]
            mnr[ii, j] = cnt[a2[ii], off]
        print(f'{v.inv} {c0:,}: {time.time() - t0:.0f} s', flush=True)
    np.savez_compressed(f, pos=pos, major=maj, minor=mnr)
    return maj, mnr


def derived_freq():
    c = pd.read_csv(os.path.join(RES, 'DsuzINV_snp_freq_by_distance.tsv'), sep='\t')
    c = c[(c.kind == 'pool') & (c.distance == 'all')]
    b = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_pool_freq.tsv'), sep='\t')
    b = b[b.kind == 'pool'].set_index('sample').f_derived
    out = {}
    for inv, lab in LAB33.items():
        out[inv] = {p: 1 - c[(c.inversion == lab) & (c['sample'] == p)].f_snp.iloc[0] for p in POOLS}  # script 33: ancestral
    out['In(3R)B'] = {p: b[p] for p in POOLS}
    return out


def rz(x):
    x = np.asarray(x, float)
    m = np.nanmedian(x)
    return (x - m) / (1.4826 * np.nanmedian(np.abs(x - m)))


def main():
    say(f'DsuzINV script 85 (test 2), {pd.Timestamp.now():%Y-%m-%d %H:%M}; pysam {pysam.__version__}, numpy '
        f'{np.__version__}, pandas {pd.__version__}; seed {SEED}; depth {DMIN}-{DMAX}; |delta| >= {DELTA_MIN} for the '
        f'aligned residual; window {s84.WIN:,} bp; China = {"+".join(CN)}; Japan A = {"+".join(JAPAN["A"])}; '
        f'Japan B = {"+".join(JAPAN["B"])}')
    rng = np.random.default_rng(SEED)
    inv = s84.inv_table()
    snp = pd.read_csv(s84.CACHE, sep='\t')
    t1w = pd.read_csv(s84.OUT + '_windows.tsv', sep='\t')
    t1p = pd.read_csv(s84.OUT + '_peaks.tsv', sep='\t')
    gff = s84.genes()
    fder = derived_freq()
    wins, cls_rows = [], []
    for _, v in inv.iterrows():
        s = snp[(snp.inv == v.inv) & (snp.nd_der >= s84.MIN_IND) & (snp.nd_anc >= s84.MIN_IND)].reset_index(drop=True)
        maj, mnr = pool_counts(v, s)
        dep = maj + mnr
        ok = ((dep >= DMIN) & (dep <= DMAX)).all(1)
        frq = np.divide(mnr, dep, out=np.zeros(dep.shape), where=dep > 0)
        names = list(POOLS)
        pc = frq[:, [names.index(p) for p in CN]].mean(1)
        s['delta'] = s.x_der - s.x_anc
        s['interior'] = (s.pos >= v.bl) & (s.pos <= v.br)
        d = np.where(s.interior, np.minimum(s.pos - v.bl, v.br - s.pos), np.where(s.pos < v.bl, v.bl - s.pos, s.pos - v.br))
        s['cls'] = np.where(s.interior, pd.cut(d, [-1, 250e3, 500e3, 1e6, 2e6, 1e9],
                                                labels=['in <0.25', 'in 0.25-0.5', 'in 0.5-1', 'in 1-2', 'in >=2']).astype(str),
                            pd.cut(d, [-1, 250e3, 1.1e6], labels=['out <0.25', 'out 0.25-1']).astype(str))
        s['w'] = np.floor((s.pos - v.bl) / s84.WIN).astype(int)
        s = s[ok].copy()
        fc = np.mean([fder[v.inv][p] for p in CN])
        say(f'\n== {v.inv}: SNPs with US frequencies {int(len(ok)):,}; passing pool depth in all six pools {int(ok.sum()):,}; '
            f'derived frequency China {fc:.3f}, ' + ', '.join(f'Japan {k} {np.mean([fder[v.inv][p] for p in ps]):.3f}'
                                                             for k, ps in JAPAN.items()))
        wv = t1w[t1w.inv == v.inv].set_index('w')
        for k, ps in JAPAN.items():
            pj = frq[ok][:, [names.index(p) for p in ps]].mean(1)
            s[f'dP_{k}'] = pj - pc[ok]
            dF = np.mean([fder[v.inv][p] for p in ps]) - fc
            s[f'r_{k}'] = np.nan
            say(f'   Japan {k}: dF {dF:.3f}; fit dP = a + beta x delta by distance class:')
            for c, g in s.groupby('cls'):
                if len(g) < 100:
                    continue
                lr = stats.linregress(g.delta, g[f'dP_{k}'])
                s.loc[g.index, f'r_{k}'] = g[f'dP_{k}'] - lr.intercept - lr.slope * g.delta
                cls_rows.append(dict(inv=v.inv, japan=k, cls=c, snps=len(g), a=lr.intercept, beta=lr.slope,
                                     beta_over_dF=lr.slope / dF, r2=lr.rvalue ** 2, dF=dF))
                say(f'      {c:12s} SNPs {len(g):7,}  beta {lr.slope:.3f} (beta/dF {lr.slope / dF:.2f}), a {lr.intercept:+.4f}, '
                    f'R2 {lr.rvalue ** 2:.3f}; mean |dP| {g[f"dP_{k}"].abs().mean():.4f}')
            s[f'al_{k}'] = np.where(s.delta.abs() >= DELTA_MIN, s[f'r_{k}'] * np.sign(s.delta), np.nan)
            s[f'sq_{k}'] = s[f'r_{k}'] ** 2
        agg = {'snps': ('pos', 'size')}
        for k in JAPAN:
            agg.update({f'al_{k}': (f'al_{k}', 'mean'), f'n_al_{k}': (f'al_{k}', 'count'), f'sq_{k}': (f'sq_{k}', 'mean')})
        w = s.groupby('w').agg(**agg).reset_index()
        w['inv'] = v.inv
        w['start'] = v.bl + w.w * s84.WIN
        w['interior'] = (w.start >= v.bl) & (w.start + s84.WIN <= v.br)
        w['t1_z'] = w.w.map(wv.z)
        w['t1_candidate'] = w.w.map(wv.candidate).fillna(False).astype(bool)
        inn = w.interior & (w.snps >= 20)
        for k in JAPAN:
            okal = inn & (w[f'n_al_{k}'] >= MIN_ALIGNED)
            w[f'al_z_{k}'] = np.nan
            w.loc[okal, f'al_z_{k}'] = rz(w.loc[okal, f'al_{k}'])
            w[f'sq_z_{k}'] = np.nan
            w.loc[inn, f'sq_z_{k}'] = rz(w.loc[inn, f'sq_{k}'])
            # ---- replication of test 1 (circular shift of test-1 z along interior windows)
            m = okal & w.t1_z.notna()
            a, b = w.loc[m, 't1_z'].values, w.loc[m, f'al_z_{k}'].values
            rho = stats.spearmanr(a, b).correlation
            cand = w.loc[m, 't1_candidate'].values
            mc = b[cand].mean() if cand.any() else np.nan
            null_r, null_c = [], []
            n = len(a)
            for sh in rng.integers(1, n, NPERM):
                aa, cc = np.roll(a, sh), np.roll(cand, sh)
                null_r.append(stats.spearmanr(aa, b).correlation)
                if cand.any():
                    null_c.append(b[cc].mean())
            pr = (1 + np.sum(np.array(null_r) >= rho)) / (1 + NPERM)
            pc_ = (1 + np.sum(np.array(null_c) >= mc)) / (1 + NPERM) if cand.any() else np.nan
            say(f'   Japan {k}: interior windows {int(m.sum())}; Spearman(test-1 z, aligned-residual z) {rho:+.3f}, '
                f'P {pr:.3g}; test-1 candidate windows {int(cand.sum())}: mean aligned-residual z {mc:+.2f}, P {pc_:.3g}')
            for _, r in w[m & w.t1_candidate].iterrows():
                say(f'      candidate {v.chrom}:{int(r.start):,}: test-1 z {r.t1_z:.2f}; aligned-residual z {r[f"al_z_{k}"]:+.2f}; '
                    f'squared-residual z {r[f"sq_z_{k}"]:+.2f}')
            say(f'   Japan {k}: aligned-residual z >= 3 in {int((w[f"al_z_{k}"] >= 3).sum())} of {int(okal.sum())} interior '
                f'windows; squared-residual z >= 3 in {int((w[f"sq_z_{k}"] >= 3).sum())} of {int(inn.sum())}')
        both = w[((w.al_z_A >= 3) & (w.al_z_B >= 3)) | ((w.sq_z_A >= 3) & (w.sq_z_B >= 3))]
        say(f'   windows with z >= 3 in both Japanese sets (aligned or squared): {len(both)}')
        for _, r in both.iterrows():
            g = gff[(gff.chrom == v.chrom) & (gff.end >= r.start) & (gff.start <= r.start + s84.WIN)]
            sym = sorted(set(g.symbol))
            d = min(r.start + s84.WIN / 2 - v.bl, v.br - r.start - s84.WIN / 2)
            say(f'      {v.chrom}:{int(r.start):,} ({d / 1e3:.0f} kb from nearer breakpoint): aligned z A {r.al_z_A:+.2f}, '
                f'B {r.al_z_B:+.2f}; squared z A {r.sq_z_A:+.2f}, B {r.sq_z_B:+.2f}; test-1 z {r.t1_z:+.2f}; genes: '
                f'{", ".join(sym[:12])}{" ..." if len(sym) > 12 else ""}')
        ab = w[w.al_z_A.notna() & w.al_z_B.notna()]
        say(f'   agreement of Japan A and B (shared Chinese pools): Spearman of aligned residuals over interior windows '
            f'{stats.spearmanr(ab.al_A, ab.al_B).correlation:+.3f}')
        wins.append(w)
    pd.concat(wins, ignore_index=True).to_csv(OUT + '_windows.tsv', sep='\t', index=False, float_format='%.5g')
    pd.DataFrame(cls_rows).to_csv(OUT + '_classes.tsv', sep='\t', index=False, float_format='%.5g')
    open(OUT + '.log', 'w').write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
