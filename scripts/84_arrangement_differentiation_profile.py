#!/usr/bin/env python3
"""DsuzINV script 84: test 1 of the follow-up to the MK results. Differentiation between the derived and
the ancestral arrangement along each inversion, from the US flies.

Question: the arrangement frequencies are not neutral (China-Japan test S5), but the MK tests
find no adaptive excess. If the inversions spread because they carry locally adapted alleles (Kirkpatrick and Barton
2006), the selected loci should keep the two arrangements differentiated even where gene flux (gene conversion and
double crossovers between arrangements) has reduced differentiation at neutral sites. Predictions:
- neutral gene flux only: differentiation highest next to the breakpoints and lower toward the centre, without
  interior peaks above this profile;
- selection on alleles inside the inversion: interior peaks above the profile;
- selection on the breakpoints only: high differentiation next to the junctions only.

Specification (written before the run):
- Flies: the script 53 groups (genotypes/angsd/c1/groups.tsv, seed 20261116): for each inversion 20 unrelated US
  female homokaryotypes of each arrangement. X: females, so 40 X chromosomes per group.
- Sites: SNPs of the 225-fly GL campaign (beagle files, ANGSD 0.940, IsoJpt1.0) from 1 Mb outside the inner breakpoint
  edges of script 55 (the INV table of script 81) to 1 Mb outside the other edge. A SNP is used if >= 15 of the 20
  flies of each group have data. Allele frequency per group: EM over the GLs (script 53 em_freq).
- Statistic: Hudson FST between the two groups, per window of 50 kb = sum of numerators / sum of denominators
  (Bhatia et al. 2013), with n = 2 x flies with data. Windows start at the left inner edge.
- Expected profile: isotonic (monotone non-increasing) regression of window FST on the distance of the window centre
  from the nearer breakpoint, interior windows with >= 20 SNPs only. Residual z = (FST - fit) / (1.4826 x MAD of the
  residuals of that inversion).
- Candidate peaks: interior windows >= 250 kb from both breakpoints with z >= 3; adjacent candidate windows are merged.
  There is no simulation null for the number of peaks; candidates are tested for replication in independent samples
  (Asian pools) by script 85.
- Also per window: number of SNPs, relative diversity of each group (sum of 2x(1-x) n/(n-1) over SNPs per kb), number
  of SNPs fixed in one group (>= 0.9) and at 0.1-0.9 in the other.
- Genes overlapping candidate peaks: IsoJpt1.0 RefSeq annotation RS_2025_01 (mRNA features, gene symbol).

Added after the first run, because FST was 0.22-0.27 even 0.25-1 Mb outside the inversions:
baseline FST between the same two groups in unlinked regions (In(2R)A groups: 3L 10-14 Mb; In(3R)A and In(3R)B
groups: 2L 10-14 Mb; In(X)A groups: X 6-8 Mb, about 10 Mb from In(X)A). This measures the part of FST that is not
caused by the arrangement (population structure of the groups and bias of the estimator with genotype likelihoods).
Cache: results/cache/DsuzINV_baseline_glsnps.tsv.gz.

Run from Dsuz_inversions/: nice ~/anaconda3/envs/jupyter-ml/bin/python scripts/84_arrangement_differentiation_profile.py
Outputs: results/DsuzINV_arrangement_profile{.log,_windows.tsv,_peaks.tsv}; per-SNP frequencies (also used by
script 85): results/cache/DsuzINV_inv_glsnps.tsv.gz (delete to re-read the beagle files, about 20 min).
"""
import gzip
import importlib.util
import os
import re

import numpy as np
import pandas as pd
import sklearn
from sklearn.isotonic import IsotonicRegression

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
GLD = os.path.join(P, 'genotypes', 'angsd', 'gl225')
GROUPS = os.path.join(P, 'genotypes', 'angsd', 'c1', 'groups.tsv')
BAMS = os.path.join(P, 'genotypes', 'angsd', 'bams_225.txt')
REGIONS = os.path.join(P, 'data', 'angsd_regions_2Mb.txt')
GFF = '/ru-auth/local/home/asato/scratch/genome/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.gff.gz'
OUT = os.path.join(RES, 'DsuzINV_arrangement_profile')
CACHE = os.path.join(RES, 'cache', 'DsuzINV_inv_glsnps.tsv.gz')
BCACHE = os.path.join(RES, 'cache', 'DsuzINV_baseline_glsnps.tsv.gz')
BASE = {'In(2R)A': ('NC_092082.1', 10_000_001, 14_000_000), 'In(3R)A': ('NC_092080.1', 10_000_001, 14_000_000),
        'In(3R)B': ('NC_092080.1', 10_000_001, 14_000_000), 'In(X)A': ('NC_092084.1', 6_000_001, 8_000_000)}
FLANK = 1_000_000
WIN = 50_000
MIN_IND = 15
MIN_SNP = 20
EDGE = 250_000
ZMIN = 3.0
TAG = {'In(2R)A': 'In2RA', 'In(3R)A': 'In3RA', 'In(3R)B': 'In3RB', 'In(X)A': 'InXA'}

spec = importlib.util.spec_from_file_location('s81', os.path.join(P, 'scripts', '81_inversion_mk_fst_enrichment.py'))
s81 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s81)
LOG = []


def say(s=''):
    print(s, flush=True)
    LOG.append(str(s))


def em_freq(gl, has, iters=50):
    """Copied from script 53: ML minor-allele frequency per site from GLs (sites x flies x 3)."""
    nd = has.sum(1)
    f = np.full(gl.shape[0], 0.2)
    for _ in range(iters):
        pr = np.stack([(1 - f) ** 2, 2 * f * (1 - f), f ** 2], 1)[:, None, :] * gl
        pr /= pr.sum(2, keepdims=True)
        e = ((pr[:, :, 1] + 2 * pr[:, :, 2]) * has).sum(1) / (2 * np.maximum(nd, 1))
        if np.max(np.abs(e - f)) < 1e-6:
            f = e
            break
        f = e
    return f, nd


def inv_table():
    rows = []
    for name, chrom, (l0, l1), (r0, r1) in s81.INV:
        rows.append(dict(inv=name, tag=TAG[name], chrom=chrom, bl=l1, br=r0, start=l1 - FLANK, end=r0 + FLANK))
    return pd.DataFrame(rows)


def read_gl(inv, baseline=False):
    cache = BCACHE if baseline else CACHE
    if os.path.exists(cache):
        say(f'reading cached SNP table {cache}')
        return pd.read_csv(cache, sep='\t')
    G = pd.read_csv(GROUPS, sep='\t')
    bams = [os.path.basename(x.strip()).replace('.bam', '') for x in open(BAMS) if x.strip()]
    idx = {r: i for i, r in enumerate(bams)}
    regs = [x.strip() for x in open(REGIONS) if x.strip()]
    out = []
    for _, v in inv.iterrows():
        grp = {a: np.array([idx[r] for r in G.run[G.group == f'{v.tag}_{a}']]) for a in ('der', 'anc')}
        grp['mixed'] = np.array([idx[r] for r in G.run[G.group == 'mixed']])
        assert all(len(x) == 20 for x in grp.values())
        assert not set(grp['der']) & set(grp['anc'])
        flies = np.unique(np.concatenate(list(grp.values())))  # sorted: usecols returns columns in file order;
        # the mixed group can share flies with the der or anc group of an inversion
        col_of = {fi: k for k, fi in enumerate(flies)}
        chrom, start, end = BASE[v.inv] if baseline else (v.chrom, v.start, v.end)
        for reg in regs:
            c, se = reg.split(':')
            s, e = map(int, se.split('-'))
            if c != chrom or e < start or s > end:
                continue
            f = os.path.join(GLD, reg.replace(':', '_').replace('-', '_') + '.beagle.gz')
            cols = [0, 1, 2] + [3 + 3 * i + k for i in flies for k in range(3)]
            df = pd.read_csv(f, sep='\t', usecols=cols, dtype={0: str})
            hdr = pd.read_csv(f, sep='\t', nrows=0).columns
            assert len(hdr) == 3 + 3 * len(bams)
            pos = df.iloc[:, 0].str.rsplit('_', n=1).str[1].astype(int).values
            assert (df.iloc[:, 0].str.rsplit('_', n=1).str[0] == c).all()
            keep = (pos >= start) & (pos <= end)
            if not keep.any():
                continue
            g3 = df.iloc[keep.nonzero()[0], 3:].values.astype(np.float64).reshape(int(keep.sum()), len(flies), 3)
            t = pd.DataFrame({'inv': v.inv, 'chrom': c, 'pos': pos[keep],
                              'major': df.iloc[keep.nonzero()[0], 1].values, 'minor': df.iloc[keep.nonzero()[0], 2].values})
            for a, ix in grp.items():
                gl = g3[:, [col_of[i] for i in ix], :]
                has = ~(np.abs(gl - 1 / 3).max(2) < 1e-4)
                fr, nd = em_freq(gl, has)
                t[f'x_{a}'] = np.round(fr, 4)
                t[f'nd_{a}'] = nd
            out.append(t)
            print(f'{v.inv} {reg}: {int(keep.sum()):,} SNPs', flush=True)
    t = pd.concat(out, ignore_index=True)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    t.to_csv(cache, sep='\t', index=False)
    return t


def fst_parts(s):
    nD, nA = 2 * s.nd_der, 2 * s.nd_anc
    xD, xA = s.x_der, s.x_anc
    s['num'] = (xD - xA) ** 2 - xD * (1 - xD) / (nD - 1) - xA * (1 - xA) / (nA - 1)
    s['den'] = xD * (1 - xA) + xA * (1 - xD)
    s['hD'] = 2 * xD * (1 - xD) * nD / (nD - 1)
    s['hA'] = 2 * xA * (1 - xA) * nA / (nA - 1)
    return s


def genes():
    rows = []
    with gzip.open(GFF, 'rt') as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            f = line.split('\t')
            if len(f) < 9 or f[2] != 'mRNA':
                continue
            g = re.search(r'gene=([^;]+)', f[8])
            rows.append((f[0], int(f[3]), int(f[4]), g.group(1) if g else ''))
    return pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'symbol']).drop_duplicates()


def main():
    say(f'DsuzINV script 84 (test 1), {pd.Timestamp.now():%Y-%m-%d %H:%M}; numpy {np.__version__}, pandas '
        f'{pd.__version__}, scikit-learn {sklearn.__version__}; window {WIN:,} bp; flank {FLANK:,} bp; MIN_IND {MIN_IND} '
        f'of 20 per group; peaks z >= {ZMIN} and >= {EDGE:,} bp from both breakpoints; no random numbers used')
    inv = inv_table()
    snp = read_gl(inv)
    base = read_gl(inv, baseline=True)
    gff = genes()
    wins, peaks = [], []
    for _, v in inv.iterrows():
        s = fst_parts(snp[(snp.inv == v.inv) & (snp.nd_der >= MIN_IND) & (snp.nd_anc >= MIN_IND)].copy())
        xD, xA = s.x_der, s.x_anc
        s['fixD'] = (xD >= 0.9) & (xA > 0.1) & (xA < 0.9)
        s['fixA'] = (xA >= 0.9) & (xD > 0.1) & (xD < 0.9)
        s['w'] = np.floor((s.pos - v.bl) / WIN).astype(int)
        w = s.groupby('w').agg(snps=('pos', 'size'), num=('num', 'sum'), den=('den', 'sum'), hD=('hD', 'sum'),
                               hA=('hA', 'sum'), fixD=('fixD', 'sum'), fixA=('fixA', 'sum')).reset_index()
        w['inv'] = v.inv
        w['start'] = v.bl + w.w * WIN
        w['end'] = w.start + WIN
        w['mid'] = w.start + WIN // 2
        w['fst'] = w.num / w.den
        w['piD_per_kb'] = w.hD / (WIN / 1000)
        w['piA_per_kb'] = w.hA / (WIN / 1000)
        w['interior'] = (w.start >= v.bl) & (w.end <= v.br)
        w['dist'] = np.where(w.interior, np.minimum(w.mid - v.bl, v.br - w.mid), np.nan)
        w['flank_dist'] = np.where(w.interior, np.nan, np.where(w.mid < v.bl, v.bl - w.mid, w.mid - v.br))
        ok = w.interior & (w.snps >= MIN_SNP)
        iso = IsotonicRegression(increasing=False).fit(w.loc[ok, 'dist'], w.loc[ok, 'fst'])
        w['fit'] = np.where(ok, iso.predict(w['dist'].fillna(0)), np.nan)
        res = w.loc[ok, 'fst'] - w.loc[ok, 'fit']
        mad = 1.4826 * np.median(np.abs(res - np.median(res)))
        w['z'] = (w.fst - w.fit) / mad
        w['candidate'] = ok & (w.dist >= EDGE) & (w.z >= ZMIN)
        wins.append(w)
        # ---- summary
        tot = s.num.sum() / s.den.sum()
        intr = s[(s.pos >= v.bl) & (s.pos <= v.br)]
        say(f'\n== {v.inv} ({v.chrom}:{v.bl:,}-{v.br:,}; {(v.br - v.bl) / 1e6:.2f} Mb): {len(intr):,} interior SNPs, '
            f'{int(ok.sum())} interior windows with >= {MIN_SNP} SNPs; interior FST {intr.num.sum() / intr.den.sum():.3f}; '
            f'whole region with flanks {tot:.3f}; residual MAD-SD {mad:.4f}')
        b = fst_parts(base[(base.inv == v.inv) & (base.nd_der >= MIN_IND) & (base.nd_anc >= MIN_IND)].copy())
        b['w'] = np.floor(b.pos / WIN).astype(int)
        bw = b.groupby('w').agg(snps=('pos', 'size'), num=('num', 'sum'), den=('den', 'sum'))
        bw = bw[bw.snps >= MIN_SNP]
        bf = bw.num / bw.den
        say(f'   baseline (unlinked, {BASE[v.inv][0]}:{BASE[v.inv][1]:,}-{BASE[v.inv][2]:,}; added after the first run): '
            f'{len(b):,} SNPs, FST {b.num.sum() / b.den.sum():.3f}; 50-kb windows ({len(bw)}): median {bf.median():.3f}, '
            f'5th-95th percentile {bf.quantile(0.05):.3f}-{bf.quantile(0.95):.3f}, MAD-SD '
            f'{1.4826 * np.median(np.abs(bf - bf.median())):.4f}; diversity per kb derived group '
            f'{b.hD.sum() / (len(bw) * WIN / 1000):.2f}, ancestral group {b.hA.sum() / (len(bw) * WIN / 1000):.2f}')
        say('   FST by distance from the nearer breakpoint (interior) or from the inversion (flank), ratio of sums:')
        cls = [(0, 250e3), (250e3, 500e3), (500e3, 1e6), (1e6, 2e6), (2e6, 1e9)]
        line = []
        for a, b in cls:
            m = ok & (w.dist >= a) & (w.dist < b)
            if m.sum():
                line.append(f'{a / 1e6:g}-{b / 1e6:g} Mb: {w.num[m].sum() / w.den[m].sum():.3f} ({int(m.sum())} w)'
                            .replace('-1000 Mb', '+'))
        say('   interior ' + '; '.join(line))
        for a, b in [(0, 250e3), (250e3, 1e6)]:
            m = (~w.interior) & (w.flank_dist >= a) & (w.flank_dist < b) & (w.snps >= MIN_SNP)
            if m.sum():
                say(f'   flank {a / 1e6:g}-{b / 1e6:g} Mb outside: FST {w.num[m].sum() / w.den[m].sum():.3f} '
                    f'({int(m.sum())} w); diversity per kb derived {w.hD[m].sum() / (m.sum() * WIN / 1000):.2f}, '
                    f'ancestral {w.hA[m].sum() / (m.sum() * WIN / 1000):.2f}')
        m = ok
        say(f'   interior diversity per kb (sum over GL SNPs of 2x(1-x)): derived {w.hD[m].sum() / (m.sum() * WIN / 1000):.2f}, '
            f'ancestral {w.hA[m].sum() / (m.sum() * WIN / 1000):.2f}')
        say(f'   z of interior windows: n {int(ok.sum())}, max {w.z[ok].max():.2f}, >= 3: {int((w.z[ok] >= 3).sum())}, '
            f'>= 4: {int((w.z[ok] >= 4).sum())}; <= -3: {int((w.z[ok] <= -3).sum())} '
            f'(a normal distribution gives {0.00135 * ok.sum():.2f} windows >= 3)')
        # ---- candidate peaks, merged
        c = w[w.candidate].sort_values('start')
        grp = (c.start != c.end.shift()).cumsum()
        for _, pk in c.groupby(grp):
            a, b = int(pk.start.min()), int(pk.end.max())
            g = gff[(gff.chrom == v.chrom) & (gff.end >= a) & (gff.start <= b)]
            sym = sorted(set(g.symbol))
            top = pk.loc[pk.z.idxmax()]
            peaks.append(dict(inv=v.inv, chrom=v.chrom, start=a, end=b, windows=len(pk), max_z=round(top.z, 2),
                              fst_max=round(top.fst, 4), fit=round(top.fit, 4), dist_kb=round(top.dist / 1000),
                              fixD=int(pk.fixD.sum()), fixA=int(pk.fixA.sum()), n_genes=len(sym),
                              genes=','.join(sym)))
            say(f'   candidate peak {v.chrom}:{a:,}-{b:,} ({len(pk)} w; {top.dist / 1e3:.0f} kb from nearer breakpoint): '
                f'max z {top.z:.2f}, FST {top.fst:.3f} vs profile {top.fit:.3f}; SNPs fixed in derived & 0.1-0.9 in '
                f'ancestral {int(pk.fixD.sum())}, reverse {int(pk.fixA.sum())}; genes ({len(sym)}): '
                f'{", ".join(sym[:15])}{" ..." if len(sym) > 15 else ""}')
        if c.empty:
            say('   no candidate peak')
    W = pd.concat(wins, ignore_index=True)
    cols = ['inv', 'w', 'start', 'end', 'mid', 'interior', 'dist', 'flank_dist', 'snps', 'fst', 'fit', 'z', 'candidate',
            'piD_per_kb', 'piA_per_kb', 'fixD', 'fixA', 'num', 'den']
    W[cols].to_csv(OUT + '_windows.tsv', sep='\t', index=False, float_format='%.5g')
    pd.DataFrame(peaks).to_csv(OUT + '_peaks.tsv', sep='\t', index=False)
    open(OUT + '.log', 'w').write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
