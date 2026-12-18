#!/usr/bin/env python3
"""DsuzINV script 54: are the SweepFinder2 peaks of the Japanese pools (Sato et al. scan,
../results/F_sweep_peaks.tsv) concentrated at the inversion breakpoints?

Question. The Sato et al. manuscript names two shared D. suzukii sweep peaks (chromosome 3 70.7 and 83.5 Mb); both lie
next to a breakpoint. If such peaks are caused by the history of a young arrangement (one origin, little exchange next to
the breakpoints) and the pools mostly contain derived chromosomes, peaks are expected next to EVERY breakpoint of an
arrangement that is common in the pools, and not where the derived arrangement is rare. Independent sweeps do not predict
this.
Statistic per breakpoint: the largest CLR of any pool peak whose max_pos lies within +-200 kb of the breakpoint, divided
by that pool's threshold for the chromosome class (autosome or X; column 'threshold'); 0 if there is no peak. Null: the
same statistic at 100,000 random positions in collinear sequence of the same class (outside every inversion and more
than 2 Mb from it, at least 200 kb from a sequence end; the first run excluded only 2 Mb around each
breakpoint, so the null included inversion interiors), uniform over base pairs; seed 20261116. P = (1 + number of random
positions with a value >= the observed value) / (1 + 100,000). Joint test: the number of the six autosomal breakpoints
whose value is >= the null 95th percentile, compared with a binomial(6, 0.05) (the six autosomal breakpoints are >= 4.2 Mb
apart, so the six statistics are treated as independent); Fisher's method on the six P values as a second joint test.
Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/54_breakpoint_pool_peaks.py
Second part: the same test in the US groups of script 53 (derived, ancestral, mixed; SweepFinder2 grid).
Outputs: results/DsuzINV_breakpoint_pool_peaks{.log,.tsv,_us_groups.tsv}
"""
import os

import numpy as np
import pandas as pd
import scipy
from scipy import stats

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(P, 'results', 'DsuzINV_breakpoint_pool_peaks')
SEED = 20261116
NRAND = 100_000
HALF = 200_000
PAD = 2_000_000
XCHROM = 'NC_092084.1'
AUTOS = ['NC_092080.1', 'NC_092081.1', 'NC_092082.1']
BP = {'In2RA': ('NC_092081.1', 7_409_839, 17_592_005), 'In3RA': ('NC_092082.1', 70_692_434, 77_059_511),
      'In3RB': ('NC_092082.1', 83_509_369, 87_745_869), 'InXA': (XCHROM, 17_940_962, 21_881_681)}
# derived-arrangement frequency in the pools (JP-Sap, JP-Tok: script 49 R1; JP-Sap2, JP-Kan: scripts 28 / 33,
# 1 - ancestral SNP frequency for 2R, chr 3 and X; In(3R)B: script 36)
FREQ = {'In2RA': 'JP-Sap 0.85, JP-Tok 0.69, JP-Sap2 0.74, JP-Kan 0.73',
        'In3RA': 'JP-Sap 0.86, JP-Tok 0.79, JP-Sap2 0.74, JP-Kan 0.72',
        'In3RB': 'JP-Sap 0.90, JP-Tok 0.84, JP-Sap2 0.74, JP-Kan 0.72',
        'InXA': 'JP-Sap 0.31, JP-Tok 0.38, JP-Sap2 0.42, JP-Kan 0.42'}
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def main():
    pk = pd.read_csv(os.path.join(os.path.dirname(P), 'results', 'F_sweep_peaks.tsv'), sep='\t')
    pk = pk[pk.species == 'Dsuz'].copy()
    assert len(pk) == 2728, len(pk)
    pk['rel'] = pk.max_clr / pk.threshold
    assert (pk.rel >= 1).all()
    fai = pd.read_csv(os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa.fai'), sep='\t', header=None, usecols=[0, 1],
                      names=['chrom', 'len'])
    L = dict(zip(fai.chrom, fai.len))
    bps = [(inv, side, c, x) for inv, (c, a, b) in BP.items() for side, x in (('proximal', a), ('distal', b))]

    def stat(c, x):
        s = pk[(pk.chrom == c) & (pk.max_pos >= x - HALF) & (pk.max_pos <= x + HALF)]
        if len(s) == 0:
            return 0.0, '', np.nan, np.nan
        r = s.loc[s.rel.idxmax()]
        return r.rel, r.pool, r.max_clr, r.max_pos

    rng = np.random.default_rng(SEED)
    null = {}
    for cls, chroms in (('autosome', AUTOS), ('X', [XCHROM])):
        segs = []
        for c in chroms:
            ex = [(a0 - PAD, b0 + PAD) for (cc, a0, b0) in BP.values() if cc == c]   # whole inversion +- 2 Mb
            lo, hi = HALF, L[c] - HALF
            cuts = sorted(ex)
            cur = lo
            for a, b in cuts:
                if a > cur:
                    segs.append((c, cur, min(a, hi)))
                cur = max(cur, b)
            if cur < hi:
                segs.append((c, cur, hi))
        segs = [s for s in segs if s[2] > s[1]]
        w = np.array([s[2] - s[1] for s in segs], float)
        idx = rng.choice(len(segs), NRAND, p=w / w.sum())
        pos = np.array([rng.integers(segs[i][1], segs[i][2]) for i in idx])
        # vectorised per chromosome: max rel of peaks within +-HALF
        vals = np.zeros(NRAND)
        for c in chroms:
            m = np.array([segs[i][0] == c for i in idx])
            if not m.any():
                continue
            q = pk[pk.chrom == c].sort_values('max_pos')
            mp, rv = q.max_pos.values, q.rel.values
            p = pos[m]
            lo_i = np.searchsorted(mp, p - HALF, 'left')
            hi_i = np.searchsorted(mp, p + HALF, 'right')
            v = np.zeros(len(p))
            for j in range(len(p)):
                if hi_i[j] > lo_i[j]:
                    v[j] = rv[lo_i[j]:hi_i[j]].max()
            vals[m] = v
        null[cls] = vals
        log(f'null ({cls}): {NRAND:,} random positions in {w.sum() / 1e6:.1f} Mb collinear sequence; fraction with any peak '
            f'within +-{HALF // 1000} kb {np.mean(vals > 0):.3f}; 95th / 99th percentile of CLR/threshold '
            f'{np.percentile(vals, 95):.2f} / {np.percentile(vals, 99):.2f}')
    rows = []
    log(f'\n== Pool peaks within +-{HALF // 1000} kb of each breakpoint (CLR / pool threshold; largest over the four '
        f'Dsuz pools)')
    for inv, side, c, x in bps:
        cls = 'X' if c == XCHROM else 'autosome'
        rel, pool, clr, mpos = stat(c, x)
        pv = (1 + np.sum(null[cls] >= rel)) / (1 + NRAND) if rel > 0 else 1.0
        rows.append(dict(inversion=inv, side=side, chrom=c, breakpoint=x, cls=cls, rel=rel, pool=pool, max_clr=clr,
                         max_pos=mpos, distance=(mpos - x) if rel > 0 else np.nan, p=pv,
                         above_null95=rel >= np.percentile(null[cls], 95)))
        d = f'{int(mpos - x):+,} bp' if rel > 0 else ''
        log(f'  {inv:6s} {side:8s} {x:>12,}: {rel:5.2f} ({pool} CLR {clr:.1f} at {mpos:,.0f}, {d}); P = {pv:.2g}; '
            f'derived frequency in pools: {FREQ[inv]}')
    R = pd.DataFrame(rows)
    a = R[R.cls == 'autosome']
    k = int(a.above_null95.sum())
    log(f'\nAutosomal breakpoints above the null 95th percentile: {k} of {len(a)}; binomial P(>= {k} | 6, 0.05) = '
        f'{stats.binom.sf(k - 1, len(a), 0.05):.2e}')
    xx = R[R.cls == 'X']
    fs = stats.combine_pvalues(a.p.values, method='fisher')
    log(f'Fisher combination of the six autosomal P values: chi2 = {fs[0]:.1f} (12 df), P = {fs[1]:.2e}')
    log(f'X breakpoints (derived In(X)A frequency 0.31-0.42 in the pools): {int(xx.above_null95.sum())} of {len(xx)} '
        f'above the null 95th percentile')
    R.to_csv(OUT + '.tsv', sep='\t', index=False, float_format='%.5g')

    # Same test in the US groups of script 53 (SweepFinder2 grid of each group; CLR / the group's 99th percentile of
    # collinear grid points of the class; null from random collinear positions of the same group)
    C = pd.read_csv(os.path.join(P, 'results', 'DsuzINV_arrangement_sweeps_grid.tsv.gz'), sep='\t')
    log(f'\n== US groups (script 53 SweepFinder2 grid): largest CLR within +-{HALF // 1000} kb of each breakpoint, divided by'
        f' the group\'s 99th percentile of collinear grid points; P from {NRAND // 5:,} random collinear positions')
    urows = []
    for inv, (c, a, b) in BP.items():
        cls = 'background_X' if c == XCHROM else 'background_A'
        for kind in ('der', 'anc', 'mixed'):
            g = f'{inv}_{kind}' if kind != 'mixed' else 'mixed'
            q = C[C.group == g]
            thr = np.percentile(q[q.part == cls].clr, 99)
            bgp = q[q.part == cls].sort_values(['chrom', 'pos'])
            # null: random collinear grid positions of this class; statistic = max CLR within +-HALF
            pick = bgp.iloc[rng.integers(0, len(bgp), NRAND // 5)]
            nullv = np.empty(len(pick))
            for ch in pick.chrom.unique():
                z = q[q.chrom == ch].sort_values('pos')
                zp, zc = z.pos.values, z.clr.values
                sub = pick[pick.chrom == ch].pos.values
                lo_i = np.searchsorted(zp, sub - HALF, 'left')
                hi_i = np.searchsorted(zp, sub + HALF, 'right')
                nullv[np.where(pick.chrom.values == ch)[0]] = [zc[i:j].max() for i, j in zip(lo_i, hi_i)]
            nullv = nullv / thr
            out = []
            for side, x in (('proximal', a), ('distal', b)):
                z = q[(q.chrom == c) & (q.pos >= x - HALF) & (q.pos <= x + HALF)]
                v = z.clr.max() / thr
                pv = (1 + np.sum(nullv >= v)) / (1 + len(nullv))
                urows.append(dict(inversion=inv, group=g, kind=kind, side=side, breakpoint=x, rel=v,
                                  max_pos=int(z.loc[z.clr.idxmax(), 'pos']), p=pv,
                                  above_null95=v >= np.percentile(nullv, 95)))
                out.append(f'{side} {v:5.2f} (P = {pv:.2g})')
            log(f'  {inv:6s} {kind:6s} 99th pct {thr:6.2f}: ' + '; '.join(out))
    U = pd.DataFrame(urows)
    U.to_csv(OUT + '_us_groups.tsv', sep='\t', index=False, float_format='%.5g')
    for kind in ('der', 'anc', 'mixed'):
        u = U[U.kind == kind]
        log(f'  {kind}: breakpoints above the null 95th percentile {int(u.above_null95.sum())} of {len(u)}; '
            f'binomial P(>= k | {len(u)}, 0.05) = {stats.binom.sf(int(u.above_null95.sum()) - 1, len(u), 0.05):.2e}')
    log(f'numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}; seed {SEED}')
    with open(OUT + '.log', 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
