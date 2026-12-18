"""Load and validate data for the manuscript figures drawn by script 98."""
import gzip
import os

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
INVS = ['In(2R)A', 'In(3R)A', 'In(3R)B', 'In(X)A']


def s45():
    """Functions of script 45 (fly lists, final calls) without running it."""
    f = os.path.join(P, 'scripts', '45_phase1_followup.py')
    ns = {'__file__': f, '__name__': 's45'}
    exec(compile(open(f).read(), f, 'exec'), ns)
    return ns


def freq_table():
    """Derived-arrangement frequencies (S4 Table sources): results/DsuzINV_frequencies_unrelated.tsv,
    results/DsuzINV_inv3RB_frequencies.tsv, results/DsuzINV_snp_freq_by_distance.tsv (pools,
    'all'; ancestral), results/DsuzINV_inv3RB_pool_freq.tsv, Chengdu: 0 of 18 (script 37; Wilson)."""
    U = pd.read_csv(os.path.join(RES, 'DsuzINV_frequencies_unrelated.tsv'), sep='\t')
    U = U[U.set == 'main']
    B = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_frequencies.tsv'), sep='\t').set_index('group')
    Pq = pd.read_csv(os.path.join(RES, 'DsuzINV_snp_freq_by_distance.tsv'), sep='\t')
    Pq = Pq[(Pq.kind == 'pool') & (Pq.distance == 'all')]
    PB = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_pool_freq.tsv'), sep='\t').set_index('sample')
    lab = {'In(2R)A': '2R 7.41-17.59', 'In(3R)A': '3 70.69-77.06', 'In(X)A': 'X 17.94-21.88'}
    rows = []

    def ind(group, name, region):
        v = {}
        for n in INVS:
            if n == 'In(3R)B':
                r = B.loc[group]; v[n] = (r.f_derived, r.lo, r.hi)
            else:
                r = U[(U.group == group) & (U.inversion == lab[n])].iloc[0]
                v[n] = (1 - r.f_alt_em, 1 - r.pl_hi, 1 - r.pl_lo)
        rows.append(dict(name=name, region=region, kind='flies', **v))

    def pool(sample, name, region):
        v = {}
        for n in INVS:
            if n == 'In(3R)B':
                r = PB.loc[sample]; v[n] = (r.f_derived, r.lo, r.hi)
            else:
                r = Pq[(Pq['sample'] == sample) & (Pq.inversion == lab[n])].iloc[0]
                v[n] = (1 - r.f_snp, 1 - r.hi, 1 - r.lo)
        rows.append(dict(name=name, region=region, kind='pool', **v))

    rows.append(dict(name='Chengdu (9 flies)', region='China', kind='flies', **{n: (0.0, 0.0, 0.176) for n in INVS}))
    for s_, nm in [('CN-Bei', 'Beijing'), ('CN-Lia', 'Liaoyuan'), ('CN-Nin', 'Ningbo'), ('CN-Shi', 'Shiping')]:
        pool(s_, f'{nm} (pool)', 'China')
    for s_, nm in [('JP-Sap', 'Sapporo 2014'), ('JP-Tok', 'Tokyo 2016'), ('JP-Sap2', 'Sapporo 2019'),
                   ('JP-Kan', 'Kanazawa 2019')]:
        pool(s_, f'{nm} (pool)', 'Japan and South Korea')
    ind('South Korea', 'South Korea (8 flies)', 'Japan and South Korea')
    ind('USA', 'United States (154 flies)', 'Americas')
    ind('Brazil', 'Brazil (5 flies)', 'Americas')
    ind('Europe', 'Ireland, Italy (6 flies)', 'Europe')
    pool('ES-Bar', 'Barcelona (pool)', 'Europe')
    T = pd.DataFrame(rows)
    # Check selected derived frequencies against S4 Table.
    chk = {('United States (154 flies)', 'In(2R)A'): 0.488, ('South Korea (8 flies)', 'In(X)A'): 0.297,
           ('Sapporo 2014 (pool)', 'In(3R)B'): 0.901, ('Ningbo (pool)', 'In(2R)A'): 0.114,
           ('Barcelona (pool)', 'In(3R)A'): 0.313}
    for (nm, n), val in chk.items():
        observed = T.set_index('name').loc[nm, n][0]
        if not abs(observed - val) < 0.0011:
            raise ValueError(f'{nm}, {n}: observed {observed:.4f}, expected {val:.3f} in S4 Table. '
                             'Check input versions and diagnostic SNP intervals.')
    return T


def s5_null():
    """Per-SNP China-Japan differences at frequency-matched collinear SNPs, recomputed from the cached counts of
    script 42 (results/tmp_42) with its depth and SNP filters; summaries are checked against
    results/DsuzINV_origin_pools_invdiff.tsv (primary set)."""
    src = os.path.join(P, 'scripts', '42_origin_pool_tests.py')
    ns = {'__file__': src, '__name__': 's42'}
    exec(compile(open(src).read(), src, 'exec'), ns)
    NAMES, WINDOWS, REGIONS, WIN, wfile = ns['NAMES'], ns['WINDOWS'], ns['REGIONS'], ns['WIN'], ns['wfile']
    dep = {cls: [[] for _ in NAMES] for cls in REGIONS}
    for cls, chrom, ws in WINDOWS:
        d = np.load(wfile(chrom, ws))['cnt'].astype(np.int64).sum(1)
        for j in range(len(NAMES)):
            dep[cls][j].append(d[j])
    lim = {}
    for cls in REGIONS:
        for j in range(len(NAMES)):
            d = np.concatenate(dep[cls][j]); cov = d[d > 0]
            lim[(cls, j)] = (max(10, int(np.percentile(cov, 5))), int(np.percentile(cov, 99)))
    xs, cl = [], []
    for cls, chrom, ws in WINDOWS:
        cnt = np.load(wfile(chrom, ws))['cnt'].astype(np.int64)
        d = cnt.sum(1)
        ok = np.ones(WIN, bool)
        for j in range(len(NAMES)):
            lo, hi = lim[(cls, j)]
            ok &= (d[j] >= lo) & (d[j] <= hi)
        tot = cnt.sum(0)
        order = np.argsort(-tot, axis=0, kind='stable')
        a1, a2 = order[0], order[1]
        idx = np.arange(WIN)
        m1, m2 = tot[a1, idx], tot[a2, idx]
        third = tot.sum(0) - m1 - m2
        ii = np.where(ok & (m2 >= 4) & (third <= 0.01 * tot.sum(0)))[0]
        if ii.size == 0:
            continue
        minor = cnt[:, a2[ii], ii]; major = cnt[:, a1[ii], ii]
        xs.append((minor / (minor + major)).T); cl += [cls] * ii.size
    x = np.vstack(xs); cl = np.array(cl)
    ref = pd.read_csv(os.path.join(RES, 'DsuzINV_origin_pools_invdiff.tsv'), sep='\t')
    ref = ref[ref.set == 'primary: JP-Sap, JP-Tok'].set_index('inversion')
    out = {}
    for n in INVS:
        r = ref.loc[n]
        if n == 'In(3R)A' and (r.n_matched != 28156 or round(r.D, 2) != 0.81):
            raise ValueError('In(3R)A does not match Fig 3. Check the RU_1.0 interval and rerun scripts 28, 33 and 42.')
        s = cl == ('X' if n == 'In(X)A' else 'autosome')
        xj = x[s][:, [NAMES.index(p) for p in ['JP-Sap', 'JP-Tok']]].mean(1)
        xc = x[s][:, [NAMES.index(p) for p in ['CN-Bei', 'CN-Lia', 'CN-Nin', 'CN-Shi']]].mean(1)
        ms = (xj + xc) / 2
        mt = np.abs(np.minimum(ms, 1 - ms) - r.folded_mean) <= 0.05
        Ds = np.abs(xj - xc)[mt]
        assert Ds.size == r.n_matched and abs(Ds.max() - r.snp_D_max) < 1e-4 and abs(np.median(Ds) - r.snp_D_median) < 1e-4, n
        out[n] = Ds
        out[n + '_D'] = np.array([r.D])
    return out


def diag_positions():
    """Diagnostic SNPs of all homozygous flies (script 20 definition: |p(alt) - p(ref)| >= 0.8, >= 3 flies per class;
    junction calls of script 14; X females), RU_1.0 coordinates; counts checked against the script 20 log
    (1,689; 2,806; 17,944). In(3R)B: results/DsuzINV_inv3RB_diagnostic_snps.tsv.gz (2,343; script 35)."""
    SNP = os.path.join(P, 'genotypes', 'snp')
    samples = [s_.strip() for s_ in open(os.path.join(SNP, 'samples.txt'))]
    q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run').loc[samples]
    sex = np.where(q.xa_iso < 0.70, 'male', np.where(q.xa_iso >= 0.90, 'female', 'unclear'))
    G14 = pd.read_csv(os.path.join(RES, 'DsuzINV_lewald_genotypes.tsv'), sep='\t')
    DOS = {'ref/ref': 0, 'ref/alt': 1, 'alt/alt': 2, 'ref': 0, 'alt': 2}
    REG = {'In(2R)A': ('inv_2R', '2R 7.41-17.59', 6_669_704, 16_933_057, 1689),
           # In(3R)A RU_1.0 interval: between the junction primer sites (script 59)
           'In(3R)A': ('inv_3R70', '3 70.69-77.06', 16_302_150, 23_046_243, 2806),
           'In(X)A': ('inv_X', 'X 17.94-21.88', 17_971_194, 21_907_563, 17944)}
    out = {}
    for n, (name, lab, a, b, expect) in REG.items():
        pos, rows = [], []
        with gzip.open(os.path.join(SNP, f'{name}.dos.gz'), 'rt') as fh:
            for line in fh:
                u, v = line.rstrip('\n').split('\t'); pos.append(int(u)); rows.append(v)
        G = (np.frombuffer(''.join(rows).encode(), dtype=np.uint8).reshape(len(rows), -1) - 48).astype(np.int8)
        pos = np.array(pos)
        g = G14[G14.inversion == lab].set_index('run').loc[samples]
        d = g.call.map(DOS).astype(float).values
        if lab.startswith('X'):
            d = np.where(sex == 'female', d, np.nan)
        inside = (pos >= a) & (pos <= b)
        gi = G[inside].astype(np.float32); gi[gi == 9] = np.nan
        h0, h2 = np.where(d == 0)[0], np.where(d == 2)[0]
        n0 = np.isfinite(gi[:, h0]).sum(1); n2 = np.isfinite(gi[:, h2]).sum(1)
        p0 = np.nansum(gi[:, h0], 1) / (2 * np.maximum(n0, 1)); p2 = np.nansum(gi[:, h2], 1) / (2 * np.maximum(n2, 1))
        sel = (np.abs(p2 - p0) >= 0.8) & (n0 >= 3) & (n2 >= 3)
        assert sel.sum() == expect, (n, sel.sum())
        out[n] = (pos[inside][sel] - a) / (b - a)
    Bd = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_diagnostic_snps.tsv.gz'), sep='\t')
    assert len(Bd) == 2343
    out['In(3R)B'] = (Bd.ru_pos.values - 5_460_974) / (9_701_264 - 5_460_974)
    return out
