#!/usr/bin/env python3
"""DsuzINV script 33: arrangement frequency from diagnostic SNPs, by distance from the nearest breakpoint.

Question: script 28 gives SNP-based frequencies that are 0.07 closer to 0.5 than the genotype-based value in the South
Korean flies (native range) at 2R and X. Is this attenuation real, and is it caused by gene flux (double crossovers and
gene conversion between arrangements), which is lowest near the breakpoints?
Prediction if gene flux causes it: in native-range samples, SNPs near a breakpoint give estimates further from 0.5 than
interior SNPs, and closer to the genotype-based value; in the US hold-out (same population as most training flies)
there is no such difference.

Method (definitions as script 28, which is not imported because it runs on import):
- Flies (RU_1.0 coordinates): for each hold-out group (South Korea, Europe, random half of the US flies; seed 20261112
  as in script 28, so the US half is the same), diagnostic SNPs and p_ref / p_alt are chosen without the group; per SNP
  f = (p_group - p_ref) / (p_alt - p_ref); median per distance class; compared with the genotype-based frequency of the
  same flies (final calls of script 22; X males haploid). Distance = to the nearer RU_1.0 breakpoint.
- Pools (IsoJpt1.0 coordinates): the lifted diagnostic SNPs of script 28 (results/DsuzINV_diagnostic_snps.tsv.gz)
  and allele counts with the filters of script 28 (base quality >= 20, MAPQ >= 20, flags 0xF00 excluded, depth 10-500).
  Distance = to the nearer IsoJpt1.0 breakpoint. Pools: the four Japanese pools and each finished public pool BAM.
- Distance classes: < 0.5, 0.5-1, 1-2, >= 2 Mb. Medians need >= 20 SNPs. 95% intervals: 1,000 bootstrap resamples of
  250-kb blocks within the class (seed 20261113). Near minus far: near = < 0.5 Mb, far = >= 1 Mb; interval from the
  independent bootstrap replicates of the two classes. The block bootstrap covers SNP-to-SNP variation only, not the
  sampling of chromosomes (same caveat as script 28).

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/33_snp_freq_by_distance.py
Outputs: results/DsuzINV_snp_freq_by_distance.{tsv,log}; per-SNP pool counts
results/DsuzINV_pool_counts_diagnostic.tsv.gz
"""
import gzip
import os

import numpy as np
import pandas as pd
import pysam

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
SNP = os.path.join(P, 'genotypes', 'snp')
IN = 'DsuzINV_'
OUT = os.path.join(RES, 'DsuzINV_')
SEED28, SEED = 20261112, 20261113
NBOOT, BLOCK = 1000, 250_000
CLASSES = [(0, 0.5e6, '<0.5 Mb'), (0.5e6, 1e6, '0.5-1 Mb'), (1e6, 2e6, '1-2 Mb'), (2e6, np.inf, '>=2 Mb')]
INV = {  # label: (dosage file, RU start, RU end, IsoJpt chrom, Iso start, Iso end)
    '2R 7.41-17.59': ('inv_2R', 6_669_704, 16_933_057, 'NC_092081.1', 7_409_839, 17_592_005),
    # In(3R)A RU_1.0 interval: between the junction primer sites (script 59)
    '3 70.69-77.06': ('inv_3R70', 16_302_150, 23_046_243, 'NC_092082.1', 70_692_434, 77_059_511),
    'X 17.94-21.88': ('inv_X', 17_971_194, 21_907_563, 'NC_092084.1', 17_940_962, 21_881_681),
}
POOLS = {p: f'/ru-auth/local/home/asato/scratch/population_polymorphism/reanalysis_20260821/bam_rmdup/{p}.rmdup.bam'
         for p in ['JP-Sap', 'JP-Tok', 'JP-Sap2', 'JP-Kan']}
PUBLIC = {'SRR10260017': 'CN-Bei', 'SRR10260016': 'CN-Lia', 'SRR10260027': 'CN-Nin', 'SRR10260024': 'CN-Shi',
          'SRR10260019': 'ES-Bar'}
for run, name in PUBLIC.items():
    if os.path.exists(os.path.join(P, 'realigned_public', 'done', f'{run}.ok')):
        POOLS[name] = os.path.join(P, 'realigned_public', 'IsoJpt1.0', f'{run}.bam')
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
    return np.array(pos), G


def allele_freqs(G, cols, haploid_mask=None):
    g = G[:, cols].astype(np.int16)
    miss = g == 9
    if haploid_mask is not None:
        hm = haploid_mask[cols][None, :]
        miss = miss | (hm & (g == 1))
        copies = np.where(hm, g // 2, g)
        ploidy = np.where(hm, 1, 2)
    else:
        copies, ploidy = g, np.full(g.shape, 2)
    x = np.where(miss, 0, copies).sum(1)
    n = np.where(miss, 0, ploidy).sum(1)
    return np.divide(x, n, out=np.full(len(g), np.nan), where=n > 0), (~miss).sum(1)


def diagnostic(G, ref_cols, alt_cols):
    p_r, n_r = allele_freqs(G, ref_cols)
    p_a, n_a = allele_freqs(G, alt_cols)
    sel = (n_r >= 5) & (n_a >= 5) & (np.abs(p_a - p_r) >= 0.8)
    return sel, p_r, p_a


def boot_median(f, pos, rng):
    """Median and 1,000 block-bootstrap medians; None if < 20 SNPs."""
    ok = np.isfinite(f)
    f, pos = f[ok], pos[ok]
    if len(f) < 20:
        return np.nan, None, len(f)
    blocks = pos // BLOCK
    ub = np.unique(blocks)
    idx = [np.where(blocks == b)[0] for b in ub]
    boots = np.array([np.median(f[np.concatenate([idx[k] for k in rng.integers(0, len(ub), len(ub))])])
                      for _ in range(NBOOT)])
    return np.median(f), boots, len(f)


def by_class(f, pos, dist, rng, sample, inv, kind, extra):
    rows, store = [], {}
    for lo, hi, lab in CLASSES:
        m = (dist >= lo) & (dist < hi)
        est, boots, n = boot_median(f[m], pos[m], rng)
        store[lab] = (est, boots)
        ci = np.percentile(boots, [2.5, 97.5]) if boots is not None else (np.nan, np.nan)
        rows.append(dict(inversion=inv, sample=sample, kind=kind, distance=lab, f_snp=est, lo=ci[0], hi=ci[1], n_snps=n, **extra))
    far = (dist >= 1e6)
    est_f, boots_f, n_f = boot_median(f[far], pos[far], rng)
    est_n, boots_n = store['<0.5 Mb']
    est_a, boots_a, n_a = boot_median(f, pos, rng)
    rows.append(dict(inversion=inv, sample=sample, kind=kind, distance='>=1 Mb', f_snp=est_f,
                     lo=np.percentile(boots_f, 2.5) if boots_f is not None else np.nan,
                     hi=np.percentile(boots_f, 97.5) if boots_f is not None else np.nan, n_snps=n_f, **extra))
    rows.append(dict(inversion=inv, sample=sample, kind=kind, distance='all', f_snp=est_a,
                     lo=np.percentile(boots_a, 2.5) if boots_a is not None else np.nan,
                     hi=np.percentile(boots_a, 97.5) if boots_a is not None else np.nan, n_snps=n_a, **extra))
    if boots_n is not None and boots_f is not None:
        d = boots_n - boots_f
        rows.append(dict(inversion=inv, sample=sample, kind=kind, distance='near minus far', f_snp=est_n - est_f,
                         lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), n_snps=np.nan, **extra))
    return rows


def fmt(rows):
    d = {r['distance']: r for r in rows}
    parts = []
    for lab in ['<0.5 Mb', '0.5-1 Mb', '1-2 Mb', '>=2 Mb', 'all']:
        r = d[lab]
        parts.append(f'{lab} {r["f_snp"]:.3f} (n {r["n_snps"]})' if np.isfinite(r['f_snp']) else f'{lab} na (n {r["n_snps"]})')
    s = '; '.join(parts)
    if 'near minus far' in d:
        r = d['near minus far']
        s += f'\n      near (<0.5 Mb) minus far (>=1 Mb): {r["f_snp"]:+.3f} [{r["lo"]:+.3f} to {r["hi"]:+.3f}]'
    return s


# ---------------- inputs (as script 28) ----------------
samples = [s.strip() for s in open(os.path.join(SNP, 'samples.txt'))]
fx = {s: i for i, s in enumerate(samples)}
q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run').loc[samples]
male = (q.xa_iso < 0.70).values
female = (q.xa_iso >= 0.90).values
S = pd.read_csv(os.path.join(RES, IN + 'fly_sets.tsv'), sep='\t').set_index('run')
F = pd.read_csv(os.path.join(RES, IN + 'final_genotypes.tsv'), sep='\t')
main = set(S.index[S.in_main])
region = {r: ('USA' if q.loc[r, 'population'].startswith('USA') else
              {'Ireland': 'Europe', 'Italy': 'Europe', 'SouthKorea': 'South Korea', 'Brazil': 'Brazil'}.get(q.loc[r, 'population'], 'lab'))
          for r in samples}
rng28 = np.random.default_rng(SEED28)
usa_main = sorted(r for r in main if region[r] == 'USA')
usa_half = set(rng28.choice(usa_main, len(usa_main) // 2, replace=False))  # first draw of script 28's generator
rng = np.random.default_rng(SEED)
D = pd.read_csv(os.path.join(RES, IN + 'diagnostic_snps.tsv.gz'), sep='\t')
log(f'DsuzINV script 33, {pd.Timestamp.now():%Y-%m-%d %H:%M}; pysam {pysam.__version__}; numpy {np.__version__}; '
    f'seed {SEED} (US half: seed {SEED28}, as script 28); pools: {", ".join(POOLS)}')
rows, counts = [], []

for inv, (dfile, ra, rb, iso, ia, ib) in INV.items():
    is_x = inv.startswith('X')
    log(f'\n== {inv} (length RU_1.0 {(rb - ra) / 1e6:.2f} Mb, IsoJpt1.0 {(ib - ia) / 1e6:.2f} Mb)')
    pos, G = load(dfile)
    u, c = np.unique(pos, return_counts=True)
    keep = np.isin(pos, u[c == 1]) & (pos >= ra) & (pos <= rb)
    pos, G = pos[keep], G[keep]
    fi = F[F.inversion == inv].set_index('run')
    call = fi.final_call
    ok_fly = np.array([(r in main) and ((not is_x) or female[fx[r]]) for r in samples])
    ref_cols = [fx[r] for r in samples if ok_fly[fx[r]] and call[r] == 'ref/ref']
    alt_cols = [fx[r] for r in samples if ok_fly[fx[r]] and call[r] == 'alt/alt']
    dist_ru = np.minimum(pos - ra, rb - pos)
    groups = {'South Korea': [r for r in main if region[r] == 'South Korea'],
              'Europe': [r for r in main if region[r] == 'Europe'],
              'USA, random half': sorted(usa_half)}
    for gname, gl in groups.items():
        gset = set(gl)
        rc = [c_ for c_ in ref_cols if samples[c_] not in gset]
        ac = [c_ for c_ in alt_cols if samples[c_] not in gset]
        s2, pr2, pa2 = diagnostic(G, rc, ac)
        ps, _ = allele_freqs(G[s2], [fx[r] for r in gl], male if is_x else None)
        f = (ps - pr2[s2]) / (pa2[s2] - pr2[s2])
        alt = chrom = 0
        for r in gl:
            cl = call[r]
            if cl == 'uncertain' or (is_x and fi.loc[r, 'exclude']):
                continue
            a_, n_ = {'ref/ref': (0, 2), 'ref/alt': (1, 2), 'alt/alt': (2, 2), 'ref': (0, 1), 'alt': (1, 1)}[cl]
            alt += a_; chrom += n_
        fg = alt / max(chrom, 1)
        rr = by_class(f, pos[s2], dist_ru[s2], rng, f'hold-out: {gname}', inv, 'validation',
                      dict(f_genotypes=fg, chromosomes=chrom))
        rows += rr
        log(f'  hold-out {gname} ({len(gl)} flies; genotype-based {fg:.3f}, {chrom} chromosomes):\n      {fmt(rr)}')

    d = D[D.inversion == inv].copy()
    d['dist'] = np.minimum(d.iso_pos - ia, ib - d.iso_pos)

    def cb(r):
        return (not r.is_unmapped) and r.mapping_quality >= 20 and not (r.flag & 0xF00)

    for pname, bam in POOLS.items():
        bf = pysam.AlignmentFile(bam, 'rb')
        ca, ct = [], []
        for r in d.itertuples():
            A, C, Gc, T = bf.count_coverage(iso, r.iso_pos - 1, r.iso_pos, quality_threshold=20, read_callback=cb)
            x = {'A': A[0], 'C': C[0], 'G': Gc[0], 'T': T[0]}
            ca.append(x[r.alt_base]); ct.append(x[r.alt_base] + x[r.ref_base])
        ca, ct = np.array(ca), np.array(ct)
        counts.append(pd.DataFrame({'inversion': inv, 'pool': pname, 'iso_pos': d.iso_pos.values, 'alt': ca, 'total': ct}))
        use = (ct >= 10) & (ct <= 500)
        ps = np.where(use, ca / np.maximum(ct, 1), np.nan)
        f = (ps - d.p_ref_arr.values) / (d.p_alt_arr.values - d.p_ref_arr.values)
        rr = by_class(f, d.iso_pos.values, d.dist.values, rng, pname, inv, 'pool', {})
        rows += rr
        log(f'  pool {pname}:\n      {fmt(rr)}')

R = pd.DataFrame(rows)
R.to_csv(OUT + 'snp_freq_by_distance.tsv', sep='\t', index=False, float_format='%.4f')
pd.concat(counts).to_csv(OUT + 'pool_counts_diagnostic.tsv.gz', sep='\t', index=False)
with open(OUT + 'snp_freq_by_distance.log', 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
