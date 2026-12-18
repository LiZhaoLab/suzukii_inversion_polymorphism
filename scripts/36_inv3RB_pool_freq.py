#!/usr/bin/env python3
"""DsuzINV script 36: frequency of derived In(3R)B (IsoJpt1.0 3: 83.51-87.75 Mb; RU_1.0 3R 5.46-9.70 Mb)
in the pool-seq samples, from diagnostic SNPs. Same method as script 28 (plan A3b), with the fly genotypes of script 35.

1. Diagnostic SNPs (RU_1.0 coordinates, LabRef SNP calls): training = flies of the main unrelated set (script 24) with
   homozygous In(3R)B calls of script 35 (ref/ref = ancestral, alt/alt = derived); >= 5 flies with data per class and
   |p_der - p_anc| >= 0.8.
2. f_derived per SNP = (p_sample - p_anc) / (p_der - p_anc); median over SNPs; 95% interval from 1,000 bootstrap
   resamples of 250-kb blocks (SNP-to-SNP variation only; sampling of chromosomes not included). Seed 20261113.
3. Hold-out check (as script 28): SNPs chosen without South Korea, Europe, or a random half of the US flies (half drawn
   with seed 20261112, the first draw, as in script 28); compared with the call-based frequency of the same flies.
4. Lift to IsoJpt1.0: 121-bp RU_1.0 flank, bwa-mem2 to IsoJpt1.0; primary, MAPQ >= 30, NM <= 4, centre base aligned,
   on NC_092082.1 inside 83,509,369-87,745,869, IsoJpt1.0 base = REF or ALT (strand-corrected).
5. Pools: allele counts as script 28 (base quality >= 20, MAPQ >= 20, flags 0xF00 excluded, depth 10-500).
   The four Japanese pools and the finished public pools (4 Chinese, Barcelona).
Also reported: per-SNP estimates by distance from the nearer breakpoint (< 0.5 Mb vs >= 1 Mb), as script 33.

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/36_inv3RB_pool_freq.py
Outputs: results/DsuzINV_inv3RB_pool_freq.{tsv,log}, results/DsuzINV_inv3RB_pool_diagnostic_snps.tsv.gz
"""
import gzip
import io
import os
import subprocess

import numpy as np
import pandas as pd
import pysam

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
SNP = os.path.join(P, 'genotypes', 'snp')
OUT = os.path.join(RES, 'DsuzINV_')
SEED, SEED28 = 20261113, 20261112
NBOOT, BLOCK, FLANK = 1000, 250_000, 60
VCF = os.path.join(P, 'WGS_Data_Suzukii', 'LabRefGenomeFiles', 'LabRef', 'FinalVariants_Redo_snps.vcf.gz')
BCF = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin/bcftools'
BWA = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/align/bin/bwa-mem2'
ISO_FA = os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa')
RU_FA = os.path.join(P, 'data', 'ref', 'LabRef_RU1names.fa')
TMP = os.path.join(P, 'results', 'tmp_36')
PTG, RU, RA, RB = 'ptg000011l_path_1', 'NC_089022.1', 5_460_974, 9_701_264
ISO, IA, IB = 'NC_092082.1', 83_509_369, 87_745_869
POOLS = {p: f'/ru-auth/local/home/asato/scratch/population_polymorphism/reanalysis_20260821/bam_rmdup/{p}.rmdup.bam'
         for p in ['JP-Sap', 'JP-Tok', 'JP-Sap2', 'JP-Kan']}
PUBLIC = {'SRR10260017': 'CN-Bei', 'SRR10260016': 'CN-Lia', 'SRR10260027': 'CN-Nin', 'SRR10260024': 'CN-Shi',
          'SRR10260019': 'ES-Bar'}
for run, name in PUBLIC.items():
    if os.path.exists(os.path.join(P, 'realigned_public', 'done', f'{run}.ok')):
        POOLS[name] = os.path.join(P, 'realigned_public', 'IsoJpt1.0', f'{run}.bam')
COMP = str.maketrans('ACGT', 'TGCA')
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


def freq(G, cols):
    g = G[:, cols].astype(np.int16)
    miss = g == 9
    x = np.where(miss, 0, g).sum(1)
    n = 2 * (~miss).sum(1)
    return np.divide(x, n, out=np.full(len(g), np.nan), where=n > 0), (~miss).sum(1)


def diagnostic(G, anc, der):
    pa, na = freq(G, anc)
    pd_, nd = freq(G, der)
    return (na >= 5) & (nd >= 5) & (np.abs(pd_ - pa) >= 0.8), pa, pd_


def estimate(f, pos, rng):
    ok = np.isfinite(f)
    f, pos = f[ok], pos[ok]
    if len(f) < 20:
        return np.nan, np.nan, np.nan, len(f)
    blocks = pos // BLOCK
    ub = np.unique(blocks)
    idx = [np.where(blocks == b)[0] for b in ub]
    boots = [np.median(f[np.concatenate([idx[k] for k in rng.integers(0, len(ub), len(ub))])]) for _ in range(NBOOT)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return np.median(f), lo, hi, len(f)


samples = [s.strip() for s in open(os.path.join(SNP, 'samples.txt'))]
fx = {s: i for i, s in enumerate(samples)}
q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run').loc[samples]
S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run')
B = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t').set_index('run').loc[samples]
call = B.inv3RB_call
main = set(S.index[S.in_main])
region = {r: ('USA' if q.loc[r, 'population'].startswith('USA') else
              {'Ireland': 'Europe', 'Italy': 'Europe', 'SouthKorea': 'South Korea', 'Brazil': 'Brazil'}.get(q.loc[r, 'population'], 'lab'))
          for r in samples}
rng28 = np.random.default_rng(SEED28)
usa_main = sorted(r for r in main if region[r] == 'USA')
usa_half = set(rng28.choice(usa_main, len(usa_main) // 2, replace=False))
rng = np.random.default_rng(SEED)
log(f'DsuzINV script 36, {pd.Timestamp.now():%Y-%m-%d %H:%M}; pysam {pysam.__version__}; numpy {np.__version__}; '
    f'seed {SEED}; pools: {", ".join(POOLS)}')

pos, G = load('inv_3R83')
u, c = np.unique(pos, return_counts=True)
keep = np.isin(pos, u[c == 1]) & (pos >= RA) & (pos <= RB)
pos, G = pos[keep], G[keep]
anc = [fx[r] for r in samples if r in main and call[r] == 'ref/ref']
der = [fx[r] for r in samples if r in main and call[r] == 'alt/alt']
sel, pa, pd_ = diagnostic(G, anc, der)
log(f'\n== In(3R)B: {len(pos):,} SNPs inside; training anc/anc {len(anc)}, der/der {len(der)} (main set, script 35 calls); '
    f'diagnostic SNPs {sel.sum():,}')
rows = []
dist_ru = np.minimum(pos - RA, RB - pos)
for gname, gl in {'South Korea': [r for r in main if region[r] == 'South Korea'],
                  'Europe': [r for r in main if region[r] == 'Europe'], 'USA, random half': sorted(usa_half)}.items():
    gset = set(gl)
    s2, pa2, pd2 = diagnostic(G, [c_ for c_ in anc if samples[c_] not in gset], [c_ for c_ in der if samples[c_] not in gset])
    ps, _ = freq(G[s2], [fx[r] for r in gl])
    f = (ps - pa2[s2]) / (pd2[s2] - pa2[s2])
    est, lo, hi, n = estimate(f, pos[s2], rng)
    near = estimate(f[dist_ru[s2] < 5e5], pos[s2][dist_ru[s2] < 5e5], rng)[0]
    far = estimate(f[dist_ru[s2] >= 1e6], pos[s2][dist_ru[s2] >= 1e6], rng)[0]
    cl = [call[r] for r in gl if call[r] in ('ref/ref', 'ref/alt', 'alt/alt')]
    fg = sum({'ref/ref': 0, 'ref/alt': 1, 'alt/alt': 2}[x] for x in cl) / max(2 * len(cl), 1)
    log(f'  hold-out {gname:<17} ({len(gl)} flies): SNP estimate {est:.3f} [{lo:.3f}-{hi:.3f}] from {n:,} SNPs '
        f'(near < 0.5 Mb {near:.3f}, far >= 1 Mb {far:.3f}); call-based {fg:.3f} ({2 * len(cl)} chromosomes)')
    rows.append(dict(sample=f'hold-out: {gname}', kind='validation', f_derived=est, lo=lo, hi=hi, n_snps=n, near=near,
                     far=far, f_calls=fg, chromosomes=2 * len(cl)))

# ---- lift ----
os.makedirs(TMP, exist_ok=True)
dpos = pos[sel]
tgt = os.path.join(TMP, 'inv_3R83.targets.tsv')
pd.DataFrame({'c': PTG, 'p': dpos}).to_csv(tgt, sep='\t', header=False, index=False)
env = dict(os.environ); env.pop('LD_LIBRARY_PATH', None)
out = subprocess.run([BCF, 'query', '-T', tgt, '-r', f'{PTG}:{RA}-{RB}', '-i', 'TYPE="snp"', '-f', '%POS\t%REF\t%ALT\n', VCF],
                     capture_output=True, text=True, env=env, check=True).stdout
ra_tab = pd.read_csv(io.StringIO(out), sep='\t', header=None, names=['pos', 'ref', 'alt'])
ra_tab = ra_tab[~ra_tab.pos.duplicated(keep=False)].set_index('pos')
fa = pysam.FastaFile(RU_FA)
fq = os.path.join(TMP, 'inv_3R83.flanks.fa')
with open(fq, 'w') as fh:
    for p_ in dpos:
        if p_ in ra_tab.index:
            seq = fa.fetch(RU, p_ - 1 - FLANK, p_ + FLANK).upper()
            if len(seq) == 2 * FLANK + 1 and seq[FLANK] == ra_tab.loc[p_, 'ref']:
                fh.write(f'>{p_}\n{seq}\n')
sam = os.path.join(TMP, 'inv_3R83.flanks.sam')
subprocess.run([BWA, 'mem', '-t', '2', ISO_FA, fq], stdout=open(sam, 'w'), stderr=subprocess.DEVNULL, env=env, check=True)
isofa = pysam.FastaFile(ISO_FA)
lift = {}
for a in pysam.AlignmentFile(sam, 'r'):
    if a.is_unmapped or a.is_secondary or a.is_supplementary or a.mapping_quality < 30:
        continue
    if a.reference_name != ISO or a.get_tag('NM') > 4:
        continue
    cpos = [rp for qp, rp in a.get_aligned_pairs(matches_only=True) if qp == FLANK]
    if not cpos:
        continue
    ip = cpos[0] + 1
    if not (IA <= ip <= IB):
        continue
    rp_ = int(a.query_name)
    rb_, ab_ = ra_tab.loc[rp_, 'ref'], ra_tab.loc[rp_, 'alt']
    if a.is_reverse:
        rb_, ab_ = rb_.translate(COMP), ab_.translate(COMP)
    if isofa.fetch(ISO, ip - 1, ip).upper() not in (rb_, ab_):
        continue
    lift[rp_] = (ip, rb_, ab_)
di = np.where(sel)[0]
D = pd.DataFrame({'ru_pos': pos[di], 'p_anc': pa[di], 'p_der': pd_[di]})
D['iso_pos'] = D.ru_pos.map(lambda x: lift.get(x, (np.nan,))[0])
D['ref_base'] = D.ru_pos.map(lambda x: lift.get(x, (None, None))[1])
D['alt_base'] = D.ru_pos.map(lambda x: lift.get(x, (None, None, None))[2])
D = D.dropna(subset=['iso_pos'])
D['iso_pos'] = D.iso_pos.astype(int)
D = D[~D.iso_pos.duplicated(keep=False)]
D['dist'] = np.minimum(D.iso_pos - IA, IB - D.iso_pos)
log(f'  lifted to IsoJpt1.0 {ISO}: {len(D):,} of {sel.sum():,} diagnostic SNPs')


def cb(r):
    return (not r.is_unmapped) and r.mapping_quality >= 20 and not (r.flag & 0xF00)


for pname, bam in POOLS.items():
    bf = pysam.AlignmentFile(bam, 'rb')
    ca, ct = [], []
    for r in D.itertuples():
        A, C, Gc, T = bf.count_coverage(ISO, r.iso_pos - 1, r.iso_pos, quality_threshold=20, read_callback=cb)
        x = {'A': A[0], 'C': C[0], 'G': Gc[0], 'T': T[0]}
        ca.append(x[r.alt_base]); ct.append(x[r.alt_base] + x[r.ref_base])
    ca, ct = np.array(ca), np.array(ct)
    use = (ct >= 10) & (ct <= 500)
    ps = np.where(use, ca / np.maximum(ct, 1), np.nan)
    f = (ps - D.p_anc.values) / (D.p_der.values - D.p_anc.values)
    est, lo, hi, n = estimate(f, D.iso_pos.values, rng)
    nm_ = D.dist.values < 5e5
    fm_ = D.dist.values >= 1e6
    near = estimate(f[nm_], D.iso_pos.values[nm_], rng)[0]
    far = estimate(f[fm_], D.iso_pos.values[fm_], rng)[0]
    log(f'  pool {pname:<8}: f_derived {est:.3f} [{lo:.3f}-{hi:.3f}] from {n:,} SNPs (near < 0.5 Mb {near:.3f}, far >= 1 Mb '
        f'{far:.3f}); median depth {np.median(ct[use]):.0f}')
    rows.append(dict(sample=pname, kind='pool', f_derived=est, lo=lo, hi=hi, n_snps=n, near=near, far=far,
                     median_depth=float(np.median(ct[use]))))
pd.DataFrame(rows).to_csv(OUT + 'inv3RB_pool_freq.tsv', sep='\t', index=False, float_format='%.4f')
D.to_csv(OUT + 'inv3RB_pool_diagnostic_snps.tsv.gz', sep='\t', index=False, float_format='%.4f')
with open(OUT + 'inv3RB_pool_freq.log', 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
