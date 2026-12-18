#!/usr/bin/env python3
"""DsuzINV script 28: arrangement frequencies in pool-seq samples from arrangement-diagnostic SNPs (plan
A3b). This estimate does not use junction reads, so it is free of the unequal pair detection and of the 2R 3to3 error
found by script 22.

1. Diagnostic SNPs (RU_1.0 coordinates, LabRef SNP calls of script 19): training flies = unrelated wild flies (script 24,
   in_main) homozygous by the final calls of script 22 (X: females only). Diagnostic: >= 5 training flies with data in
   each class and |p_alt - p_ref| >= 0.8, where p_alt / p_ref = frequency of the VCF ALT allele on chromosomes of the
   alt (ancestral) / ref (IsoJpt1.0) arrangement.
2. Estimator per SNP: f = (p_sample - p_ref) / (p_alt - p_ref), not truncated; per sample the median over SNPs. 95%
   interval: 1,000 bootstrap resamples of 250-kb blocks of SNPs (seed 20261112). The estimator assumes that the
   within-arrangement allele frequencies of the training flies (mostly USA) also hold in the sample.
3. Validation of that assumption (hold-out): diagnostic SNPs and p_alt / p_ref chosen without the flies of group G; f
   estimated from the pooled genotype dosages of G (a "pseudo-pool"); compared with the genotype-based frequency of the
   same flies. G = South Korea (native range), Europe, and a random half of the US flies (seed 20261112).
4. Coordinates: 121-bp RU_1.0 sequence centred on each diagnostic SNP (LabRef_RU1names.fa) mapped with bwa-mem2 2.2.1
   to IsoJpt1.0; kept if primary, MAPQ >= 30, NM <= 4, the centre base aligned, on the expected IsoJpt1.0 chromosome
   and inside the IsoJpt1.0 inversion interval, and the IsoJpt1.0 base equals REF or ALT (strand-corrected).
5. Pools: allele counts at the IsoJpt1.0 positions (pysam count_coverage; base quality >= 20; reads with MAPQ >= 20, not
   duplicate, secondary, supplementary or QC-failed); SNPs with depth 10-500 used. Pools: the four Japanese pools
   (A. Sato, bam_rmdup) and any finished BAM of campaign dsuzinv_public_native (realigned_public/IsoJpt1.0).

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/28_pool_snp_frequencies.py
Outputs: results/DsuzINV_pool_snp_freq.{tsv,log}, results/DsuzINV_diagnostic_snps.tsv.gz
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
TAG = 'DsuzINV_'
SEED = 20261112
NBOOT = 1000
BLOCK = 250_000
FLANK = 60
VCF = os.path.join(P, 'WGS_Data_Suzukii', 'LabRefGenomeFiles', 'LabRef', 'FinalVariants_Redo_snps.vcf.gz')
BCF = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin/bcftools'
BWA = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/align/bin/bwa-mem2'
ISO_FA = os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa')
RU_FA = os.path.join(P, 'data', 'ref', 'LabRef_RU1names.fa')
TMP = os.path.join(P, 'results', 'tmp_28')
INV = {  # label: (dosage file, ptg contig, RU_1.0 name, RU start, RU end, IsoJpt chrom, Iso start, Iso end)
    '2R 7.41-17.59': ('inv_2R', 'ptg000010l_path_1', 'NC_089020.1', 6_669_704, 16_933_057, 'NC_092081.1', 7_409_839, 17_592_005),
    # In(3R)A RU_1.0 interval: between the junction primer sites (script 59)
    '3 70.69-77.06': ('inv_3R70', 'ptg000011l_path_1', 'NC_089022.1', 16_302_150, 23_046_243, 'NC_092082.1', 70_692_434, 77_059_511),
    'X 17.94-21.88': ('inv_X', 'ptg000004l_path_1', 'NC_089024.1', 17_971_194, 21_907_563, 'NC_092084.1', 17_940_962, 21_881_681),
}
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


def allele_freqs(G, cols, haploid_mask=None):
    """ALT-allele frequency and number of flies with data over columns cols. Males' X (haploid_mask True): 0 -> 0,
    2 -> 1 copy of 1 chromosome, 1 -> missing."""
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


def estimate(p_s, p_r, p_a, pos, rng, nboot=NBOOT):
    f = (p_s - p_r) / (p_a - p_r)
    ok = np.isfinite(f)
    f, pos = f[ok], pos[ok]
    if len(f) < 20:
        return np.nan, np.nan, np.nan, len(f)
    blocks = pos // BLOCK
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    boots = []
    for _ in range(nboot):
        pick = rng.choice(ub, len(ub), replace=True)
        boots.append(np.median(np.concatenate([f[idx[b]] for b in pick])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return np.median(f), lo, hi, len(f)


# ---------------- inputs ----------------
samples = [s.strip() for s in open(os.path.join(SNP, 'samples.txt'))]
fx = {s: i for i, s in enumerate(samples)}
q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run').loc[samples]
male = (q.xa_iso < 0.70).values
female = (q.xa_iso >= 0.90).values
S = pd.read_csv(os.path.join(RES, TAG + 'fly_sets.tsv'), sep='\t').set_index('run')
F = pd.read_csv(os.path.join(RES, TAG + 'final_genotypes.tsv'), sep='\t')
FR = pd.read_csv(os.path.join(RES, TAG + 'frequencies_unrelated.tsv'), sep='\t')
main = set(S.index[S.in_main])
region = {r: ('USA' if q.loc[r, 'population'].startswith('USA') else
              {'Ireland': 'Europe', 'Italy': 'Europe', 'SouthKorea': 'South Korea', 'Brazil': 'Brazil'}.get(q.loc[r, 'population'], 'lab'))
          for r in samples}
rng = np.random.default_rng(SEED)
usa_main = sorted(r for r in main if region[r] == 'USA')
usa_half = set(rng.choice(usa_main, len(usa_main) // 2, replace=False))
log(f'DsuzINV script 28, {pd.Timestamp.now():%Y-%m-%d %H:%M}; pysam {pysam.__version__}; numpy {np.__version__}; '
    f'seed {SEED}; pools: {", ".join(POOLS)}')
os.makedirs(TMP, exist_ok=True)
out_rows, diag_rows = [], []

for inv, (dfile, ptg, ru, ra, rb, iso, ia, ib) in INV.items():
    is_x = inv.startswith('X')
    pos, G = load(dfile)
    # positions that occur once only (split multi-allelic records would repeat a position)
    u, c = np.unique(pos, return_counts=True)
    keep = np.isin(pos, u[c == 1]) & (pos >= ra) & (pos <= rb)
    pos, G = pos[keep], G[keep]
    fi = F[F.inversion == inv].set_index('run')
    call = fi.final_call
    ok_fly = np.array([(r in main) and ((not is_x) or female[fx[r]]) for r in samples])
    ref_cols = [fx[r] for r in samples if ok_fly[fx[r]] and call[r] == 'ref/ref']
    alt_cols = [fx[r] for r in samples if ok_fly[fx[r]] and call[r] == 'alt/alt']
    sel, p_r, p_a = diagnostic(G, ref_cols, alt_cols)
    log(f'\n== {inv}: {len(pos):,} SNPs inside (unique positions); training ref/ref {len(ref_cols)}, alt/alt '
        f'{len(alt_cols)}; diagnostic SNPs {sel.sum():,}')

    # ---- hold-out validation ----
    groups = {'South Korea': [r for r in main if region[r] == 'South Korea'],
              'Europe': [r for r in main if region[r] == 'Europe'],
              'USA, random half': sorted(usa_half)}
    for gname, gl in groups.items():
        gset = set(gl)
        rc = [c_ for c_ in ref_cols if samples[c_] not in gset]
        ac = [c_ for c_ in alt_cols if samples[c_] not in gset]
        s2, pr2, pa2 = diagnostic(G, rc, ac)
        gcols = [fx[r] for r in gl]
        hm = male if is_x else None
        ps, ns = allele_freqs(G[s2], gcols, hm)
        est, lo, hi, nsnp = estimate(ps, pr2[s2], pa2[s2], pos[s2], rng, nboot=300)
        # genotype-based frequency of the same flies (final calls; X males haploid)
        alt = chrom = 0
        for r in gl:
            cl = call[r]
            if cl == 'uncertain' or (is_x and fi.loc[r, 'exclude']):
                continue
            a_, n_ = {'ref/ref': (0, 2), 'ref/alt': (1, 2), 'alt/alt': (2, 2), 'ref': (0, 1), 'alt': (1, 1)}[cl]
            alt += a_; chrom += n_
        log(f'  hold-out {gname:<17} ({len(gl)} flies): SNP estimate {est:.3f} [{lo:.3f}-{hi:.3f}] from {nsnp:,} SNPs '
            f'(diagnostic without these flies: {s2.sum():,}); genotype-based {alt / max(chrom, 1):.3f} ({chrom} chromosomes)')
        out_rows.append(dict(inversion=inv, sample=f'hold-out: {gname}', kind='validation', f_snp=est, lo=lo, hi=hi,
                             n_snps=nsnp, f_genotypes=alt / max(chrom, 1), chromosomes=chrom))

    # ---- lift diagnostic SNPs to IsoJpt1.0 ----
    dpos = pos[sel]
    tgt = os.path.join(TMP, f'{dfile}.targets.tsv')
    pd.DataFrame({'c': ptg, 'p': dpos}).to_csv(tgt, sep='\t', header=False, index=False)
    env = dict(os.environ); env.pop('LD_LIBRARY_PATH', None)
    out = subprocess.run([BCF, 'query', '-T', tgt, '-r', f'{ptg}:{ra}-{rb}', '-i', 'TYPE="snp"', '-f', '%POS\t%REF\t%ALT\n', VCF],
                         capture_output=True, text=True, env=env, check=True).stdout
    ra_tab = pd.read_csv(io.StringIO(out), sep='\t', header=None, names=['pos', 'ref', 'alt'])
    ra_tab = ra_tab[~ra_tab.pos.duplicated(keep=False)].set_index('pos')
    fa = pysam.FastaFile(RU_FA)
    fq = os.path.join(TMP, f'{dfile}.flanks.fa')
    with open(fq, 'w') as fh:
        for p_ in dpos:
            if p_ in ra_tab.index:
                seq = fa.fetch(ru, p_ - 1 - FLANK, p_ + FLANK).upper()
                if len(seq) == 2 * FLANK + 1 and seq[FLANK] == ra_tab.loc[p_, 'ref']:
                    fh.write(f'>{p_}\n{seq}\n')
    sam = os.path.join(TMP, f'{dfile}.flanks.sam')
    subprocess.run([BWA, 'mem', '-t', '2', ISO_FA, fq], stdout=open(sam, 'w'), stderr=subprocess.DEVNULL, env=env, check=True)
    isofa = pysam.FastaFile(ISO_FA)
    lift = {}
    for a in pysam.AlignmentFile(sam, 'r'):
        if a.is_unmapped or a.is_secondary or a.is_supplementary or a.mapping_quality < 30:
            continue
        if a.reference_name != iso or a.get_tag('NM') > 4:
            continue
        cpos = [rp for qp, rp in a.get_aligned_pairs(matches_only=True) if qp == FLANK]
        if not cpos:
            continue
        ip = cpos[0] + 1
        if not (ia <= ip <= ib):
            continue
        rp_ = int(a.query_name)
        rb_, ab_ = ra_tab.loc[rp_, 'ref'], ra_tab.loc[rp_, 'alt']
        if a.is_reverse:
            rb_, ab_ = rb_.translate(COMP), ab_.translate(COMP)
        base = isofa.fetch(iso, ip - 1, ip).upper()
        if base not in (rb_, ab_):
            continue
        lift[rp_] = (ip, rb_, ab_, a.is_reverse)
    di = np.where(sel)[0]
    D = pd.DataFrame({'ru_pos': pos[di], 'p_ref_arr': p_r[di], 'p_alt_arr': p_a[di]})
    D['iso_pos'] = D.ru_pos.map(lambda x: lift.get(x, (np.nan,))[0])
    D['ref_base'] = D.ru_pos.map(lambda x: lift.get(x, (None, None))[1])
    D['alt_base'] = D.ru_pos.map(lambda x: lift.get(x, (None, None, None))[2])
    D = D.dropna(subset=['iso_pos'])
    D['iso_pos'] = D.iso_pos.astype(int)
    D = D[~D.iso_pos.duplicated(keep=False)]
    log(f'  lifted to IsoJpt1.0 {iso}: {len(D):,} of {sel.sum():,} diagnostic SNPs')
    D.insert(0, 'inversion', inv)
    diag_rows.append(D)

    # ---- pools ----
    def cb(r):
        return (not r.is_unmapped) and r.mapping_quality >= 20 and not (r.flag & 0xF00)

    pool_f = {}
    for pname, bam in POOLS.items():
        bf = pysam.AlignmentFile(bam, 'rb')
        cnt_alt, cnt_tot = [], []
        for r in D.itertuples():
            A, C, Gc, T = bf.count_coverage(iso, r.iso_pos - 1, r.iso_pos, quality_threshold=20, read_callback=cb)
            d = {'A': A[0], 'C': C[0], 'G': Gc[0], 'T': T[0]}
            cnt_alt.append(d[r.alt_base]); cnt_tot.append(d[r.alt_base] + d[r.ref_base])
        cnt_alt, cnt_tot = np.array(cnt_alt), np.array(cnt_tot)
        use = (cnt_tot >= 10) & (cnt_tot <= 500)
        ps = np.where(use, cnt_alt / np.maximum(cnt_tot, 1), np.nan)
        est, lo, hi, nsnp = estimate(ps, D.p_ref_arr.values, D.p_alt_arr.values, D.iso_pos.values, rng)
        pool_f[pname] = est
        log(f'  pool {pname:<8}: f_alt (SNPs) {est:.3f} [{lo:.3f}-{hi:.3f}] from {nsnp:,} SNPs; median depth '
            f'{np.median(cnt_tot[use]):.0f}')
        out_rows.append(dict(inversion=inv, sample=pname, kind='pool', f_snp=est, lo=lo, hi=hi, n_snps=nsnp,
                             median_depth=float(np.median(cnt_tot[use]))))

R = pd.DataFrame(out_rows)
J = pd.read_csv(os.path.join(RES, 'DsuzINV_pool_f_joint.tsv'), sep='\t')
log('\n== Pools: SNP estimate vs junction-pair estimate (script 12, Delly, both junctions)')
log('  ' + ' | '.join(J.columns))
for line in J.to_string(index=False).split('\n')[:20]:
    log('  ' + line)
R.to_csv(os.path.join(RES, TAG + 'pool_snp_freq.tsv'), sep='\t', index=False, float_format='%.4f')
pd.concat(diag_rows).to_csv(os.path.join(RES, TAG + 'diagnostic_snps.tsv.gz'), sep='\t', index=False, float_format='%.4f')
with open(os.path.join(RES, TAG + 'pool_snp_freq.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
