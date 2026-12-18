#!/usr/bin/env python3
"""DsuzINV script 45: phase 1 follow-up of the genotype-likelihood campaign dsuzinv_gl225 (script 40;
225 flies = 216 Lewald + 9 Chengdu; ANGSD 0.940 beagle GLs, 93 regions of 2 Mb on IsoJpt1.0).

Analyses (plan section 5):
  A2  Local PCA inside each inversion (PCAngsd 1.36.4 on GLs; whole inversion and its left, middle and right thirds).
      PC1 is split into 3 clusters (1-D k-means); clusters are matched to genotypes by the order of their PC1 means.
      Agreement with (a) final calls (script 22; In(3R)B: script 35) and (b) junction-read calls alone (script 15/22
      column junction_call; independent data). In(3R)B final calls come from SNP PCA, so (a) is not independent there.
  A4  Relatedness of the 216 Lewald flies (NgsRelate 2.3.1; collinear 2L 2-24 Mb and chromosome 3 2-22 Mb; MAF >= 0.05;
      every 4th SNP; allele frequencies from the ANGSD mafs of all flies). KING-robust kinship from the 2D SFS
      (frequency-free): >= 0.0884 second degree or closer. Compared with the hard-call KING pairs of script 23.
  G1  Gate G1 recomputed after removing flies of the main set (in_main) that A4 finds related (greedy: drop the fly in
      most related pairs; ties: lower depth). Compared with results/DsuzINV_gate_G1.tsv.
  F1  Local PCA along all assembled chromosomes (lostruct method, Li and Ralph 2019, implemented here in numpy):
      173 unrelated wild Lewald flies (in_main); windows of 2,000 SNPs (MAF >= 0.05); per window the covariance of
      standardised expected genotypes (posterior with HWE prior from the mafs frequency); k = 2 eigenvectors;
      distance between windows = Frobenius norm of the difference of the normalised rank-2 matrices; classical MDS
      per chromosome (2 coordinates). Outlier windows: distance from the chromosome median in MDS space above the 98th
      percentile; runs of outlier windows (gap <= 1 window) = candidate regions; for each region >= 300 kb, PC1 of the
      region's merged windows is tested for 3-cluster structure (ratio of within-cluster variance for k = 3 to the
      total; < 0.15 = clear clusters). Known inversions are labelled. Chromosome 4 and unplaced scaffolds are not in
      the campaign.
  C5  Genome-wide PCA (PCAngsd; every 10th SNP with MAF >= 0.05; 225 flies) with all regions and with the 4 inversions
      +- 2 Mb masked; r2 of PCs 1-6 with each inversion's genotype dosage (Lewald flies with a call) and with region.
Caveat: ANGSD counted overlapping mates twice. Lewald libraries lose 3-9% of bases on overlap clipping, Chengdu
17-28%; Chengdu GLs are therefore over-confident. Chengdu flies are not used in A4 and F1; they are in A2 and C5.

Stages: extract | pcangsd | ngsrelate | analyse (all by default). Run: scripts/45_phase1_followup.sbatch, or
  ~/anaconda3/envs/jupyter-ml/bin/python scripts/45_phase1_followup.py <stage> [--test]   (--test: 2 regions)
Outputs: genotypes/angsd/phase1/ (work); results/DsuzINV_phase1{.log,_A2.tsv,_A2_assign.tsv,_A4_pairs.tsv,
  _G1.tsv,_F1_windows.tsv,_F1_regions.tsv,_C5.tsv}
"""
import gzip
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
GL = os.path.join(P, 'genotypes', 'angsd', 'gl225')
TEST = '--test' in sys.argv
W = os.path.join(P, 'genotypes', 'angsd', 'phase1' + ('_test' if TEST else ''))
OUT = os.path.join(RES, 'DsuzINV_phase1') if not TEST else os.path.join(W, 'TEST_phase1')
E = os.path.join(os.path.dirname(P), 'envs', 'inv_popgen', 'bin')
T = int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))
SEED = 20261114
WINSNP = 2000
CHROMS = {'NC_092080.1': '2L', 'NC_092081.1': '2R', 'NC_092082.1': '3', 'NC_092083.1': '4', 'NC_092084.1': 'X'}
INV = {'In2RA': ('NC_092081.1', 7_410_000, 17_590_000, '2R 7.41-17.59'),
       'In3RA': ('NC_092082.1', 70_690_000, 77_060_000, '3 70.69-77.06'),
       'In3RB': ('NC_092082.1', 83_510_000, 87_750_000, None),
       'InXA': ('NC_092084.1', 17_940_000, 21_880_000, 'X 17.94-21.88')}
COLLINEAR = [('NC_092080.1', 2_000_000, 24_000_000), ('NC_092082.1', 2_000_000, 22_000_000)]
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)
    with open(OUT + '.log', 'a') as fh:
        fh.write(s + '\n')


def run(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, executable='/bin/bash')
    if r.returncode != 0:
        raise RuntimeError(f'{cmd}\n{r.stderr[-3000:]}')
    return r.stdout


def regions():
    regs = [l.strip() for l in open(os.path.join(P, 'data', 'angsd_regions_2Mb.txt')) if l.strip()]
    out = []
    for r in regs:
        c, se = r.split(':')
        s, e = map(int, se.split('-'))
        out.append((c, s, e))
    if TEST:
        out = [x for x in out if x[0] == 'NC_092080.1'][5:7] + [x for x in out if x[0] == 'NC_092081.1' and x[1] > 7e6][:1]
    return out


def flies():
    runs = [os.path.basename(l.strip()).replace('.bam', '') for l in open(os.path.join(P, 'genotypes', 'angsd', 'bams_225.txt'))]
    assert len(runs) == 225
    S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run')
    lew = [r for r in runs if r in S.index]
    assert len(lew) == 216, len(lew)
    main = [r for r in runs if r in S.index and bool(S.loc[r, 'in_main'])]
    return runs, lew, main, S


def in_inv(c, pos, pad=0):
    m = np.zeros(len(pos), bool)
    for ch, s, e, _ in INV.values():
        if ch == c:
            m |= (pos >= s - pad) & (pos <= e + pad)
    return m


# ---------------------------------------------------------------- extract
def extract_region(args):
    c, s, e, idx_main, idx_lew = args
    base = os.path.join(GL, f'{c}_{s}_{e}')
    B = pd.read_csv(base + '.beagle.gz', sep='\t')
    M = pd.read_csv(base + '.mafs.gz', sep='\t')
    assert len(B) == len(M)
    pos = M.position.values
    p = M.knownEM.values
    gl = B.iloc[:, 3:].values.astype(np.float64).reshape(len(B), -1, 3)  # snps x flies x 3
    assert gl.shape[1] == 225
    keep = (p >= 0.05) & (p <= 0.95)
    res = {'n_snps': len(B), 'n_maf05': int(keep.sum())}
    lines_hdr = '\t'.join(B.columns[:3])
    # thinned beagle subsets (text lines kept exactly as ANGSD wrote them)
    raw = B.astype(str).values
    def subset(mask, cols):
        idx = np.where(mask)[0]
        out = []
        for i in idx:
            row = raw[i]
            out.append('\t'.join(list(row[:3]) + [row[3 + 3 * j + k] for j in cols for k in range(3)]))
        return out
    all_cols = list(range(225))
    gw = keep & (np.arange(len(B)) % 10 == 0)
    res['genome'] = subset(gw, all_cols)
    res['genome_masked_flag'] = list(in_inv(c, pos[gw], pad=2_000_000))
    coll = keep & np.zeros(len(B), bool)
    for ch, a, b in COLLINEAR:
        if ch == c:
            coll |= keep & (pos >= a) & (pos <= b)
    coll &= (np.arange(len(B)) % 4 == 0)
    res['relate'] = subset(coll, idx_lew)
    res['relate_freq'] = [f'{v:.6f}' for v in p[coll]]
    res['inv'] = {}
    for name, (ch, a, b, _) in INV.items():
        if ch == c:
            m = keep & (pos >= a) & (pos <= b) & (np.arange(len(B)) % 2 == 0)
            if m.any():
                res['inv'][name] = (subset(m, all_cols), pos[m])
    # F1 local PCA windows on in_main flies
    g = gl[keep][:, idx_main, :]
    pk = p[keep]
    prior = np.stack([(1 - pk) ** 2, 2 * pk * (1 - pk), pk ** 2], 1)[:, None, :]
    post = g * prior
    post /= post.sum(2, keepdims=True)
    dos = post[:, :, 1] + 2 * post[:, :, 2]
    Z = (dos - 2 * pk[:, None]) / np.sqrt(2 * pk * (1 - pk))[:, None]
    wins = []
    kp = pos[keep]
    for i in range(0, Z.shape[0] - WINSNP + 1, WINSNP):
        z = Z[i:i + WINSNP]
        C = z.T @ z / z.shape[0]
        C = C - C.mean(0, keepdims=True) - C.mean(1, keepdims=True) + C.mean()
        val, vec = np.linalg.eigh(C)
        o = np.argsort(val)[::-1][:2]
        wins.append(dict(chrom=c, start=int(kp[i]), end=int(kp[i + WINSNP - 1]), lam1=val[o[0]], lam2=val[o[1]],
                         trace=np.trace(C), v1=vec[:, o[0]].astype(np.float32), v2=vec[:, o[1]].astype(np.float32)))
    res['wins'] = wins
    res['hdr'] = lines_hdr
    res['region'] = (c, s, e)
    return res


def stage_extract():
    os.makedirs(W, exist_ok=True)
    runs, lew, main, S = flies()
    idx_main = [runs.index(r) for r in main]
    idx_lew = [runs.index(r) for r in lew]
    regs = regions()
    log(f'extract: {len(regs)} regions; flies 225 (Lewald 216, in_main {len(main)}); window {WINSNP} SNPs; {T} processes')
    hdr_all = 'marker\tallele1\tallele2\t' + '\t'.join(f'{r}\t{r}\t{r}' for r in runs)
    hdr_lew = 'marker\tallele1\tallele2\t' + '\t'.join(f'{r}\t{r}\t{r}' for r in lew)
    fo = {k: gzip.open(os.path.join(W, f'{k}.beagle.gz'), 'wt', compresslevel=3) for k in ['genome', 'genome_masked', 'relate']}
    fo['genome'].write(hdr_all + '\n'); fo['genome_masked'].write(hdr_all + '\n'); fo['relate'].write(hdr_lew + '\n')
    ff = open(os.path.join(W, 'relate.freq'), 'w')
    finv = {n: gzip.open(os.path.join(W, f'inv_{n}.beagle.gz'), 'wt', compresslevel=3) for n in INV}
    for f in finv.values():
        f.write(hdr_all + '\n')
    invpos = {n: [] for n in INV}
    wins = []
    nsnp = nmaf = 0
    with Pool(min(T, 8)) as pool:
        for r in pool.imap(extract_region, [(c, s, e, idx_main, idx_lew) for c, s, e in regs]):
            nsnp += r['n_snps']; nmaf += r['n_maf05']
            for line, masked in zip(r['genome'], r['genome_masked_flag']):
                fo['genome'].write(line + '\n')
                if not masked:
                    fo['genome_masked'].write(line + '\n')
            for line in r['relate']:
                fo['relate'].write(line + '\n')
            ff.write('\n'.join(r['relate_freq']) + ('\n' if r['relate_freq'] else ''))
            for n, (lines, pos) in r['inv'].items():
                finv[n].write('\n'.join(lines) + '\n')
                invpos[n].append(pos)
            wins += r['wins']
            print(f'  {r["region"]}', flush=True)
    for f in list(fo.values()) + list(finv.values()):
        f.close()
    ff.close()
    for n in INV:
        np.save(os.path.join(W, f'inv_{n}.pos.npy'), np.concatenate(invpos[n]) if invpos[n] else np.array([], int))
    V = pd.DataFrame([{k: v for k, v in w.items() if k not in ('v1', 'v2')} for w in wins])
    V.to_csv(os.path.join(W, 'f1_windows.tsv'), sep='\t', index=False)
    np.save(os.path.join(W, 'f1_v1.npy'), np.stack([w['v1'] for w in wins]))
    np.save(os.path.join(W, 'f1_v2.npy'), np.stack([w['v2'] for w in wins]))
    with open(os.path.join(W, 'f1_flies.txt'), 'w') as fh:
        fh.write('\n'.join(main) + '\n')
    cnt = {k: int(run(f'zcat {W}/{k}.beagle.gz | tail -n +2 | wc -l')) for k in ['genome', 'genome_masked', 'relate']}
    cnt.update({f'inv_{n}': int(run(f'zcat {W}/inv_{n}.beagle.gz | tail -n +2 | wc -l')) for n in INV})
    log(f'extract done: {nsnp:,} SNPs, {nmaf:,} with MAF >= 0.05; F1 windows {len(wins):,}; beagle subsets: ' +
        ', '.join(f'{k} {v:,}' for k, v in cnt.items()))


# ---------------------------------------------------------------- pcangsd / ngsrelate
def pcangsd(beagle, out):
    if not os.path.exists(out + '.cov'):
        run(f'{E}/pcangsd -b {beagle} -o {out} -t {T} > {out}.pcangsd.log 2>&1')
    return np.loadtxt(out + '.cov')


def stage_pcangsd():
    for n in INV:
        b = os.path.join(W, f'inv_{n}.beagle.gz')
        pos = np.load(os.path.join(W, f'inv_{n}.pos.npy'))
        if len(pos) < 100:
            log(f'A2 {n}: {len(pos)} SNPs, skipped')
            continue
        pcangsd(b, os.path.join(W, f'pca_inv_{n}'))
        # thirds of the inversion
        ch, a, e_, _ = INV[n]
        cuts = [a + (e_ - a) * k / 3 for k in range(4)]
        with gzip.open(b, 'rt') as fh:
            hdr = fh.readline()
            lines = fh.readlines()
        assert len(lines) == len(pos)
        for k, lab in enumerate(['left', 'middle', 'right']):
            m = (pos >= cuts[k]) & (pos < cuts[k + 1])
            if m.sum() < 100:
                log(f'A2 {n} {lab}: {int(m.sum())} SNPs, skipped')
                continue
            f = os.path.join(W, f'inv_{n}_{lab}.beagle.gz')
            if not os.path.exists(f):
                with gzip.open(f, 'wt', compresslevel=3) as fh:
                    fh.write(hdr)
                    fh.writelines([l for l, mm in zip(lines, m) if mm])
            pcangsd(f, os.path.join(W, f'pca_inv_{n}_{lab}'))
        log(f'A2 {n}: PCAngsd done ({len(pos):,} SNPs)')
    for k in ['genome', 'genome_masked']:
        pcangsd(os.path.join(W, f'{k}.beagle.gz'), os.path.join(W, f'pca_{k}'))
        log(f'C5 {k}: PCAngsd done')


def stage_ngsrelate():
    runs, lew, main, S = flies()
    o = os.path.join(W, 'relate.res')
    if not os.path.exists(o):
        run(f'{E}/ngsRelate -G {W}/relate.beagle.gz -f {W}/relate.freq -n {len(lew)} -p {T} -O {o} > {o}.log 2>&1')
    log('A4 NgsRelate done')


# ---------------------------------------------------------------- analyse
def kmeans1d(x, k=3, iters=100):
    c = np.quantile(x, np.linspace(0.1, 0.9, k))
    for _ in range(iters):
        lab = np.argmin(np.abs(x[:, None] - c[None, :]), 1)
        c_new = np.array([x[lab == j].mean() if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(c_new, c):
            break
        c = c_new
    o = np.argsort(c)
    rank = np.empty(k, int); rank[o] = np.arange(k)
    lab = rank[lab]
    within = sum(((x[lab == j] - x[lab == j].mean()) ** 2).sum() for j in range(k) if (lab == j).any())
    return lab, within / ((x - x.mean()) ** 2).sum()


def pc1(cov):
    val, vec = np.linalg.eigh(cov)
    return vec[:, -1], val[-1] / val.sum()


def calls_table():
    runs, lew, main, S = flies()
    F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
    B = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t').set_index('run')
    dos = {'ref/ref': 0, 'ref': 0, 'ref/alt': 1, 'alt/alt': 2, 'alt': 2}
    tab = {}
    for n, (_, _, _, lab) in INV.items():
        d = pd.DataFrame(index=runs)
        if lab is None:
            d['final'] = B.reindex(runs)['inv3RB_call'].map(dos)
            d['junction'] = np.nan
        else:
            f = F[F.inversion == lab].set_index('run')
            d['final'] = f.reindex(runs)['final_call'].map(dos)
            d['junction'] = f.reindex(runs)['junction_call'].map(dos)
        chengdu = [r for r in runs if r not in S.index]
        # all 9 Chengdu flies are homozygous ancestral (script 37). IsoJpt1.0 (ref) carries the derived arrangement of
        # In(2R)A, In(3R)A and In(X)A, so ancestral = alt/alt = 2; for In(3R)B (script 35) ancestral = ref/ref = 0.
        d.loc[chengdu, 'final'] = 0.0 if n == 'In3RB' else 2.0
        tab[n] = d
    return tab


def agreement(lab, truth):
    """Cluster labels 0,1,2 (ordered by PC1) vs dosage 0,1,2: try both orientations, keep the better one."""
    m = ~np.isnan(truth)
    best = None
    for orient in [lab, 2 - lab]:
        a = (orient[m] == truth[m]).mean() if m.any() else np.nan
        if best is None or a > best[0]:
            best = (a, orient)
    return best[0], int(m.sum()), best[1]


def stage_analyse():
    runs, lew, main, S = flies()
    tab = calls_table()
    rows, assign = [], []
    log('\n== A2. Local PCA inside inversions: PC1 clusters (k = 3) against final and junction-only calls')
    for n in INV:
        for lab in ['', '_left', '_middle', '_right']:
            f = os.path.join(W, f'pca_inv_{n}{lab}.cov')
            if not os.path.exists(f):
                continue
            v, ve = pc1(np.loadtxt(f))
            cl, wr = kmeans1d(v)
            a_f, n_f, orient = agreement(cl.astype(float), tab[n]['final'].values.astype(float))
            a_j, n_j, _ = agreement(orient.astype(float), tab[n]['junction'].values.astype(float))
            a_j = (orient[~np.isnan(tab[n]['junction'].values)] == tab[n]['junction'].values[~np.isnan(tab[n]['junction'].values)]).mean() \
                if (~np.isnan(tab[n]['junction'].values)).any() else np.nan
            rows.append(dict(inversion=n, part=lab.strip('_') or 'whole', pc1_var=ve, within_ratio=wr,
                             agree_final=a_f, n_final=n_f, agree_junction=a_j, n_junction=n_j))
            log(f'  {n} {lab.strip("_") or "whole"}: PC1 {ve:.3f} of variance; within-cluster ratio {wr:.3f}; agreement '
                f'with final calls {a_f:.3f} ({n_f} flies); with junction-only calls {a_j:.3f} ({n_j})')
            if lab == '':
                for r, c_, t in zip(runs, orient, tab[n]['final'].values):
                    assign.append(dict(inversion=n, run=r, cluster=int(c_), final=t, pc1=v[runs.index(r)]))
    pd.DataFrame(rows).to_csv(OUT + '_A2.tsv', sep='\t', index=False, float_format='%.5g')
    pd.DataFrame(assign).to_csv(OUT + '_A2_assign.tsv', sep='\t', index=False, float_format='%.5g')
    if any(r['inversion'] == 'In3RB' for r in rows):
        log('  note: In(3R)B final calls come from SNP PCA (script 35), so agreement there is not independent.')

    # ---- A4
    o = os.path.join(W, 'relate.res')
    if os.path.exists(o):
        R = pd.read_csv(o, sep='\t')
        R['fly_a'] = [lew[i] for i in R.a]; R['fly_b'] = [lew[i] for i in R.b]
        R['degree'] = np.where(R.KING >= 0.177, 'first', np.where(R.KING >= 0.0884, 'second', 'unrelated'))
        K = pd.read_csv(os.path.join(RES, 'DsuzINV_king_pairs.tsv'), sep='\t')
        kk = {tuple(sorted((a, b))): d for a, b, d in zip(K.run1, K.run2, K.degree)}
        R['king_hardcall'] = [kk.get(tuple(sorted((a, b))), 'not_tested') for a, b in zip(R.fly_a, R.fly_b)]
        R[['fly_a', 'fly_b', 'nSites', 'KING', 'theta', 'R0', 'R1', 'Fa', 'Fb', 'degree', 'king_hardcall']].to_csv(
            OUT + '_A4_pairs.tsv', sep='\t', index=False, float_format='%.5g')
        rel = R[R.degree != 'unrelated']
        # false-positive check (added after the test run gave many related pairs with 28k sites): pairs
        # of flies from different populations are expected to be unrelated
        popn = S['population']
        cross = R[popn.reindex(R.fly_a).values != popn.reindex(R.fly_b).values]
        same = R[popn.reindex(R.fly_a).values == popn.reindex(R.fly_b).values]
        fp = (cross.degree != 'unrelated').mean()
        log(f'  check: pairs from different populations called related: {(cross.degree != "unrelated").sum()} of '
            f'{len(cross)} ({fp:.4f}); median KING {cross.KING.median():.4f} (different populations) vs '
            f'{same.KING.median():.4f} (same population)')
        if fp > 0.01:
            log('  WARNING: > 1% of between-population pairs are called related; the KING threshold is not calibrated '
                'for these GLs, so the drop list and G1 recheck below are not reliable.')
        log(f'\n== A4. NgsRelate (216 Lewald flies, {R.nSites.median():,.0f} sites per pair): {len(rel)} pairs second '
            f'degree or closer ({(rel.degree == "first").sum()} first degree)')
        log('  cross-table with hard-call KING (script 23): ' + rel.king_hardcall.value_counts().to_dict().__repr__())
        newrel = rel[rel.king_hardcall.isin(['unrelated', 'not_tested'])]
        log(f'  related by NgsRelate but not by hard-call KING: {len(newrel)} pairs; among in_main flies: '
            f'{(newrel.fly_a.isin(main) & newrel.fly_b.isin(main)).sum()}')
        mm = rel[rel.fly_a.isin(main) & rel.fly_b.isin(main)]
        drop = []
        pairs = [tuple(x) for x in mm[['fly_a', 'fly_b']].values]
        while pairs:
            cnt = pd.Series([x for pr in pairs for x in pr]).value_counts()
            f = cnt.index[0]
            drop.append(f)
            pairs = [pr for pr in pairs if f not in pr]
        log(f'  in_main flies to drop (greedy): {len(drop)} {drop}')
        # ---- G1 recheck
        F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
        keep = set(main) - set(drop)
        F = F[F.run.isin(keep)]
        g = []
        for (inv, region), d in F.groupby(['inversion', 'region']):
            c = d.final_call.value_counts()
            der_hom = c.get('ref/ref', 0) + c.get('ref', 0)   # IsoJpt1.0 (ref) carries the derived arrangement
            anc_hom = c.get('alt/alt', 0) + c.get('alt', 0)
            g.append(dict(inversion=inv, region=region, flies=len(d), derived_hom=der_hom, ancestral_hom=anc_hom,
                          passes_3=(der_hom >= 3) and (anc_hom >= 3), passes_5=(der_hom >= 5) and (anc_hom >= 5)))
        G = pd.DataFrame(g)
        G.to_csv(OUT + '_G1.tsv', sep='\t', index=False)
        log('\n== G1 recheck (in_main minus A4-related flies; derived/ancestral homokaryotypes incl. hemizygous males)')
        log(G.to_string(index=False))

    # ---- F1
    V = pd.read_csv(os.path.join(W, 'f1_windows.tsv'), sep='\t')
    v1, v2 = np.load(os.path.join(W, 'f1_v1.npy')), np.load(os.path.join(W, 'f1_v2.npy'))
    lam = V[['lam1', 'lam2']].values
    norm = np.sqrt((lam ** 2).sum(1))
    fw, fr = [], []
    for c, idx in V.groupby('chrom').groups.items():
        idx = np.array(sorted(idx, key=lambda i: V.start[i]))
        n = len(idx)
        if n < 10:
            continue
        # ||A - B||_F^2 for A = sum_k l_k u_k u_k^T / norm: use traces with inner products of eigenvectors
        U = np.stack([v1[idx], v2[idx]], 1).astype(np.float64)  # n x 2 x flies
        L = lam[idx] / norm[idx, None]
        G = np.einsum('aip,bjp->abij', U, U) ** 2  # (u_ai . u_bj)^2
        cross = np.einsum('ai,bj,abij->ab', L, L, G)
        self_ = (L ** 2).sum(1)
        D2 = self_[:, None] + self_[None, :] - 2 * cross
        D = np.sqrt(np.clip(D2, 0, None))
        J = np.eye(n) - 1 / n
        Bm = -0.5 * J @ (D ** 2) @ J
        val, vec = np.linalg.eigh(Bm)
        o = np.argsort(val)[::-1][:2]
        mds = vec[:, o] * np.sqrt(np.clip(val[o], 0, None))
        dist = np.sqrt(((mds - np.median(mds, 0)) ** 2).sum(1))
        thr = np.percentile(dist, 98)
        out = dist > thr
        for k, i in enumerate(idx):
            fw.append(dict(chrom=c, arm=CHROMS.get(c, c), start=V.start[i], end=V.end[i], mds1=mds[k, 0], mds2=mds[k, 1],
                           dist=dist[k], outlier=bool(out[k])))
        # runs of outliers (gap <= 1 window)
        k = 0
        while k < n:
            if not out[k]:
                k += 1; continue
            j = k
            while j + 1 < n and (out[j + 1] or (j + 2 < n and out[j + 2])):
                j += 1 if out[j + 1] else 2
            s_, e_ = V.start[idx[k]], V.end[idx[j]]
            known = [nm for nm, (ch, a, b, _) in INV.items() if ch == c and s_ <= b and e_ >= a]
            fr.append(dict(chrom=c, arm=CHROMS.get(c, c), start=int(s_), end=int(e_), length=int(e_ - s_),
                           windows=int(j - k + 1), known_inversion=','.join(known) or ''))
            k = j + 1
    FW, FR = pd.DataFrame(fw), pd.DataFrame(fr)
    FW.to_csv(OUT + '_F1_windows.tsv', sep='\t', index=False, float_format='%.5g')
    # 3-cluster test on the mean PC1 of each candidate's windows (sign-aligned to the first window)
    tc = []
    for r in FR.itertuples():
        ii = V.index[(V.chrom == r.chrom) & (V.start >= r.start) & (V.end <= r.end)].values
        ref = v1[ii[0]]
        x = np.mean([v1[i] * np.sign(np.dot(v1[i], ref)) for i in ii], 0)
        _, wr = kmeans1d(x.astype(float))
        tc.append(wr)
    if len(FR):
        FR['within_ratio_k3'] = tc
        FR['three_clusters'] = FR.within_ratio_k3 < 0.15
    FR.to_csv(OUT + '_F1_regions.tsv', sep='\t', index=False, float_format='%.5g')
    log(f'\n== F1. Local PCA: {len(V):,} windows of {WINSNP} SNPs ({len(main)} in_main flies); outlier windows '
        f'{int(FW.outlier.sum()) if len(FW) else 0}; candidate regions {len(FR)}')
    if len(FR):
        log(FR[FR.length >= 300_000].to_string(index=False))

    # ---- C5
    log('\n== C5. Genome-wide PCA: r2 of PCs 1-6 with inversion dosage (flies with a call) and with region (Asia vs other)')
    region = pd.Series({r: (S.loc[r, 'population'] if r in S.index else 'China_Chengdu') for r in runs})
    asia = region.str.contains('Korea|Ehime|Japan|China').astype(float).values
    c5 = []
    for k in ['genome', 'genome_masked']:
        f = os.path.join(W, f'pca_{k}.cov')
        if not os.path.exists(f):
            continue
        val, vec = np.linalg.eigh(np.loadtxt(f))
        o = np.argsort(val)[::-1][:6]
        for j, oi in enumerate(o):
            row = dict(set=k, pc=j + 1, var=val[oi] / val.sum())
            for n in INV:
                y = tab[n]['final'].values.astype(float)
                m = ~np.isnan(y)
                row[f'r2_{n}'] = np.corrcoef(vec[m, oi], y[m])[0, 1] ** 2
            row['r2_asia'] = np.corrcoef(vec[:, oi], asia)[0, 1] ** 2
            c5.append(row)
    C5 = pd.DataFrame(c5)
    C5.to_csv(OUT + '_C5.tsv', sep='\t', index=False, float_format='%.4g')
    if len(C5):
        log(C5.to_string(index=False, float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    st = [a for a in sys.argv[1:] if not a.startswith('--')]
    stages = {'extract': stage_extract, 'pcangsd': stage_pcangsd, 'ngsrelate': stage_ngsrelate, 'analyse': stage_analyse}
    todo = st or list(stages)
    os.makedirs(W, exist_ok=True)
    log(f'\n#### script 45 {" ".join(todo)} ({time.strftime("%Y-%m-%d %H:%M")}); numpy {np.__version__}; pandas '
        f'{pd.__version__}; PCAngsd ' + run(f'{E}/pcangsd --version 2>&1 || true').strip().split('\n')[-1]
        + f'; CPUs {T}' + (' TEST' if TEST else ''))
    for s in todo:
        stages[s]()
    log(f'done {time.strftime("%Y-%m-%d %H:%M")}')
