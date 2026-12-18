#!/usr/bin/env python3
"""DsuzINV script 53: diversity, Tajima's D and SweepFinder2 CLR within each arrangement, along the whole
genome (analysis plan C1 and the SFS part of E6).

Question. Are diversity and the site frequency spectrum (SFS) inside each inversion different between the derived and
the ancestral arrangement, and do sweep-like signals (low diversity, negative Tajima's D, high SweepFinder2 CLR) occur
within one arrangement, or only when flies of both arrangements are mixed (as in pools)? The Sato et al. pool scan has
SweepFinder2 peaks 21-47 kb from the In(3R)A and In(3R)B breakpoints.

Groups (9; US unrelated wild females, in_main, region USA; females only, so that the X is diploid in every group):
  <inv>_der, <inv>_anc for In2RA, In3RA, In3RB, InXA: 20 homokaryotypes of each arrangement, drawn at random;
  mixed: 20 US females drawn at random without regard to karyotype (the arrangement mixture of a population sample).
  Genotypes: script 22 final calls (In(2R)A, In(3R)A, In(X)A; IsoJpt1.0 = ref = derived) and script 35 calls
  (In(3R)B; alt/alt = derived). Seed 20261116. Gate G1 fails for native flies, so these are invaded-range groups.
Diversity (stage region; one campaign step per 2-Mb region of data/angsd_regions_2Mb.txt):
  reads of all group flies overlap-clipped (bamUtil clipOverlap) in node-local temporary space; ANGSD 0.940 -doSaf 1 per
  group with the reference as -anc and a FOLDED SFS (no outgroup: all sites are used; Fay and Wu's H is therefore not
  computed); filters as scripts 43/47 (GL 2, MAPQ and base quality >= 20, proper pairs, unique, BAQ, -C 50), -minInd 10,
  -setMaxDepth = 3 x the summed mean coverage of the group's flies; realSFS folded SFS of the region as prior;
  saf2theta; per-site thetaStat print summed into 50-kb windows by this script (thetaStat do_stat -type 2 started its
  windows at position 1 of the chromosome and dropped the last window of a region; values checked
  against do_stat). Large SAF/theta files are deleted; the SFS and window files are kept.
Stats: the collinear genome background is NOT a good reference for pi inside the
  inversions, because it includes low-diversity sequence (chromosome 3 28-60 Mb, chromosome ends), whereas all four
  inversions lie in high-diversity sequence in the middle of the arms; the main comparison is derived / ancestral pi in
  the same windows. Tajima's D is raised along the whole chromosome that carries the inversion in groups chosen by
  karyotype (both arrangements), not only inside the inversion; this section of the log reports it.
SweepFinder2 (stages sf2input, sf2): SNPs of the 225-fly GL campaign (script 40; beagle GLs). For each group the minor
  allele frequency at each SNP is estimated by EM from the GLs of the group's flies (flies without reads skipped; site
  kept if >= 10 of 20 flies have reads); x = round(f * 40), n = 40, folded, polymorphic sites only (as the Sato et al.
  pool scan: folded, n fixed, grid 2 kb, 1-Mb cores with 100-kb flanks, background SFS per group and chromosome class).
  Chromosome 4 (NC_092083.1) is excluded from SweepFinder2, as in the Sato et al. scan.
Stages: groups | region REG | sf2input | sf2 "GROUP CHROM START END" | stats
Run from Dsuz_inversions/ with ~/anaconda3/envs/jupyter-ml/bin/python scripts/53_arrangement_diversity.py <stage> [args]
Outputs: genotypes/angsd/c1/ (groups.tsv, theta/<group>/<region>.{sfs,w50k.pestPG}, sf2/<group>/...);
  results/DsuzINV_arrangement_diversity* (stats stage).
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
W = os.environ.get('C1_W', os.path.join(P, 'genotypes', 'angsd', 'c1'))   # C1_W: test directory
E = os.path.join(os.path.dirname(P), 'envs', 'inv_popgen', 'bin')
SAM = os.path.join(os.path.dirname(P), 'envs', 'align', 'bin', 'samtools')
SF2 = os.path.join(os.path.dirname(P), 'envs', 'popgen', 'bin', 'SweepFinder2')
REF = os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa')
REGIONS = os.path.join(P, 'data', 'angsd_regions_2Mb.txt')
GL = os.path.join(P, 'genotypes', 'angsd', 'gl225')
BAMS225 = os.path.join(P, 'genotypes', 'angsd', 'bams_225.txt')
T = int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))
SEED = 20261116
NGRP = 20
WIN = 50_000
MIN_IND = 10
INVS = ['In2RA', 'In3RA', 'In3RB', 'InXA']
LAB = {'In2RA': '2R 7.41-17.59', 'In3RA': '3 70.69-77.06', 'InXA': 'X 17.94-21.88'}
XCHROM = 'NC_092084.1'
SF2_CHROMS = ['NC_092080.1', 'NC_092081.1', 'NC_092082.1', 'NC_092084.1']


def run(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, executable='/bin/bash')
    if r.returncode != 0:
        raise RuntimeError(f'{cmd}\n{r.stderr[-3000:]}')
    return r.stdout


# ---------------------------------------------------------------- groups
def stage_groups():
    S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run')
    F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
    B = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t').set_index('run')
    main = set(S.index[S.in_main.astype(bool)])
    one = F.drop_duplicates('run').set_index('run')
    fem = sorted(r for r in one.index if r in main and one.loc[r, 'region'] == 'USA' and one.loc[r, 'sex'] == 'female')
    assert len(fem) == 131, len(fem)
    call = {}
    for n, lab in LAB.items():
        d = F[F.inversion == lab].set_index('run').final_call
        call[n] = {r: {'ref/ref': 'der', 'alt/alt': 'anc', 'ref/alt': 'het'}.get(d.get(r), 'unclear') for r in fem}
    call['In3RB'] = {r: {'alt/alt': 'der', 'ref/ref': 'anc', 'ref/alt': 'het'}.get(B.inv3RB_call.get(r), 'unclear')
                     for r in fem}
    rng = np.random.default_rng(SEED)
    rows = []
    for n in INVS:
        for k in ('der', 'anc'):
            pool = [r for r in fem if call[n][r] == k]
            pick = sorted(rng.choice(pool, NGRP, replace=False))
            rows += [dict(group=f'{n}_{k}', run=r, available=len(pool)) for r in pick]
    pick = sorted(rng.choice(fem, NGRP, replace=False))
    rows += [dict(group='mixed', run=r, available=len(fem)) for r in pick]
    G = pd.DataFrame(rows)
    for n in INVS:
        G[n] = [call[n][r] for r in G.run]
    G['coverage'] = [one.loc[r, 'coverage'] for r in G.run]
    os.makedirs(W, exist_ok=True)
    G.to_csv(os.path.join(W, 'groups.tsv'), sep='\t', index=False)
    print(G.groupby('group').agg(n=('run', 'size'), available=('available', 'first'), cov=('coverage', 'median')))
    print('mixed group karyotypes:')
    for n in INVS:
        print(' ', n, G[G.group == 'mixed'][n].value_counts().to_dict())


def load_groups():
    return pd.read_csv(os.path.join(W, 'groups.tsv'), sep='\t')


# ---------------------------------------------------------------- region (campaign step)
def stage_region(reg, groups=None):
    G = load_groups()
    if groups:
        G = G[G.group.isin(groups)]
    tag = reg.replace(':', '_').replace('-', '_')
    todo = [g for g in G.group.unique() if not os.path.exists(os.path.join(W, 'theta', g, f'{tag}.w50k.tsv'))]
    if not todo:
        print(f'{reg}: all groups done')
        return
    tmp = tempfile.mkdtemp(prefix='c1_', dir=os.environ.get('TMPDIR', '/tmp'))
    try:
        flies = sorted(G[G.group.isin(todo)].run.unique())

        def clip(r):
            src = os.path.join(P, 'realigned', 'IsoJpt1.0', f'{r}.bam')
            a, b = os.path.join(tmp, f'{r}.raw.bam'), os.path.join(tmp, f'{r}.bam')
            run(f'{SAM} view -b -M -o {a} {src} {reg} && {E}/bam clipOverlap --in {a} --out {b} > {b}.stats 2>&1 '
                f'&& {SAM} index {b}')
            os.remove(a)
        with ThreadPoolExecutor(T) as ex:
            list(ex.map(clip, flies))
        print(f'{reg}: clipped {len(flies)} flies ({time.strftime("%H:%M:%S")})', flush=True)
        rs, re_ = (int(x) for x in reg.split(':')[1].split('-'))

        def one(g):
            # groups run in parallel, one thread each (ANGSD -P 4 gave only 1.7x in a test)
            d = G[G.group == g]
            od = os.path.join(W, 'theta', g)
            os.makedirs(od, exist_ok=True)
            o = os.path.join(tmp, f'{g}')
            with open(o + '.bams', 'w') as fh:
                fh.write('\n'.join(os.path.join(tmp, f'{r}.bam') for r in d.run) + '\n')
            maxd = int(round(3 * d.coverage.sum()))
            run(f'{E}/angsd -b {o}.bams -ref {REF} -anc {REF} -r {reg} -out {o} -GL 2 -doSaf 1 '
                f'-minMapQ 20 -minQ 20 -remove_bads 1 -uniqueOnly 1 -only_proper_pairs 1 -C 50 -baq 1 -doCounts 1 '
                f'-minInd {MIN_IND} -setMaxDepth {maxd} -P 1')
            sfs = run(f'{E}/realSFS {o}.saf.idx -fold 1 -cores 1 -seed {SEED} -maxiter 200').strip()
            assert len(sfs.split()) == 2 * len(d) + 1, (g, reg, sfs[:200])
            with open(o + '.sfs', 'w') as fh:
                fh.write(sfs + '\n')
            run(f'{E}/realSFS saf2theta {o}.saf.idx -sfs {o}.sfs -fold 1 -outname {o}')
            shutil.copy(o + '.sfs', os.path.join(od, f'{tag}.sfs'))
            # Window sums from per-site thetas (thetaStat do_stat -win drops the last window of a region when the
            # window reaches past the last site). Columns of thetaStat print: chrom, pos, log tW,
            # log tP, ... (folded SFS: only tW and tP are valid).
            run(f'{E}/thetaStat print {o}.thetas.idx 2>/dev/null | grep -v "^#" | cut -f2-4 > {o}.site.txt')
            th = pd.read_csv(o + '.site.txt', sep='\t', comment='#', header=None, names=['pos', 'ltW', 'ltP'])
            nwin = len(range(rs, re_ + 1, WIN))
            wi = ((th.pos.values - rs) // WIN).astype(int)
            assert ((wi >= 0) & (wi < nwin)).all()
            out = pd.DataFrame({'chrom': reg.split(':')[0], 'start': [rs + i * WIN for i in range(nwin)]})
            out['end'] = np.minimum(out.start + WIN - 1, re_)
            out['nSites'] = np.bincount(wi, minlength=nwin)
            out['tW'] = np.bincount(wi, weights=np.exp(th.ltW.values), minlength=nwin)
            out['tP'] = np.bincount(wi, weights=np.exp(th.ltP.values), minlength=nwin)
            out.to_csv(os.path.join(od, f'{tag}.w50k.tsv.tmp'), sep='\t', index=False, float_format='%.6g')
            os.replace(os.path.join(od, f'{tag}.w50k.tsv.tmp'), os.path.join(od, f'{tag}.w50k.tsv'))
            if os.environ.get('C1_KEEP_DOSTAT'):          # test only: thetaStat's own windows for comparison
                run(f'{E}/thetaStat do_stat {o}.thetas.idx -win {WIN} -step {WIN} -type 2 -outnames {o}.w50k')
                shutil.copy(o + '.w50k.pestPG', os.path.join(od, f'{tag}.w50k.pestPG'))
            for f in glob.glob(o + '.saf*') + glob.glob(o + '.thetas*') + [o + '.site.txt']:
                os.remove(f)
            print(f'{reg} {g}: done (maxDepth {maxd}; {len(th):,} sites; {time.strftime("%H:%M:%S")})', flush=True)
        with ThreadPoolExecutor(min(T, len(todo))) as ex:
            list(ex.map(one, todo))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- SweepFinder2 input from beagle GLs
def em_freq(gl, has, iters=50):
    """ML minor-allele frequency per site from GLs (sites x flies x 3; AA, Aa, aa of the 225-fly major/minor alleles);
    flies without data (has False) are skipped."""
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


def stage_sf2input():
    G = load_groups()
    bams = [os.path.basename(x.strip()).replace('.bam', '') for x in open(BAMS225) if x.strip()]
    idx = {r: i for i, r in enumerate(bams)}
    grp = {g: np.array([idx[r] for r in d.run]) for g, d in G.groupby('group')}
    out = {g: {c: [] for c in SF2_CHROMS} for g in grp}
    regs = [x.strip() for x in open(REGIONS) if x.strip()]
    n_sites = 0
    for reg in regs:
        c = reg.split(':')[0]
        if c not in SF2_CHROMS:
            continue
        tag = reg.replace(':', '_').replace('-', '_')
        df = pd.read_csv(os.path.join(GL, f'{tag}.beagle.gz'), sep='\t')
        pos = df.marker.str.rsplit('_', n=1).str[1].astype(int).values
        assert (df.marker.str.rsplit('_', n=1).str[0] == c).all()
        g3 = df.iloc[:, 3:].values.astype(np.float64).reshape(len(df), -1, 3)
        assert g3.shape[1] == len(bams)
        n_sites += len(df)
        for g, ix in grp.items():
            gl = g3[:, ix, :]
            has = ~(np.abs(gl - 1 / 3).max(2) < 1e-4)
            f, nd = em_freq(gl, has)
            x = np.rint(f * 2 * NGRP).astype(int)
            x = np.minimum(x, 2 * NGRP - x)
            k = (nd >= MIN_IND) & (x > 0)
            out[g][c].append(np.c_[pos[k], x[k]])
        print(f'{reg}: {len(df)} SNPs', flush=True)
    for g in grp:
        od = os.path.join(W, 'sf2', g)
        os.makedirs(od, exist_ok=True)
        for cls, chroms in (('A', [c for c in SF2_CHROMS if c != XCHROM]), ('X', [XCHROM])):
            with open(os.path.join(od, f'{cls}.all.sf2.txt'), 'w') as fa:
                fa.write('position\tx\tn\tfolded\n')
                for c in chroms:
                    a = np.vstack(out[g][c])
                    with open(os.path.join(od, f'{c}.sf2.txt'), 'w') as fh:
                        fh.write('position\tx\tn\tfolded\n')
                        for p_, x_ in a:
                            fh.write(f'{p_}\t{x_}\t{2 * NGRP}\t1\n')
                            fa.write(f'{p_}\t{x_}\t{2 * NGRP}\t1\n')
            run(f'{SF2} -f {od}/{cls}.all.sf2.txt {od}/{cls}.spect.txt')
        print(g, {c: len(np.vstack(out[g][c])) for c in SF2_CHROMS}, flush=True)
    print(f'beagle SNPs read: {n_sites:,}')
    # campaign inputs: one 1-Mb core per group and chromosome
    fai = pd.read_csv(REF + '.fai', sep='\t', header=None, index_col=0)[1]
    with open(os.path.join(W, 'sf2_inputs.txt'), 'w') as fh:
        for g in sorted(grp):
            for c in SF2_CHROMS:
                for s in range(1, int(fai[c]) + 1, 1_000_000):
                    fh.write(f'{g} {c} {s} {min(s + 1_000_000 - 1, int(fai[c]))}\n')


def stage_sf2(g, c, s, e):
    s, e = int(s), int(e)
    od = os.path.join(W, 'sf2', g)
    os.makedirs(os.path.join(od, 'clr'), exist_ok=True)
    out = os.path.join(od, 'clr', f'{c}_{s}.txt')
    if os.path.exists(out):
        return
    cls = 'X' if c == XCHROM else 'A'
    tmp = tempfile.mkdtemp(prefix='sf2_', dir=os.environ.get('TMPDIR', '/tmp'))
    try:
        d = pd.read_csv(os.path.join(od, f'{c}.sf2.txt'), sep='\t')
        d = d[(d.position >= s - 100_000) & (d.position <= e + 100_000)]
        if len(d) < 50:
            open(out, 'w').write('# too few SNPs\n')
            return
        d.to_csv(os.path.join(tmp, 'in.txt'), sep='\t', index=False)
        with open(os.path.join(tmp, 'grid.txt'), 'w') as fh:
            fh.write('\n'.join(str(x) for x in range(s, e + 1, 2000)) + '\n')
        run(f'{SF2} -lu {tmp}/grid.txt {tmp}/in.txt {od}/{cls}.spect.txt {tmp}/out.txt > /dev/null')
        shutil.move(os.path.join(tmp, 'out.txt'), out + '.tmp')
        os.replace(out + '.tmp', out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- statistics (after both campaigns)
# Breakpoints in IsoJpt1.0 (script 02; In(3R)B from the assembly comparison)
BP = {'In2RA': ('NC_092081.1', 7_409_839, 17_592_005), 'In3RA': ('NC_092082.1', 70_692_434, 77_059_511),
      'In3RB': ('NC_092082.1', 83_509_369, 87_745_869), 'InXA': (XCHROM, 17_940_962, 21_881_681)}
ZONE = 500_000          # breakpoint zone: within 0.5 Mb inside a breakpoint
PAD = 2_000_000         # collinear background: windows farther than 2 Mb from every inversion
MIN_SITES = 10_000      # window kept if >= 10,000 of 50,000 sites pass the filters
# Sato et al. pool-scan peaks next to the left breakpoints (../results/F_sweep_peaks.tsv; max CLR positions
# 70,714,001-70,722,001 and 83,530,001-83,556,001): the test intervals are 70.69-70.80 and 83.50-83.60 Mb.
SATO = {'In3RA': ('NC_092082.1', 70_690_000, 70_800_000), 'In3RB': ('NC_092082.1', 83_500_000, 83_600_000)}


def tajima(tw, tp, n=2 * NGRP):
    i = np.arange(1, n)
    a1, a2 = (1 / i).sum(), (1 / i ** 2).sum()
    b1, b2 = (n + 1) / (3 * (n - 1)), 2 * (n * n + n + 3) / (9 * n * (n - 1))
    c1, c2 = b1 - 1 / a1, b2 - (n + 2) / (a1 * n) + a2 / a1 ** 2
    e1, e2 = c1 / a1, c2 / (a1 * a1 + a2)
    s = tw * a1
    with np.errstate(invalid='ignore', divide='ignore'):
        return (tp - tw) / np.sqrt(e1 * s + e2 * s * (s - 1))


def classify(c, pos):
    """part of each position: '<inv> zone' / '<inv> interior' / '<inv> flank' (0-2 Mb outside) / background_A /
    background_X / chr4."""
    out = np.full(len(pos), 'background_X' if c == XCHROM else 'background_A', dtype=object)
    if c == 'NC_092083.1':
        out[:] = 'chr4'
        return out
    for n, (ch, a, b) in BP.items():
        if ch != c:
            continue
        near = (pos > a - PAD) & (pos < b + PAD)
        out[near] = f'{n} flank'
        inside = (pos >= a) & (pos <= b)
        out[inside] = f'{n} interior'
        out[inside & ((pos - a < ZONE) | (b - pos < ZONE))] = f'{n} zone'
    return out


def stage_stats():
    out = os.path.join(RES, 'DsuzINV_arrangement_diversity')
    L = []

    def log(s=''):
        print(s, flush=True)
        L.append(s)
    G = load_groups()
    groups = list(G.group.unique())
    regs = [x.strip() for x in open(REGIONS) if x.strip()]
    rows = []
    for g in groups:
        for reg in regs:
            f = os.path.join(W, 'theta', g, reg.replace(':', '_').replace('-', '_') + '.w50k.tsv')
            assert os.path.exists(f), f'missing {f}'
            d = pd.read_csv(f, sep='\t')
            d['group'] = g
            rows.append(d)
    Wd = pd.concat(rows, ignore_index=True)
    Wd['mid'] = (Wd.start + Wd.end) // 2
    Wd = pd.concat([d.assign(part=classify(c, d.mid.values)) for c, d in Wd.groupby('chrom', sort=False)])
    Wd['ok'] = Wd.nSites >= MIN_SITES
    Wd['pi'] = Wd.tP / Wd.nSites
    Wd['thetaW'] = Wd.tW / Wd.nSites
    Wd['D'] = tajima(Wd.tW.values, Wd.tP.values)
    Wd.to_csv(out + '_windows.tsv.gz', sep='\t', index=False, float_format='%.6g')
    log('DsuzINV script 53 stats: diversity and Tajima\'s D within arrangements (US females, 20 per group)')
    log(f'windows: {Wd.groupby("group").size().iloc[0]:,} per group of 50 kb; kept (>= {MIN_SITES:,} sites): '
        + ', '.join(f'{g} {int(d.ok.sum())}' for g, d in Wd.groupby('group')))

    # background per group (background D differs between groups; not explained by coverage, see the Spearman line)
    bg = {}
    log('\n== Background (collinear windows > 2 Mb from every inversion): pi (sum tP / sum sites), median window D')
    for g, d in Wd[Wd.ok].groupby('group'):
        for cls in ('background_A', 'background_X'):
            b = d[d.part == cls]
            bg[(g, cls)] = dict(pi=b.tP.sum() / b.nSites.sum(), D=b.D.median(), n=len(b))
        cov = G[G.group == g].coverage.median()
        log(f'  {g:10s} median coverage {cov:5.1f}x  autosomes pi {bg[(g, "background_A")]["pi"]:.5f} D '
            f'{bg[(g, "background_A")]["D"]:+.3f} ({bg[(g, "background_A")]["n"]} windows); X pi '
            f'{bg[(g, "background_X")]["pi"]:.5f} D {bg[(g, "background_X")]["D"]:+.3f}')
    covs = G.groupby('group').coverage.median()
    dA = pd.Series({g: bg[(g, 'background_A')]['D'] for g in groups})
    log(f'  Spearman correlation of background D with median coverage over the 9 groups: '
        f'{pd.Series(dA).corr(covs[dA.index], method="spearman"):.2f}')

    # per inversion, per group, per part: pi relative to the group's background; D minus background median
    res = []
    for n, (c, a, b) in BP.items():
        cls = 'background_X' if c == XCHROM else 'background_A'
        for g in [f'{n}_der', f'{n}_anc', 'mixed']:
            d = Wd[(Wd.group == g) & Wd.ok]
            for part in ('zone', 'interior', 'flank'):
                x = d[d.part == f'{n} {part}']
                if x.empty:
                    continue
                pi = x.tP.sum() / x.nSites.sum()
                blk = (x.start // 1_000_000).values      # delete-one-1-Mb-block jackknife
                ub = np.unique(blk)
                reps = np.array([x.tP[blk != k].sum() / x.nSites[blk != k].sum() for k in ub])
                se = np.sqrt((len(ub) - 1) / len(ub) * ((reps - reps.mean()) ** 2).sum()) if len(ub) > 1 else np.nan
                res.append(dict(inversion=n, group=g, arrangement=g.split('_')[-1] if g != 'mixed' else 'mixed',
                                part=part, windows=len(x), pi=pi, pi_se=se, pi_rel=pi / bg[(g, cls)]['pi'],
                                pi_rel_se=se / bg[(g, cls)]['pi'], D_median=x.D.median(),
                                D_rel=x.D.median() - bg[(g, cls)]['D']))
    R = pd.DataFrame(res)
    R.to_csv(out + '.tsv', sep='\t', index=False, float_format='%.5g')
    log('\n== Inside each inversion: pi relative to the same group\'s collinear background (pi_rel; SE from a 1-Mb block')
    log('   jackknife) and median window Tajima\'s D minus the background median (D_rel). zone = within 0.5 Mb inside a')
    log('   breakpoint; interior = rest of the inversion; flank = 0-2 Mb outside')
    log(R.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    log('   Note: pi_rel > 1 also in the flanks and in the mixed group, because the background includes')
    log('   low-diversity sequence and the inversions lie in high-diversity sequence; use the derived / ancestral ratio below.')

    # derived / ancestral pi in the same windows (windows kept in both groups)
    def ratio_jk(x, blk):
        num = x.tP_d / x.n_d
        r = lambda m: (x.tP_d[m].sum() / x.n_d[m].sum()) / (x.tP_a[m].sum() / x.n_a[m].sum())
        est = r(np.ones(len(x), bool))
        ub = np.unique(blk)
        reps = np.array([r(blk != k) for k in ub])
        se = np.sqrt((len(ub) - 1) / len(ub) * ((reps - reps.mean()) ** 2).sum()) if len(ub) > 1 else np.nan
        assert np.isfinite(num).all()
        return est, se, len(ub)
    dr = []
    for n, (c, a, b) in BP.items():
        d = Wd[(Wd.group == f'{n}_der') & Wd.ok][['chrom', 'start', 'mid', 'part', 'tP', 'nSites']]
        an = Wd[(Wd.group == f'{n}_anc') & Wd.ok][['chrom', 'start', 'tP', 'nSites']]
        x = d.merge(an, on=['chrom', 'start'], suffixes=('_d', '_a')).rename(columns={'nSites_d': 'n_d', 'nSites_a': 'n_a'})
        x = x[x.chrom == c]
        sets = [(p, x[x.part == f'{n} {p}'], '1-Mb blocks') for p in ('zone', 'interior', 'flank')]
        for side, bp, sg in (('proximal', a, 1), ('distal', b, -1)):
            dist = sg * (x.mid - bp)
            sets.append((f'{side} 0-250 kb inside', x[(dist >= 0) & (dist < 250_000)], 'windows'))
            sets.append((f'{side} 0-250 kb outside', x[(dist < 0) & (dist >= -250_000)], 'windows'))
        for p, y, unit in sets:
            blk = (y.start // 1_000_000).values if unit == '1-Mb blocks' else y.start.values
            est, se, k = ratio_jk(y, blk)
            dr.append(dict(inversion=n, part=p, windows=len(y), pi_der=y.tP_d.sum() / y.n_d.sum(),
                           pi_anc=y.tP_a.sum() / y.n_a.sum(), ratio=est, ratio_se=se, jackknife_unit=unit, units=k))
    DR = pd.DataFrame(dr)
    DR.to_csv(out + '_der_anc.tsv', sep='\t', index=False, float_format='%.5g')
    log('\n== Derived / ancestral pi in the same 50-kb windows (windows kept in both groups; delete-one jackknife SE over')
    log('   1-Mb blocks for zone / interior / flank, over windows for the 250-kb ends). Expected about 1 outside.')
    for x in DR.itertuples():
        log(f'  {x.inversion:6s} {x.part:26s} windows {x.windows:4d}  pi der {1000 * x.pi_der:6.2f} anc '
            f'{1000 * x.pi_anc:6.2f} (x 1e-3)  ratio {x.ratio:.3f} (SE {x.ratio_se:.3f})')

    # Tajima's D on the chromosome that carries the inversion, outside it, by group
    log('\n== Median window Tajima\'s D 2-10 Mb outside each inversion on the same chromosome (collinear; > 2 Mb from every')
    log('   other inversion), minus the group\'s genome background median. "others" = mean over the groups not chosen by')
    log('   karyotype of an inversion on this chromosome. Groups chosen at this inversion vs the others:')
    td = []
    for n, (c, a, b) in BP.items():
        d = Wd[(Wd.chrom == c) & Wd.ok]
        dist = np.minimum(np.abs(d.mid - a), np.abs(d.mid - b))
        outside = (d.mid < a) | (d.mid > b)
        sel = outside & (dist >= PAD) & (dist <= 10_000_000)
        for m, (ch, a2, b2) in BP.items():
            if m != n and ch == c:
                sel &= (d.mid < a2 - PAD) | (d.mid > b2 + PAD)
        d = d[sel]
        cls = 'background_X' if c == XCHROM else 'background_A'
        same_chr = {m for m, (ch, _, _) in BP.items() if ch == c}
        vals = {}
        for g, y in d.groupby('group'):
            vals[g] = y.D.median() - bg[(g, cls)]['D']
            td.append(dict(inversion=n, group=g, windows=len(y), D_median=y.D.median(), D_minus_background=vals[g]))
        oth = [g for g in vals if g != 'mixed' and g.rsplit('_', 1)[0] not in same_chr] + ['mixed']
        log(f'  {n:6s} ({int(sel.sum() / len(vals))} windows): der {vals[n + "_der"]:+.2f}, anc {vals[n + "_anc"]:+.2f}, '
            f'mixed {vals["mixed"]:+.2f}, others {np.mean([vals[g] for g in oth]):+.2f} '
            f'(range {min(vals[g] for g in oth):+.2f} to {max(vals[g] for g in oth):+.2f}; {len(oth)} groups)')
    pd.DataFrame(td).to_csv(out + '_chromosome_D.tsv', sep='\t', index=False, float_format='%.5g')
    log('   Interpretation: choosing flies by karyotype changes the site frequency spectrum over many megabases of the')
    log('   chromosome, in both arrangements; the cause (linkage of the arrangement with ancestry or with shared')
    log('   haplotypes in the invaded range) was not tested. Tajima\'s D inside an inversion is therefore not a measure of')
    log('   selection within one arrangement in these samples.')
    log(f'\nnumpy {np.__version__}, pandas {pd.__version__}; ANGSD 0.940; seed {SEED}')
    with open(out + '.log', 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    return Wd, R, bg


def stage_sweepstats():
    """SweepFinder2 CLR within each group; thresholds from the group's own collinear grid points."""
    out = os.path.join(RES, 'DsuzINV_arrangement_sweeps')
    L = []

    def log(s=''):
        print(s, flush=True)
        L.append(s)
    G = load_groups()
    groups = list(G.group.unique())
    inp = [x.split() for x in open(os.path.join(W, 'sf2_inputs.txt')) if x.strip()]
    rows = []
    for g, c, s, e in inp:
        f = os.path.join(W, 'sf2', g, 'clr', f'{c}_{s}.txt')
        assert os.path.exists(f), f'missing {f}'
        if open(f).readline().startswith('#'):
            continue
        d = pd.read_csv(f, sep='\t')
        d.columns = [x.strip() for x in d.columns]
        rows.append(pd.DataFrame({'group': g, 'chrom': c, 'pos': d.location.astype(int), 'clr': d.LR}))
    C = pd.concat(rows, ignore_index=True)
    C = pd.concat([d.assign(part=classify(c, d.pos.values)) for c, d in C.groupby('chrom', sort=False)])
    C.to_csv(out + '_grid.tsv.gz', sep='\t', index=False, float_format='%.5g')
    log('DsuzINV script 53 sweepstats: SweepFinder2 CLR within arrangements (US females, n = 40 chromosomes)')
    thr = {}
    for g, d in C.groupby('group'):
        for cls in ('background_A', 'background_X'):
            v = d[d.part == cls].clr.values
            thr[(g, cls)] = (np.percentile(v, 99), np.percentile(v, 99.9), len(v))
    log('\n== Thresholds: 99th and 99.9th percentiles of the group\'s CLR at collinear grid points (2-kb grid)')
    for g in groups:
        a, x = thr[(g, 'background_A')], thr[(g, 'background_X')]
        log(f'  {g:10s} autosomes {a[0]:7.2f} {a[1]:7.2f} ({a[2]:,} points); X {x[0]:7.2f} {x[1]:7.2f} ({x[2]:,})')
    res = []
    for n, (c, a, b) in BP.items():
        cls = 'background_X' if c == XCHROM else 'background_A'
        for g in [f'{n}_der', f'{n}_anc', 'mixed']:
            d = C[C.group == g]
            t99, t999, _ = thr[(g, cls)]
            for part in ('zone', 'interior', 'flank'):
                x = d[d.part == f'{n} {part}']
                res.append(dict(inversion=n, group=g, part=part, points=len(x), frac_gt_p99=(x.clr > t99).mean(),
                                frac_gt_p999=(x.clr > t999).mean(), max_clr=x.clr.max(),
                                max_pos=int(x.pos.iloc[x.clr.values.argmax()]) if len(x) else np.nan))
    R = pd.DataFrame(res)
    R.to_csv(out + '.tsv', sep='\t', index=False, float_format='%.5g')
    log('\n== Fraction of grid points above the group\'s 99th / 99.9th percentile (expected 0.01 / 0.001 under the'
        ' background distribution)')
    log(R.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    log('\n== Sato et al. pool-scan loci (max CLR in the interval; percentile = share of the group\'s collinear points'
        ' below it)')
    for n, (c, a, b) in SATO.items():
        for g in [f'{n}_der', f'{n}_anc', 'mixed']:
            d = C[(C.group == g) & (C.chrom == c) & (C.pos >= a) & (C.pos <= b)]
            ref = C[(C.group == g) & (C.part == 'background_A')].clr.values
            m = d.clr.max()
            log(f'  {n} {c}:{a:,}-{b:,} {g:10s} max CLR {m:7.2f} at {int(d.pos.iloc[d.clr.values.argmax()]):,}; '
                f'percentile {100 * (ref < m).mean():.2f}')
    with open(out + '.log', 'w') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'stats':
        stage_stats()
        sys.exit()
    if st == 'sweepstats':
        stage_sweepstats()
        sys.exit()
    if st == 'groups':
        stage_groups()
    elif st == 'region':
        stage_region(sys.argv[2], sys.argv[3].split(',') if len(sys.argv) > 3 else None)
    elif st == 'sf2input':
        stage_sf2input()
    elif st == 'sf2':
        stage_sf2(*sys.argv[2].split())
    else:
        raise SystemExit(f'unknown stage {st}')
