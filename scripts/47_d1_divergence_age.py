#!/usr/bin/env python3
"""DsuzINV script 47: plan D1, divergence-based age of each derived arrangement.

Statistic (Corbett-Detig and Hartl 2012): age ratio A = (d_XY - pi_anc) / K at sites near the breakpoints, where d_XY is
the mean number of differences per site between a derived and an ancestral chromosome, pi_anc the diversity among
ancestral chromosomes, and K the divergence of D. suzukii (ancestral chromosomes) from D. subpulchrella at the same
sites. A estimates the age of the derived arrangement as a fraction of the D. suzukii - D. subpulchrella split time
(no mutation rate needed). Gene flux and the invasion bottleneck both bias it: gene flux lowers d_XY (younger), a
bottleneck lowers pi_anc (older). pi_der is reported as well (a young arrangement from one chromosome has pi_der << pi_anc).

Flies: gate G1 fails for native-range flies (South Korea has <= 3 homokaryotypes per arrangement for most
inversions), so the estimate uses unrelated wild US flies (in_main, region USA) and is an INVADED-RANGE estimate.
Groups: homokaryotypes of each arrangement (X: females only), at most 20 flies per group, drawn at random (seed
20261114). Genotypes: script 22 final calls (In(2R)A, In(3R)A, In(X)A; IsoJpt1.0 = ref = derived) and script 35 calls
(In(3R)B; alt/alt = derived, ref/ref = ancestral).
Sites: 100 kb inside each breakpoint ('left', 'right'), the central 200 kb ('middle'; gene flux is expected to be
highest there), and two collinear control regions of 200 kb (2L 12.0-12.2 Mb, chromosome 3 12.0-12.2 Mb), where the
same groups should give d_XY - pi_anc close to 0. Exons of the RefSeq annotation (GCF_043229965.1-RS_2025_01) are
excluded. Only sites with a D. subpulchrella base (script-41a alignment, exactly one primary alignment, MAPQ >= 5) are
used (ANGSD -anc skips N).
Reads: overlap-clipped (bamUtil clipOverlap) region BAMs; ANGSD 0.940 filters as script 43 (GL 2, MAPQ/BQ >= 20, proper
pairs, BAQ, -C 50); -minInd = half of the group.
Estimation: 2D SFS (realSFS) per 10-kb block; statistics from the summed spectrum; delete-one-block jackknife SE.

Stages: dsub | clip | saf | stats. Run: scripts/47_d1_divergence_age.sbatch or
  ~/anaconda3/envs/jupyter-ml/bin/python scripts/47_d1_divergence_age.py <stage> [--test]
Outputs: genotypes/angsd/d1/ (work); asm/outgroup/Dsub_on_IsoJpt1.0.fa; results/DsuzINV_D1_age{.log,.tsv,_blocks.tsv}
"""
import gzip
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pysam

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
TEST = '--test' in sys.argv
W = os.path.join(P, 'genotypes', 'angsd', 'd1' + ('_test' if TEST else ''))
OUT = os.path.join(RES, 'DsuzINV_D1_age') if not TEST else os.path.join(W, 'TEST_D1_age')
E = os.path.join(os.path.dirname(P), 'envs', 'inv_popgen', 'bin')
SAM = os.path.join(os.path.dirname(P), 'envs', 'align', 'bin', 'samtools')
REF = os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa')
DSUB = os.path.join(P, 'asm', 'outgroup', 'Dsub_on_IsoJpt1.0.fa')
GFF = '/ru-auth/local/home/asato/scratch/genome/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.gff.gz'
T = int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))
SEED = 20261114
NMAX = 6 if TEST else 20
BLOCK = 10_000
INV = {'In2RA': ('NC_092081.1', 7_410_000, 17_590_000, '2R 7.41-17.59'),
       'In3RA': ('NC_092082.1', 70_690_000, 77_060_000, '3 70.69-77.06'),
       'In3RB': ('NC_092082.1', 83_510_000, 87_750_000, None),
       'InXA': ('NC_092084.1', 17_940_000, 21_880_000, 'X 17.94-21.88')}
CONTROLS = [('control_2L', 'NC_092080.1', 12_000_000, 12_200_000), ('control_3L', 'NC_092082.1', 12_000_000, 12_200_000)]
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


def parts(name):
    c, a, b, _ = INV[name]
    mid = (a + b) // 2
    p = [('left', c, a, a + 100_000), ('right', c, b - 100_000, b), ('middle', c, mid - 100_000, mid + 100_000)]
    p += [(lab, ch, s, e) for lab, ch, s, e in CONTROLS]
    if TEST:
        p = [(lab, ch, s, s + 20_000) for lab, ch, s, e in p if lab in ('left', 'control_2L')]
    return p


# ---------------------------------------------------------------- dsub
def stage_dsub():
    """D. subpulchrella base at each IsoJpt1.0 position, all chromosomes (script 41b logic, D. subpulchrella only)."""
    if os.path.exists(DSUB + '.fai'):
        return
    CODE = np.zeros(256, np.uint8)
    for i, b in enumerate('ACGT'):
        CODE[ord(b)] = CODE[ord(b.lower())] = i + 1
    fa = pysam.FastaFile(REF)
    lens = dict(zip(fa.references, fa.lengths))
    ref = {c: CODE[np.frombuffer(fa.fetch(c).encode(), np.uint8)] for c in fa.references}
    base = {c: np.zeros(n, np.uint8) for c, n in lens.items()}
    cov = {c: np.zeros(n, np.uint8) for c, n in lens.items()}
    cs_re = re.compile(r'(:\d+|\*[a-z][a-z]|[+\-][a-z]+)')
    with gzip.open(os.path.join(P, 'asm', 'outgroup', 'IsoJpt_tgt_Dsub.paf.gz'), 'rt') as fh:
        for line in fh:
            f = line.rstrip('\n').split('\t')
            tags = dict((t[:2], t[5:]) for t in f[12:])
            if tags.get('tp') != 'P':
                continue
            chrom, ts, te, mapq = f[5], int(f[7]), int(f[8]), int(f[11])
            c = cov[chrom][ts:te]
            np.minimum(c.astype(np.uint16) + 1, 255, out=c, casting='unsafe')
            if mapq < 5:
                continue
            pos = ts
            b = base[chrom]
            for op in cs_re.findall(tags['cs']):
                if op[0] == ':':
                    n = int(op[1:]); b[pos:pos + n] = ref[chrom][pos:pos + n]; pos += n
                elif op[0] == '*':
                    b[pos] = CODE[ord(op[2])]; pos += 1
                elif op[0] == '-':
                    pos += len(op) - 1
            assert pos == te
    LET = np.frombuffer(b'NACGT', np.uint8)
    with open(DSUB + '.tmp', 'w') as fh:
        for c in fa.references:
            base[c][cov[c] != 1] = 0
            s = LET[base[c]].tobytes().decode()
            fh.write(f'>{c}\n')
            for i in range(0, len(s), 80):
                fh.write(s[i:i + 80] + '\n')
    os.replace(DSUB + '.tmp', DSUB)
    pysam.faidx(DSUB)
    log('D. subpulchrella FASTA: ' + '; '.join(f'{c} {(base[c] > 0).mean():.3f}' for c in
                                               ['NC_092080.1', 'NC_092081.1', 'NC_092082.1', 'NC_092084.1']))


# ---------------------------------------------------------------- groups, sites, clip
def groups():
    S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run')
    F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
    B = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t').set_index('run')
    main = set(S.index[S.in_main.astype(bool)])
    rng = np.random.default_rng(SEED)
    out = {}
    for n, (c, a, b, lab) in INV.items():
        if lab is None:
            d = B[B.index.isin(main)]
            usa = [r for r in d.index if F[(F.run == r)].region.iloc[0] == 'USA']
            d = d.loc[usa]
            der = sorted(d.index[d.inv3RB_call == 'alt/alt'])
            anc = sorted(d.index[d.inv3RB_call == 'ref/ref'])
        else:
            d = F[(F.inversion == lab) & F.run.isin(main) & (F.region == 'USA')]
            if n == 'InXA':
                d = d[d.sex == 'female']
            der = sorted(d.run[d.final_call == 'ref/ref'])
            anc = sorted(d.run[d.final_call == 'alt/alt'])
        n_der, n_anc = len(der), len(anc)
        der = sorted(rng.choice(der, min(NMAX, len(der)), replace=False))
        anc = sorted(rng.choice(anc, min(NMAX, len(anc)), replace=False))
        out[n] = {'der': list(der), 'anc': list(anc), 'available': (n_der, n_anc)}
    return out


def exon_mask():
    ex = {}
    with gzip.open(GFF, 'rt') as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            f = line.split('\t')
            if len(f) > 4 and f[2] == 'exon':
                ex.setdefault(f[0], []).append((int(f[3]) - 1, int(f[4])))
    return ex


def stage_clip():
    os.makedirs(os.path.join(W, 'clipped'), exist_ok=True)
    G = groups()
    allp = {(lab, c, s, e) for n in INV for lab, c, s, e in parts(n)}
    bed = os.path.join(W, 'regions.bed')
    with open(bed, 'w') as fh:
        for lab, c, s, e in sorted(allp, key=lambda x: (x[1], x[2])):
            fh.write(f'{c}\t{s}\t{e}\n')
    flies = sorted({r for g in G.values() for k in ('der', 'anc') for r in g[k]})
    log(f'clip: {len(flies)} flies; regions {len(allp)}')
    for n, g in G.items():
        log(f'  {n}: derived homokaryotypes available {g["available"][0]}, used {len(g["der"])}; ancestral available '
            f'{g["available"][1]}, used {len(g["anc"])}')

    def one(r):
        out = os.path.join(W, 'clipped', f'{r}.bam')
        if os.path.exists(out + '.bai'):
            return
        tmp = out + '.tmp.bam'
        src = os.path.join(P, 'realigned', 'IsoJpt1.0', f'{r}.bam')
        run(f'{SAM} view -b -M -L {bed} -o {tmp} {src} && {SAM} index {tmp}')
        run(f'{E}/bam clipOverlap --in {tmp} --out {out} > {out}.stats 2>&1 && {SAM} index {out}')
        os.remove(tmp); os.remove(tmp + '.bai')

    with ThreadPoolExecutor(T) as ex_:
        list(ex_.map(one, flies))
    # sites file: region positions outside exons
    ex = exon_mask()
    sf = os.path.join(W, 'sites.txt')
    n_all = n_keep = 0
    with open(sf, 'w') as fh:
        for lab, c, s, e in sorted(allp, key=lambda x: (x[1], x[2])):
            m = np.ones(e - s, bool)
            for a, b in ex.get(c, []):
                if b > s and a < e:
                    m[max(a, s) - s:min(b, e) - s] = False
            n_all += e - s; n_keep += int(m.sum())
            for i in np.where(m)[0]:
                fh.write(f'{c}\t{s + i + 1}\n')
    run(f'{E}/angsd sites index {sf}')
    log(f'sites outside exons: {n_keep:,} of {n_all:,}')


# ---------------------------------------------------------------- saf and 2D SFS
def stage_saf():
    G = groups()
    sf = os.path.join(W, 'sites.txt')
    jobs = []
    for n, g in G.items():
        rf = os.path.join(W, f'{n}.rf')
        with open(rf, 'w') as fh:
            # ANGSD needs the -rf regions sorted by reference order and position.
            order = {c: i for i, c in enumerate(pysam.FastaFile(REF).references)}
            for lab, c, s, e in sorted(parts(n), key=lambda x: (order[x[1]], x[2])):
                fh.write(f'{c}:{s + 1}-{e}\n')
        for k in ('der', 'anc'):
            o = os.path.join(W, f'{n}_{k}')
            with open(o + '.bams', 'w') as fh:
                fh.write('\n'.join(os.path.join(W, 'clipped', f'{r}.bam') for r in g[k]) + '\n')
            if not os.path.exists(o + '.saf.idx'):
                nf = len(g[k])
                run(f'{E}/angsd -b {o}.bams -ref {REF} -anc {DSUB} -rf {rf} -sites {sf} -out {o} -GL 2 -doSaf 1 '
                    f'-minMapQ 20 -minQ 20 -remove_bads 1 -uniqueOnly 1 -only_proper_pairs 1 -C 50 -baq 1 -doCounts 1 '
                    f'-minInd {max(2, nf // 2)} -setMaxDepth {nf * 60} -P {min(T, 4)}')
        for lab, c, s, e in parts(n):
            for bs in range(s, e, BLOCK):
                jobs.append((n, lab, c, bs, min(bs + BLOCK, e)))
    log(f'saf done; {len(jobs)} blocks of {BLOCK // 1000} kb for 2D spectra')

    def one(j):
        # a realSFS error or an output that is not exactly one spectrum is reported, not written as
        # an empty file that the stats stage skips without a message.
        n, lab, c, bs, be = j
        f = os.path.join(W, f'2d_{n}_{lab}_{bs}.sfs')
        if os.path.exists(f):
            return None
        r = subprocess.run(f'{E}/realSFS {W}/{n}_der.saf.idx {W}/{n}_anc.saf.idx -r {c}:{bs + 1}-{be} -P 1 '
                           f'-seed {SEED} -maxIter 200', shell=True, capture_output=True, text=True)
        lines = [x for x in r.stdout.splitlines() if x.strip()]
        if r.returncode != 0 or len(lines) != 1:
            return f'{n} {lab} {c}:{bs + 1}-{be}: returncode {r.returncode}, {len(lines)} lines; {r.stderr[-300:]}'
        with open(f, 'w') as fh:
            fh.write(lines[0] + '\n')
        return None
    with ThreadPoolExecutor(T) as ex_:
        bad = [x for x in ex_.map(one, jobs) if x]
    log(f'realSFS failed for {len(bad)} of {len(jobs)} blocks' + (':' if bad else ''))
    for x in bad:
        log('  ' + x.replace('\n', ' '))
    if len(bad) > 0.05 * len(jobs):
        raise RuntimeError('realSFS failed for more than 5% of blocks')


# ---------------------------------------------------------------- statistics
def stage_stats():
    G = groups()
    rows, brows = [], []
    for n, g in G.items():
        n1, n2 = 2 * len(g['der']), 2 * len(g['anc'])
        i = np.arange(n1 + 1)[:, None] / n1
        j = np.arange(n2 + 1)[None, :] / n2
        w_dxy = i * (1 - j) + j * (1 - i)
        w_pa = 2 * j * (1 - j) * n2 / (n2 - 1) * np.ones_like(i)
        w_pd = 2 * i * (1 - i) * n1 / (n1 - 1) * np.ones_like(j)
        w_ka = j * np.ones_like(i)       # frequency of the non-D. subpulchrella allele among ancestral chromosomes
        w_kd = i * np.ones_like(j)
        for lab, c, s, e in parts(n):
            for bs in range(s, e, BLOCK):
                f = os.path.join(W, f'2d_{n}_{lab}_{bs}.sfs')
                txt = open(f).read().split() if os.path.exists(f) else []
                if len(txt) != (n1 + 1) * (n2 + 1):
                    continue
                m = np.array(txt, float).reshape(n1 + 1, n2 + 1)
                brows.append(dict(inversion=n, part=lab, start=bs, sites=m.sum(), dxy=(m * w_dxy).sum(),
                                  pi_anc=(m * w_pa).sum(), pi_der=(m * w_pd).sum(), K_anc=(m * w_ka).sum(),
                                  K_der=(m * w_kd).sum()))
    Bk = pd.DataFrame(brows)
    Bk.to_csv(OUT + '_blocks.tsv', sep='\t', index=False, float_format='%.6g')

    def est(d):
        tot = d[['sites', 'dxy', 'pi_anc', 'pi_der', 'K_anc', 'K_der']].sum()
        a = (tot.dxy - tot.pi_anc) / tot.K_anc
        reps = []
        for k in d.index:
            t = tot - d.loc[k, ['sites', 'dxy', 'pi_anc', 'pi_der', 'K_anc', 'K_der']]
            reps.append((t.dxy - t.pi_anc) / t.K_anc)
        g = len(reps)
        se = np.sqrt((g - 1) / g * ((np.array(reps) - np.mean(reps)) ** 2).sum()) if g > 1 else np.nan
        return dict(sites=tot.sites, blocks=g, dxy=tot.dxy / tot.sites, pi_anc=tot.pi_anc / tot.sites,
                    pi_der=tot.pi_der / tot.sites, K=tot.K_anc / tot.sites, age_ratio=a, age_ratio_se=se)

    # Number of blocks used per part is logged (expected = part length / BLOCK).
    exp = {(n, lab): len(range(s, e, BLOCK)) for n in G for lab, c, s, e in parts(n)}
    exp.update({(n, 'breakpoints'): exp[(n, 'left')] + exp[(n, 'right')] for n in G})
    exp.update({(n, 'controls'): exp[(n, 'control_2L')] + exp[(n, 'control_3L')] for n in G})
    log('\n== D1. Age ratio A = (d_XY - pi_anc) / K (fraction of the D. suzukii - D. subpulchrella split); USA flies')
    log('   A_corr = A - A(controls): the same two groups of flies give A(controls) != 0 at collinear sites when they differ'
        ' in genome-wide diversity or ancestry; SE of A_corr = sqrt(SE^2 + SE_controls^2) (independent regions)')
    sel = {'breakpoints': ['left', 'right'], 'controls': ['control_2L', 'control_3L']}
    for n, g in G.items():
        res = {}
        for lab in ['left', 'right', 'breakpoints', 'middle', 'control_2L', 'control_3L', 'controls']:
            d = Bk[(Bk.inversion == n) & Bk.part.isin(sel.get(lab, [lab]))] if len(Bk) else Bk
            if d.empty:
                log(f'  {n} {lab}: no blocks (expected {exp[(n, lab)]})')
                continue
            res[lab] = r = dict(inversion=n, part=lab, n_der=len(g['der']), n_anc=len(g['anc']),
                                **est(d.reset_index(drop=True)))
            r['blocks_expected'] = exp[(n, lab)]
            rows.append(r)
        for lab, r in res.items():
            if 'controls' in res and not lab.startswith('control'):
                c = res['controls']
                r['age_ratio_corr'] = r['age_ratio'] - c['age_ratio']
                r['age_ratio_corr_se'] = np.sqrt(r['age_ratio_se'] ** 2 + c['age_ratio_se'] ** 2)
            log(f'  {n} {lab}: blocks {r["blocks"]}/{r["blocks_expected"]}; sites {r["sites"]:,.0f}; d_XY {r["dxy"]:.5f}; '
                f'pi_anc {r["pi_anc"]:.5f}; pi_der {r["pi_der"]:.5f}; K {r["K"]:.4f}; A {r["age_ratio"]:.4f} '
                f'(SE {r["age_ratio_se"]:.4f})' + (f'; A_corr {r["age_ratio_corr"]:.4f} (SE {r["age_ratio_corr_se"]:.4f})'
                                                   if 'age_ratio_corr' in r else ''))
    pd.DataFrame(rows).to_csv(OUT + '.tsv', sep='\t', index=False, float_format='%.6g')


if __name__ == '__main__':
    st = [a for a in sys.argv[1:] if not a.startswith('--')]
    stages = {'dsub': stage_dsub, 'clip': stage_clip, 'saf': stage_saf, 'stats': stage_stats}
    todo = st or list(stages)
    os.makedirs(W, exist_ok=True)
    log(f'\n#### script 47 {" ".join(todo)} ({time.strftime("%Y-%m-%d %H:%M")}); ANGSD 0.940; bamUtil 1.0.15; seed {SEED}; '
        f'CPUs {T}; max flies per group {NMAX}' + (' TEST' if TEST else ''))
    for s in todo:
        stages[s]()
    log(f'done {time.strftime("%Y-%m-%d %H:%M")}')
