#!/usr/bin/env python3
"""DsuzINV script 59: feasibility checks for short, positive-signal genotyping assays of In(3R)A.

Question: the In(3R)A junction primers work poorly, and a missing long-range product does not
show that the arrangement is absent. Which alternative assays are feasible?

Checks (no primer design here):
1. Junction coordinates in RU_1.0. The derived junctions lie between the outer and inner set-A/B primer sites
   (C-D junction: 3_707_D 16,297,655 .. 3_707_C2 16,302,150; A-B junction: 3_707_B 23,046,243 .. 3_707_A 23,050,400;
   NC_089022.1, from results/DsuzINV_pcr_insilico_all.tsv). A first version of scripts 20, 22, 28,
   33 and 50 used the interpolated interval 16,275,420-22,933,761; this script measures the difference.
2. Structure of the two derived junction segments in RU_1.0: inverted copies inside each segment (self BLAST) and
   genome copy number along each segment (hits elsewhere in RU_1.0, >= 90% identity, >= 100 bp).
3. Specificity of a primer inside the palindrome arms: BLAST of both arms against +-5 kb around both ancestral
   junctions of the Yantai assembly (ancestral In(3R)A; products of script 56).
4. Diagnostic SNPs near the junctions, before lift-over to IsoJpt1.0: genotype dosages genotypes/snp/inv_3R70.dos.gz
   (Lewald flies on RU_1.0 coordinates; 0/1/2 ALT dosage, 9 missing); training flies as script 28 (unrelated wild
   flies, fly_sets in_main, homozygous by the script-22 final calls); >= 5 flies with data per class; |dp| = |p_der -
   p_anc|. Counts by distance inside each junction, clusters (gap <= 600 bp) for short amplicons, and the share of
   diagnostic SNPs (|dp| >= 0.8) within 0.5 Mb of a breakpoint under the old and the primer-defined interval.

Run from Dsuz_inversions/ (about 2 min, 1 CPU):
  unset LD_LIBRARY_PATH; ~/anaconda3/envs/jupyter-ml/bin/python scripts/59_inv3RA_short_assay_checks.py
Software: Python 3.9.6, numpy 1.21.1, pandas 1.3.1; samtools (envs/sv); BLAST+ 2.17.0
(/ru-auth/local/home/asato/scratch/conda_envs/blast_env). No random steps.
Outputs: results/DsuzINV_inv3RA_short_assay_checks.log, ..._snp_clusters.tsv
"""
import gzip
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
OUT = os.path.join(RES, 'DsuzINV_inv3RA_short_assay_checks')
SAM = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin/samtools'
BL = '/ru-auth/local/home/asato/scratch/conda_envs/blast_env/bin'
RU = os.path.join(P, 'data', 'ref', 'RU_1.0.fa')
YT = os.path.join(P, 'public_data/A_assemblies/GCA_050084665.1/ncbi_dataset/data/GCA_050084665.1/'
                     'GCA_050084665.1_ASM5008466v1_genomic.fna')
CH = 'NC_089022.1'
JX = {'C-D (RU 16.30 = Iso 77.06)': (16_297_655, 16_302_150), 'A-B (RU 23.05 = Iso 70.69)': (23_046_243, 23_050_400)}
OLD = (16_275_420, 22_933_761)
NEW = (16_302_150, 23_046_243)            # inner primer sites (3_707_C2 3' end, 3_707_B 5' end)
YANTAI = {'Yantai B-D2 +-5 kb': ('CM114352.1', 16_252_901 - 5000, 16_255_793 + 5000),
          'Yantai A-C2 +-5 kb': ('CM114352.1', 22_929_716 - 5000, 22_930_184 + 5000)}
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def faidx(fa, region, name):
    out = subprocess.run([SAM, 'faidx', fa, region], capture_output=True, text=True, check=True).stdout
    seq = ''.join(out.split('\n')[1:])
    assert len(seq) > 0, region
    return f'>{name}\n{seq}\n', len(seq)


def blast(q, extra):
    cols = 'q s pid len qs qe ss se ev'.split()
    r = subprocess.run([f'{BL}/blastn', '-query', q, '-outfmt', '6 ' + ' '.join(
        ['qseqid', 'sseqid', 'pident', 'length', 'qstart', 'qend', 'sstart', 'send', 'evalue']), '-evalue', '1e-10',
        '-dust', 'no'] + extra, capture_output=True, text=True, check=True).stdout
    return pd.read_csv(pd.io.common.StringIO(r), sep='\t', names=cols) if r.strip() else pd.DataFrame(columns=cols)


log('DsuzINV script 59')
with tempfile.TemporaryDirectory(dir=RES) as tmp:
    # ---- 2. junction structure in RU_1.0
    db = os.path.join(tmp, 'RU')
    subprocess.run([f'{BL}/makeblastdb', '-in', RU, '-dbtype', 'nucl', '-out', db], capture_output=True, check=True)
    arms = {}
    for name, (a, b) in JX.items():
        fa, n = faidx(RU, f'{CH}:{a}-{b}', 'q')
        assert n == b - a + 1
        qf = os.path.join(tmp, 'q.fa')
        open(qf, 'w').write(fa)
        h = blast(qf, ['-db', db, '-max_target_seqs', '100000', '-max_hsps', '100000'])
        h = h[(h.pid >= 90) & (h.len >= 100)]
        on_self = (h.s == CH) & (np.minimum(h.ss, h.se) <= b) & (np.maximum(h.ss, h.se) >= a)
        inv = h[on_self & ~((h.qs == 1) & (h.qe == n)) & ((h.se < h.ss))].copy()  # inverted copies within the segment
        # the two arms must not overlap (a hit across the palindrome centre aligns the centre to itself)
        inv = inv[(inv.se - a + 1 > inv.qe) | (inv.ss - a + 1 < inv.qs)]
        top = inv.sort_values('len', ascending=False).iloc[0]
        a1 = (int(top.qs), int(top.qe))
        a2 = (int(min(top.ss, top.se)) - a + 1, int(max(top.ss, top.se)) - a + 1)
        (l1, r1), (l2, r2) = sorted([a1, a2])
        arms[name] = (a + l1 - 1, a + r1 - 1)
        log(f'\n{name}: segment {CH}:{a:,}-{b:,} ({n:,} bp between the outer and inner primer sites)')
        log(f'  longest inverted pair: arms at {l1}-{r1} and {l2}-{r2} (segment positions), {top.len} bp, '
            f'{top.pid:.1f}% identity; spacer {l2 - r1 - 1} bp; unique flank before arm 1 {l1 - 1} bp, after arm 2 '
            f'{n - r2} bp')
        cov = np.zeros(n, int)
        for _, r in h[~on_self].iterrows():
            cov[r.qs - 1:r.qe] += 1
        log('  genome copies elsewhere (median per 200-bp window): ' +
            ' '.join(f'{i * 200}:{int(np.median(cov[i * 200:(i + 1) * 200]))}' for i in range((n + 199) // 200)))
    # ---- 3. arms near the Yantai ancestral junctions
    af = os.path.join(tmp, 'arms.fa')
    with open(af, 'w') as fh:
        for name, (a, b) in arms.items():
            fh.write(faidx(RU, f'{CH}:{a}-{b}', name.split()[0])[0])
    yf = os.path.join(tmp, 'yantai.fa')
    with open(yf, 'w') as fh:
        for name, (c, a, b) in YANTAI.items():
            fh.write(faidx(YT, f'{c}:{a}-{b}', name.replace(' ', '_'))[0])
    hy = blast(af, ['-subject', yf])
    log(f'\nArms vs Yantai (ancestral) +-5 kb around both ancestral junctions: {len(hy)} hits (e <= 1e-10)')
    ha = blast(af, ['-db', db, '-max_target_seqs', '100000', '-max_hsps', '100000'])
    ha = ha[(ha.pid >= 90) & (ha.len >= 100)]
    log('Arm hits in RU_1.0 (>= 90% identity, >= 100 bp; HSPs): ' + ', '.join(
        f'{k} {v}' for k, v in ha.groupby('q').size().items()))

# ---- 4. diagnostic SNPs
samples = [s.strip() for s in open(os.path.join(P, 'genotypes/snp/samples.txt'))]
S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run')
F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
F = F[F.inversion == '3 70.69-77.06'].set_index('run')
main = set(S.index[S.in_main])
der = np.array([s in main and F.loc[s, 'final_call'] == 'ref/ref' for s in samples])   # IsoJpt1.0 order = derived
anc = np.array([s in main and F.loc[s, 'final_call'] == 'alt/alt' for s in samples])
pos, G = [], []
with gzip.open(os.path.join(P, 'genotypes/snp/inv_3R70.dos.gz'), 'rt') as fh:
    for line in fh:
        p, g = line.split()
        assert len(g) == len(samples)
        pos.append(int(p))
        G.append(np.frombuffer(g.encode(), dtype=np.uint8) - 48)
pos, G = np.array(pos), np.vstack(G)
assert set(np.unique(G)) <= {0, 1, 2, 9}


def freq(cols):
    g = G[:, cols]
    ok = g != 9
    return np.where(ok, g, 0).sum(1) / np.maximum(2 * ok.sum(1), 1), ok.sum(1)


pd_, nd = freq(der)
pa, na = freq(anc)
ok = (nd >= 5) & (na >= 5)
dp = np.abs(pd_ - pa)
log(f'\nTraining flies: derived/derived {der.sum()}, ancestral/ancestral {anc.sum()}; SNPs {len(pos):,}')
for lab, (b0, b1) in (('old interval', OLD), ('primer-defined', NEW)):
    ins = (pos > b0) & (pos < b1) & ok & (dp >= 0.8)
    near = ins & ((pos - b0 <= 500_000) | (b1 - pos <= 500_000))
    log(f'{lab:15s} {b0:,}-{b1:,}: diagnostic (|dp| >= 0.8) {ins.sum():,}; within 0.5 Mb {near.sum():,} = '
        f'{near.sum() / ins.sum():.3f} (share of length {1e6 / (b1 - b0):.3f})')
gap = (pos > OLD[1]) & (pos < NEW[1])
outside = (pos > OLD[0]) & (pos < NEW[0])
log(f'inside the inversion but outside the old interval: SNPs {gap.sum():,}, diagnostic {(gap & ok & (dp >= .8)).sum()}')
log(f'outside the inversion but inside the old interval: SNPs {outside.sum():,}, diagnostic '
    f'{(outside & ok & (dp >= .8)).sum()}')
b0, b1 = NEW
inside = (pos > b0) & (pos < b1)
dist = np.where(pos - b0 < b1 - pos, pos - b0, b1 - pos)
side = np.where(pos - b0 < b1 - pos, 'C-D (RU 16.30 = Iso 77.06)', 'A-B (RU 23.05 = Iso 70.69)')
rows = []
for sd in sorted(set(side)):
    for lo, hi in [(0, 20e3), (20e3, 50e3), (50e3, 100e3), (100e3, 200e3)]:
        m = inside & (side == sd) & (dist > lo) & (dist <= hi) & ok
        rows.append((sd, f'{int(lo / 1e3)}-{int(hi / 1e3)} kb', m.sum(), (m & (dp >= .8)).sum(), (m & (dp >= .9)).sum(),
                     (m & (dp >= .95)).sum()))
log('\nDiagnostic SNPs inside In(3R)A by distance from the junction (primer-defined)')
log(pd.DataFrame(rows, columns=['junction', 'distance', 'SNPs', 'dp>=0.8', 'dp>=0.9', 'dp>=0.95']).to_string(index=False))
sel = np.where(inside & ok & (dp >= .9) & (dist <= 200_000))[0]
cl, cur = [], [sel[0]]
for i in sel[1:]:
    if pos[i] - pos[cur[-1]] <= 600 and side[i] == side[cur[-1]]:
        cur.append(i)
    else:
        cl.append(cur)
        cur = [i]
cl.append(cur)
C = pd.DataFrame([dict(junction=side[c[0]], start=pos[c[0]], end=pos[c[-1]], span=pos[c[-1]] - pos[c[0]], n=len(c),
                       dist_kb=round(dist[c[0]] / 1e3, 1), max_dp=round(dp[c].max(), 3),
                       n_dp95=int((dp[c] >= .95).sum())) for c in cl])
C.to_csv(OUT + '_snp_clusters.tsv', sep='\t', index=False)
log('\nClusters (|dp| >= 0.9, gap <= 600 bp, within 200 kb inside) with >= 3 SNPs or any |dp| >= 0.95:')
log(C[(C.n >= 3) | (C.n_dp95 > 0)].to_string(index=False))
open(OUT + '.log', 'w').write('\n'.join(LOG) + '\n')
