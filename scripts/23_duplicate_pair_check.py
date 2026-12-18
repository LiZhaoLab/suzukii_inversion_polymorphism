#!/usr/bin/env python3
"""DsuzINV script 23: are the two duplicate-level KING pairs (script 20) one individual sequenced twice,
and is it the same library?

Pairs: SRR13964120 (USA_California, Watsonville, sample WV2, lane 4) - SRR13964115 (USA_Washington, Olympia, BL2,
lane 5), phi 0.419; SRR13964227 - SRR13964228 (USA_Washington, Napavine, NV3 and NV2, both lane 8), phi 0.401.

Test 1 (SNP genotypes, 2L + 3L control SNPs of script 19): over SNPs called in both flies, IBS0 = fraction of opposite
homozygotes (0 vs 2), discordance = fraction with different genotypes, and the fraction of one fly's heterozygous calls
that are heterozygous in the other. Reference pairs: the 5 Ehime laboratory-strain flies (inbred siblings), the
first-degree USA_Hawaii pairs, and 200 random between-population pairs (seed 20261112). Same individual: IBS0 near 0.
Full siblings in an outbred population: IBS0 about 1/4 of the unrelated value or more.

Test 2 (reads): proper pairs, first read, primary, MAPQ >= 20 in IsoJpt1.0 2L (NC_092080.1) 5-15 Mb, from the realigned
BAMs (duplicates kept). Fragment key = (leftmost position, insert size, strand). Shared fraction = fraction of fly A's
distinct fragment keys found in fly B. One library sequenced in two runs (or one library split between two samples)
shares PCR duplicates: the shared fraction is about the duplicate rate. Two libraries (same DNA or different flies) share
keys only by chance. Controls: random flies of the same lanes, and the Ehime siblings.

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/23_duplicate_pair_check.py
Output: results/DsuzINV_duplicate_pairs.log
"""
import gzip
import os
import subprocess

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
SAM = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin/samtools'
BAM = os.path.join(P, 'realigned', 'IsoJpt1.0', '{}.bam')
REGION = 'NC_092080.1:5000001-15000000'
SEED = 20261112
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def load(name):
    rows = []
    with gzip.open(os.path.join(P, 'genotypes', 'snp', f'{name}.dos.gz'), 'rt') as fh:
        for line in fh:
            rows.append(line.rstrip('\n').split('\t')[1])
    return np.frombuffer(''.join(rows).encode(), dtype=np.uint8).reshape(len(rows), -1) - 48


samples = [s.strip() for s in open(os.path.join(P, 'genotypes', 'snp', 'samples.txt'))]
ix = {s: i for i, s in enumerate(samples)}
q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run')
meta = pd.read_csv(os.path.join(P, 'WGS_Data_Suzukii', 'SRAMetadata.txt'), sep='\t').set_index('Run')
K = pd.read_csv(os.path.join(RES, 'DsuzINV_king_pairs.tsv'), sep='\t')
G = np.vstack([load('ctl_2L'), load('ctl_3L')])
log(f'DsuzINV script 23, {pd.Timestamp.now():%Y-%m-%d %H:%M}; control SNPs {len(G):,}; region for reads {REGION}')

TEST = [('SRR13964120', 'SRR13964115'), ('SRR13964227', 'SRR13964228')]
ehime = [r for r in samples if q.loc[r, 'population'] == 'Japan']
hawaii1 = K[(K.pop1 == 'USA_Hawaii') & (K.pop2 == 'USA_Hawaii') & (K.degree == 'first')][['run1', 'run2']]
rng = np.random.default_rng(SEED)
_pairs = []
while len(_pairs) < 200:   # the KING table keeps only within-population and related pairs, so draw pairs directly
    a, b = rng.choice(samples, 2, replace=False)
    if q.loc[a, 'population'] != q.loc[b, 'population'] and 'Japan' not in (q.loc[a, 'population'], q.loc[b, 'population']):
        _pairs.append((a, b))
between = pd.DataFrame(_pairs, columns=['run1', 'run2'])


def snp_stats(a, b):
    x, y = G[:, ix[a]], G[:, ix[b]]
    ok = (x != 9) & (y != 9)
    x, y = x[ok], y[ok]
    ibs0 = np.mean(np.abs(x.astype(int) - y.astype(int)) == 2)
    disc = np.mean(x != y)
    hx = x == 1
    het_sh = np.mean(y[hx] == 1) if hx.any() else np.nan
    return ibs0, disc, het_sh, int(ok.sum())


log('\n== Test 1. SNP genotypes (2L + 3L control SNPs called in both flies)')
log('  pair                                       IBS0     discordant  het in A also het in B   SNPs')
for a, b in TEST:
    s = snp_stats(a, b)
    log(f'  TEST {a} ({q.loc[a, "population"]}) - {b} ({q.loc[b, "population"]}): {s[0]:.5f}  {s[1]:.4f}  '
        f'{s[2]:.3f}  {s[3]:,}')
for name, pairs in (('Ehime siblings (10 pairs)', [(ehime[i], ehime[j]) for i in range(5) for j in range(i + 1, 5)]),
                    (f'USA_Hawaii first-degree ({len(hawaii1)} pairs)', list(hawaii1.itertuples(index=False))),
                    ('random between-population (200 pairs)', list(between.itertuples(index=False)))):
    st = np.array([snp_stats(a, b) for a, b in pairs])
    log(f'  {name:<40}: IBS0 median {np.median(st[:, 0]):.5f} (range {st[:, 0].min():.5f}-{st[:, 0].max():.5f}); '
        f'discordant median {np.median(st[:, 1]):.4f} (range {st[:, 1].min():.4f}-{st[:, 1].max():.4f}); het shared '
        f'median {np.median(st[:, 2]):.3f} (range {st[:, 2].min():.3f}-{st[:, 2].max():.3f})')


# ---- Test 2. reads ----
def keys(run):
    cmd = [SAM, 'view', '-f', '67', '-F', '2304', '-q', '20', BAM.format(run), REGION]
    env = dict(os.environ); env.pop('LD_LIBRARY_PATH', None)
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True).stdout
    ks = set()
    n = 0
    for line in out.splitlines():
        f = line.split('\t', 9)
        flag, pos, tlen = int(f[1]), int(f[3]), int(f[8])
        rev = bool(flag & 16)
        left = pos if tlen > 0 else int(f[7])
        ks.add((left, abs(tlen), rev))
        n += 1
    return ks, n


lane = meta['sequencing_lane']
pool = {L: [r for r in samples if lane.get(r) == L and r not in sum(TEST, ()) and q.loc[r, 'population'] != 'Japan']
        for L in (4, 5, 8)}
ctrl = [(rng.choice(pool[4]), rng.choice(pool[5])) for _ in range(3)]
p8 = rng.choice(pool[8], 6, replace=False)
ctrl += [(p8[0], p8[1]), (p8[2], p8[3]), (p8[4], p8[5])]
ctrl += [(ehime[0], ehime[1]), (ehime[2], ehime[3])]
cache = {}


def shared(a, b):
    for r in (a, b):
        if r not in cache:
            cache[r] = keys(r)
    ka, na = cache[a]; kb, nb = cache[b]
    inter = len(ka & kb)
    return inter / len(ka), inter / len(kb), len(ka), len(kb), 1 - len(ka) / na, 1 - len(kb) / nb


log('\n== Test 2. Shared fragment keys (reads; IsoJpt1.0 2L 5-15 Mb; first reads of proper pairs, MAPQ >= 20)')
log('  pair (lane)                                         shared A->B  B->A   distinct keys A, B   within-fly duplicate '
    'key fraction A, B')
for tag, pairs in (('TEST', TEST), ('control', ctrl)):
    for a, b in pairs:
        s = shared(a, b)
        log(f'  {tag:<7} {a} (lane {lane.get(a)}, {q.loc[a, "population"]}) - {b} (lane {lane.get(b)}, '
            f'{q.loc[b, "population"]}): {s[0]:.4f} {s[1]:.4f}   {s[2]:,} {s[3]:,}   {s[4]:.4f} {s[5]:.4f}')

log('\n== Inversion genotypes (script 22 final calls) of the test pairs')
F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
for a, b in TEST:
    for inv, g in F[F.run.isin([a, b])].groupby('inversion'):
        g = g.set_index('run')
        log(f'  {inv}: {a} {g.loc[a, "final_call"]} (k/n {g.loc[a, "k"]}/{g.loc[a, "n"]}, SNP {g.loc[a, "snp_score"]:.3f}); '
            f'{b} {g.loc[b, "final_call"]} (k/n {g.loc[b, "k"]}/{g.loc[b, "n"]}, SNP {g.loc[b, "snp_score"]:.3f})')
for a, b in TEST:
    log(f'  {a}: sample {meta.loc[a, "Sample Name"]}, collected {meta.loc[a, "Collection_Date"]}, lane {lane[a]}, '
        f'reads {q.loc[a, "reads_iso"]:,}, insert median {q.loc[a, "insert_median"]}, X/A {q.loc[a, "xa_iso"]:.3f}; '
        f'{b}: sample {meta.loc[b, "Sample Name"]}, collected {meta.loc[b, "Collection_Date"]}, lane {lane[b]}, reads '
        f'{q.loc[b, "reads_iso"]:,}, insert median {q.loc[b, "insert_median"]}, X/A {q.loc[b, "xa_iso"]:.3f}')

with open(os.path.join(RES, 'DsuzINV_duplicate_pairs.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
