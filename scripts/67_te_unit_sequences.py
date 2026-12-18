#!/usr/bin/env python3
"""Sequences of the junction repeat unit TE01374 + TE01209 and their similarity to lncRNA XR_011604786.1.

1. Writes the two consensus sequences of the shared TE library (EDTA 2.0.1 + CD-HIT 4.8.1; suzukii scripts 81, 83)
   with their EDTA and RepeatModeler 2.0.1 family names.
2. Builds the RefSeq lncRNA XR_011604786.1 (LOC118878188, transcript variant X8; chromosome X) from the IsoJpt1.0
   genome (GCF_043229965.1) and the RefSeq annotation GCF_043229965.1-RS_2025_01. If a FASTA or plain-text sequence
   file is given as argv[1], the built transcript must be identical to it.
3. BLASTN (BLAST 2.10.0+, -task blastn, E <= 1e-5) of both consensus sequences against the lncRNA; hit coordinates
   are converted to exon and genomic coordinates.
4. RepeatMasker records (RepeatMasker 4.1.1, shared library) of TE01209/TE01374 inside the lncRNA locus, and the
   number of RefSeq transcripts whose exons overlap any TE01209/TE01374 record in the genome.
No random numbers are used.
"""
import collections
import os
import re
import subprocess
import sys

P = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions'
LIB = '/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/te/lib'
GD = '/ru-auth/local/home/asato/scratch/genome/Dsuz_IsoJpt1.0'
FNA = f'{GD}/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.fna'
GFF = f'{GD}/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.gff'
BLASTN = '/ru-auth/local/home/lzhao/anaconda3/envs/EDTA/bin/blastn'
TES = ('TE01374', 'TE01209')
RM_FAMILY = {'TE01209': 'rnd-1_family-1', 'TE01374': 'rnd-3_family-660'}  # traced through EDTA files
XR = 'XR_011604786.1'
OUT_TE = f'{P}/results/DsuzINV_TE01209_TE01374.fa'
OUT_XR = f'{P}/results/DsuzINV_{XR}.fa'
OUT_HITS = f'{P}/results/DsuzINV_TE_unit_vs_{XR}.tsv'
COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
os.environ.pop('LD_LIBRARY_PATH', None)


def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        if line.startswith('>'):
            name = line[1:].split()[0]
            seqs[name] = []
        else:
            seqs[name].append(line.strip())
    return {k: ''.join(v) for k, v in seqs.items()}


def fetch(chrom, start, end):
    """1-based inclusive genomic interval from the FASTA index."""
    for line in open(FNA + '.fai'):
        f = line.split('\t')
        if f[0] == chrom:
            off, blen, llen = int(f[2]), int(f[3]), int(f[4])
            break
    else:
        raise KeyError(chrom)
    with open(FNA) as fh:
        first = off + ((start - 1) // blen) * llen + (start - 1) % blen
        last = off + ((end - 1) // blen) * llen + (end - 1) % blen
        fh.seek(first)
        raw = fh.read(last - first + 1)
        out = raw.replace('\n', '')
    assert len(out) == end - start + 1
    return out.upper()


def wrap(s, n=80):
    return '\n'.join(s[i:i + n] for i in range(0, len(s), n))


# 1. consensus sequences
lib = read_fasta(f'{LIB}/shared.te.fa')
meta = {}
for line in open(f'{LIB}/shared.te.tsv'):
    f = line.rstrip('\n').split('\t')
    if f[0] in TES:
        meta[f[0]] = f
assert set(meta) == set(TES)
with open(OUT_TE, 'w') as fo:
    for t in TES:
        s = lib[t]
        assert len(s) == int(meta[t][4])
        fo.write(f'>{t} EDTA={meta[t][1]} RepeatModeler={RM_FAMILY[t]} length={len(s)} '
                 f'source=IsoJpt1.0_EDTA2.0.1_sensitive1;shared_library_CD-HIT4.8.1_80-80\n{wrap(s)}\n')
print('wrote', OUT_TE)

# 2. lncRNA from genome + annotation
exons = []
for line in open(GFF):
    if line.startswith('#'):
        continue
    f = line.rstrip('\n').split('\t')
    if f[2] == 'exon' and f'Parent=rna-{XR};' in f[8]:
        exons.append((f[0], int(f[3]), int(f[4]), f[6]))
assert exons and len({(c, s) for c, _, _, s in exons}) == 1
chrom, strand = exons[0][0], exons[0][3]
exons.sort(key=lambda e: e[1], reverse=(strand == '-'))  # transcript order
parts = []
for c, s, e, st in exons:
    seq = fetch(c, s, e)
    parts.append(seq.translate(COMP)[::-1] if st == '-' else seq)
xr = ''.join(parts)
print(f'{XR}: {chrom} {strand}, {len(exons)} exons, {len(xr)} nt, locus {min(e[1] for e in exons)}-'
      f'{max(e[2] for e in exons)}')
if len(sys.argv) > 1:
    txt = open(sys.argv[1]).read()
    given = ''.join(re.sub(r'[^ACGTNacgtn]', '', l) for l in txt.splitlines() if not l.startswith('>')).upper()
    assert given == xr, 'built transcript differs from the given sequence'
    print(f'built transcript is identical to {sys.argv[1]} ({len(given)} nt)')
with open(OUT_XR, 'w') as fo:
    fo.write(f'>{XR} LOC118878188 uncharacterized lncRNA transcript variant X8; {chrom}(X) {strand} exons '
             + ','.join(f'{s}-{e}' for _, s, e, _ in exons) + f'; GCF_043229965.1-RS_2025_01\n{wrap(xr)}\n')
print('wrote', OUT_XR)

# transcript position -> exon number and genomic position
tmap, off = [], 0
for i, (c, s, e, st) in enumerate(exons, 1):
    tmap.append((off + 1, off + e - s + 1, i, s, e))
    off += e - s + 1


def t2g(t):
    for a, b, i, s, e in tmap:
        if a <= t <= b:
            return i, (e - (t - a)) if strand == '-' else (s + (t - a))
    raise ValueError(t)


# 3. BLASTN
cols = 'qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore'
res = subprocess.run([BLASTN, '-task', 'blastn', '-query', OUT_TE, '-subject', OUT_XR, '-evalue', '1e-5',
                      '-outfmt', '6 ' + cols], capture_output=True, text=True, check=True).stdout
hits = [dict(zip(cols.split(), l.split('\t'))) for l in res.strip().splitlines()]
with open(OUT_HITS, 'w') as fo:
    fo.write('\t'.join(cols.split() + ['xr_exons', 'genomic_start', 'genomic_end']) + '\n')
    for h in hits:
        lo, hi = sorted((int(h['sstart']), int(h['send'])))
        (e1, g1), (e2, g2) = t2g(lo), t2g(hi)
        h.update(xr_exons=f'{e1}' if e1 == e2 else f'{e1}-{e2}', genomic_start=min(g1, g2), genomic_end=max(g1, g2))
        fo.write('\t'.join(str(h[k]) for k in cols.split() + ['xr_exons', 'genomic_start', 'genomic_end']) + '\n')
        print('  ' + '\t'.join(str(h[k]) for k in ('qseqid', 'pident', 'length', 'qstart', 'qend', 'sstart', 'send',
                                                     'evalue', 'xr_exons', 'genomic_start', 'genomic_end')))
print('wrote', OUT_HITS, f'({len(hits)} HSPs)')
# TE01209 has three tandem copies of a ~225-bp unit, so several HSPs align different consensus parts to the same
# lncRNA segment: report the lncRNA positions covered, not consensus coverage summed over HSPs.
allcov = set()
for t in TES:
    hs = [h for h in hits if h['qseqid'] == t]
    cov = set()
    for h in hs:
        a, b = sorted((int(h['sstart']), int(h['send'])))
        cov.update(range(a, b + 1))
    allcov |= cov
    best = max(hs, key=lambda h: float(h['bitscore']))
    print(f'  {t}: lncRNA positions {min(cov)}-{max(cov)} ({len(cov)} nt) similar; best HSP {best["length"]} bp at '
          f'{best["pident"]}% identity (consensus {best["qstart"]}-{best["qend"]}, lncRNA {best["sstart"]}-'
          f'{best["send"]})')
print(f'  union: {len(allcov)} of {len(xr)} lncRNA nt ({100 * len(allcov) / len(xr):.1f}%), positions '
      f'{min(allcov)}-{max(allcov)}; exon 1 = lncRNA 1-{tmap[0][1]}')

# 4. RepeatMasker records in the locus, and transcripts overlapping any record genome-wide
lo_locus, hi_locus = min(e[1] for e in exons), max(e[2] for e in exons)
recs = []
for i, line in enumerate(open(f'{LIB}/rm_Dsuz/Dsuz.fa.out')):
    if i < 3:
        continue
    f = line.split()
    if f[9] in TES:
        recs.append((f[4], int(f[5]), int(f[6]), f[8], f[9], float(f[1])))
print(f'RepeatMasker TE01209/TE01374 records in the {XR} locus ({chrom}:{lo_locus}-{hi_locus}):')
for r in recs:
    if r[0] == chrom and r[1] <= hi_locus and r[2] >= lo_locus:
        print(f'  {r[0]}:{r[1]}-{r[2]} {r[3]} {r[4]} div {r[5]}%')
byc = collections.defaultdict(list)
for r in recs:
    byc[r[0]].append(r)
tx_type, tx_gene, hit_tx = {}, {}, set()
for line in open(GFF):
    if line.startswith('#'):
        continue
    f = line.rstrip('\n').split('\t')
    if len(f) < 9:
        continue
    if f[2] in ('mRNA', 'lnc_RNA', 'ncRNA', 'transcript', 'snoRNA', 'snRNA', 'tRNA', 'rRNA', 'primary_transcript'):
        tid = re.search(r'ID=([^;]+)', f[8]).group(1)
        tx_type[tid] = f[2]
        g = re.search(r'gene=([^;]+)', f[8])
        tx_gene[tid] = g.group(1) if g else tid
    elif f[2] == 'exon':
        par = re.search(r'Parent=([^;]+)', f[8])
        if not par or f[0] not in byc:
            continue
        s, e = int(f[3]), int(f[4])
        if any(r[1] <= e and r[2] >= s for r in byc[f[0]]):
            hit_tx.add(par.group(1))
cnt = collections.Counter(tx_type.get(t, 'other') for t in hit_tx)
genes = collections.defaultdict(set)
for t in hit_tx:
    genes[tx_type.get(t, 'other')].add(tx_gene.get(t, t))
print('RefSeq transcripts with an exon overlapping a TE01209/TE01374 record (genome-wide):')
for k, v in cnt.most_common():
    print(f'  {k}: {v} transcripts, {len(genes[k])} genes: ' + ','.join(sorted(genes[k])[:15]))
allg = set().union(*genes.values())
print(f'  total: {len(hit_tx)} transcripts, {len(allg)} distinct genes')

# distance of the lncRNA locus to the X derived-junction repeat units (scripts 29a, 29)
xj = [l.split('\t') for l in open(f'{P}/results/DsuzINV_junction_repeats.tsv')][1:]
xj = [(int(f[1]), int(f[2])) for f in xj if f[0] == chrom and f[4] in TES]
assert xj
for a, b in sorted({(min(s for s, e in xj if abs(s - c) < 1e5), max(e for s, e in xj if abs(s - c) < 1e5))
                    for c, _ in xj}):
    d = lo_locus - b if lo_locus > b else a - hi_locus
    print(f'  X derived-junction repeat unit {chrom}:{a}-{b}: {d:,} bp from the {XR} locus')
