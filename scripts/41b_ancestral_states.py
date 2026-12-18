#!/usr/bin/env python3
"""DsuzINV script 41b: ancestral base at each IsoJpt1.0 position from the outgroup alignments of script 41a
(plan D6; also usable for D1).

Rule: for each outgroup, use primary alignments (tp:A:P) with MAPQ >= 5; an IsoJpt1.0 position gets the outgroup base
only if exactly one primary alignment of that outgroup covers it (any MAPQ), so duplicated outgroup regions are
excluded. The cs tag is in target (IsoJpt1.0) orientation, also for minus-strand alignments, so the query base in a
substitution is already on the IsoJpt1.0 strand. Positions deleted in the outgroup get no base.
Ancestral base = D. subpulchrella base where it equals the D. biarmipes base. Codes: 0 unknown, 1-4 = A, C, G, T (the
order of pysam count_coverage).

Outputs (asm/outgroup/):
- ancestral_windows.npz: arrays anc_<chrom> (both outgroups agree) and sub_<chrom> (D. subpulchrella only) for the
  chromosomes used in script 42 (2L, 3, X), indexed by 0-based position.
- ancestral_Dsub_Dbia_IsoJpt1.0.fa(.fai): FASTA of the agreed ancestral base, N elsewhere, all 55 sequences (for ANGSD
  -anc).
- ancestral_states.log
Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/41b_ancestral_states.py
"""
import gzip
import os
import re

import numpy as np
import pysam

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(P, 'asm', 'outgroup')
REF = os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa')
CODE = np.zeros(256, np.uint8)
for i, b in enumerate('ACGT'):
    CODE[ord(b)] = CODE[ord(b.lower())] = i + 1
KEEP = ['NC_092080.1', 'NC_092082.1', 'NC_092084.1']
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


fa = pysam.FastaFile(REF)
lens = dict(zip(fa.references, fa.lengths))
ref = {c: CODE[np.frombuffer(fa.fetch(c).encode(), np.uint8)] for c in fa.references}
out = {}
cs_re = re.compile(r'(:\d+|\*[a-z][a-z]|[+\-][a-z]+)')
for og in ['Dsub', 'Dbia']:
    base = {c: np.zeros(n, np.uint8) for c, n in lens.items()}
    cov = {c: np.zeros(n, np.uint8) for c, n in lens.items()}
    nal = nused = 0
    with gzip.open(os.path.join(D, f'IsoJpt_tgt_{og}.paf.gz'), 'rt') as fh:
        for line in fh:
            f = line.rstrip('\n').split('\t')
            tags = dict((t[:2], t[5:]) for t in f[12:])
            if tags.get('tp') != 'P':
                continue
            nal += 1
            chrom, ts, te, mapq = f[5], int(f[7]), int(f[8]), int(f[11])
            c = cov[chrom][ts:te]
            np.minimum(c.astype(np.uint16) + 1, 255, out=c, casting='unsafe')
            if mapq < 5:
                continue
            nused += 1
            pos = ts
            b = base[chrom]
            for op in cs_re.findall(tags['cs']):
                if op[0] == ':':
                    n = int(op[1:])
                    b[pos:pos + n] = ref[chrom][pos:pos + n]
                    pos += n
                elif op[0] == '*':
                    b[pos] = CODE[ord(op[2])]
                    pos += 1
                elif op[0] == '-':
                    pos += len(op) - 1  # deleted in the outgroup: no base
                # '+': inserted in the outgroup, no target position
            assert pos == te, (chrom, ts, te, pos)
    tot = sum(lens.values())
    for chrom in lens:
        base[chrom][cov[chrom] != 1] = 0
    called = sum(int((base[c] > 0).sum()) for c in lens)
    diff = sum(int(((base[c] > 0) & (ref[c] > 0) & (base[c] != ref[c])).sum()) for c in lens)
    log(f'{og}: {nal:,} primary alignments, {nused:,} with MAPQ >= 5; base assigned at {called:,} of {tot:,} IsoJpt1.0 '
        f'positions ({called / tot:.3f}); differs from IsoJpt1.0 at {diff / max(called, 1):.4f} of them')
    for c in KEEP:
        log(f'  {c}: base assigned at {(base[c] > 0).mean():.3f} of positions; multiply covered {(cov[c] > 1).mean():.3f}')
    out[og] = base
anc = {c: np.where((out['Dsub'][c] > 0) & (out['Dsub'][c] == out['Dbia'][c]), out['Dsub'][c], 0).astype(np.uint8)
       for c in lens}
called = sum(int((anc[c] > 0).sum()) for c in lens)
log(f'Ancestral base (both outgroups agree): {called:,} positions ({called / sum(lens.values()):.3f}); '
    + '; '.join(f'{c} {(anc[c] > 0).mean():.3f}' for c in KEEP))
both = sum(int(((out['Dsub'][c] > 0) & (out['Dbia'][c] > 0)).sum()) for c in lens)
log(f'Where both outgroups have a base, they agree at {called / max(both, 1):.4f} of {both:,} positions')
np.savez_compressed(os.path.join(D, 'ancestral_windows.npz'),
                    **{f'anc_{c}': anc[c] for c in KEEP}, **{f'sub_{c}': out['Dsub'][c] for c in KEEP})
LET = np.frombuffer(b'NACGT', np.uint8)
fo = os.path.join(D, 'ancestral_Dsub_Dbia_IsoJpt1.0.fa')
with open(fo + '.tmp', 'w') as fh:
    for c in fa.references:
        s = LET[anc[c]].tobytes().decode()
        fh.write(f'>{c}\n')
        for i in range(0, len(s), 80):
            fh.write(s[i:i + 80] + '\n')
os.replace(fo + '.tmp', fo)
pysam.faidx(fo)
with open(os.path.join(D, 'ancestral_states.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
