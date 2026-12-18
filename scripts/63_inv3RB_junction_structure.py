#!/usr/bin/env python3
"""DsuzINV script 63: structure of the derived In(3R)B junctions, for short positive assays.

Purpose: design In(3R)B primers with the idea used for In(3R)A (scripts 59-62): short products
for each arrangement, a primer in the junction repeat pointing to the unique flank (half-junction PCR), and SNP
amplicons inside the inversion.

In(3R)B: IsoJpt1.0 (and Yantai, WT3 primary, Italy) carry the ancestral arrangement; RU_1.0 (WT10), UK_pri, UK_alt,
Romania and WT3_alt the derived one (script 58). Ancestral products: A-B and C2-D; derived products: C2-A and D-B
(5.5-13.1 kb; results/DsuzINV_pcr_insilico_all.tsv).

Checks:
1. Derived junction segments (between the primer sites of the derived products) in every derived assembly,
   oriented with C2 (A-C junction) or D (B-D junction) at the start.
2. Ancestral origin of each part of a derived segment: BLAST against the two ancestral junction regions of IsoJpt1.0
   (A-B and C2-D products +- 5 kb). The A, B, C and D flanks end where the match ends; the rest is inserted sequence
   (absent from the ancestral junctions).
3. Inserted sequence: inverted or direct copies within and between the two RU_1.0 junctions (self BLAST), copy
   number in the RU_1.0 genome per 200-bp window (>= 90% identity, >= 100 bp), and conservation of the first and last
   600 nt of each insert in the other derived assemblies.
4. Interval used by scripts 35-58 (RU_1.0 5,460,974-9,701,264) against the primer-defined junctions.
Run from Dsuz_inversions/ (about 2 min, 1 CPU):
  unset LD_LIBRARY_PATH; <venv with primer3-py 2.4.0>/bin/python scripts/63_inv3RB_junction_structure.py
Software: Python 3.9.6, numpy 1.21.1, pandas 1.3.1; samtools 1.24 (envs/sv); BLAST+ 2.17.0. No random steps.
Outputs: results/DsuzINV_inv3RB_junction_structure.log, ..._segments.tsv
"""
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
OUT = os.path.join(RES, 'DsuzINV_inv3RB_junction_structure')
SAM = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin/samtools'
BL = '/ru-auth/local/home/asato/scratch/conda_envs/blast_env/bin'
LOG = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def rc(s):
    return s[::-1].translate(str.maketrans('ACGTNacgtn', 'TGCANtgcan'))


def blast(q, extra, cols='qseqid sseqid pident length qstart qend sstart send evalue'):
    r = subprocess.run([f'{BL}/blastn', '-query', q, '-outfmt', '6 ' + cols, '-evalue', '1e-10', '-dust', 'no']
                       + extra, capture_output=True, text=True, check=True).stdout
    names = 'q s pid len qs qe ss se ev'.split()
    return pd.read_csv(pd.io.common.StringIO(r), sep='\t', names=names) if r.strip() else pd.DataFrame(columns=names)


# assembly paths as in scripts 29 and 56 (script 56 imports primer3: run with the primer3-py venv)
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location('s56', os.path.join(P, 'scripts', '56_pcr_primer_check_backup.py'))
s56 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s56)
ASM = dict(s56.ASM)

log('DsuzINV script 63;', subprocess.run([f'{BL}/blastn', '-version'], capture_output=True,
                                                     text=True).stdout.split('\n')[0])
X = pd.read_csv(os.path.join(RES, 'DsuzINV_pcr_insilico_all.tsv'), sep='\t')
X = X[X.fwd.str.startswith('3_835') & X.rev.str.startswith('3_835')]
PAIRS = {'A-C': ('3_835_C2', '3_835_A'), 'B-D': ('3_835_D', '3_835_B')}   # first primer = start of the oriented segment
DER = ['RU_1.0', 'UK_pri', 'UK_alt', 'Romania', 'WT3_alt', 'ICDPP']
seg = {}
rows = []
for jx, (p0, p1) in PAIRS.items():
    d = X[(X.type == 'derived') & (((X.fwd == p0) & (X.rev == p1)) | ((X.fwd == p1) & (X.rev == p0)))]
    for _, r in d.iterrows():
        out = subprocess.run([SAM, 'faidx', ASM[r.assembly], f'{r.seq}:{r.start}-{r.end}'], capture_output=True,
                             text=True, check=True).stdout
        s = ''.join(out.split('\n')[1:]).upper()
        assert len(s) == r['size'], (r.assembly, len(s), r['size'])
        if r.fwd != p0:
            s = rc(s)
        key = f'{r.assembly}|{jx}|{r.seq}:{r.start}'
        seg[key] = s
        rows.append(dict(key=key, assembly=r.assembly, junction=jx, seq=r.seq, start=r.start, end=r.end,
                         size=r['size'], flipped=r.fwd != p0))
SG = pd.DataFrame(rows)
log('\nDerived junction segments (oriented C2 -> A and D -> B):')
log(SG[['assembly', 'junction', 'seq', 'start', 'end', 'size']].to_string(index=False))

# ancestral junction regions in IsoJpt1.0 (+- 5 kb)
anc = {}
for jx, (f, r_) in {'A-B': ('3_835_A', '3_835_B'), 'C-D': ('3_835_C2', '3_835_D')}.items():
    d = X[(X.assembly == 'IsoJpt1.0') & (X.type == 'ancestral') & (X.fwd == f) & (X.rev == r_)].iloc[0]
    out = subprocess.run([SAM, 'faidx', ASM['IsoJpt1.0'], f'{d.seq}:{d.start - 5000}-{d.end + 5000}'],
                         capture_output=True, text=True, check=True).stdout
    anc[jx] = (d.start - 5000, ''.join(out.split('\n')[1:]).upper(), d)
    log(f'IsoJpt1.0 ancestral {jx}: {d.seq}:{d.start:,}-{d.end:,} ({d["size"]} bp); region +- 5 kb')

with tempfile.TemporaryDirectory(dir=RES) as tmp:
    af = os.path.join(tmp, 'anc.fa')
    open(af, 'w').write(''.join(f'>{k}\n{v[1]}\n' for k, v in anc.items()))
    # ---- 2. ancestral origin of each part of each derived segment
    log('\n== Parts of each derived segment that match the ancestral junction regions of IsoJpt1.0 '
        '(>= 90% identity, >= 50 bp); segment positions')
    bp = []
    for _, r in SG.iterrows():
        qf = os.path.join(tmp, 'q.fa')
        open(qf, 'w').write(f'>q\n{seg[r.key]}\n')
        h = blast(qf, ['-subject', af])
        h = h[(h.pid >= 90) & (h.len >= 50)].sort_values('qs')
        n = len(seg[r.key])
        parts = [f'{int(x.qs)}-{int(x.qe)}:{x.s}:{"+" if x.se > x.ss else "-"}:{x.pid:.0f}%' for _, x in h.iterrows()]
        left = h[h.qs <= 30]
        right = h[h.qe >= n - 30]
        lend = int(left.qe.max()) if len(left) else 0
        rstart = int(right.qs.min()) if len(right) else n + 1
        bp.append(dict(key=r.key, left_flank_end=lend, right_flank_start=rstart, insert=rstart - lend - 1))
        log(f'{r.assembly:8s} {r.junction} ({n} bp): flank at start ends {lend}, flank at end starts {rstart}; '
            f'insert {rstart - lend - 1} bp; parts {parts}')
    SG = SG.merge(pd.DataFrame(bp), on='key')
    # ---- 3. inserted sequence in RU_1.0
    db = os.path.join(tmp, 'RU')
    subprocess.run([f'{BL}/makeblastdb', '-in', ASM['RU_1.0'], '-dbtype', 'nucl', '-out', db], capture_output=True,
                   check=True)
    ru = SG[SG.assembly == 'RU_1.0'].set_index('junction')
    ins = {}
    for jx, r in ru.iterrows():
        s = seg[r.key]
        ins[jx] = s[r.left_flank_end:r.right_flank_start - 1]
    inf = os.path.join(tmp, 'ins.fa')
    open(inf, 'w').write(''.join(f'>{k}\n{v}\n' for k, v in ins.items()))
    log('\n== RU_1.0 inserts: copies within and between the two junctions (>= 90%, >= 100 bp)')
    hs = blast(inf, ['-subject', inf])
    hs = hs[(hs.pid >= 90) & (hs.len >= 100) & ~((hs.q == hs.s) & (hs.qs == hs.ss) & (hs.qe == hs.se))]
    for _, x in hs.sort_values('len', ascending=False).head(20).iterrows():
        log(f'  {x.q} {x.qs}-{x.qe} vs {x.s} {x.ss}-{x.se} ({"inverted" if x.se < x.ss else "direct"}), {x.len} bp, '
            f'{x.pid:.1f}%')
    log('\n== Genome copies of the inserts in RU_1.0 (HSPs >= 90%, >= 100 bp outside the insert itself), median per '
        '200-bp window from the C2 / D end')
    for jx, s in ins.items():
        qf = os.path.join(tmp, 'q.fa')
        open(qf, 'w').write(f'>q\n{s}\n')
        h = blast(qf, ['-db', db, '-max_target_seqs', '100000', '-max_hsps', '100000'])
        h = h[(h.pid >= 90) & (h.len >= 100)]
        r = ru.loc[jx]
        lo, hi = r.start + (r.left_flank_end if not r.flipped else 0), r.end
        self_hit = (h.s == r.seq) & (np.minimum(h.ss, h.se) >= r.start - 10) & (np.maximum(h.ss, h.se) <= r.end + 10)
        cov = np.zeros(len(s), int)
        for _, x in h[~self_hit].iterrows():
            cov[x.qs - 1:x.qe] += 1
        log(f'  {jx} insert ({len(s)} bp): ' + ' '.join(
            f'{i * 200}:{int(np.median(cov[i * 200:(i + 1) * 200]))}' for i in range((len(s) + 199) // 200)))
    # ---- 3b. conservation of the insert ends in the other derived assemblies
    log('\n== Insert ends (600 nt next to each flank) of RU_1.0 in the other derived segments (best HSP)')
    for jx in ins:
        r = ru.loc[jx]
        s = seg[r.key]
        ends = {'start-side': s[r.left_flank_end:r.left_flank_end + 600],
                'end-side': s[max(r.left_flank_end, r.right_flank_start - 601):r.right_flank_start - 1]}
        for side, e in ends.items():
            qf = os.path.join(tmp, 'q.fa')
            open(qf, 'w').write(f'>q\n{e}\n')
            out = []
            for _, o in SG[(SG.junction == jx) & (SG.assembly != 'RU_1.0')].iterrows():
                sf = os.path.join(tmp, 's.fa')
                open(sf, 'w').write(f'>s\n{seg[o.key]}\n')
                h = blast(qf, ['-subject', sf])
                if len(h):
                    b = h.sort_values('len', ascending=False).iloc[0]
                    out.append(f'{o.assembly}:{b.qs}-{b.qe}/{b.len}bp/{b.pid:.1f}%/{"+" if b.se > b.ss else "-"}'
                               f'@{b.ss}')
                else:
                    out.append(f'{o.assembly}:none')
            log(f'  {jx} {side} ({len(e)} nt): ' + '; '.join(out))
SG.drop(columns=[]).to_csv(OUT + '_segments.tsv', sep='\t', index=False)

# ---- 4. interval of scripts 35-58
B0, B1 = 5_460_974, 9_701_264
bd = ru.loc['B-D']
ac = ru.loc['A-C']
log(f'\n== Interval of scripts 35-58: RU_1.0 {B0:,}-{B1:,}. Derived B-D segment {bd.start:,}-{bd.end:,} '
    f'(insert ends at segment position {bd.right_flank_start - 1}); derived A-C segment {ac.start:,}-{ac.end:,}.')
log(f'   B0 lies inside the B-D segment: {bd.start <= B0 <= bd.end}; B1 inside the A-C segment: '
    f'{ac.start <= B1 <= ac.end}')
open(OUT + '.log', 'w').write('\n'.join(LOG) + '\n')
