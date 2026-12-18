#!/usr/bin/env python3
"""Inversion origin test that uses only the derived (inverted) assembly.

Question: were the junction elements present at both breakpoints before the inversion arose (ectopic recombination
between two insertions, or an alternative-transposition event), or were they inserted into the junctions after the
inversion arose?

Predictions. An insertion at ancestral breakpoint P1 leaves  a TSD1 E TSD1 b  (TSD = target-site duplication).
  (i) Element-mediated origin (exchange between two inserted copies, or alternative transposition): the junctions
      are  J1 = a TSD1 E' rc(TSD2) rc(c)  and  J2 = rc(b) rc(TSD1) E'' TSD2 d. The TSD of each ancestral insertion is
      split between the two junctions: the flank pair that comes from one ancestral breakpoint (J1-left with J2-left for
      P1; J1-right with J2-right for P2) shares a TSD-sized sequence when one flank is reverse-complemented.
      Within one junction there is no TSD-sized direct repeat.
 (ii) Insertion after the inversion arose: each junction carries a TSD-sized direct repeat (J1-left vs J1-right,
      J2-left vs J2-right). The cross-junction pairs share sequence only at chance level, unless the inversion itself
      left a duplication of similar size.
This test does not use the ancestral assemblies. It is therefore not affected by sequence differences between the
ancestral assemblies and the derived chromosome at the breakpoints (In(3R)B P2: Yantai and WT3_pri carry a 180-200 bp
segment that IsoJpt1.0 lacks; script 71 overlaps differ between ancestral assemblies there).

Element ends. Located from element sequence, not from flank alignments: BLASTN (no DUST) of two terminal probes
against the derived window (insert +/- 400 bp): (1) TE01374 consensus 1-300 (young subfamily, In(X)A and In(3R)A
junctions); (2) the first 300 bp of the In(3R)B J1 insert in RU_1.0 (diverged subfamily; 76-79% identity to TE01374;
In(3R)B and In(2R)A junctions). The outermost probe match that starts within probe position 10 defines each end.

TSD search: find_tsd of script 68 (longest k with an exact match, each boundary allowed to move up to SL bases).
Chance level: the same search on 2,000 random pairs of a left boundary and a right boundary from two different
element loci of script 68 (IsoJpt1.0, 280 loci, rebuilt here from the RepeatMasker output as in script 68),
seed 20261210, for each SL used. Flanks here are 1-based inclusive with exactly SL element bases on each side
(script 68 took SL - 1 element bases on the right side, an off-by-one that its +/- 3 slack absorbs).

Inputs: results/DsuzINV_junction_origin.tsv (script 71; derived insert coordinates), script 71 configuration
(assembly paths), results/DsuzINV_TE_unit_loci.tsv (script 68), shared TE library
(~/Data_scratch/zhao/suzukii_QC/te/lib/shared.te.fa). BLAST 2.10.0+ (EDTA env).
Output: results/DsuzINV_junction_virtual_site_tsd.tsv
"""
import collections
import csv
import random
import subprocess

P = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions'
EB = '/ru-auth/local/home/lzhao/anaconda3/envs/EDTA/bin'
LIB = '/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/te/lib/shared.te.fa'
WORK = f'{P}/results/junction_origin_work'
SEED = 20261210
PAD = 400
FL = 40

src = open(f'{P}/scripts/71_junction_origin_test.py').read()
ns = {}
exec(src[:src.index('def pick_pair')], ns)  # configuration, rc() and fetch() of script 71
fetch, rc, INV = ns['fetch'], ns['rc'], ns['INV']


def find_tsd(left, right, maxk=20, slack=3):
    """As in script 68: `left` ends with `slack` element bases, `right` starts with `slack` element bases."""
    best = (0, None)
    for dl in range(-slack, slack + 1):
        for dr in range(-slack, slack + 1):
            L_ = left[:len(left) - slack + dl]
            R_ = right[slack + dr:]
            for k in range(maxk, 1, -1):
                if k > best[0] and L_[-k:] == R_[:k]:
                    best = (k, L_[-k:])
                    break
    return best


def lib_seq(name):
    out = subprocess.run(['samtools', 'faidx', LIB, name], capture_output=True, text=True, check=True).stdout
    return ''.join(out.split('\n')[1:]).upper()


probes = {'young_TE01374_1-300': lib_seq('TE01374')[:300]}
s, _ = fetch('RU_1.0', 'NC_089022.1', 9701280, 9701579)
probes['diverged_In3RB_J1_1-300'] = s.upper()
assert len(probes['diverged_In3RB_J1_1-300']) == 300


def element_ends(win):
    """Outermost left end (probe on + strand) and right end (probe on - strand), 1-based in win."""
    with open(f'{WORK}/vs_win.fa', 'w') as f:
        f.write(f'>w\n{win}\n')
    lefts, rights = [], []
    for pn, ps in probes.items():
        with open(f'{WORK}/vs_probe.fa', 'w') as f:
            f.write(f'>p\n{ps}\n')
        o = subprocess.run([f'{EB}/blastn', '-task', 'blastn', '-query', f'{WORK}/vs_probe.fa', '-subject',
                            f'{WORK}/vs_win.fa', '-dust', 'no', '-evalue', '1e-10',
                            '-outfmt', '6 qstart qend sstart send pident length'],
                           capture_output=True, text=True, check=True).stdout
        for l in o.strip().splitlines():
            qs, qe, ss, se, pid, ln = l.split('\t')
            qs, ss, se = int(qs), int(ss), int(se)
            if qs > 10:
                continue
            if se > ss:
                lefts.append((ss - (qs - 1), pn, float(pid)))
            else:
                rights.append((ss + (qs - 1), pn, float(pid)))
    # outermost end; among probes giving the same end, report the one with the higher identity
    return (min(lefts, key=lambda t: (t[0], -t[2])) if lefts else None,
            max(rights, key=lambda t: (t[0], t[2])) if rights else None)


# ---- derived insert coordinates (union over the ancestral comparisons with status ok)
ins = collections.defaultdict(lambda: [10 ** 12, 0, 10 ** 12, 0])
for r in csv.DictReader(open(f'{P}/results/DsuzINV_junction_origin.tsv'), delimiter='\t'):
    if r['status'] != 'ok':
        continue
    k = (r['inversion'], r['derived'])
    a1, b1 = map(int, r['J1_insert'].split('-'))
    a2, b2 = map(int, r['J2_insert'].split('-'))
    v = ins[k]
    ins[k] = [min(v[0], a1), max(v[1], b1), min(v[2], a2), max(v[3], b2)]

chrom = {}
for inv, cfg in INV.items():
    for t in cfg:
        if isinstance(t, tuple):
            chrom[(inv, t[0])] = t[1]

rows = []
print('===== element ends and flanks in the derived assemblies (window = insert union +/- 400 bp)')
flanks = {}
for (inv, dasm), (a1, b1, a2, b2) in sorted(ins.items()):
    c = chrom[(inv, dasm)]
    for j, (s_, e_) in (('J1', (a1, b1)), ('J2', (a2, b2))):
        ws = s_ - PAD
        win, _ = fetch(dasm, c, ws, e_ + PAD)
        win = win.upper()
        le, re_ = element_ends(win)
        assert le and re_, (inv, j, le, re_)
        L0, R0 = le[0], re_[0]
        print(f'  {inv} {dasm} {j}: element {c}:{ws + L0 - 1:,}-{ws + R0 - 1:,} ({R0 - L0 + 1} bp); left end by '
              f'{le[1]} ({le[2]:.0f}%), right end by {re_[1]} ({re_[2]:.0f}%); offset from the script 71 insert '
              f'{L0 - PAD - 1:+d} / {R0 - (len(win) - PAD):+d} bp')
        flanks[(inv, dasm, j)] = (win, L0, R0)


def lf(win, L0, sl):
    return win[L0 - 1 - FL:L0 - 1 + sl]


def rf(win, R0, sl):
    return win[R0 - sl:R0 + FL]


# chance level: all 280 element loci of script 68 (RepeatMasker records of TE01374/TE01209 in IsoJpt1.0 merged
# within 500 bp; same construction as script 68). The script 68 loci table holds only the 6 testable loci.
RMOUT = '/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/te/lib/rm_Dsuz/Dsuz.fa.out'
recs = []
for i, line in enumerate(open(RMOUT)):
    if i < 3:
        continue
    f = line.split()
    if f[9] in ('TE01374', 'TE01209'):
        recs.append((f[4], int(f[5]), int(f[6])))
recs.sort()
loci = []
for c_, s_, e_ in recs:
    if loci and loci[-1]['chrom'] == c_ and s_ - loci[-1]['end'] <= 500:
        loci[-1]['end'] = max(loci[-1]['end'], e_)
    else:
        loci.append(dict(chrom=c_, start=s_, end=e_))
assert len(loci) == 280, len(loci)
nulls = {}
for SL in (3, 5):
    random.seed(SEED)
    null = []
    for _ in range(2000):
        x, y = random.sample([L for L in loci if L['start'] > FL + 10], 2)
        L_, _ = fetch('IsoJpt1.0', x['chrom'], x['start'] - FL, x['start'] - 1 + SL)
        R_, _ = fetch('IsoJpt1.0', y['chrom'], y['end'] + 1 - SL, y['end'] + FL)
        assert len(L_) == len(R_) == FL + SL
        null.append(find_tsd(L_.upper(), R_.upper(), slack=SL)[0])
    nulls[SL] = null
    print(f'\n  chance (2000 random left/right boundary pairs, script 68 loci, SL = {SL}): '
          + ', '.join(f'>={k}: {100 * sum(v >= k for v in null) / len(null):.1f}%' for k in (6, 7, 8, 9, 10)))

print('\n===== TSD search: cross-junction pairs (prediction of element-mediated origin) vs within-junction pairs '
      '(prediction of later insertion)')
for SL in (3, 5):
    print(f'  --- boundary slack SL = {SL}')
    for (inv, dasm) in sorted(ins):
        w1, L1, R1 = flanks[(inv, dasm, 'J1')]
        w2, L2, R2 = flanks[(inv, dasm, 'J2')]
        J1L, J1R, J2L, J2R = lf(w1, L1, SL), rf(w1, R1, SL), lf(w2, L2, SL), rf(w2, R2, SL)
        tests = {'P1 (J1-left x rc J2-left)': find_tsd(J1L, rc(J2L), slack=SL),
                 'P2 (rc J1-right x J2-right)': find_tsd(rc(J1R), J2R, slack=SL),
                 'within J1': find_tsd(J1L, J1R, slack=SL),
                 'within J2': find_tsd(J2L, J2R, slack=SL)}
        cells = []
        for t, (k, sq) in tests.items():
            p = sum(v >= k for v in nulls[SL]) / len(nulls[SL])
            cells.append(f'{t}: {k} bp {sq or ""} (chance >= {k}: {100 * p:.1f}%)')
            rows.append(dict(inversion=inv, derived=dasm, slack=SL, pair=t, tsd_len=k, tsd_seq=sq or '',
                             chance_ge=round(p, 4)))
        print(f'  {inv} {dasm}:\n      ' + '\n      '.join(cells))

with open(f'{P}/results/DsuzINV_junction_virtual_site_tsd.tsv', 'w', newline='') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0]), delimiter='\t')
    w.writeheader()
    w.writerows(rows)
print('\nwrote results/DsuzINV_junction_virtual_site_tsd.tsv')
