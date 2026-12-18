#!/usr/bin/env python3
"""DsuzINV script 71: how did the inversions arise? Sequence tests at the breakpoints.

Notation. Ancestral order: a | b ... c | d (breakpoint P1 between a and b, P2 between c and d). Derived order:
a [J1] rc(c) ... rc(b) [J2] d, where J1 and J2 are the derived junction inserts (the junction element and any other
sequence absent from the ancestral breakpoints).

Competing explanations and their predictions:
(1) Recombination between two inverted copies of the junction element that were inserted at P1 and P2 before the
    inversion (as described for Galileo in D. buzzatii). Each insertion carried a target-site duplication (TSD;
    9-12 bp for this element, script 68). The inversion separates the two copies of each TSD, so the short sequence
    at P1 occurs at both derived junctions (end of a at J1, start of b at J2), and likewise at P2.
    Prediction: overlap o1 = a_end - b_start + 1 > 0 and o2 = c_end - d_start + 1 > 0, of TSD size, in ancestral
    coordinates; no direct repeat around the insert within one junction.
(2) Breakage and rejoining without the element (blunt or staggered breaks), with later insertion of the element at
    the junctions. Prediction: o1, o2 about 0, small deletions (< 0) or duplications of any size; an intact TSD
    (direct repeat) flanking each insert within its own junction.
(3) Insertion of one copy of the element at an existing junction cannot explain copies at both junctions without
    two independent insertions; it is covered by the within-junction direct-repeat check of (2).

Method. For each inversion, derived assembly D and ancestral assembly A:
- Derived junction windows W1, W2 = junction centre +- 15 kb in D.
- Their outer 3-kb ends are mapped to A (minimap2 2.30 -x asm20) to locate P1 and P2; A windows = +- 40 kb.
- BLASTN (2.10.0+, -task blastn, E <= 1e-20, low-complexity filter off: -dust no -soft_masking false, because
  several breakpoints lie in AT-rich runs) of W1 and W2 against both A windows. For each side of each insert, the
  high-scoring segment pair (HSP) on the main diagonal of that flank that reaches closest to the insert is used; its
  end gives the exact ancestral coordinate (a_end, rc(c) -> c_end, rc(b) -> b_start, d -> d_start).
- A is accepted as ancestral at P1 if a and b are within 5 kb of each other on the same sequence (likewise P2).
- Direct repeat within each junction: longest exact repeat (2-20 bp) at the two insert boundaries in D (boundaries
  +- 3 bp), as in script 68.
- Junction-element arms: palindromic arms of each insert found by BLASTN of the insert against its reverse
  complement; identities of all arm pairs within and between junctions. Under (1) with two different original
  copies, J1-left and J2-right come from one original copy and J1-right and J2-left from the other.
Outputs: results/DsuzINV_junction_origin.tsv (one row per inversion x derived x ancestral assembly),
results/DsuzINV_junction_arms.tsv; log on stdout. No random numbers.
"""
import os
import subprocess

P = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions'
MM = '/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/minimap2'
EB = '/ru-auth/local/home/lzhao/anaconda3/envs/EDTA/bin'
TEF = f'{P}/results/DsuzINV_TE01209_TE01374.fa'
A_ = f'{P}/public_data/A_assemblies'
XD = f'{A_}/extra'
ASM = {'IsoJpt1.0': f'{P}/data/ref/IsoJpt1.0.fa',
       'RU_1.0': f'{P}/data/ref/RU_1.0.fa',
       'Yantai': f'{A_}/GCA_050084665.1/ncbi_dataset/data/GCA_050084665.1/GCA_050084665.1_ASM5008466v1_genomic.fna',
       'UK_pri': f'{A_}/GCA_986694505.1/ncbi_dataset/data/GCA_986694505.1/GCA_986694505.1_idDroSuzu1.1_genomic.fna',
       'UK_alt': (f'{A_}/GCA_986694565.1/ncbi_dataset/data/GCA_986694565.1/'
                  'GCA_986694565.1_idDroSuzu1.1_alternate_haplotype_genomic.fna'),
       'Romania': (f'{A_}/GCA_037074645.2/ncbi_dataset/data/GCA_037074645.2/'
                   'GCA_037074645.2_Dsuzukii_GB_ls_coga_4_min_genomic.fna'),
       'WT3_pri': f'{XD}/GCA_013340165.1_LBDM_Dsuz_2.1.pri_genomic.fna',
       'WT3_v01': f'{XD}/GCA_000472105.1_Dsuzukii.v01_genomic.fna',
       'ICDPP': f'{XD}/GCA_040114545.1_ASM4011454v1_genomic.fna',
       'Italy': f'{XD}/GCA_000326985.1_ASM32698v1_genomic.fna'}
# derived assembly, junction sequence, junction centres (from scripts 29a, 59, 63 and the junction repeat table);
# ancestral assemblies from the in-silico PCR table (results/DsuzINV_pcr_main_set.tsv)
INV = {
    'In(X)A': [('IsoJpt1.0', 'NC_092084.1', 17940970, 21881760),
               ['Yantai', 'RU_1.0', 'UK_pri', 'WT3_pri', 'Italy', 'ICDPP', 'WT3_v01', 'Romania']],
    'In(3R)A': [('IsoJpt1.0', 'NC_092082.1', 70694108, 77058072),
                ['Yantai', 'Italy', 'WT3_v01', 'WT3_pri', 'Romania']],
    'In(3R)A_RU': [('RU_1.0', 'NC_089022.1', 23048320, 16299900),
                   ['Yantai', 'Italy', 'WT3_v01', 'WT3_pri', 'Romania']],
    'In(2R)A': [('IsoJpt1.0', 'NC_092081.1', 7409840, 17592000),
                ['Yantai', 'RU_1.0', 'UK_pri', 'UK_alt', 'WT3_pri', 'Italy', 'ICDPP', 'WT3_v01', 'Romania']],
    'In(3R)B': [('RU_1.0', 'NC_089022.1', 9704400, 5456900),
                ['IsoJpt1.0', 'Yantai', 'WT3_pri', 'Italy', 'ICDPP', 'WT3_v01']],
}
HW, END, AW, MAXGAP = 15000, 3000, 40000, 5000
WORK = f'{P}/results/junction_origin_work'
COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
os.environ.pop('LD_LIBRARY_PATH', None)
os.makedirs(WORK, exist_ok=True)


def rc(s):
    return s.translate(COMP)[::-1]


_fai = {}


def fetch(asm, chrom, start, end):
    """1-based inclusive; clipped to the sequence."""
    path = ASM[asm]
    if path not in _fai:
        if not os.path.exists(path + '.fai'):
            subprocess.run([f'{P}/../envs/sv/bin/samtools', 'faidx', path], check=True)
        _fai[path] = {l.split('\t')[0]: tuple(int(x) for x in l.split('\t')[1:5]) for l in open(path + '.fai')}
    ln, off, blen, llen = _fai[path][chrom]
    start, end = max(1, start), min(ln, end)
    a = off + ((start - 1) // blen) * llen + (start - 1) % blen
    b = off + ((end - 1) // blen) * llen + (end - 1) % blen
    with open(path) as fh:
        fh.seek(a)
        s = fh.read(b - a + 1).replace('\n', '').replace('\r', '')
    assert len(s) == end - start + 1
    return s.upper(), start


def blast(q, s, extra=(), evalue='1e-20'):
    cols = 'qstart qend sstart send pident length evalue bitscore'
    with open(f'{WORK}/q.fa', 'w') as f:
        f.write(f'>q\n{q}\n')
    with open(f'{WORK}/s.fa', 'w') as f:
        f.write(f'>s\n{s}\n')
    if not q or not s:
        return []
    pr = subprocess.run([f'{EB}/blastn', '-task', 'blastn', '-query', f'{WORK}/q.fa', '-subject', f'{WORK}/s.fa',
                         '-evalue', evalue, '-dust', 'no', '-soft_masking', 'false', '-outfmt', '6 ' + cols, *extra],
                        capture_output=True, text=True)
    if pr.returncode != 0:
        raise RuntimeError(pr.stderr[-2000:])
    out = pr.stdout
    hs = []
    for l in out.strip().splitlines():
        v = l.split('\t')
        h = dict(zip(cols.split(), [int(v[0]), int(v[1]), int(v[2]), int(v[3]), float(v[4]), int(v[5]),
                                     float(v[6]), float(v[7])]))
        h['strand'] = '+' if h['send'] >= h['sstart'] else '-'
        hs.append(h)
    return hs


def find_tsd(left, right, maxk=20, slack=3):
    best = (0, '')
    for dl in range(-slack, slack + 1):
        for dr in range(-slack, slack + 1):
            L_, R_ = left[:len(left) - slack + dl], right[slack + dr:]
            for k in range(maxk, 1, -1):
                if k > best[0] and L_[-k:] == R_[:k]:
                    best = (k, L_[-k:])
                    break
    return best


def pick_pair(h_left, str_left, h_right, str_right, which):
    """Choose the innermost pair of flank HSPs at one ancestral breakpoint.
    which 'P1': left = a (W1 vs A1, '+'), right = rc(b) (W2 vs A1, '-'); both are the left parts of their windows,
    so the HSP closest to the insert has the largest qend. which 'P2': left = rc(c) (W1 vs A2, '-'), right = d
    (W2 vs A2, '+'); both are right parts, closest = smallest qstart. The pair must lie within MAXGAP in A.
    Returns (hsp_left, hsp_right, coordinate_left, coordinate_right) in oriented window coordinates."""
    def ok(h, strand, part):
        return (h['strand'] == strand and h['length'] >= 40 and h['pident'] >= 85 and
                ((part == 'L' and h['qstart'] < HW) or (part == 'R' and h['qend'] > HW)))
    part = 'L' if which == 'P1' else 'R'
    L_ = [h for h in h_left if ok(h, str_left, part)]
    R_ = [h for h in h_right if ok(h, str_right, part)]
    best = None
    for x in L_:
        for y in R_:
            if which == 'P1':
                cx, cy = x['send'], y['send']          # a_end; b_start (minus strand: qend <-> send)
                score = x['qend'] + y['qend']
            else:
                cx, cy = x['sstart'], y['sstart']      # c_end (minus strand: qstart <-> sstart); d_start
                score = -(x['qstart'] + y['qstart'])
            if abs(cx - cy) <= MAXGAP and (best is None or score > best[0]):
                best = (score, x, y, cx, cy)
    return None if best is None else best[1:]


# ---- step 1: windows and outer ends for mapping
wins = {}
qfa = f'{WORK}/outer_ends.fa'
with open(qfa, 'w') as fo:
    for inv, ((dasm, chrom, c1, c2), _) in INV.items():
        for j, c in (('J1', c1), ('J2', c2)):
            s, st = fetch(dasm, chrom, c - HW, c + HW)
            wins[(inv, j)] = (s, st)
            fo.write(f'>{inv}|{j}|L\n{s[HW - 10000:HW - 7000]}\n>{inv}|{j}|R\n{s[HW + 7000:HW + 10000]}\n')

# ---- step 2: map outer ends to each ancestral assembly
anc_all = sorted({a for _, (_, al) in INV.items() for a in al})
loc = {}
for a in anc_all:
    paf = f'{WORK}/outer_ends_vs_{a}.paf'
    if not os.path.exists(paf) or os.path.getsize(paf) == 0:
        with open(paf, 'w') as fo:
            subprocess.run(['nice', '-n', '10', MM, '-x', 'asm20', '-c', '-t', '1', ASM[a], qfa], stdout=fo,
                           stderr=open(paf + '.log', 'w'), check=True)
    for l in open(paf):
        f = l.split('\t')
        tags = dict(t.split(':', 2)[0::2] for t in f[12:])
        if tags.get('tp') != 'P' or int(f[11]) < 20:
            continue
        key = (a, f[0])
        alen = int(f[3]) - int(f[2])
        if key not in loc or alen > loc[key][3]:
            loc[key] = (f[5], int(f[7]), int(f[8]), alen, f[4])

rows, arms_rows = [], []
inserts = {}
for inv, ((dasm, chrom, c1, c2), anc_list) in INV.items():
    print(f'\n===== {inv}: derived {dasm} {chrom} junction centres {c1:,} and {c2:,}')
    W1, s1 = wins[(inv, 'J1')]
    W2, s2 = wins[(inv, 'J2')]
    for a in anc_list:
        # P1 region: J1 left end (a) and J2 left end (rc b); P2 region: J1 right end (rc c) and J2 right end (d)
        k = {x: loc.get((a, f'{inv}|{x}')) for x in ('J1|L', 'J2|L', 'J1|R', 'J2|R')}
        if any(v is None for v in k.values()):
            print(f'  {a}: outer ends not all mapped ({[x for x, v in k.items() if v is None]}); skipped')
            rows.append(dict(inversion=inv, derived=dasm, ancestral=a, status='ends not mapped'))
            continue
        if k['J1|L'][0] != k['J2|L'][0] or k['J1|R'][0] != k['J2|R'][0]:
            print(f'  {a}: P1 or P2 ends on different sequences; skipped')
            rows.append(dict(inversion=inv, derived=dasm, ancestral=a, status='ends on different sequences'))
            continue
        p1c, p1 = k['J1|L'][0], (k['J1|L'][1] + k['J2|L'][2]) // 2
        p2c, p2 = k['J1|R'][0], (k['J1|R'][1] + k['J2|R'][2]) // 2
        A1, a1s = fetch(a, p1c, p1 - AW, p1 + AW)
        A2, a2s = fetch(a, p2c, p2 - AW, p2 + AW)
        # orient the ancestral windows like the derived flanks: a (J1|L) and d (J2|R) must be on the plus strand
        f1, f2 = k['J1|L'][4] == '-', k['J2|R'][4] == '-'
        if f1:
            A1 = rc(A1)
        if f2:
            A2 = rc(A2)

        def to_asm(i, ws, wseq, flip):
            return ws + len(wseq) - i if flip else ws + i - 1
        h11, h12 = blast(W1, A1), blast(W1, A2)
        h21, h22 = blast(W2, A1), blast(W2, A2)
        q1 = pick_pair(h11, '+', h21, '-', 'P1')
        q2 = pick_pair(h12, '-', h22, '+', 'P2')
        if q1 is None or q2 is None:
            print(f'  {a}: no flank pair within {MAXGAP} bp at {"P1" if q1 is None else ""} '
                  f'{"P2" if q2 is None else ""} (assembly not ancestral there, or alignment gap); skipped')
            rows.append(dict(inversion=inv, derived=dasm, ancestral=a, status='no ancestral flank pair'))
            continue
        fa, fb, a_end, b_start = q1
        fc, fd, c_end, d_start = q2
        o1, o2 = a_end - b_start + 1, c_end - d_start + 1
        ins1 = (fa['qend'] + 1, fc['qstart'] - 1)  # insert in W1 coordinates (1-based)
        ins2 = (fb['qend'] + 1, fd['qstart'] - 1)
        seq_o1 = A1[b_start - 1:a_end] if o1 > 0 else ''
        seq_o2 = A2[d_start - 1:c_end] if o2 > 0 else ''
        ctx1 = A1[min(a_end, b_start) - 11:max(a_end, b_start) + 10]
        ctx2 = A2[min(c_end, d_start) - 11:max(c_end, d_start) + 10]
        anc1 = anc2 = True
        a_end_asm, c_end_asm = to_asm(a_end, a1s, A1, f1), to_asm(c_end, a2s, A2, f2)
        t1 = find_tsd(W1[ins1[0] - 31:ins1[0] - 1 + 3], W1[ins1[1] - 3:ins1[1] + 30])
        t2 = find_tsd(W2[ins2[0] - 31:ins2[0] - 1 + 3], W2[ins2[1] - 3:ins2[1] + 30])
        r = dict(inversion=inv, derived=dasm, ancestral=a, status='ok' if anc1 and anc2 else
                 f'not ancestral at {"P1" if not anc1 else ""}{"P2" if not anc2 else ""}',
                 P1=f'{p1c}:{a_end_asm}', P2=f'{p2c}:{c_end_asm}', P1_strand='-' if f1 else '+',
                 P2_strand='-' if f2 else '+', o1=o1, o2=o2, o1_seq=seq_o1, o2_seq=seq_o2,
                 J1_insert=f'{s1 + ins1[0] - 1}-{s1 + ins1[1] - 1}', J1_len=ins1[1] - ins1[0] + 1,
                 J2_insert=f'{s2 + ins2[0] - 1}-{s2 + ins2[1] - 1}', J2_len=ins2[1] - ins2[0] + 1,
                 J1_direct_repeat=f'{t1[0]} {t1[1]}', J2_direct_repeat=f'{t2[0]} {t2[1]}',
                 flank_identity=f'a {fa["pident"]:.1f} b {fb["pident"]:.1f} c {fc["pident"]:.1f} d {fd["pident"]:.1f}')
        rows.append(r)
        inserts.setdefault((inv, dasm), (W1[ins1[0] - 1:ins1[1]], W2[ins2[0] - 1:ins2[1]],
                                          s1 + ins1[0] - 1, s2 + ins2[0] - 1))
        print(f'  {a}: {r["status"]}; P1 {p1c}:{a_end_asm:,} overlap o1 = {o1} bp {seq_o1}; P2 {p2c}:{c_end_asm:,} '
              f'overlap o2 = {o2} bp {seq_o2}')
        print(f'      ancestral context P1 {ctx1.lower()}  P2 {ctx2.lower()}')
        print(f'      derived inserts: J1 {r["J1_insert"]} ({r["J1_len"]} bp), J2 {r["J2_insert"]} ({r["J2_len"]} bp); '
              f'direct repeat within J1 {t1[0]} bp {t1[1]}, within J2 {t2[0]} bp {t2[1]}; flank HSP identity '
              f'{r["flank_identity"]}')

# ---- step 3: element content of the inserts, and ancestral element copies near P1/P2
print('\n===== junction-element content of the derived inserts (BLASTN of TE01374/TE01209, E <= 1e-10)')
te = {}
name = None
for l in open(TEF):
    if l.startswith('>'):
        name = l[1:].split()[0]
        te[name] = ''
    else:
        te[name] += l.strip()


def layout(seq):
    hs = []
    for t, ts in te.items():
        with open(f'{WORK}/te1.fa', 'w') as f:
            f.write(f'>t\n{ts}\n')
        with open(f'{WORK}/ins.fa', 'w') as f:
            f.write(f'>i\n{seq}\n')
        o = subprocess.run([f'{EB}/blastn', '-task', 'blastn', '-query', f'{WORK}/ins.fa', '-subject',
                            f'{WORK}/te1.fa', '-evalue', '1e-10', '-outfmt', '6 qstart qend sstart send pident'],
                           capture_output=True, text=True, check=True).stdout
        for l in o.strip().splitlines():
            q1, q2, x1, x2, pid = l.split('\t')
            hs.append((int(q1), int(q2), 'A' if t == 'TE01374' else 'b', '>' if int(x2) > int(x1) else '<',
                       float(pid)))
    hs.sort()
    keep = []
    for h in hs:  # drop HSPs mostly contained in an earlier kept one
        if keep and h[0] < keep[-1][1] - 50 and h[1] <= keep[-1][1] + 50:
            continue
        keep.append(h)
    cov = set()
    for h in keep:
        cov.update(range(h[0], h[1] + 1))
    return ' '.join(f'{h[2]}{h[3]}' for h in keep), len(cov)


for (inv, dasm), (i1, i2, g1, g2) in inserts.items():
    for j, s in (('J1', i1), ('J2', i2)):
        lay, cov = layout(s)
        print(f'  {inv} {dasm} {j}: {len(s)} bp; element layout {lay or "none"}; element-covered {cov} bp '
              f'({100 * cov / max(len(s), 1):.0f}%)')

print('\n===== element copies within 5 kb of the ancestral breakpoints')
for r in rows:
    if r.get('status') not in ('ok',) and not str(r.get('status', '')).startswith('not ancestral'):
        continue
    for pk in ('P1', 'P2'):
        c, x = r[pk].rsplit(':', 1)
        s, st = fetch(r['ancestral'], c, int(x) - 5000, int(x) + 5000)
        n = 0
        for t, ts in te.items():
            with open(f'{WORK}/te1.fa', 'w') as f:
                f.write(f'>t\n{ts}\n')
            with open(f'{WORK}/ins.fa', 'w') as f:
                f.write(f'>i\n{s}\n')
            o = subprocess.run([f'{EB}/blastn', '-task', 'blastn', '-query', f'{WORK}/ins.fa', '-subject',
                                f'{WORK}/te1.fa', '-evalue', '1e-10', '-outfmt', '6 qstart qend'],
                               capture_output=True, text=True, check=True).stdout
            n += len(o.strip().splitlines())
        r[f'{pk}_element_hsps_5kb'] = n
    print(f'  {r["inversion"]} vs {r["ancestral"]}: element HSPs within 5 kb of P1 {r["P1_element_hsps_5kb"]}, '
          f'of P2 {r["P2_element_hsps_5kb"]}')

# ---- step 4: palindromic arms of the inserts
print('\n===== palindromic arms of the derived inserts')


def arms(seq):
    """Longest HSP of seq against rc(seq) that lies in the left half: returns (left arm, right arm) as
    (start, end) 1-based in seq, and identity."""
    hs = blast(seq, rc(seq))
    n = len(seq)
    best = None
    for h in hs:
        # position x in rc(seq) corresponds to n - x + 1 in seq
        s1, e1 = h['qstart'], h['qend']
        s2, e2 = sorted((n - h['sstart'] + 1, n - h['send'] + 1))
        if e1 < s2 and h['strand'] == '+' and (best is None or h['length'] > best[4]):
            best = (s1, e1, s2, e2, h['length'], h['pident'])
    return best


armseq = {}
for (inv, dasm), (i1, i2, g1, g2) in inserts.items():
    for j, s in (('J1', i1), ('J2', i2)):
        b = arms(s)
        if not b:
            print(f'  {inv} {dasm} {j}: no palindromic arms found')
            continue
        L, R = s[b[0] - 1:b[1]], rc(s[b[2] - 1:b[3]])
        armseq[(inv, dasm, j, 'L')], armseq[(inv, dasm, j, 'R')] = L, R
        print(f'  {inv} {dasm} {j}: arms {b[0]}-{b[1]} and {b[2]}-{b[3]} ({b[4]} bp aligned, {b[5]:.1f}% identity), '
              f'spacer {b[2] - b[1] - 1} bp')
# the non-junction insertions of script 68 (IsoJpt1.0) as a reference for arm identity within one element
for lid, c, s_, e_ in (('L0049', 'NC_092082.1', 11848261, 11849971), ('L0083', 'NC_092082.1', 91874372, 91876789)):
    s, _ = fetch('IsoJpt1.0', c, s_, e_)
    b = arms(s)
    if b:
        armseq[(lid, 'IsoJpt1.0', 'ins', 'L')], armseq[(lid, 'IsoJpt1.0', 'ins', 'R')] = s[b[0] - 1:b[1]], rc(
            s[b[2] - 1:b[3]])
        print(f'  non-junction insertion {lid}: arms {b[0]}-{b[1]} and {b[2]}-{b[3]} ({b[4]} bp, {b[5]:.1f}%), '
              f'spacer {b[2] - b[1] - 1} bp')


def ident(x, y):
    hs = blast(x, y, evalue='1e-10')
    hs = [h for h in hs if h['strand'] == '+']
    if not hs:
        return None, 0
    h = max(hs, key=lambda h: h['bitscore'])
    return h['pident'], h['length']


print('  arm identities (BLASTN best HSP, same orientation; L = left arm, R = right arm reverse-complemented):')
keys = sorted(armseq)
for i in range(len(keys)):
    for k2 in keys[i + 1:]:
        k1 = keys[i]
        same_inv = k1[0] == k2[0] and k1[1] == k2[1]
        if not same_inv and not (k1[0] in ('L0049', 'L0083') or k2[0] in ('L0049', 'L0083')):
            continue
        pid, ln = ident(armseq[k1], armseq[k2])
        tag = 'within junction' if same_inv and k1[2] == k2[2] else ('between junctions' if same_inv else 'vs insertion')
        arms_rows.append(dict(a='|'.join(k1), b='|'.join(k2), relation=tag, identity=pid, aligned=ln))
        if same_inv:
            print(f'    {"|".join(k1)} vs {"|".join(k2)} ({tag}): {pid}% over {ln} bp')

import csv
with open(f'{P}/results/DsuzINV_junction_origin.tsv', 'w', newline='') as fo:
    keys_ = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    w = csv.DictWriter(fo, fieldnames=keys_, delimiter='\t', extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
with open(f'{P}/results/DsuzINV_junction_arms.tsv', 'w', newline='') as fo:
    w = csv.DictWriter(fo, fieldnames=['a', 'b', 'relation', 'identity', 'aligned'], delimiter='\t')
    w.writeheader()
    w.writerows(arms_rows)
print('\nwrote results/DsuzINV_junction_origin.tsv and _junction_arms.tsv')
