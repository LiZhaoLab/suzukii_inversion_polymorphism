#!/usr/bin/env python3
"""Is the TE01374 + TE01209 repeat unit a transposable element? Tests that distinguish transposition from other
ways of making repeat copies (satellite expansion, segmental duplication).

A transposable element (TE) predicts: (1) copies with the same defined ends; (2) copies at sites that are empty in
other genomes of the species (insertion polymorphism), where the empty site shows that the copy was inserted between
two flanking sequences; (3) a short target-site duplication (TSD) at the insertion: the target sequence of a few bp
occurs once at the empty site and on both sides of the copy. A satellite or a segmental duplication predicts no
defined ends, and no TSD at empty sites.

Steps
1. Copies: RepeatMasker 4.1.1 records of TE01374 and TE01209 in IsoJpt1.0 (shared library). Records within 500 bp
   are merged into loci. Young loci: at least one record with divergence < 10%.
2. Defined ends: consensus position of the outer end of TE01374 and of the 3' end of TE01209 (young records).
3. Flanks: 1,000 bp on each side of each young locus. A flank is used if <= 30% of it is covered by any RepeatMasker
   record and it maps back to its own position in IsoJpt1.0 with MAPQ >= 30 (minimap2 2.30 -x asm20).
4. The flanks are mapped to RU_1.0, Yantai, UK primary, UK alternate and Romania. A locus is classified in an
   assembly if both flanks map with MAPQ >= 30 to the same sequence, in the same order and orientation as in
   IsoJpt1.0. The distance between the inner ends of the two flank alignments is compared with the locus length:
   empty (< 100 bp: the copy is absent), filled (>= 70% of the locus length), or other.
5. TSD: the longest exact direct repeat (2-20 bp) that ends at the left boundary of the locus and starts at the
   right boundary in IsoJpt1.0, each boundary allowed to shift by up to 3 bp (RepeatMasker ends are approximate).
   The same search on random pairs of a left boundary and a right boundary from two different loci (all 280 loci;
   2,000 pairs, seed 20261210) gives the chance expectation. At each empty site the target sequence across the site
   is printed and searched for the TSD sequence. At empty sites, a negative gap between the two flank alignments
   in the other assembly (the flanks overlap by k bp) is consistent with a k-bp TSD present once at the empty site.
Outputs: results/DsuzINV_TE_unit_loci.tsv, results/DsuzINV_TE_unit_empty_sites.tsv; log on stdout.
"""
import collections
import os
import random
import subprocess

P = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions'
LIB = '/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/te/lib'
RMOUT = f'{LIB}/rm_Dsuz/Dsuz.fa.out'
MM = '/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/minimap2'
A = f'{P}/public_data/A_assemblies'
ASM = {'IsoJpt1.0': f'{P}/data/ref/IsoJpt1.0.fa',
       'RU_1.0': f'{P}/data/ref/RU_1.0.fa',
       'Yantai': f'{A}/GCA_050084665.1/ncbi_dataset/data/GCA_050084665.1/GCA_050084665.1_ASM5008466v1_genomic.fna',
       'UK_pri': f'{A}/GCA_986694505.1/ncbi_dataset/data/GCA_986694505.1/GCA_986694505.1_idDroSuzu1.1_genomic.fna',
       'UK_alt': (f'{A}/GCA_986694565.1/ncbi_dataset/data/GCA_986694565.1/'
                  'GCA_986694565.1_idDroSuzu1.1_alternate_haplotype_genomic.fna'),
       'Romania': (f'{A}/GCA_037074645.2/ncbi_dataset/data/GCA_037074645.2/'
                   'GCA_037074645.2_Dsuzukii_GB_ls_coga_4_min_genomic.fna')}
TES = ('TE01374', 'TE01209')
LEN = {'TE01374': 552, 'TE01209': 887}
FL, MERGE, YOUNG, MAXREP, MINQ = 1000, 500, 10.0, 0.30, 30
SEED = 20261210
WORK = f'{P}/results/te_unit_mobility_work'
COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
os.environ.pop('LD_LIBRARY_PATH', None)
os.makedirs(WORK, exist_ok=True)


def rc(s):
    return s.translate(COMP)[::-1]


class Fasta:
    """Random access through a samtools-style .fai index (built here if missing)."""

    def __init__(self, path):
        self.path = path
        if not os.path.exists(path + '.fai'):
            self._index()
        self.idx = {}
        for line in open(path + '.fai'):
            f = line.split('\t')
            self.idx[f[0]] = (int(f[1]), int(f[2]), int(f[3]), int(f[4]))

    def _index(self):
        with open(self.path, 'rb') as fh, open(self.path + '.fai', 'w') as fo:
            name, ln, off, blen, llen = None, 0, 0, None, None
            pos = 0
            for line in fh:
                if line.startswith(b'>'):
                    if name:
                        fo.write(f'{name}\t{ln}\t{off}\t{blen}\t{llen}\n')
                    name, ln, blen, llen = line[1:].split()[0].decode(), 0, None, None
                    off = pos + len(line)
                else:
                    if blen is None:
                        blen, llen = len(line.rstrip(b'\r\n')), len(line)
                    ln += len(line.rstrip(b'\r\n'))
                pos += len(line)
            fo.write(f'{name}\t{ln}\t{off}\t{blen}\t{llen}\n')

    def length(self, chrom):
        return self.idx[chrom][0]

    def fetch(self, chrom, start, end):
        """1-based inclusive."""
        ln, off, blen, llen = self.idx[chrom]
        assert 1 <= start <= end <= ln, (chrom, start, end, ln)
        a = off + ((start - 1) // blen) * llen + (start - 1) % blen
        b = off + ((end - 1) // blen) * llen + (end - 1) % blen
        with open(self.path) as fh:
            fh.seek(a)
            s = fh.read(b - a + 1).replace('\n', '').replace('\r', '')
        assert len(s) == end - start + 1
        return s.upper()


# 1. copies and loci
recs, allrep = [], collections.defaultdict(list)
for i, line in enumerate(open(RMOUT)):
    if i < 3:
        continue
    f = line.split()
    c, s, e = f[4], int(f[5]), int(f[6])
    allrep[c].append((s, e))
    if f[9] in TES:
        st = '+' if f[8] == '+' else '-'
        cb, ce = (int(f[11]), int(f[12])) if st == '+' else (int(f[13]), int(f[12]))
        recs.append(dict(c=c, s=s, e=e, st=st, te=f[9], div=float(f[1]), cb=cb, ce=ce))
print(f'records: TE01374 {sum(r["te"] == "TE01374" for r in recs)}, TE01209 {sum(r["te"] == "TE01209" for r in recs)}')

# 2. defined ends (young records)
for te, lo_end, hi_end in (('TE01374', 'cb', None), ('TE01209', None, 'ce')):
    y = [r for r in recs if r['te'] == te and r['div'] < YOUNG]
    if lo_end:
        n = sum(r['cb'] <= 10 for r in y)
        print(f'{te} young records {len(y)}: consensus start within 1-10: {n} ({100 * n / len(y):.0f}%); '
              f'start histogram (100-bp bins) {sorted(collections.Counter(r["cb"] // 100 * 100 for r in y).items())}')
    else:
        n = sum(r['ce'] >= LEN[te] - 10 for r in y)
        print(f'{te} young records {len(y)}: consensus end within last 10 bp: {n} ({100 * n / len(y):.0f}%); '
              f'end histogram (100-bp bins) {sorted(collections.Counter(r["ce"] // 100 * 100 for r in y).items())}')

recs.sort(key=lambda r: (r['c'], r['s']))
loci = []
for r in recs:
    if loci and loci[-1]['c'] == r['c'] and r['s'] - loci[-1]['e'] <= MERGE:
        loci[-1]['recs'].append(r)
        loci[-1]['e'] = max(loci[-1]['e'], r['e'])
    else:
        loci.append(dict(c=r['c'], s=r['s'], e=r['e'], recs=[r]))
for k, L in enumerate(loci):
    L['id'] = f'L{k + 1:04d}'
    L['mindiv'] = min(r['div'] for r in L['recs'])
    L['layout'] = ' '.join(('A' if r['te'] == 'TE01374' else 'b') + ('>' if r['st'] == '+' else '<') for r in L['recs'])
young = [L for L in loci if L['mindiv'] < YOUNG]
print(f'loci (records merged within {MERGE} bp): {len(loci)}; young (min divergence < {YOUNG}%): {len(young)}')

# 3. flanks
iso = Fasta(ASM['IsoJpt1.0'])
for c in allrep:
    allrep[c].sort()


def rep_frac(c, s, e):
    cov = 0
    for a, b in allrep.get(c, []):
        if b < s:
            continue
        if a > e:
            break
        cov += min(b, e) - max(a, s) + 1
    return min(cov, e - s + 1) / (e - s + 1)


qfa = f'{WORK}/flanks.fa'
cand = []
with open(qfa, 'w') as fo:
    for L in young:
        if L['s'] - FL < 1 or L['e'] + FL > iso.length(L['c']):
            L['flank'] = 'edge'
            continue
        fr = (rep_frac(L['c'], L['s'] - FL, L['s'] - 1), rep_frac(L['c'], L['e'] + 1, L['e'] + FL))
        L['flank_rep'] = fr
        if max(fr) > MAXREP:
            L['flank'] = 'repetitive'
            continue
        L['flank'] = 'ok'
        cand.append(L)
        fo.write(f'>{L["id"]}_L\n{iso.fetch(L["c"], L["s"] - FL, L["s"] - 1)}\n')
        fo.write(f'>{L["id"]}_R\n{iso.fetch(L["c"], L["e"] + 1, L["e"] + FL)}\n')
print(f'young loci with both flanks <= {100 * MAXREP:.0f}% repeat: {len(cand)} '
      f'(repetitive {sum(L.get("flank") == "repetitive" for L in young)}, '
      f'at sequence end {sum(L.get("flank") == "edge" for L in young)})')


# 4. map flanks
def run_mm(name):
    out = f'{WORK}/flanks_vs_{name}.paf'
    if not os.path.exists(out) or os.path.getsize(out) == 0:
        with open(out, 'w') as fo:
            subprocess.run(['nice', '-n', '10', MM, '-x', 'asm20', '-c', '-t', '1', ASM[name], qfa], stdout=fo,
                           stderr=open(out + '.log', 'w'), check=True)
    best = {}
    for line in open(out):
        f = line.rstrip('\n').split('\t')
        tags = dict(t.split(':', 2)[0::2] for t in f[12:])
        if tags.get('tp') != 'P':
            continue
        q = f[0]
        h = dict(qlen=int(f[1]), qs=int(f[2]), qe=int(f[3]), st=f[4], t=f[5], ts=int(f[7]), te=int(f[8]),
                 mapq=int(f[11]), alen=int(f[3]) - int(f[2]))
        if q not in best or h['alen'] > best[q]['alen']:
            best[q] = h
    return best


maps = {}
for name in ASM:
    maps[name] = run_mm(name)
    print(f'mapped flanks to {name}: {len(maps[name])} of {2 * len(cand)} with a primary alignment')

# self check: flanks map back to their own position with MAPQ >= 30
for L in cand:
    hl, hr = maps['IsoJpt1.0'].get(L['id'] + '_L'), maps['IsoJpt1.0'].get(L['id'] + '_R')
    ok = (hl and hr and hl['mapq'] >= MINQ and hr['mapq'] >= MINQ and hl['t'] == hr['t'] == L['c']
          and abs(hl['ts'] - (L['s'] - FL - 1)) < 50 and abs(hr['ts'] - L['e']) < 50)
    L['unique'] = bool(ok)
uniq = [L for L in cand if L['unique']]
print(f'loci whose two flanks map back uniquely (MAPQ >= {MINQ}) to their own position: {len(uniq)}')


def classify(L, name):
    hl, hr = maps[name].get(L['id'] + '_L'), maps[name].get(L['id'] + '_R')
    if not (hl and hr) or min(hl['mapq'], hr['mapq']) < MINQ or hl['t'] != hr['t'] or hl['st'] != hr['st']:
        return 'unmapped', None
    if min(hl['alen'], hr['alen']) < 0.5 * FL:
        return 'unmapped', None
    if hl['st'] == '+':
        # left flank end (query end FL) -> target position te + (FL - qe); right flank start -> ts - qs
        lend = hl['te'] + (hl['qlen'] - hl['qe'])
        rstart = hr['ts'] - hr['qs']
        if rstart < lend - 2 * FL:
            return 'rearranged', None
        gap = rstart - lend
    else:
        lend = hl['ts'] - (hl['qlen'] - hl['qe'])
        rstart = hr['te'] + hr['qs']
        if lend < rstart - 2 * FL:
            return 'rearranged', None
        gap = lend - rstart
    size = L['e'] - L['s'] + 1
    if gap < 100:
        return 'empty', gap
    if 0.7 * size <= gap <= 1.5 * size + 1000:
        return 'filled', gap
    return 'other', gap


names = [n for n in ASM if n != 'IsoJpt1.0']
for L in uniq:
    L['cls'] = {n: classify(L, n) for n in names}
with open(f'{P}/results/DsuzINV_TE_unit_loci.tsv', 'w') as fo:
    fo.write('locus\tchrom\tstart\tend\tlength\tmin_div\tlayout\tflank_rep_L\tflank_rep_R\t'
             + '\t'.join(f'{n}_class\t{n}_gap' for n in names) + '\n')
    for L in uniq:
        fo.write(f'{L["id"]}\t{L["c"]}\t{L["s"]}\t{L["e"]}\t{L["e"] - L["s"] + 1}\t{L["mindiv"]}\t{L["layout"]}\t'
                 f'{L["flank_rep"][0]:.2f}\t{L["flank_rep"][1]:.2f}\t'
                 + '\t'.join(f'{L["cls"][n][0]}\t{L["cls"][n][1] if L["cls"][n][1] is not None else "NA"}'
                             for n in names) + '\n')
print('per assembly: empty / filled / other / rearranged / unmapped')
for n in names:
    cnt = collections.Counter(L['cls'][n][0] for L in uniq)
    print(f'  {n}: {cnt["empty"]} / {cnt["filled"]} / {cnt["other"]} / {cnt["rearranged"]} / {cnt["unmapped"]}')
poly = [L for L in uniq if any(L['cls'][n][0] == 'empty' for n in names)]
print(f'loci empty in at least one assembly: {len(poly)} of {len(uniq)}')
for L in poly:
    print(f'  {L["id"]} {L["c"]}:{L["s"]}-{L["e"]} ({L["e"] - L["s"] + 1} bp, min div {L["mindiv"]}%) '
          f'{L["layout"]} | ' + ' '.join(f'{n}={L["cls"][n][0]}' for n in names))


# 5. TSD at empty sites
def find_tsd(left, right, maxk=20, slack=3):
    """Longest k (>= 2) such that the last k bases of `left` (allowing the boundary to be up to `slack` bases inside
    the element or flank) equal the first k bases of `right` with the same allowance. `left` ends at the IsoJpt1.0
    locus start, `right` starts at the locus end; both include `slack` bases of the element."""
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


SL = 3
rows = []
for L in uniq:
    left = iso.fetch(L['c'], L['s'] - 30, L['s'] - 1 + SL)
    right = iso.fetch(L['c'], L['e'] + 1 - SL, L['e'] + 30)
    k, seq = find_tsd(left, right, slack=SL)
    L['tsd'] = (k, seq)
    rows.append((L['id'], k, seq or '', 'yes' if L in poly else 'no', L['layout'],
                 ';'.join(f'{n}:{L["cls"][n][1]}' for n in names if L['cls'][n][0] == 'empty')))
random.seed(SEED)
null = []
for _ in range(2000):
    a, b = random.sample([L for L in loci if L['s'] > 40 and L['e'] + 40 < iso.length(L['c'])], 2)
    left = iso.fetch(a['c'], a['s'] - 30, a['s'] - 1 + SL)
    right = iso.fetch(b['c'], b['e'] + 1 - SL, b['e'] + 30)
    null.append(find_tsd(left, right, slack=SL)[0])
with open(f'{P}/results/DsuzINV_TE_unit_empty_sites.tsv', 'w') as fo:
    fo.write('locus\ttsd_len\ttsd_seq\tempty_in_another_assembly\tlayout\tempty_site_gaps\n')
    for r in rows:
        fo.write('\t'.join(map(str, r)) + '\n')
nc = collections.Counter(null)
print(f'TSD (longest flanking direct repeat, boundaries +- {SL} bp):')
print('  chance (2000 random left/right pairs): '
      + ', '.join(f'>={k}: {sum(v for kk, v in nc.items() if kk >= k) / 20:.1f}%' for k in (4, 6, 8, 10)))
for lab, sub in (('all loci with unique flanks', rows), ('loci empty in another assembly', [r for r in rows if r[3] == 'yes'])):
    obs = collections.Counter(r[1] for r in sub)
    print(f'  {lab} (n = {len(sub)}): ' + ', '.join(
        f'>={k}: {sum(v for kk, v in obs.items() if kk >= k)} ({100 * sum(v for kk, v in obs.items() if kk >= k) / max(len(sub), 1):.0f}%)'
        for k in (4, 6, 8, 10)))
byid = {L['id']: L for L in uniq}
for r in rows:
    print(f'  {r[0]} {byid[r[0]]["c"]}:{byid[r[0]]["s"]}-{byid[r[0]]["e"]} {r[4]}: TSD {r[1]} bp {r[2]}; '
          f'empty in another assembly: {r[3]} {r[5]}')
# sequence at each empty site: 20 bp on each side of the junction of the two flank alignments
fas = {}
for L in poly:
    k, tsd = L['tsd']
    for n in names:
        cls, gap = L['cls'][n]
        if cls != 'empty':
            continue
        hl, hr = maps[n][L['id'] + '_L'], maps[n][L['id'] + '_R']
        fas.setdefault(n, Fasta(ASM[n]))
        if hl['st'] == '+':
            j = hl['te'] + (hl['qlen'] - hl['qe'])  # 0-based end of left flank = junction
            site = fas[n].fetch(hl['t'], j - 20 + 1, j + 20)
        else:
            j = hl['ts'] - (hl['qlen'] - hl['qe'])
            site = rc(fas[n].fetch(hl['t'], j - 20 + 1, j + 20))
        print(f'  empty site {L["id"]} in {n} ({hl["t"]}): {site[:20].lower()}|{site[20:].lower()}  '
              f'TSD {tsd} occurs {site.count(tsd) if tsd else 0} time(s) in these 40 bp')

# 6. composition and coding capacity of the loci that are empty in another assembly
STOPS = {'TAA', 'TAG', 'TGA'}
print('composition of loci empty in another assembly:')
for L in poly:
    unit, other = set(), set()
    for a, b in allrep[L['c']]:
        if b < L['s'] or a > L['e']:
            continue
        other.update(range(max(a, L['s']), min(b, L['e']) + 1))
    for r in L['recs']:
        unit.update(range(r['s'], r['e'] + 1))
    seq = iso.fetch(L['c'], L['s'], L['e'])
    best = 0
    for strand_seq in (seq, rc(seq)):
        for fr in range(3):
            run = 0
            for i in range(fr, len(strand_seq) - 2, 3):
                if strand_seq[i:i + 3] in STOPS:
                    best, run = max(best, run), 0
                else:
                    run += 1
            best = max(best, run)
    n = L['e'] - L['s'] + 1
    print(f'  {L["id"]}: {n} bp; TE01374/TE01209 records cover {len(unit)} bp ({100 * len(unit) / n:.1f}%); '
          f'other repeat records {len(other - unit)} bp; longest stop-free reading frame {best} codons')
