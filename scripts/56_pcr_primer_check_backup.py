#!/usr/bin/env python3
"""DsuzINV script 56: strain check of the junction-PCR primers of script 29, and backup primers.

Purpose: a protocol to test the inversions by PCR; check that the primers
work in several strains (no variant near the primer 3' end); design an alternative primer set.

Primer sets
  Set A  the 16 primers of script 29 (results/DsuzINV_pcr_primers.tsv); four per inversion, sites A-D.
  Set B  one replacement primer for each set-A primer, in the same script-29 window, sharing no base with the
         set-A primer. Any set-B primer can replace its set-A primer in any reaction.
  Set C  'J' primers: one per derived junction, placed in sequence that exists only in the derived junction
         (the repeat-rich junction segment), pointing back to a set-A flank primer. The pair gives a short product
         (150-1,200 bp) only from a chromosome with the derived arrangement. Used if the long derived products fail.
  CTL    DNA-quality control in collinear, single-copy sequence of 2L: one forward primer, one reverse primer for a
         ~6-kb product and one for a ~0.8-kb product.

Data
  Assemblies, 11 haplotypes from 8 strains or individuals: the six of script 29, and five downloaded from
  the NCBI FTP site (public_data/A_assemblies/extra; MD5 checked): LBDM_Dsuz_2.1 primary and alternate
  (GCA_013340165.1, GCA_013340185.1; strain WT3_2.0, Watsonville, California, USA), Dsuzukii.v01 (GCA_000472105.1;
  2013 Illumina assembly; strain not given in the NCBI record), ASM4011454v1 (GCA_040114545.1; strain ICDPP-ams-1,
  Bucharest, Romania), ASM32698v1 (GCA_000326985.1; Trentino, Italy; 2013).
  Reads: 216 Lewald et al. flies and 9 Chengdu flies (bwa-mem2 to IsoJpt1.0; realigned/, realigned_public/);
  nine pools on IsoJpt1.0 (JP-Sap, JP-Tok, JP-Sap2, JP-Kan, CN-Bei, CN-Lia, CN-Nin, CN-Shi, ES-Bar). Sites that
  exist only in the RU_1.0 order (In(3R)B derived junction) are checked in the 216 flies mapped to RU_1.0
  (labref_renamed/); no pool data exist on RU_1.0.

Methods
  Seed scan: all 12-mers of each assembly (2-bit codes, numpy) are matched against the 3'-terminal 12-mers of every
  primer (both strands) and against 12-nt anchors next to every primer site.
  Binding site and in-silico PCR: as script 29 (3'-terminal 12 nt exact, <= 3 mismatches in total; two convergent
  sites on one sequence within 20 kb give a product).
  Primer site in each assembly: two 12-nt anchors, one on each side of the site (0, 15, 30, 50, 100 or 150 nt away;
  nearest pair first), are found on the same sequence and strand at the expected distance (+-120 nt, so that indels
  up to 120 bp are seen); the sequence between
  them is aligned (global, unit costs) to the reference. Differences inside the primer are reported by distance
  from the primer 3' end (1 = 3'-terminal base). A site that is not found (assembly gap, contig end, divergent
  anchors, or the arrangement that lacks the site) is reported as not found.
  Reads: samtools mpileup -a -B -q 20 -Q 20. A difference is a mismatching base or an indel that changes the
  primer site. Indels in tandem repeats can be placed at several equivalent positions (aligners place them
  leftmost); each indel is moved to the equivalent placement most favourable for the primer and is ignored if one
  placement lies entirely outside the primer. Indels starting up to 300 bp before the primer are included (a 68-bp
  deletion that ends at the 3'-terminal base of 3_707_D starts 68 bp upstream; revision after the first run, where a 10-bp deletion of one repeat
  unit next to 3_835_C was counted as a 3'-end variant although the primer sequence is unchanged). The same rule is
  applied to the assemblies: semi-global alignment of the primer to the site +- 15 nt, choosing among optimal
  alignments the one whose first difference is farthest from the 3' end. The pool CN-Nin (>= 9.7% reads of
  another species, scripts 42 and 46) is reported but not used for the read-check classes. A fly carries a variant at a position if >= 2 reads and >= 20% of its reads differ.
  A fly is assessable for a primer if every primer position has >= 3 reads. Pooled fly frequency = differing reads
  / all reads, summed over flies. Pools: fraction of differing reads, counted only if >= 3 reads differ.
  Read-check classes (for choosing set B, J and CTL primers): 'strict' = no assembly difference in the 3'-terminal
  5 nt, at most one assembly with any difference, no fly with a variant in the 3'-terminal 5 nt, pooled fly
  frequency < 0.02 and pool fraction < 0.05 at every position; 'relaxed' = no assembly difference in the
  3'-terminal 5 nt, <= 1 fly with a variant there, pooled fly frequency < 0.10, pool fraction < 0.15.
  Set B choice: script-29 copy-number rule and ranking, then the best 'strict' candidate (else 'relaxed').
  J read check (revised after the first run): J sites exist only on derived chromosomes, so
  reads of ancestral chromosomes that run across the breakpoint, and repeat copies elsewhere, appear as variants.
  J primers are therefore checked only in flies homozygous (or hemizygous) for the derived arrangement (script 22
  calls for In(2R)A, In(3R)A, In(X)A; script 35 calls for In(3R)B), without pools: 'strict' = no fly with a variant
  in the 3'-terminal 5 nt and pooled frequency < 0.05; 'relaxed' = <= 1 such fly, pooled frequency < 0.05 in the
  3'-terminal 5 nt and < 0.10 elsewhere; >= 5 assessable flies. The assembly part is the number of
  derived-carrying assemblies that give the J product, out of those in which the junction is assembled.
  J specificity (revised after the fourth run): in every assembly with only the ancestral arrangement the J site
  must be absent (no located site with <= 6 differences) or differ at >= 3 of its 3'-terminal 8 bases; J primers
  are paired with the main-set primer of the partner site (set A, or set B where set A failed), product <= 1,500 bp.
  J choice: exactly one binding site in the derived reference, <= 3 in every assembly; a product with the partner
  primer in the derived reference; no product (with the partner, or J with itself) and no hit of the J 3'-terminal
  12-mer within 3 kb of the partner site in any assembly that carries only the ancestral arrangement (assignment of
  arrangements from the set-A products). Ranked by the number of derived-carrying assemblies that give the product,
  the largest number of binding sites, product size, primer3 penalty; then read check.
  CTL products: F and R may bind either strand, because 2L is stored in opposite orientations in different
  assemblies (this was a bug in the first run, fixed); exactly one product and no other product per assembly.
  CTL choice (revised): up to eight 7-kb windows of IsoJpt1.0 2L (5-20 Mb, <= 1% soft-masked, >= 500 kb apart);
  per window single primer3 candidates for CTL_F (forward, window offset 100-500), CTL_R1k (reverse, 800-1,200) and
  CTL_R6k (reverse, 6,000-6,600); per slot the best 'strict' candidate (else 'relaxed', allowed for this control
  because a failing control primer can only make a sample 'not called') among the first 10 with exactly one exact match in IsoJpt1.0,
  RU_1.0, UK primary, Yantai and WT3 primary, no assembly difference in the 3'-terminal 5 nt and <= 2 binding
  sites; both products present once in these five assemblies within +-30 bp; first window that passes.

Run from Dsuz_inversions/ (about 20-30 min on 2 CPUs; memory about 6 GB):
  unset LD_LIBRARY_PATH; <venv with primer3-py 2.4.0>/bin/python scripts/56_pcr_primer_check_backup.py
  (versions used: Python 3.9.6, numpy 1.21.1,
  pandas 1.3.1, primer3-py 2.4.0). No random steps.
Outputs (results/): DsuzINV_pcr_final_primers.tsv, ..._pcr_site_check_assemblies.tsv,
  ..._pcr_read_check.tsv, ..._pcr_candidates_backup.tsv, ..._pcr_insilico_all.tsv, ..._pcr_reactions.tsv,
  ..._pcr_check_backup.log
"""
import glob
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np
import pandas as pd
import primer3

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
spec = importlib.util.spec_from_file_location('s29', os.path.join(P, 'scripts', '29_breakpoint_pcr_primers.py'))
s29 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s29)
rc = s29.rc
SAMT = f'{s29.SV}/samtools'

XD = os.path.join(P, 'public_data', 'A_assemblies', 'extra')
ASM = dict(s29.ASM)
ASM.update({'WT3_pri': f'{XD}/GCA_013340165.1_LBDM_Dsuz_2.1.pri_genomic.fna',
            'WT3_alt': f'{XD}/GCA_013340185.1_LBDM_Dsuz_2.1.alt_genomic.fna',
            'WT3_v01': f'{XD}/GCA_000472105.1_Dsuzukii.v01_genomic.fna',
            'ICDPP': f'{XD}/GCA_040114545.1_ASM4011454v1_genomic.fna',
            'Italy': f'{XD}/GCA_000326985.1_ASM32698v1_genomic.fna'})
STRAIN = {'IsoJpt1.0': 'IsoJpt isofemale line, Tokyo, Japan', 'RU_1.0': 'WT10, USA (lab strain)',
          'Yantai': 'RW-2025a, Yantai, China', 'UK_pri': 'wild fly, UK, haplotype 1',
          'UK_alt': 'same UK fly, haplotype 2', 'Romania': 'GB-ls-coga4, Bucharest, Romania',
          'WT3_pri': 'WT3, Watsonville, California, USA (2020 assembly, primary)',
          'WT3_alt': 'WT3, alternate haplotigs (2020)', 'WT3_v01': '2013 Illumina assembly (strain not in record)',
          'ICDPP': 'ICDPP-ams-1, Bucharest, Romania', 'Italy': 'Trentino, Italy (2013 assembly)'}
MAIN5 = ['IsoJpt1.0', 'RU_1.0', 'UK_pri', 'Yantai', 'WT3_pri']
INVNAME = {'2R': 'In(2R)A', '3-70.7': 'In(3R)A', 'X': 'In(X)A', '3-83.5': 'In(3R)B'}
PRE = {'2R': '2R', '3-70.7': '3_707', 'X': 'X', '3-83.5': '3_835'}
K = 12
MAXMM, MAXPROD = s29.MAXMM, s29.MAXPROD
LOG = []

# derived and ancestral pairs (site letters) per inversion; IsoJpt1.0 order = A-B, C-D
DER = {inv: ({'A', 'B'}, {'C', 'D'}) if INV[3] == 'derived' else ({'A', 'C'}, {'B', 'D'})
       for inv, INV in s29.INV.items()}
ANC = {inv: ({'A', 'C'}, {'B', 'D'}) if INV[3] == 'derived' else ({'A', 'B'}, {'C', 'D'})
       for inv, INV in s29.INV.items()}

# BAMs
LEW = sorted(glob.glob(os.path.join(P, 'realigned', 'IsoJpt1.0', 'SRR*.bam')))
CHD = sorted(glob.glob(os.path.join(P, 'realigned_public', 'IsoJpt1.0', 'SRR265447*.bam')))
POOLS = [(p, f'{s29.POOLDIR}/{p}.rmdup.bam') for p in s29.POOLS] + \
        [(n, os.path.join(P, 'realigned_public', 'IsoJpt1.0', f'{r}.bam')) for n, r in
         [('CN-Bei', 'SRR10260017'), ('CN-Lia', 'SRR10260016'), ('CN-Nin', 'SRR10260027'),
          ('CN-Shi', 'SRR10260024'), ('ES-Bar', 'SRR10260019')]]
LABREF = sorted(glob.glob(os.path.join(P, 'labref_renamed', 'SRR*.bam')))
LABREF_FA = os.path.join(P, 'data', 'ref', 'LabRef_RU1names.fa')
_pop = pd.read_csv(os.path.join(P, 'data', 'lewald_fly_population.tsv'), sep='\t')
POP = dict(zip(_pop['run'], _pop['population']))
POP.update({os.path.basename(b).replace('.bam', ''): 'China_Chengdu' for b in CHD})
# Flies homozygous (or hemizygous) for the derived arrangement, used for the read check of J primers, whose sites
# exist only on derived chromosomes. Script 22 calls (ref = IsoJpt1.0 = derived for 2R, 3-70.7, X); script 35
# calls for In(3R)B (alt = derived).
_g = pd.read_csv(os.path.join(P, 'results', 'DsuzINV_final_genotypes.tsv'), sep='\t')
_g = _g[~_g['exclude'].astype(bool)]
_ginv = {'2R': '2R 7.41-17.59', '3-70.7': '3 70.69-77.06', 'X': 'X 17.94-21.88'}
DERHOM = {inv: sorted(_g[(_g.inversion == lab) & _g.final_call.isin(['ref/ref', 'ref'])]['run'])
          for inv, lab in _ginv.items()}
_b = pd.read_csv(os.path.join(P, 'results', 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t')
DERHOM['3-83.5'] = sorted(_b[_b.inv3RB_call == 'alt/alt']['run'])


def log(s=''):
    print(s, flush=True)
    LOG.append(str(s))


# ---------------------------------------------------------------- seed scan
LUT = np.full(256, 4, np.uint8)
for _i, _c in enumerate(b'ACGT'):
    LUT[_c] = _i
    LUT[_c + 32] = _i


def code_of(s):
    c = 0
    for ch in s:
        c = (c << 2) | 'ACGT'.index(ch)
    return c


def scan_genome(G, seeds):
    """All positions (0-based start) of the given 12-mer codes in genome G; returns {code: [(seq, pos)]}."""
    arr = np.array(sorted(seeds), dtype=np.uint64)
    out = defaultdict(list)
    for name, s in G.items():
        n = len(s) - K + 1
        if n <= 0:
            continue
        a = LUT[np.frombuffer(s.encode('ascii'), np.uint8)]
        bad = a == 4
        a64 = a.astype(np.uint64)
        a64[bad] = 0
        code = np.zeros(n, np.uint64)
        for j in range(K):
            code <<= np.uint64(2)
            code |= a64[j:j + n]
        idx = np.searchsorted(arr, code)
        idx[idx == len(arr)] = 0
        m = arr[idx] == code
        if bad.any():
            cs = np.concatenate(([0], np.cumsum(bad, dtype=np.int64)))
            m &= (cs[K:K + n] - cs[:n]) == 0
        ps = np.nonzero(m)[0]
        for p, c in zip(ps.tolist(), code[ps].tolist()):
            out[c].append((name, p))
        del a, a64, code, idx, m
    return out


MAXHITS = 3000


def seed_hits3(Pr, hits):
    """Positions of the primer's 3'-terminal 12-mer in binding orientation: (seq, 3'-end position, strand)."""
    out = [(nm, i + K - 1, '+') for nm, i in hits.get(code_of(Pr[-K:]), [])]
    out += [(nm, i, '-') for nm, i in hits.get(code_of(rc(Pr)[:K]), [])]
    return out


def sites_for(Pr, G, hits):
    """Binding sites (script 29 rule): (seq, 3'-end position 0-based, strand, mismatches).
    None if the 3'-terminal 12-mer occurs more than MAXHITS times (repeat; such a primer is rejected)."""
    L = len(Pr)
    if len(hits.get(code_of(Pr[-K:]), [])) + len(hits.get(code_of(rc(Pr)[:K]), [])) > MAXHITS:
        return None
    out = set()
    for name, i in hits.get(code_of(Pr[-K:]), []):
        st = i + K - L
        if st < 0:
            continue
        mm = sum(a != b for a, b in zip(G[name][st:st + L], Pr))
        if mm <= MAXMM:
            out.add((name, i + K - 1, '+', mm))
    rp = rc(Pr)
    for name, i in hits.get(code_of(rp[:K]), []):
        if i + L > len(G[name]):
            continue
        mm = sum(a != b for a, b in zip(G[name][i:i + L], rp))
        if mm <= MAXMM:
            out.add((name, i, '-', mm))
    return sorted(out)


def find_products(site_lists, lens, maxprod=MAXPROD):
    """site_lists: {primer: [(seq, pos, strand, mm)]}; all convergent pairs within maxprod."""
    fw, rv = defaultdict(list), defaultdict(list)
    for nm, lst in site_lists.items():
        for sq, pos, strand, mm in lst:
            (fw if strand == '+' else rv)[sq].append((pos, nm, mm))
    out = []
    for sq in fw:
        r = sorted(rv.get(sq, []))
        rpos = [x[0] for x in r]
        for f, fn, fmm in fw[sq]:
            for rp_, rn, rmm in r[bisect_right(rpos, f):bisect_right(rpos, f + maxprod)]:
                lf, lr = lens[fn], lens[rn]
                out.append(dict(seq=sq, fwd=fn, rev=rn, start=f - lf + 2, end=rp_ + lr,
                                size=rp_ + lr - (f - lf + 1), mm_fwd=fmm, mm_rev=rmm))
    return out


# ---------------------------------------------------------------- primer site via anchors
ANCHOR_OFFSETS = (0, 15, 30, 50, 100, 150)
MAXDIFF = 6     # a located site with more differences is not treated as the primer site (wrong anchor pair or
                # missing sequence); reported as 'divergent' and not scored (revision after the third run)
LOOKBACK = 300


def anchor_sets(ref, s0, e0):
    """Left and right 12-nt anchors at several distances from the primer site; returns [(dl, dr, la, ra)]
    ordered by dl + dr."""
    L = [(d, ref[s0 - d - K:s0 - d]) for d in ANCHOR_OFFSETS]
    R = [(d, ref[e0 + d:e0 + d + K]) for d in ANCHOR_OFFSETS]
    L = [(d, x) for d, x in L if len(x) == K and set(x) <= set('ACGT') and s0 - d - K >= 0]
    R = [(d, x) for d, x in R if len(x) == K and set(x) <= set('ACGT')]
    return sorted([(dl, dr, la, ra) for dl, la in L for dr, ra in R], key=lambda t: (t[0] + t[1], t[0]))


def primer_diffs(p, t):
    """Differences between primer p (5'->3') and assembly sequence t around its site (same orientation).
    Semi-global alignment (whole primer, free ends in t), unit costs. Among the optimal alignments, the one whose
    first difference is farthest from the primer 3' end is chosen, so that an indel in a tandem repeat is placed
    where it is most favourable for the primer (or outside it). Returns sorted [(dist_from_3prime, kind)] with
    kind X = mismatch, D = primer base missing in t, I = extra base in t next to the primer base at dist."""
    q, u = p[::-1], t[::-1]                    # 3' end first
    n, m = len(q), len(u)
    INF = 10 ** 6
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    fdv = [[INF] * (m + 1) for _ in range(n + 1)]
    ptr = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0], fdv[i][0], ptr[i][0] = i, 1, 2
        qi = q[i - 1]
        ci1, fi1, ci = cost[i - 1], fdv[i - 1], cost[i]
        fi = fdv[i]
        pi = ptr[i]
        for j in range(1, m + 1):
            d = qi != u[j - 1]
            f0 = fi1[j - 1]
            best = (ci1[j - 1] + d, -(f0 if f0 != INF else (i if d else INF)), 1)
            f1 = fi1[j]
            c1 = (ci1[j] + 1, -(f1 if f1 != INF else i), 2)
            if c1 < best:
                best = c1
            f2 = fi[j - 1]
            c2 = (ci[j - 1] + 1, -(f2 if f2 != INF else i), 3)
            if c2 < best:
                best = c2
            ci[j], fi[j], pi[j] = best[0], -best[1], best[2]
    j = min(range(m + 1), key=lambda jj: (cost[n][jj], -fdv[n][jj]))
    i, out = n, []
    while i > 0:
        k = ptr[i][j]
        if k == 1:
            if q[i - 1] != u[j - 1]:
                out.append((i, 'X'))
            i, j = i - 1, j - 1
        elif k == 2:
            out.append((i, 'D'))
            i -= 1
        else:
            out.append((i, 'I'))
            j -= 1
    return sorted(out)


def locate_site(G, hits, ref, s0, e0, orient):
    """Primer site [s0, e0) of reference chromosome string ref, located in assembly G.
    Returns list of (seq, pos, strand, diffs) with diffs = [(dist_from_3prime, kind)], or [] if not found."""
    L = e0 - s0
    prim = ref[s0:e0] if orient == 'forward' else rc(ref[s0:e0])
    for dl, dr, la, ra in anchor_sets(ref, s0, e0):
        refseg = ref[s0 - dl:e0 + dr]
        found = []
        lo_, hi_ = len(refseg) - 120, len(refseg) + 120
        Rf = defaultdict(list)
        for nm, q in hits.get(code_of(ra), []):
            Rf[nm].append(q)
        for v in Rf.values():
            v.sort()
        for nm, p in hits.get(code_of(la), []):
            st = p + K
            v = Rf.get(nm, [])
            for q in v[bisect_left(v, st + lo_):bisect_right(v, st + hi_)]:
                found.append((nm, st, '+', G[nm][st:q]))
        Lr = defaultdict(list)
        for nm, p in hits.get(code_of(rc(la)), []):
            Lr[nm].append(p)
        for v in Lr.values():
            v.sort()
        for nm, q in hits.get(code_of(rc(ra)), []):
            st = q + K
            v = Lr.get(nm, [])
            for p in v[bisect_left(v, st + lo_):bisect_right(v, st + hi_)]:
                found.append((nm, st, '-', rc(G[nm][st:p])))
        if not found:
            continue
        res = []
        for nm, st, strand, seg in found:
            t = seg[max(0, dl - 15):len(seg) - max(0, dr - 15)]      # site +- 15 nt (reference orientation)
            t = t if orient == 'forward' else rc(t)
            diffs = [] if prim in t else primer_diffs(prim, t)
            res.append((nm, st, strand, diffs))
        return res
    return []


# ---------------------------------------------------------------- reads
def parse_bases(b):
    """Mismatching bases (deleted-base markers '*'/'#' are not counted) and indel events [(kind, seq)]
    in a samtools mpileup base string; an indel is listed at the base before it."""
    mm, ev = 0, []
    i, n = 0, len(b)
    while i < n:
        ch = b[i]
        if ch == '^':
            i += 2
            continue
        if ch == '$':
            i += 1
            continue
        if ch in '+-':
            j = i + 1
            while j < n and b[j].isdigit():
                j += 1
            ln = int(b[i + 1:j])
            ev.append(('I' if ch == '+' else 'D', b[j:j + ln].upper()))
            i = j + ln
            continue
        if ch in 'ACGTNacgtn':
            mm += 1
        i += 1
    return mm, ev


def indel_effect(ref, p, kind, seq, s0, e0, orient):
    """Distance from the primer 3' end of the primer base nearest to the 3' end that an indel changes, after
    moving the indel (within its repeat) to the placement most favourable for the primer. None if some
    equivalent placement lies entirely outside the primer [s0, e0) (0-based). p: 1-based base before the indel."""
    n = len(seq)
    if kind == 'D':
        a = p                                   # 0-based first deleted base
        a0 = a
        while a0 > 0 and ref[a0 - 1] == ref[a0 + n - 1]:
            a0 -= 1
        a1 = a
        while a1 + n < len(ref) and ref[a1] == ref[a1 + n]:
            a1 += 1
        if a0 + n <= s0 or a1 >= e0:
            return None
        if orient == 'forward':
            return e0 - min(a0 + n, e0) + 1
        return max(a1, s0) - s0 + 1
    x = p                                       # insertion before 0-based index x
    x0, I0 = x, seq
    while x0 > 0 and I0 and ref[x0 - 1] == I0[-1]:
        I0 = I0[-1] + I0[:-1]
        x0 -= 1
    x1, I1 = x, seq
    while x1 < len(ref) and I1 and ref[x1] == I1[0]:
        I1 = I1[1:] + I1[0]
        x1 += 1
    if x0 <= s0 or x1 >= e0:
        return None
    return (e0 - x0) if orient == 'forward' else (x1 - s0)


PILE_CACHE = {}
EFF_CACHE = {}


def pileup(ref_fa, bams, region):
    """{pos: (depth array, mismatch array, {sample: [(kind, seq)]})}"""
    key = (ref_fa, tuple(bams), region)
    if key in PILE_CACHE:
        return PILE_CACHE[key]
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as fh:
        fh.write('\n'.join(bams) + '\n')
        lst = fh.name
    q = subprocess.run([SAMT, 'mpileup', '-a', '-B', '-q', '20', '-Q', '20', '-f', ref_fa, '-r', region, '-b', lst],
                       capture_output=True, text=True)
    os.unlink(lst)
    assert q.returncode == 0, q.stderr[-2000:]
    res = {}
    ns = len(bams)
    for line in q.stdout.splitlines():
        f = line.split('\t')
        pos = int(f[1])
        dp = np.zeros(ns, np.int32)
        mm = np.zeros(ns, np.int32)
        ev = {}
        for k in range(ns):
            dp[k] = int(f[3 + 3 * k])
            if dp[k]:
                mm[k], e = parse_bases(f[4 + 3 * k])
                if e:
                    ev[k] = e
        res[pos] = (dp, mm, ev)
    PILE_CACHE[key] = res
    return res


def variant_matrix(pf, ref, s, e, orient, ns):
    """Per sample and distance from the 3' end (1..L): number of reads that differ (mismatch, or an indel that
    changes the primer site after normalisation), and depth at that primer base."""
    L = e - s + 1
    s0, e0 = s - 1, e
    V = np.zeros((ns, L + 1), np.int32)
    D = np.zeros((ns, L + 1), np.int32)
    have = np.zeros(L + 1, bool)
    for pos in range(s, e + 1):
        dist = (e - pos + 1) if orient == 'forward' else (pos - s + 1)
        if pos in pf:
            dp, mm, _ = pf[pos]
            V[:, dist] += mm
            D[:, dist] = dp
            have[dist] = True
    for pos in range(s - LOOKBACK, e + 1):
        if pos not in pf:
            continue
        for k, evs in pf[pos][2].items():
            for kind, seq in evs:
                key = (id(ref), pos, kind, seq, s0, e0, orient)
                if key not in EFF_CACHE:
                    EFF_CACHE[key] = indel_effect(ref, pos, kind, seq, s0, e0, orient)
                d = EFF_CACHE[key]
                if d is not None and 1 <= d <= L:
                    V[k, d] += 1
    return V, D, have


def read_check(c, region_pad=0, region=None, runs=None):
    """Read summary for a primer record c (ref IsoJpt1.0 or RU_1.0). runs: restrict to these flies, no pools.
    The pool CN-Nin (>= 9.7% reads of another species) is reported but not used for pool_max."""
    s, e, orient = c['start'], c['end'], c['orient']
    if c['ref'] == 'IsoJpt1.0':
        fa, flies, pools = ASM['IsoJpt1.0'], LEW + CHD, [b for _, b in POOLS]
    else:
        fa, flies, pools = LABREF_FA, LABREF, []
    if runs is not None:
        keep = set(runs)
        flies = [b for b in flies if os.path.basename(b).replace('.bam', '') in keep]
        pools = []
    pnames = [n for n, _ in POOLS]
    reg = region or c.get('pile_region') or ''
    ok_reg = False
    if reg:
        ch, rr = reg.split(':')
        a, b = map(int, rr.split('-'))
        ok_reg = ch == c['chrom'] and a <= s - LOOKBACK and b >= e
    if not ok_reg:
        reg = f"{c['chrom']}:{s - LOOKBACK - region_pad}-{e + 5 + region_pad}"
    ref = REFSTR[c['ref']][c['chrom']]
    pf = pileup(fa, flies, reg)
    V, D, have = variant_matrix(pf, ref, s, e, orient, len(flies))
    L = e - s + 1
    nf = len(flies)
    ok = have[1:].all() & (D[:, 1:] >= 3).all(axis=1) if have[1:].all() else np.zeros(nf, bool)
    vf = (V >= 2) & (V >= 0.2 * np.maximum(D, 1))
    vf[:, 0] = False
    var_any = vf.any(axis=1)
    var_3p5 = vf[:, 1:6].any(axis=1)
    if pools:
        pp = pileup(fa, pools, reg)
        PV, PD, _ = variant_matrix(pp, ref, s, e, orient, len(pools))
        PF = np.where((PV >= 3) & (PD > 0), PV / np.maximum(PD, 1), 0.0)
        use = np.array([n != 'CN-Nin' for n in pnames])
    fly_freq, pool_frac, detail = [], [], []
    for d in range(1, L + 1):
        ff = V[:, d].sum() / D[:, d].sum() if D[:, d].sum() else float('nan')
        fly_freq.append((d, ff))
        pmax, pname, cn = 0.0, '', 0.0
        if pools:
            col = PF[:, d]
            pmax = float(col[use].max())
            pname = pnames[int(np.argmax(np.where(use, col, -1)))] if pmax > 0 else ''
            cn = float(col[~use].max()) if (~use).any() else 0.0
        pool_frac.append((d, pmax))
        nv = int(vf[:, d].sum())
        if nv or (ff == ff and ff >= 0.01) or pmax >= 0.02 or cn >= 0.02:
            txt = f'{d}:{nv}fl:{ff:.3f}:{pmax:.2f}' + (f'({pname})' if pname else '')
            if cn >= 0.02:
                txt += f'[CN-Nin {cn:.2f}]'
            detail.append(txt)
    ffv = [x for _, x in fly_freq if x == x]
    return dict(n_flies=nf, fly_assessable=int(ok.sum()), fly_var_any=int(var_any.sum()),
                fly_var_3p5=int(var_3p5.sum()),
                fly_freq_max=round(max(ffv), 4) if ffv else float('nan'),
                fly_freq_max_3p5=round(max([x for d, x in fly_freq if d <= 5 and x == x], default=float('nan')), 4),
                pool_max=round(max([x for _, x in pool_frac], default=0.0), 3) if pools else float('nan'),
                pool_max_3p5=round(max([x for d, x in pool_frac if d <= 5], default=0.0), 3) if pools else float('nan'),
                min_mean_depth=round(float(D[:, 1:].mean(axis=0).min()), 1) if have[1:].all() else 0.0,
                read_detail=';'.join(detail),
                fly_var_any_pops=','.join(f'{k}:{v}' for k, v in sorted(pd.Series(
                    [POP.get(os.path.basename(flies[k]).replace('.bam', ''), '?') for k in np.nonzero(var_any)[0]],
                    dtype=object).value_counts().items())),
                fly_var_3p5_samples=','.join(os.path.basename(flies[k]).replace('.bam', '')
                                             for k in np.nonzero(var_3p5)[0]))


def classify_J(c):
    """J primers: reads of derived-homozygous flies only; the J+partner product in the derived reference is
    required before this step."""
    ff = c['fly_freq_max'] if c['fly_freq_max'] == c['fly_freq_max'] else 0.0
    f3 = c['fly_freq_max_3p5'] if c['fly_freq_max_3p5'] == c['fly_freq_max_3p5'] else 0.0
    if c['fly_assessable'] < 5:
        return 'fail'
    if c['fly_var_3p5'] == 0 and ff < 0.05:
        return 'strict'
    if c['fly_var_3p5'] <= 1 and f3 < 0.05 and ff < 0.10:
        return 'relaxed'
    return 'fail'


def win_region(inv, site):
    chrom, b1, b2 = s29.INV[inv][:3]
    b = b1 if site in 'AB' else b2
    lo, hi = s29.WIN[inv][site]
    return f'{chrom}:{b + lo - 30 - LOOKBACK}-{b + hi + 30}'


def classify(c, sc):
    """Combine assembly site check (sc: list over assemblies of diffs or None) and read check."""
    found = [x for x in sc.values() if x is not None]
    any_diff = sum(1 for x in found if any(len(site[3]) for site in x))
    d3p5 = sum(1 for x in found if any(any(dd <= 5 for dd, _ in site[3]) for site in x))
    pm = c['pool_max'] if c['pool_max'] == c['pool_max'] else 0.0
    ff = c['fly_freq_max'] if c['fly_freq_max'] == c['fly_freq_max'] else 0.0
    if d3p5 == 0 and any_diff <= 1 and ff < 0.02 and c['fly_var_3p5'] == 0 and pm < 0.05:
        return 'strict'
    if d3p5 == 0 and c['fly_var_3p5'] <= 1 and ff < 0.10 and pm < 0.15:
        return 'relaxed'
    return 'fail'


# ---------------------------------------------------------------- primer3 helpers
def p3_single(tmpl, inc, left, excl, nret):
    g = dict(s29.P3_GLOBAL)
    g['PRIMER_NUM_RETURN'] = nret
    args = dict(SEQUENCE_ID='x', SEQUENCE_TEMPLATE=tmpl, SEQUENCE_INCLUDED_REGION=[inc[0], inc[1] - inc[0]],
                PRIMER_PICK_LEFT_PRIMER=int(left), PRIMER_PICK_RIGHT_PRIMER=int(not left),
                PRIMER_PICK_INTERNAL_OLIGO=0, PRIMER_TASK='generic')
    if excl:
        args['SEQUENCE_EXCLUDED_REGION'] = [list(x) for x in excl]
    r = primer3.bindings.design_primers(args, g)
    side = 'LEFT' if left else 'RIGHT'
    out = []
    for k in range(r.get(f'PRIMER_{side}_NUM_RETURNED', 0)):
        seq = r[f'PRIMER_{side}_{k}_SEQUENCE']
        pos, ln = r[f'PRIMER_{side}_{k}']
        st = pos if left else pos - ln + 1                   # 0-based leftmost base in template
        assert (tmpl[st:st + ln] == seq) if left else (rc(tmpl[st:st + ln]) == seq)
        out.append(dict(off=st, len=ln, seq=seq, tm=round(r[f'PRIMER_{side}_{k}_TM'], 1),
                        gc=round(r[f'PRIMER_{side}_{k}_GC_PERCENT'], 1),
                        p3_penalty=round(r[f'PRIMER_{side}_{k}_PENALTY'], 2)))
    return out


def tm(seq):
    return round(primer3.calc_tm(seq, mv_conc=50, dv_conc=1.5, dntp_conc=0.6, dna_conc=50), 1)


def gc(seq):
    return round(100 * sum(ch in 'GC' for ch in seq) / len(seq), 1)


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    log(f'DsuzINV script 56. primer3-py {primer3.__version__}; numpy {np.__version__}; '
        f'pandas {pd.__version__}; python {sys.version.split()[0]}; samtools {SAMT}')
    log(f'Flies on IsoJpt1.0: {len(LEW)} Lewald + {len(CHD)} Chengdu; pools: {len(POOLS)}; '
        f'flies on RU_1.0 (LabRef renamed): {len(LABREF)}')
    assert len(LEW) == 216 and len(CHD) == 9 and len(LABREF) == 216
    for _, b in POOLS:
        assert os.path.exists(b), b

    iso = s29.read_fasta(ASM['IsoJpt1.0'])
    ru = s29.read_fasta(ASM['RU_1.0'])
    REF = {'IsoJpt1.0': iso, 'RU_1.0': ru}
    global REFSTR
    REFSTR = REF
    need = {'NC_092080.1', 'NC_092081.1', 'NC_092082.1', 'NC_092084.1'}
    masked = {}
    with open(ASM['IsoJpt1.0']) as fh:
        name, buf = None, []
        for line in fh:
            if line.startswith('>'):
                if name in need:
                    masked[name] = ''.join(buf)
                name, buf = line[1:].split()[0], []
            elif name in need:
                buf.append(line.strip())
        if name in need:
            masked[name] = ''.join(buf)

    cand = []      # every primer record (set A, and candidates for B, J, CTL)

    def add(rec):
        rec['id'] = len(cand)
        seq_ref = REF[rec['ref']][rec['chrom']][rec['start'] - 1:rec['end']]
        assert (seq_ref == rec['seq']) if rec['orient'] == 'forward' else (rc(seq_ref) == rec['seq']), rec
        cand.append(rec)

    # set A
    A = pd.read_csv(os.path.join(RES, 'DsuzINV_pcr_primers.tsv'), sep='\t')
    assert len(A) == 16
    for _, r in A.iterrows():
        add(dict(set='A', slot=r['name'], name=r['name'], inv=r['inv'], site=r['site'], orient=r['orient'],
                 ref='IsoJpt1.0', chrom=r['chrom'], start=int(r['start']), end=int(r['end']), seq=r['seq'],
                 len=len(r['seq']), tm=tm(r['seq']), gc=gc(r['seq']), p3_penalty=r['p3_penalty'],
                 rel_b=int(r['rel_b']), dist_edge=np.nan, pile_region=win_region(r['inv'], r['site'])))
    setA = {c['name']: c for c in cand}

    # set B candidates
    for inv, (chrom, b1, b2, pol, arr) in s29.INV.items():
        for site in 'ABCD':
            b = b1 if site in 'AB' else b2
            lo, hi = s29.WIN[inv][site]
            s0 = b + lo - s29.FLANK
            tmpl = iso[chrom][s0 - 1:b + hi + s29.FLANK]
            soft = masked[chrom][s0 - 1:b + hi + s29.FLANK]
            excl, i = [], 0
            while i < len(soft):
                if soft[i].islower():
                    j = i
                    while j < len(soft) and soft[j].islower():
                        j += 1
                    excl.append((i, j - i))
                    i = j
                else:
                    i += 1
            a = setA[f'{PRE[inv]}_{site}']
            excl.append((a['start'] - s0, a['len']))                      # no base shared with set A
            left = site in 'AC'
            for x in p3_single(tmpl, (s29.FLANK, s29.FLANK + hi - lo + 1), left, excl, 80):
                st = s0 + x['off']
                en = st + x['len'] - 1
                three = en if left else st
                edge = b + (hi if lo < 0 else lo)
                assert en < a['start'] or st > a['end']
                add(dict(set='B', slot=f'{PRE[inv]}_{site}2', inv=inv, site=site,
                         orient='forward' if left else 'reverse', ref='IsoJpt1.0', chrom=chrom, start=st, end=en,
                         seq=x['seq'], len=x['len'], tm=x['tm'], gc=x['gc'], p3_penalty=x['p3_penalty'],
                         rel_b=three - b, dist_edge=abs(three - edge), pile_region=win_region(inv, site)))

    # set C (J) candidates: derived-junction products of set A in the derived reference (script 29 in-silico table)
    ins = pd.read_csv(os.path.join(RES, 'DsuzINV_pcr_insilico.tsv'), sep='\t')
    JUN = []
    for inv in s29.INV:
        dref = 'IsoJpt1.0' if s29.INV[inv][3] == 'derived' else 'RU_1.0'
        for k, pair in enumerate(DER[inv]):
            names = {f'{PRE[inv]}_{s}' for s in pair}
            row = ins[(ins.assembly == dref) & ins.fwd.isin(names) & ins.rev.isin(names)]
            assert len(row) == 1, (inv, pair, row)
            row = row.iloc[0]
            JUN.append(dict(inv=inv, j=f'J{k + 1}', pair=''.join(sorted(pair)), ref=dref, chrom=row.seq,
                            start=int(row.start), end=int(row.end), fwd=row.fwd, rev=row.rev, size=int(row['size'])))
    for J in JUN:
        tmpl = REF[J['ref']][J['chrom']][J['start'] - 1:J['end']]
        n = len(tmpl)
        for left, partner, rng in ((False, J['fwd'], (130, 1200)), (True, J['rev'], (n - 1200, n - 130))):
            for a in range(rng[0], rng[1], 100):
                for x in p3_single(tmpl, (a, min(a + 130, rng[1])), left, [], 8):
                    st = J['start'] + x['off']
                    en = st + x['len'] - 1
                    psize = (en - J['start'] + 1) if not left else (J['end'] - st + 1)
                    add(dict(set='J', slot=f"{PRE[J['inv']]}_{J['j']}", inv=J['inv'], site=J['j'],
                             orient='forward' if left else 'reverse', ref=J['ref'], chrom=J['chrom'], start=st,
                             end=en, seq=x['seq'], len=x['len'], tm=x['tm'], gc=x['gc'],
                             p3_penalty=x['p3_penalty'], partner=partner, exp_size=psize, rel_b=np.nan,
                             dist_edge=np.nan, pile_region=f"{J['chrom']}:{J['start'] - LOOKBACK}-{J['end']}"))

    # CTL candidates on 2L (revised after the second run: single-primer candidates in fixed windows, as for set B;
    # the first design used five primer3 pairs per region, and all carried common SNPs)
    chrom = 'NC_092080.1'
    low = np.frombuffer(masked[chrom].encode('ascii'), np.uint8)
    isl = (low >= 97) | (low == ord('N'))
    cs = np.concatenate(([0], np.cumsum(isl, dtype=np.int64)))
    W = 7000
    wins = []
    for st in range(5_000_000, 20_000_000 - W, 500):
        if cs[st + W] - cs[st] <= 0.01 * W and (not wins or st - wins[-1] >= 500_000):
            wins.append(st)
        if len(wins) == 8:
            break
    log(f'CTL: {len(wins)} 7-kb windows on 2L with <= 1% soft-masked bases: '
        + ', '.join(f'{w / 1e6:.2f}' for w in wins))
    for wi, w in enumerate(wins):
        tmpl = iso[chrom][w:w + W]
        soft = masked[chrom][w:w + W]
        excl, i = [], 0
        while i < len(soft):
            if soft[i].islower() or soft[i] in 'Nn':
                j = i
                while j < len(soft) and (soft[j].islower() or soft[j] in 'Nn'):
                    j += 1
                excl.append((i, j - i))
                i = j
            else:
                i += 1
        for slot, left, inc in (('CTL_F', True, (100, 500)), ('CTL_R1k', False, (800, 1200)),
                                ('CTL_R6k', False, (6000, 6600))):
            for x in p3_single(tmpl, inc, left, excl, 30):
                stt = w + x['off'] + 1
                add(dict(set='CTL', slot=slot, inv='CTL', site=f'w{wi}', orient='forward' if left else 'reverse',
                         ref='IsoJpt1.0', chrom=chrom, start=stt, end=stt + x['len'] - 1, seq=x['seq'],
                         len=x['len'], tm=x['tm'], gc=x['gc'], p3_penalty=x['p3_penalty'], rel_b=np.nan,
                         dist_edge=np.nan, pile_region=f'{chrom}:{w + 1 - LOOKBACK}-{w + W}'))
    nset = pd.Series([c['set'] for c in cand]).value_counts().to_dict()
    log(f'Primer records: {nset}  ({time.time() - t0:.0f} s)')

    # seeds: 3'-terminal 12-mers (both strands) and anchors (both strands)
    seeds = set()
    for c in cand:
        seeds.add(code_of(c['seq'][-K:]))
        seeds.add(code_of(rc(c['seq'])[:K]))
        ref = REF[c['ref']][c['chrom']]
        for dl, dr, la, ra in anchor_sets(ref, c['start'] - 1, c['end']):
            for x in (la, ra, rc(la), rc(ra)):
                seeds.add(code_of(x))
    log(f'Seeds: {len(seeds)}')

    useqs = sorted({c['seq'] for c in cand})
    SITES = {}          # assembly -> seq -> list of sites (None = repeat)
    SEEDH = {}          # assembly -> J seq -> 3'-terminal 12-mer positions
    SC = defaultdict(dict)
    SCDIV = defaultdict(dict)   # id -> assembly -> number of located sites with > MAXDIFF differences   # id -> assembly -> list of located sites or None
    for an, path in ASM.items():
        t1 = time.time()
        G = iso if an == 'IsoJpt1.0' else (ru if an == 'RU_1.0' else s29.read_fasta(path))
        hits = scan_genome(G, seeds)
        SITES[an] = {s: sites_for(s, G, hits) for s in useqs}
        SEEDH[an] = {c['seq']: seed_hits3(c['seq'], hits) for c in cand if c['set'] == 'J'
                     and SITES[an][c['seq']] is not None}
        for c in cand:
            loc = locate_site(G, hits, REF[c['ref']][c['chrom']], c['start'] - 1, c['end'], c['orient'])
            good = [x for x in loc if len(x[3]) <= MAXDIFF]
            SC[c['id']][an] = good if good else None
            SCDIV[c['id']][an] = len(loc) - len(good)
        log(f'  {an}: {len(G)} sequences scanned in {time.time() - t1:.0f} s')
        if an not in REF:
            del G
        del hits

    lens = {c['seq']: c['len'] for c in cand}
    # arrangement of each assembly from the set-A products
    ARR = defaultdict(dict)
    setA_prod = []
    for an in ASM:
        sl = {c['name']: SITES[an][c['seq']] for c in setA.values()}
        pr = find_products(sl, {c['name']: c['len'] for c in setA.values()})
        for p in pr:
            p['assembly'] = an
        setA_prod += pr
        for inv in s29.INV:
            got = set()
            for p in pr:
                fi, ri = p['fwd'].rsplit('_', 1), p['rev'].rsplit('_', 1)
                if fi[0] == PRE[inv] and ri[0] == PRE[inv]:
                    got.add(frozenset({fi[1], ri[1]}))
            der = any(frozenset(x) in got for x in DER[inv])
            anc = any(frozenset(x) in got for x in ANC[inv])
            ARR[an][inv] = 'both' if der and anc else 'derived' if der else 'ancestral' if anc else 'none'
    log('\n== Arrangement of each assembly from the set-A in-silico products (derived / ancestral / both / none)')
    log('  ' + 'assembly'.ljust(10) + ''.join(INVNAME[i].ljust(10) for i in s29.INV))
    for an in ASM:
        log('  ' + an.ljust(10) + ''.join(ARR[an][i].ljust(10) for i in s29.INV))

    # assembly-check summary per record
    def sc_summary(c):
        parts, nf, nd, n3 = [], 0, 0, 0
        for an in ASM:
            x = SC[c['id']][an]
            if x is None:
                parts.append(f'{an}:' + ('divergent' if SCDIV[c['id']].get(an) else 'nf'))
                continue
            nf += 1
            worst = max(x, key=lambda s: len(s[3]))
            if worst[3]:
                nd += 1
                n3 += any(dd <= 5 for dd, _ in worst[3])
                parts.append(f"{an}:" + '/'.join(f'{k}{dd}' for dd, k in worst[3]) + (f'(x{len(x)})' if len(x) > 1 else ''))
            else:
                parts.append(f'{an}:ok' + (f'(x{len(x)})' if len(x) > 1 else ''))
        return dict(asm_found=nf, asm_diff=nd, asm_diff_3p5=n3, asm_detail=' '.join(parts))

    for c in cand:
        c.update(sc_summary(c))
        ex = {an: (sum(1 for s in SITES[an][c['seq']] if s[3] == 0) if SITES[an][c['seq']] is not None else 99)
              for an in ASM}
        ns = {an: (len(SITES[an][c['seq']]) if SITES[an][c['seq']] is not None else 9999) for an in ASM}
        c.update({f'n_{an}': ex[an] for an in ASM})
        c['max_sites'] = max(ns.values())
        c['n_present'] = sum(ex[an] >= 1 for an in ASM)

    # ---------------- read check of set A
    log('\n== Read check of set A')
    for c in setA.values():
        c.update(read_check(c))
        c['check_class'] = classify(c, SC[c['id']])

    # ---------------- choose set B
    log('\n== Set B: candidates per site (total, pass copy-number rule, read-checked, strict, relaxed)')
    final = {c['name']: c for c in setA.values()}
    for inv in s29.INV:
        other = [a for a, v in s29.INV[inv][4].items() if v == 'other']
        for site in 'ABCD':
            slot = f'{PRE[inv]}_{site}2'
            cs_ = [c for c in cand if c['set'] == 'B' and c['slot'] == slot]
            for c in cs_:
                c['ok_exact'] = (all(c[f'n_{a}'] == 1 for a in ('IsoJpt1.0', 'RU_1.0', 'UK_pri'))
                                 and c['n_Yantai'] <= 1 and c['n_UK_alt'] <= 2 and c['n_Romania'] <= 3
                                 and any(c[f'n_{a}'] >= 1 for a in other) and c['asm_diff_3p5'] == 0)
            cs_.sort(key=lambda c: (-c['ok_exact'], -c['n_present'], c['asm_diff'], c['dist_edge'] // 250,
                                    c['p3_penalty']))
            chk = 0
            win = None
            for c in cs_:
                if not c['ok_exact'] or chk >= 12:
                    continue
                c.update(read_check(c))
                c['check_class'] = classify(c, SC[c['id']])
                chk += 1
            okc = [c for c in cs_ if c.get('check_class') in ('strict', 'relaxed')]
            okc.sort(key=lambda c: (c['check_class'] != 'strict', cs_.index(c)))
            # dimer screen with the set-A primers it will be paired with
            for c in okc:
                partners = [setA[f'{PRE[inv]}_{s}'] for s in 'ABCD' if s != site]
                worst = min(primer3.calc_heterodimer(c['seq'], p['seq']).dg / 1000 for p in partners)
                if worst > -9 and primer3.calc_homodimer(c['seq']).dg / 1000 > -9:
                    win = c
                    break
            log(f'  {slot:9s}: {len(cs_):3d}, {sum(c["ok_exact"] for c in cs_):3d}, {chk:2d}, '
                f'{sum(c.get("check_class") == "strict" for c in cs_)}, '
                f'{sum(c.get("check_class") == "relaxed" for c in cs_)}'
                + ('' if win else '  -> NONE chosen'))
            if win:
                win['name'] = slot
                final[slot] = win

    # ---------------- choose J
    log('\n== Set C (J primers): candidates per derived junction (total, unique in derived reference, '
        'specific to derived, read-checked, chosen)')
    # main set: set-A primer unless its class is 'fail', then its set-B partner (same rule as script 56b)
    MAINP = {}
    for nm, a in setA.items():
        b = final.get(nm + '2')
        MAINP[nm] = b['name'] if (a['check_class'] == 'fail' and b is not None and b['check_class'] != 'fail') \
            else nm
    log('  main set replaces: ' + ', '.join(f'{k} -> {v}' for k, v in MAINP.items() if k != v))
    for J in JUN:
        slot = f"{PRE[J['inv']]}_{J['j']}"
        cs_ = [c for c in cand if c['set'] == 'J' and c['slot'] == slot]
        inv = J['inv']
        anc_asm = [an for an in ASM if ARR[an][inv] == 'ancestral']
        der_asm = [an for an in ASM if ARR[an][inv] in ('derived', 'both')]
        n_u = n_s = 0
        good = []
        for c in cs_:
            c['partner'] = MAINP[c['partner']]
            partner = final[c['partner']]
            dsites = SITES[J['ref']][c['seq']]
            if not (c['max_sites'] <= 3 and len(dsites) == 1 and dsites[0][3] == 0):
                continue
            n_u += 1
            ok, sup, sizes = True, 0, []
            for an in ASM:
                sl = {'J': SITES[an][c['seq']], 'P': SITES[an][partner['seq']]}
                pr = find_products(sl, {'J': c['len'], 'P': partner['len']})
                pr_jp = [p for p in pr if {p['fwd'], p['rev']} == {'J', 'P'}]
                pr_jj = [p for p in pr if p['fwd'] == 'J' and p['rev'] == 'J']
                if an in anc_asm:
                    if pr_jp or pr_jj:
                        ok = False
                    # the J site must be absent from the ancestral chromosome (no located site with <= MAXDIFF
                    # differences), or differ there at >= 3 of its 3'-terminal 8 bases (revision after the fourth
                    # run: sites with 1-2 mismatches, e.g. at 5 and 8 nt from the 3' end, are not specific in PCR)
                    x = SC[c['id']][an]
                    if x is not None and any(sum(1 for d, k in site[3] if d <= 8) < 3 for site in x):
                        ok = False
                    # 3'-terminal 12-mer of J (any mismatches elsewhere) within 3 kb of the partner site
                    psites = SITES[an][partner['seq']]
                    if any(sq == ps[0] and abs(pos - ps[1]) < 3000 for sq, pos, strand in SEEDH[an][c['seq']]
                           for ps in psites):
                        ok = False
                if an == J['ref']:
                    if len(pr_jp) != 1 or pr_jj or pr_jp[0]['size'] > 1500:
                        ok = False
                    else:
                        c['exp_size'] = pr_jp[0]['size']
                if an in der_asm and pr_jp:
                    sup += 1
                    sizes.append(f"{an}:{'/'.join(str(p['size']) for p in pr_jp)}")
            if not ok:
                continue
            n_s += 1
            c['n_der_support'] = sup
            c['der_sizes'] = ' '.join(sizes)
            good.append(c)
        good.sort(key=lambda c: (-c['n_der_support'], c['max_sites'], abs(c['exp_size'] - 500) // 200,
                                 c['p3_penalty']))
        # derived-carrying assemblies in which the junction itself is assembled (set-A derived product present)
        jpair = {f"{PRE[inv]}_{x}" for x in J['pair']}
        der_jun = sorted({p['assembly'] for p in setA_prod if {p['fwd'], p['rev']} == jpair
                          and p['assembly'] in der_asm})
        J['der_jun'] = der_jun
        chk, win = 0, None
        runs = DERHOM[inv]
        for c in good[:20]:
            c.update(read_check(c, runs=runs))
            c['check_class'] = classify_J(c)
            c['n_der_jun'] = len(der_jun)
            chk += 1
        okc = [c for c in good[:20] if c['check_class'] in ('strict', 'relaxed')]
        okc.sort(key=lambda c: (c['check_class'] != 'strict', good.index(c)))
        for c in okc:
            partner = final[c['partner']]
            if (primer3.calc_heterodimer(c['seq'], partner['seq']).dg / 1000 > -9
                    and primer3.calc_homodimer(c['seq']).dg / 1000 > -9):
                win = c
                break
        log(f"  {slot:9s} ({J['ref']} {J['chrom']}:{J['start']}-{J['end']}, derived product {J['size']} bp; "
            f"ancestral-only assemblies {anc_asm}; junction assembled in {der_jun}; "
            f"derived-homozygous flies {len(runs)}): {len(cs_)}, {n_u}, {n_s}, {chk}, "
            + (f"{win['seq']} ({win['orient']}, with {win['partner']}, {win['exp_size']} bp, class "
               f"{win['check_class']}; product in {win['der_sizes']})" if win else 'NONE'))
        if win:
            win['name'] = slot
            final[slot] = win

    # ---------------- choose CTL
    log('\n== CTL: control primers (2L)')
    best = None
    ctl = [c for c in cand if c['set'] == 'CTL']

    def ctl_products(f, rr):
        """Sizes of the F+R product in the five main assemblies. F and R may bind either strand (2L is stored in
        opposite orientations in different assemblies). None unless every assembly has exactly one F+R product
        and no other product (single-primer products included)."""
        out = {}
        for an in MAIN5:
            pr = find_products({'F': SITES[an][f['seq']], 'R': SITES[an][rr['seq']]},
                               {'F': f['len'], 'R': rr['len']})
            fr = [p for p in pr if {p['fwd'], p['rev']} == {'F', 'R'}]
            if len(fr) != 1 or len(pr) != 1:
                return None
            out[an] = fr[0]['size']
        if max(out.values()) - min(out.values()) > 30:
            return None
        return out

    def ok_copy(x):
        return all(x[f'n_{a}'] == 1 for a in MAIN5) and x['asm_diff_3p5'] == 0 and x['max_sites'] <= 2

    for wi in range(len(wins)):
        picks = {}
        for slot in ('CTL_F', 'CTL_R1k', 'CTL_R6k'):
            lst = sorted([c for c in ctl if c['site'] == f'w{wi}' and c['slot'] == slot and ok_copy(c)],
                         key=lambda c: (c['asm_diff'], c['p3_penalty']))
            for x in lst[:10]:
                x.update(read_check(x))
                x['check_class'] = classify(x, SC[x['id']])
            okl = [x for x in lst[:10] if x['check_class'] in ('strict', 'relaxed')]
            okl.sort(key=lambda x: x['check_class'] != 'strict')
            if okl:
                picks[slot] = okl[0]
        if len(picks) < 3:
            log(f'  window w{wi} ({wins[wi] / 1e6:.2f} Mb): strict or relaxed primers found for {sorted(picks)} only')
            continue
        f, r1, r6 = picks['CTL_F'], picks['CTL_R1k'], picks['CTL_R6k']
        s1, s6 = ctl_products(f, r1), ctl_products(f, r6)
        if s1 is None or s6 is None:
            log(f'  window w{wi}: products not consistent in the five main assemblies')
            continue
        if min(primer3.calc_heterodimer(f['seq'], r['seq']).dg for r in (r1, r6)) / 1000 <= -9:
            continue
        det = {('CTL_R6k', an): v for an, v in s6.items()}
        det.update({('CTL_R1k', an): v for an, v in s1.items()})
        best = (f, r6, r1, det)
        break
    if best:
        f, r6, r1, det = best
        for x, nm in ((f, 'CTL_F'), (r6, 'CTL_R6k'), (r1, 'CTL_R1k')):
            x['name'] = nm
            final[nm] = x
        log(f"  chosen window {f['site']} 2L:{f['start']}-{r6['end']}; classes {f['check_class']}/"
            f"{r6['check_class']}/{r1['check_class']}; sizes: "
            + ', '.join(f'{k[0]} {k[1]} {v}' for k, v in det.items()))
    else:
        log('  NO control set passed')

    # ---------------- final in-silico PCR of all chosen primers together
    fin = list(final.values())
    for c in fin:
        if 'fly_assessable' not in c:
            c.update(read_check(c))
            c['check_class'] = classify(c, SC[c['id']])
        if c['set'] == 'J':
            c['read_set'] = f"derived-homozygous flies ({len(DERHOM[c['inv']])})"
        else:
            c['read_set'] = 'all flies and pools' if c['ref'] == 'IsoJpt1.0' else 'all flies (RU_1.0)'
    assert all(SITES[an][c['seq']] is not None for an in ASM for c in fin)
    flen = {c['name']: c['len'] for c in fin}
    prods = []
    for an in ASM:
        sl = {c['name']: SITES[an][c['seq']] for c in fin}
        for p in find_products(sl, flen):
            p['assembly'] = an
            prods.append(p)
    pr = pd.DataFrame(prods)

    def group(nm):
        if nm.startswith('CTL'):
            return 'CTL'
        return nm.rsplit('_', 1)[0]

    def site_of(nm):
        s = nm.rsplit('_', 1)[1]
        return s[0] if s[0] in 'ABCD' else s

    exp = []
    for _, p in pr.iterrows():
        gf, gr = group(p.fwd), group(p.rev)
        e = 'unexpected'
        if gf == gr == 'CTL':
            e = 'control'
        elif gf == gr:
            inv = [i for i in s29.INV if PRE[i] == gf][0]
            sf, sr = site_of(p.fwd), site_of(p.rev)
            if sf.startswith('J') or sr.startswith('J'):
                j = p.fwd if sf.startswith('J') else p.rev
                o = p.rev if sf.startswith('J') else p.fwd
                part = final[j]['partner']
                if p.fwd != p.rev and site_of(o) == site_of(part):
                    e = 'derived (J)'
            elif {sf, sr} in [set(x) for x in DER[inv]]:
                e = 'derived'
            elif {sf, sr} in [set(x) for x in ANC[inv]]:
                e = 'ancestral'
        exp.append(e)
    pr['type'] = exp
    pr = pr.sort_values(['assembly', 'type', 'fwd', 'rev'])
    pr.to_csv(os.path.join(RES, 'DsuzINV_pcr_insilico_all.tsv'), sep='\t', index=False)
    log(f'\n== In-silico PCR of all {len(fin)} chosen primers together in {len(ASM)} assemblies: '
        f'{len(pr)} products; by type: {pr.type.value_counts().to_dict()}')
    for _, p in pr[pr.type == 'unexpected'].iterrows():
        log(f'  UNEXPECTED {p.assembly} {p.seq}:{p.start}-{p.end} {p.fwd}+{p.rev} {p["size"]} bp '
            f'[{p.mm_fwd}/{p.mm_rev}]')

    # ---------------- reactions and expected sizes per assembly
    rx = []
    for inv in s29.INV:
        pre = PRE[inv]
        for kind, pairs in (('ancestral', ANC[inv]), ('derived', DER[inv])):
            for pair in pairs:
                s1, s2 = sorted(pair)
                for tag, n1, n2 in (('A', f'{pre}_{s1}', f'{pre}_{s2}'), ('B', f'{pre}_{s1}2', f'{pre}_{s2}2')):
                    if n1 in final and n2 in final:
                        rx.append(dict(inv=inv, name=INVNAME[inv], set=tag, arrangement=kind, p1=n1, p2=n2))
        for j in ('J1', 'J2'):
            nm = f'{pre}_{j}'
            if nm in final:
                rx.append(dict(inv=inv, name=INVNAME[inv], set='C', arrangement='derived (J)', p1=nm,
                               p2=final[nm]['partner']))
    if 'CTL_F' in final:
        rx += [dict(inv='CTL', name='control', set='CTL', arrangement='DNA quality', p1='CTL_F', p2='CTL_R6k'),
               dict(inv='CTL', name='control', set='CTL', arrangement='DNA quality', p1='CTL_F', p2='CTL_R1k')]
    for r in rx:
        s = pr[((pr.fwd == r['p1']) & (pr.rev == r['p2'])) | ((pr.fwd == r['p2']) & (pr.rev == r['p1']))]
        for an in ASM:
            v = s[s.assembly == an]['size'].tolist()
            r[an] = '/'.join(str(x) for x in sorted(v)) if v else '-'
        a, b = final[r['p1']]['seq'], final[r['p2']]['seq']
        r['dimer_dG'] = round(primer3.calc_heterodimer(a, b).dg / 1000, 1)
        r['dimer_3p_dG'] = round(min(primer3.calc_end_stability(a, b).dg, primer3.calc_end_stability(b, a).dg)
                                 / 1000, 1)
        r['tm_diff'] = round(abs(final[r['p1']]['tm'] - final[r['p2']]['tm']), 1)
    rxd = pd.DataFrame(rx)
    rxd.to_csv(os.path.join(RES, 'DsuzINV_pcr_reactions.tsv'), sep='\t', index=False)
    log('\n== Reactions: product size (bp) per assembly ("-" = no product)')
    log(rxd.to_string(index=False))

    # ---------------- outputs
    for c in fin:
        c['hairpin_dG'] = round(primer3.calc_hairpin(c['seq']).dg / 1000, 1)
        c['homodimer_dG'] = round(primer3.calc_homodimer(c['seq']).dg / 1000, 1)
    cols = ['name', 'set', 'inv', 'site', 'orient', 'seq', 'len', 'tm', 'gc', 'ref', 'chrom', 'start', 'end',
            'rel_b', 'partner', 'exp_size', 'n_der_support', 'n_der_jun', 'der_sizes', 'read_set', 'check_class', 'asm_found', 'asm_diff', 'asm_diff_3p5', 'asm_detail',
            'n_flies', 'fly_assessable', 'fly_var_any', 'fly_var_3p5', 'fly_freq_max', 'fly_freq_max_3p5',
            'pool_max', 'pool_max_3p5', 'min_mean_depth', 'read_detail', 'fly_var_3p5_samples', 'fly_var_any_pops',
            'max_sites',
            'hairpin_dG', 'homodimer_dG', 'p3_penalty'] + [f'n_{a}' for a in ASM]
    fd = pd.DataFrame(fin)
    for col in cols:
        if col not in fd:
            fd[col] = np.nan
    order = {'A': 0, 'B': 1, 'J': 2, 'CTL': 3}
    fd['o'] = fd['set'].map(order)
    fd = fd.sort_values(['o', 'name'])[cols]
    fd.to_csv(os.path.join(RES, 'DsuzINV_pcr_final_primers.tsv'), sep='\t', index=False)
    log('\n== Final primers: assembly and read check')
    log(fd[['name', 'seq', 'tm', 'check_class', 'asm_found', 'asm_diff', 'asm_diff_3p5', 'fly_assessable',
            'fly_var_any', 'fly_var_3p5', 'fly_freq_max', 'pool_max', 'max_sites']].to_string(index=False))
    log('\n== Final primers: differences by assembly (k<dist> = kind X mismatch / D deletion / I insertion at '
        'distance <dist> from the 3\' end; nf = site not found)')
    for _, r in fd.iterrows():
        log(f"  {r['name']:10s} {r['asm_detail']}")
    log('\n== Final primers: read positions with a difference (dist:flies with variant:pooled fly freq:max pool '
        'fraction)')
    for _, r in fd.iterrows():
        log(f"  {r['name']:10s} {r['read_detail']}  3'-5 carriers: {r['fly_var_3p5_samples']}")

    rows = []
    for c in fin:
        for an in ASM:
            x = SC[c['id']][an]
            rows.append(dict(primer=c['name'], assembly=an, strain=STRAIN[an],
                             n_sites=0 if x is None else len(x),
                             differences='' if x is None else ' | '.join(
                                 ','.join(f'{k}{dd}' for dd, k in s[3]) or 'none' for s in x),
                             site=('' if x is None else ' | '.join(f'{s[0]}:{s[1] + 1}{s[2]}' for s in x))))
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'DsuzINV_pcr_site_check_assemblies.tsv'), sep='\t',
                              index=False)
    rc_cols = ['name', 'n_flies', 'fly_assessable', 'fly_var_any', 'fly_var_3p5', 'fly_freq_max',
               'fly_freq_max_3p5', 'pool_max', 'pool_max_3p5', 'min_mean_depth', 'read_detail',
               'fly_var_3p5_samples', 'fly_var_any_pops']
    fd[rc_cols].to_csv(os.path.join(RES, 'DsuzINV_pcr_read_check.tsv'), sep='\t', index=False)
    cd = pd.DataFrame([c for c in cand if c['set'] != 'A'])
    keep = [c for c in ['id', 'set', 'slot', 'name', 'inv', 'site', 'orient', 'seq', 'len', 'tm', 'gc', 'ref', 'chrom',
                        'start', 'end', 'rel_b', 'dist_edge', 'partner', 'exp_size', 'ok_exact', 'n_present',
                        'max_sites', 'asm_found', 'asm_diff', 'asm_diff_3p5', 'n_der_support', 'n_der_jun', 'der_sizes',
                        'check_class', 'fly_assessable', 'fly_var_any', 'fly_var_3p5', 'fly_freq_max', 'pool_max',
                        'p3_penalty'] + [f'n_{a}' for a in ASM] if c in cd]
    cd[keep].to_csv(os.path.join(RES, 'DsuzINV_pcr_candidates_backup.tsv'), sep='\t', index=False)
    log(f'\nDone in {time.time() - t0:.0f} s')
    with open(os.path.join(RES, 'DsuzINV_pcr_check_backup.log'), 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
