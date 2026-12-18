#!/usr/bin/env python3
"""DsuzINV script 29: PCR primers for both junctions of both arrangements of the four inversions,
checked in silico against six D. suzukii assemblies, SNPs of 216 flies and the four Japanese pools.

Design (one set of four primers per inversion; IsoJpt1.0 orientation):
  A = outside the inversion, left of breakpoint b1, forward (points to b1)
  B = inside the inversion, right of b1, reverse (points to b1)
  C = inside the inversion, left of b2, forward (points to b2)
  D = outside the inversion, right of b2, reverse (points to b2)
  IsoJpt1.0 order gives products A+B (junction b1) and C+D (junction b2).
  The other order joins A to C and B to D, so A+C and B+D give products and A+B, C+D do not.
  Three-primer reactions: A+B+C (junction b1 of either order) and B+C+D (junction b2 of either order).

Primer windows (relative to the IsoJpt1.0 breakpoint) were chosen from base-level minimap2 asm20 alignments of
b +- 25 kb to all six assemblies (script 29a): each window lies in sequence that aligns uniquely (MAPQ 60) next
to the junction in every assembly, outside the multi-copy sequence that the derived junctions carry.

Steps:
 1. primer3 (primer3-py 2.4.0; settings below) picks up to 25 single primers per window from IsoJpt1.0; soft-masked
    (lower-case) bases are excluded.
 2. Exact matches of each candidate (both strands) are counted in each assembly. Required (revised after the first
    run, which required <= 1 everywhere and so ranked IsoJpt1.0-only alleles first): exactly 1 in IsoJpt1.0, RU_1.0
    and UK primary; <= 1 in Yantai; <= 2 in the UK alternate haplotype and <= 3 in Romania (both contain duplicated
    haplotigs); present in >= 1 assembly that carries the other order. Rank: assemblies with a match (more first),
    assemblies with >= 2 matches (fewer first), distance from the junction-side window edge (250-bp bins), primer3
    penalty.
 3. SNPs: the top 20 passing candidates per window are checked against the 216 Lewald et al. flies (LabRef SNP VCF,
    RU_1.0 coordinates via the exact RU_1.0 match; frequency of the allele that differs from the primer, AC/AN) and
    the four Japanese pools (samtools mpileup, IsoJpt1.0 coordinates, MAPQ >= 20, base quality >= 20; fraction of
    reads that differ, counted only with >= 3 such reads). Class 'strict': fly < 0.02 and pool < 0.05 at every
    position. Class 'relaxed': < 0.10 and < 0.15 at every position, and < 0.01 and < 0.05 in the 3'-terminal 8 nt.
 4. Per window the best 'strict' candidate is kept, else the best 'relaxed' one. Heterodimers and hairpins
    (primer3 thermodynamics, 37 C) are
    reported for the primers of each three-primer reaction.
 5. In-silico PCR genome-wide in each assembly: binding sites need the 3'-terminal 12 nt exact and <= 3 mismatches
    in total; any two binding sites on the same sequence in convergent orientation within 20 kb make a product.

Run from Dsuz_inversions/ (primer3-py 2.4.0 is needed; the version is printed in the log):
  PY=<venv with primer3-py>/bin/python; unset LD_LIBRARY_PATH; $PY scripts/29_breakpoint_pcr_primers.py
Outputs: results/DsuzINV_pcr_primers.tsv (chosen primers), ..._pcr_candidates.tsv (all checked
candidates), ..._pcr_insilico.tsv (all predicted products), ..._pcr_primers.log
"""
import os
import re
import subprocess
import sys
from collections import defaultdict

import pandas as pd
import primer3

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
SV = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin'
A = os.path.join(P, 'public_data', 'A_assemblies')
ASM = {'IsoJpt1.0': os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa'),
       'RU_1.0': os.path.join(P, 'data', 'ref', 'RU_1.0.fa'),
       'Yantai': f'{A}/GCA_050084665.1/ncbi_dataset/data/GCA_050084665.1/GCA_050084665.1_ASM5008466v1_genomic.fna',
       'UK_pri': f'{A}/GCA_986694505.1/ncbi_dataset/data/GCA_986694505.1/GCA_986694505.1_idDroSuzu1.1_genomic.fna',
       'UK_alt': (f'{A}/GCA_986694565.1/ncbi_dataset/data/GCA_986694565.1/'
                  'GCA_986694565.1_idDroSuzu1.1_alternate_haplotype_genomic.fna'),
       'Romania': (f'{A}/GCA_037074645.2/ncbi_dataset/data/GCA_037074645.2/'
                   'GCA_037074645.2_Dsuzukii_GB_ls_coga_4_min_genomic.fna')}
VCF = os.path.join(P, 'WGS_Data_Suzukii', 'LabRefGenomeFiles', 'LabRef', 'FinalVariants_Redo_snps.vcf.gz')
NAMEMAP = os.path.join(P, 'data', 'labref_to_RU1.0_names.tsv')
POOLDIR = '/ru-auth/local/home/asato/scratch/population_polymorphism/reanalysis_20260821/bam_rmdup'
POOLS = ['JP-Sap', 'JP-Tok', 'JP-Sap2', 'JP-Kan']

# Inversion: chromosome, b1, b2, polarity of the IsoJpt1.0 order, arrangement carried by each assembly
# (script 27 and the base-level alignments; 'iso' = IsoJpt1.0 order, 'other' = the other order, '?' = unresolved).
INV = {
    '2R':     ('NC_092081.1', 7_409_839, 17_592_005, 'derived',
               {'IsoJpt1.0': 'iso', 'RU_1.0': 'other', 'Yantai': 'other', 'UK_pri': 'other', 'UK_alt': 'other', 'Romania': '?'}),
    '3-70.7': ('NC_092082.1', 70_692_434, 77_059_511, 'derived',
               {'IsoJpt1.0': 'iso', 'RU_1.0': 'iso', 'Yantai': 'other', 'UK_pri': 'iso', 'UK_alt': '?', 'Romania': 'iso'}),
    'X':      ('NC_092084.1', 17_940_962, 21_881_681, 'derived',
               {'IsoJpt1.0': 'iso', 'RU_1.0': 'other', 'Yantai': '?', 'UK_pri': 'other', 'UK_alt': '?', 'Romania': '?'}),
    '3-83.5': ('NC_092082.1', 83_509_369, 87_745_869, 'ancestral',
               {'IsoJpt1.0': 'iso', 'RU_1.0': 'other', 'Yantai': 'iso', 'UK_pri': 'other', 'UK_alt': 'other', 'Romania': 'other'}),
}
# Primer windows relative to the breakpoint (lo, hi); 'edge' = the window end nearest the junction.
# Left primers (A, C) are forward; right primers (B, D) are reverse.
WIN = {
    '2R':     dict(A=(-4300, -2800), B=(2850, 4350), C=(-5300, -3850), D=(2950, 4450)),
    '3-70.7': dict(A=(-1500, -40), B=(3380, 4880), C=(-4400, -2900), D=(150, 4500)),  # D widened:
    # +205..+243 is absent from Yantai (the only ancestral assembly); +692..+1616 has 2 copies in RU_1.0 and UK primary
    'X':      dict(A=(-2960, -1460), B=(1480, 2980), C=(-2900, -1400), D=(1430, 2930)),
    '3-83.5': dict(A=(-1600, -60), B=(10, 1510), C=(-1570, -70), D=(30, 1530)),
}
P3_GLOBAL = dict(PRIMER_OPT_SIZE=22, PRIMER_MIN_SIZE=20, PRIMER_MAX_SIZE=26,
                 PRIMER_OPT_TM=60.0, PRIMER_MIN_TM=58.0, PRIMER_MAX_TM=62.5,
                 PRIMER_MIN_GC=38.0, PRIMER_MAX_GC=60.0, PRIMER_MAX_POLY_X=4, PRIMER_GC_CLAMP=1,
                 PRIMER_MAX_END_GC=3, PRIMER_NUM_RETURN=25, PRIMER_MAX_SELF_ANY_TH=40.0,
                 PRIMER_MAX_SELF_END_TH=35.0, PRIMER_MAX_HAIRPIN_TH=40.0,
                 PRIMER_SALT_MONOVALENT=50.0, PRIMER_SALT_DIVALENT=1.5, PRIMER_DNTP_CONC=0.6, PRIMER_DNA_CONC=50.0)
FLANK = 6_000          # sequence given to primer3 around the window
SEED, MAXMM, MAXPROD = 12, 3, 20_000
SNP_AF, POOL_AF = 0.02, 0.05
LOG = []
COMP = str.maketrans('ACGTN', 'TGCAN')


def log(s=''):
    print(s, flush=True)
    LOG.append(str(s))


def rc(s):
    return s.translate(COMP)[::-1]


def read_fasta(f):
    seqs, name, buf = {}, None, []
    with open(f) as fh:
        for line in fh:
            if line.startswith('>'):
                if name:
                    seqs[name] = ''.join(buf).upper()
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name:
        seqs[name] = ''.join(buf).upper()
    return seqs


def find_all(s, pat):
    out, i = [], s.find(pat)
    while i >= 0:
        out.append(i)
        i = s.find(pat, i + 1)
    return out


def exact_hits(genome, primer):
    """0-based start of the primer (forward) or of its reverse complement (strand '-') on each sequence."""
    hits, r = [], rc(primer)
    for c, s in genome.items():
        hits += [(c, i, '+') for i in find_all(s, primer)]
        if r != primer:
            hits += [(c, i, '-') for i in find_all(s, r)]
    return hits


def binding_sites(genome, primer):
    """Sites with the 3'-terminal SEED nt exact and <= MAXMM mismatches over the whole primer.
    Returns (seq, 3'-end position (0-based, the base the polymerase extends from), strand, mismatches)."""
    L, seed = len(primer), primer[-SEED:]
    rseed, rp = rc(seed), rc(primer)
    out = []
    for c, s in genome.items():
        for i in find_all(s, seed):          # forward: primer occupies [i+SEED-L, i+SEED)
            st = i + SEED - L
            if st < 0:
                continue
            mm = sum(a != b for a, b in zip(s[st:st + L], primer))
            if mm <= MAXMM:
                out.append((c, i + SEED - 1, '+', mm))
        for i in find_all(s, rseed):         # reverse: rc(primer) occupies [i, i+L)
            if i + L > len(s):
                continue
            mm = sum(a != b for a, b in zip(s[i:i + L], rp))
            if mm <= MAXMM:
                out.append((c, i, '-', mm))
    return out


def pick_candidates(iso, inv, site):
    chrom, b1, b2, _, _ = INV[inv]
    b = b1 if site in 'AB' else b2
    lo, hi = WIN[inv][site]
    s0 = b + lo - FLANK                       # 1-based start of the template
    tmpl = iso[chrom][s0 - 1: b + hi + FLANK]  # upper-case genome; soft mask read separately
    soft = MASKED[chrom][s0 - 1: b + hi + FLANK]
    excl = [(m.start(), m.end() - m.start()) for m in re.finditer(r'[acgtn]+', soft)]
    inc = (FLANK, hi - lo + 1)
    left = site in 'AC'
    nret = {('3-70.7', 'D'): 80}.get((inv, site), P3_GLOBAL['PRIMER_NUM_RETURN'])
    args = dict(SEQUENCE_ID=f'{inv}_{site}', SEQUENCE_TEMPLATE=tmpl, SEQUENCE_INCLUDED_REGION=list(inc),
                PRIMER_NUM_RETURN=nret,
                PRIMER_PICK_LEFT_PRIMER=int(left), PRIMER_PICK_RIGHT_PRIMER=int(not left),
                PRIMER_PICK_INTERNAL_OLIGO=0, PRIMER_TASK='generic')
    if excl:
        args['SEQUENCE_EXCLUDED_REGION'] = excl
    r = primer3.bindings.design_primers(args, P3_GLOBAL)
    side = 'LEFT' if left else 'RIGHT'
    n = r.get(f'PRIMER_{side}_NUM_RETURNED', 0)
    out = []
    for k in range(n):
        seq = r[f'PRIMER_{side}_{k}_SEQUENCE']
        pos, ln = r[f'PRIMER_{side}_{k}']
        # primer3: left -> (5' start, length); right -> (5' end = rightmost base, length)
        st = s0 + pos if left else s0 + pos - ln + 1      # 1-based leftmost base on IsoJpt1.0
        en = st + ln - 1
        g = iso[chrom][st - 1:en]
        assert (g == seq) if left else (rc(g) == seq), (inv, site, k, seq, g)
        three = en if left else st                        # 1-based 3'-end base on IsoJpt1.0
        edge = b + (hi if lo < 0 else lo)                 # junction-side end of the window
        out.append(dict(inv=inv, site=site, seq=seq, len=ln, chrom=chrom, start=st, end=en, three_prime=three,
                        rel_b=three - b, dist_edge=abs(three - edge), tm=round(r[f'PRIMER_{side}_{k}_TM'], 1),
                        gc=round(r[f'PRIMER_{side}_{k}_GC_PERCENT'], 1),
                        p3_penalty=round(r[f'PRIMER_{side}_{k}_PENALTY'], 2)))
    if not out:
        log(f'  {inv} {site}: primer3 returned none; explain: {r.get(f"PRIMER_{side}_EXPLAIN")}')
    return out


def fly_snps(ru_chrom, start, end, ru2lab):
    """SNPs of the 216 flies in RU_1.0 [start, end] (1-based); returns list of (pos, alt freq)."""
    lab = ru2lab[ru_chrom]
    q = subprocess.run([f'{SV}/bcftools', 'query', '-r', f'{lab}:{start}-{end}', '-f', '%POS\t%INFO/AC\t%INFO/AN\n',
                        VCF], capture_output=True, text=True, check=True).stdout
    out = []
    for line in q.strip().splitlines():
        pos, ac, an = line.split('\t')
        ac = sum(int(x) for x in ac.split(','))
        out.append((int(pos), ac / int(an) if int(an) else float('nan')))
    return out


def count_alt(bases):
    """Mismatching bases (and deletions '*') in a samtools mpileup base string; insertion/deletion
    sequences after +n/-n, read starts (^ plus mapping quality) and read ends ($) are skipped."""
    i, n, alt = 0, len(bases), 0
    while i < n:
        ch = bases[i]
        if ch == '^':
            i += 2
            continue
        if ch == '$':
            i += 1
            continue
        if ch in '+-':
            j = i + 1
            while j < n and bases[j].isdigit():
                j += 1
            i = j + int(bases[i + 1:j])
            continue
        if ch in 'ACGTNacgtn*':
            alt += 1
        i += 1
    return alt


def pool_alt(chrom, start, end):
    """Per IsoJpt1.0 position in [start, end]: (max alt fraction over the 4 pools, alt reads in that pool,
    minimum depth over the 4 pools)."""
    bams = [f'{POOLDIR}/{p}.rmdup.bam' for p in POOLS]
    q = subprocess.run([f'{SV}/samtools', 'mpileup', '-a', '-q', '20', '-Q', '20', '-B', '-f', ASM['IsoJpt1.0'],
                        '-r', f'{chrom}:{start}-{end}'] + bams, capture_output=True, text=True).stdout
    res = {}
    for line in q.strip().splitlines():
        f = line.split('\t')
        pos, best, mind = int(f[1]), (0.0, 0), 10 ** 9
        for k in range(len(bams)):
            dp = int(f[3 + 3 * k])
            alt = count_alt(f[4 + 3 * k]) if dp else 0
            mind = min(mind, dp)
            if dp and alt / dp > best[0]:
                best = (alt / dp, alt)
        res[pos] = (best[0], best[1], mind)
    return res


def main():
    log(f'DsuzINV script 29. primer3-py {primer3.__version__}; python {sys.version.split()[0]}')
    global MASKED
    log('Loading assemblies ...')
    G = {}
    for name, f in ASM.items():
        G[name] = read_fasta(f)
        log(f'  {name}: {len(G[name])} sequences, {sum(map(len, G[name].values())) / 1e6:.1f} Mb')
    MASKED = {}
    with open(ASM['IsoJpt1.0']) as fh:                    # keep case for the soft mask (needed chromosomes only)
        name, buf = None, []
        need = {v[0] for v in INV.values()}
        for line in fh:
            if line.startswith('>'):
                if name in need:
                    MASKED[name] = ''.join(buf)
                name, buf = line[1:].split()[0], []
            elif name in need:
                buf.append(line.strip())
        if name in need:
            MASKED[name] = ''.join(buf)
    nm = pd.read_csv(NAMEMAP, sep='\t')
    ru2lab = dict(zip(nm['RU_1.0'], nm['lab_contig']))

    # 1-3. candidates, exact-match counts, SNP checks
    rows = []
    for inv in INV:
        for site in 'ABCD':
            cands = pick_candidates(G['IsoJpt1.0'], inv, site)
            other = [a for a, v in INV[inv][4].items() if v == 'other']
            for c in cands:
                for a in ASM:
                    h = exact_hits(G[a], c['seq'])
                    c[f'n_{a}'] = len(h)
                    if a == 'RU_1.0' and len(h) == 1:
                        c['ru_chrom'], c['ru_start'], c['ru_strand'] = h[0][0], h[0][1] + 1, h[0][2]
                c['n_present'] = sum(c[f'n_{a}'] >= 1 for a in ASM)
                c['n_multi'] = sum(c[f'n_{a}'] >= 2 for a in ASM)
                # Rule (revised after the first run): exactly one copy in the three chromosome-level
                # assemblies used for the fly and pool data and their comparison (IsoJpt1.0, RU_1.0, UK primary);
                # <= 1 in Yantai; Romania (<= 3) and the UK alternate haplotype (<= 2) contain duplicated haplotigs.
                # The primer must also be present in at least one assembly that carries the other order.
                c['ok_exact'] = (all(c[f'n_{a}'] == 1 for a in ('IsoJpt1.0', 'RU_1.0', 'UK_pri'))
                                 and c['n_Yantai'] <= 1 and c['n_UK_alt'] <= 2 and c['n_Romania'] <= 3
                                 and any(c[f'n_{a}'] >= 1 for a in other))
            cands.sort(key=lambda c: (-c['ok_exact'], -c['n_present'], c['n_multi'], c['dist_edge'] // 250,
                                      c['p3_penalty']))
            for k, c in enumerate(cands):
                c['rank_pre_snp'] = k + 1
                c['snp_class'] = 'not checked'
                if k < 20 and c['ok_exact']:
                    L = c['len']
                    # flies: RU_1.0 coordinates; offset = 1-based position from the primer 5' end
                    sn = fly_snps(c['ru_chrom'], c['ru_start'], c['ru_start'] + L - 1, ru2lab)
                    off = [(p - c['ru_start'] + 1) if c['ru_strand'] == '+' else (c['ru_start'] + L - p)
                           for p, _ in sn]
                    c['fly_snps'] = ';'.join(f'{o}:{af:.3f}' for o, (_, af) in zip(off, sn))
                    fly_all = max([af if af == af else 1.0 for _, af in sn], default=0.0)
                    fly_3p = max([af if af == af else 1.0 for o, (_, af) in zip(off, sn) if o > L - 8], default=0.0)
                    # pools: IsoJpt1.0 coordinates; forward primers (A, C) have the 3' end at 'end'
                    pa = pool_alt(c['chrom'], c['start'], c['end'])
                    pool = {(p - c['start'] + 1) if site in 'AC' else (c['end'] - p + 1): v for p, v in pa.items()}
                    pool_all = max([v[0] for v in pool.values() if v[1] >= 3], default=0.0)
                    pool_3p = max([v[0] for o, v in pool.items() if v[1] >= 3 and o > L - 8], default=0.0)
                    c.update(fly_max_af=round(fly_all, 4), fly_max_af_3p8=round(fly_3p, 4),
                             pool_max_alt=round(pool_all, 3), pool_max_alt_3p8=round(pool_3p, 3),
                             pool_min_depth=min([v[2] for v in pa.values()], default=0))
                    # strict: no variant >= 0.02 (flies) or >= 0.05 (pools) anywhere in the primer;
                    # relaxed: anywhere < 0.10 / 0.15, and in the 3'-terminal 8 nt < 0.01 / 0.05
                    if fly_all < 0.02 and pool_all < 0.05:
                        c['snp_class'] = 'strict'
                    elif fly_all < 0.10 and pool_all < 0.15 and fly_3p < 0.01 and pool_3p < 0.05:
                        c['snp_class'] = 'relaxed'
                    else:
                        c['snp_class'] = 'fail'
                rows.append(c)
    cand = pd.DataFrame(rows)
    cand.to_csv(os.path.join(RES, 'DsuzINV_pcr_candidates.tsv'), sep='\t', index=False)
    log('\n== Candidates per window: total, pass copy-number rule, SNP class strict / relaxed / fail')
    for (inv, site), g in cand.groupby(['inv', 'site'], sort=False):
        vc = g.snp_class.value_counts()
        log(f'  {inv:7s} {site}: {len(g):3d}, {int(g.ok_exact.sum()):3d}, '
            f'{vc.get("strict", 0)} / {vc.get("relaxed", 0)} / {vc.get("fail", 0)}')

    # 4. choose: strict before relaxed, then pre-SNP rank
    chosen = []
    for (inv, site), g in cand.groupby(['inv', 'site'], sort=False):
        ok = g[g.ok_exact & g.snp_class.isin(['strict', 'relaxed'])].copy()
        ok['cls'] = (ok.snp_class == 'relaxed').astype(int)
        ok = ok.sort_values(['cls', 'rank_pre_snp'])
        if not len(ok):
            log(f'  {inv} {site}: NO candidate passes; best pre-SNP rank shown in candidates table')
            continue
        chosen.append(ok.iloc[0])
    ch = pd.DataFrame(chosen).reset_index(drop=True)
    ch['name'] = ch.inv.str.replace('.', '', regex=False).str.replace('-', '_') + '_' + ch.site
    ch['orient'] = ch.site.map(dict(A='forward', B='reverse', C='forward', D='reverse'))
    cols = ['name', 'inv', 'site', 'orient', 'seq', 'len', 'tm', 'gc', 'chrom', 'start', 'end', 'rel_b', 'ru_chrom',
            'ru_start', 'ru_strand', 'snp_class', 'fly_snps', 'fly_max_af', 'fly_max_af_3p8', 'pool_max_alt',
            'pool_max_alt_3p8', 'pool_min_depth', 'p3_penalty'] + [f'n_{a}' for a in ASM]
    ch[cols].to_csv(os.path.join(RES, 'DsuzINV_pcr_primers.tsv'), sep='\t', index=False)

    log("\n== Chosen primers (5'->3'); rel_b = position of the 3' end relative to the IsoJpt1.0 breakpoint;"
        " fly = highest frequency among the 216 flies of an allele that differs from the primer; pool = highest"
        " fraction of such reads in a Japanese pool; _3p8 = in the 3'-terminal 8 nt; n_ = exact matches")
    log(ch[['name', 'seq', 'len', 'tm', 'gc', 'rel_b', 'snp_class', 'fly_max_af', 'fly_max_af_3p8', 'pool_max_alt',
            'pool_max_alt_3p8', 'pool_min_depth'] + [f'n_{a}' for a in ASM]].to_string(index=False))

    # dimers within each three-primer reaction
    log('\n== Dimers and hairpins (primer3 thermodynamics, kcal/mol at 37 C; more negative = more stable;'
        ' values above about -9 are usually harmless)')
    seqs = dict(zip(ch.name, ch.seq))
    for inv in INV:
        pre = inv.replace('.', '').replace('-', '_')
        for rx in (('A', 'B', 'C'), ('B', 'C', 'D')):
            names = [f'{pre}_{s}' for s in rx if f'{pre}_{s}' in seqs]
            worst = []
            for i, x in enumerate(names):
                for y in names[i:]:
                    d = primer3.calc_heterodimer(seqs[x], seqs[y]) if x != y else primer3.calc_homodimer(seqs[x])
                    e = primer3.calc_end_stability(seqs[x], seqs[y])
                    worst.append(f'{x}/{y} dG {d.dg / 1000:.1f} (3\' end {e.dg / 1000:.1f})')
            hp = [f'{x} hairpin dG {primer3.calc_hairpin(seqs[x]).dg / 1000:.1f}' for x in names]
            log(f'  {inv} reaction {"+".join(rx)}: ' + '; '.join(worst + hp))

    # 5. in-silico PCR
    log('\n== In-silico PCR (3\'-terminal 12 nt exact, <= 3 mismatches, convergent sites within 20 kb)')
    prods = []
    for a, g in G.items():
        sites = defaultdict(list)
        for _, r in ch.iterrows():
            for c, pos, strand, mm in binding_sites(g, r.seq):
                sites[c].append((pos, strand, mm, r['name']))
        nsites = {r['name']: sum(1 for c in sites for x in sites[c] if x[3] == r['name']) for _, r in ch.iterrows()}
        log(f'  {a}: binding sites per primer: ' + ', '.join(f'{k} {v}' for k, v in nsites.items()))
        for c, lst in sites.items():
            fw = [x for x in lst if x[1] == '+']
            rv = [x for x in lst if x[1] == '-']
            for f in fw:
                for r in rv:
                    # forward 3' end at f[0] (primer extends to the right); reverse primer occupies r[0]..
                    if 0 < r[0] - f[0] <= MAXPROD:
                        lf = len(seqs[f[3]])
                        size = r[0] + len(seqs[r[3]]) - (f[0] - lf + 1)
                        prods.append(dict(assembly=a, seq=c, fwd=f[3], rev=r[3], start=f[0] - lf + 2,
                                          end=r[0] + len(seqs[r[3]]), size=size, mm_fwd=f[2], mm_rev=r[2]))
    pr = pd.DataFrame(prods)
    pr.to_csv(os.path.join(RES, 'DsuzINV_pcr_insilico.tsv'), sep='\t', index=False)

    # summary per inversion: expected vs predicted
    log('\n== Predicted products per inversion and assembly (pair: size in bp [mismatches fwd/rev])')
    for inv, (chrom, b1, b2, pol, arr) in INV.items():
        pre = inv.replace('.', '').replace('-', '_')
        mine = set(f'{pre}_{s}' for s in 'ABCD')
        log(f'\n  {inv} (IsoJpt1.0 order = {pol}; expected: IsoJpt1.0 order A+B, C+D; other order A+C, B+D)')
        for a in ASM:
            s = pr[(pr.assembly == a) & (pr.fwd.isin(mine) | pr.rev.isin(mine))] if len(pr) else pr
            items = [f'{r.fwd.split("_")[-1]}+{r.rev.split("_")[-1]}: {r["size"]} [{r.mm_fwd}/{r.mm_rev}]'
                     + ('' if (r.fwd in mine and r.rev in mine) else f' (with {r.fwd}/{r.rev})')
                     for _, r in s.sort_values('size').iterrows()]
            log(f'    {a:10s} assembly carries {arr[a]:5s}: ' + ('; '.join(items) if items else 'no product'))
    others = pr[pr.apply(lambda r: r.fwd.rsplit('_', 1)[0] != r.rev.rsplit('_', 1)[0], axis=1)] if len(pr) else pr
    log(f'\n  Products between primers of different inversions: {len(others)}')

    with open(os.path.join(RES, 'DsuzINV_pcr_primers.log'), 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
