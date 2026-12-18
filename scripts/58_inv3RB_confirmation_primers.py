#!/usr/bin/env python3
"""DsuzINV script 58: an independent primer set to test which In(3R)B arrangements the WT10 DNA carries.

Question: the first laboratory run gave both short ancestral In(3R)B products (A-B, C2-D) and the derived
set-C product (J2-B) from WT10 DNA, whereas the RU_1.0 assembly of WT10 carries the derived arrangement.
This script designs an independent primer set to test this.
Hypotheses for the WT10 DNA: H1 ancestral only; H2 derived only (RU_1.0); H3 both (several flies or a heterozygote).

Design: three independent tests, none of which shares a primer site with the first run, and whose primer sites lie
outside every first-run amplicon, so that products of the first run cannot serve as template (carry-over).
  1. New junction primers A3, B3, C3, D3 (IsoJpt1.0 = ancestral order). Each lies 100-720 nt farther from the
     breakpoint than every earlier primer of its site (A, A2 / B, B2 / C, C2 / D, D2). Ancestral products A3-B3 and
     C3-D3 (short); derived products A3-C3 and B3-D3 (long; optional).
  2. Derived-only short product J3 + D3. J3 = the strict set-C candidate of script 56 at the D side of the derived
     B-D junction (RU_1.0 3R 5,452,921-5,452,942, reverse; product with 3_835_D 356 bp in 5 derived haplotypes;
     not chosen in script 56 because J2 detects 6). J2 is at the B side, 8 kb away; J3 and J2 share no base.
  3. SNP amplicons inside the inverted segment: short products (380-700 bp) that contain one SNP whose allele
     differs between the arrangements, read by restriction digestion (when one allele creates a site) or Sanger
     sequencing. Two SNPs near each breakpoint, where exchange between arrangements is lowest.

SNPs: diagnostic SNPs of script 35 (results/DsuzINV_inv3RB_diagnostic_snps.tsv.gz; RU_1.0 3R positions;
p_anc, p_der = frequency of the non-RU allele in the training classes) inside the inversion, within 200 kb of a
breakpoint, |p_anc - p_der| >= 0.85; top 30 per breakpoint by |p_anc - p_der|. Each SNP is mapped to IsoJpt1.0 by a
unique exact match of the 30-nt flanks (either strand) within 200 kb of the In(3R)B interval. The ancestral allele is
the IsoJpt1.0 base (IsoJpt1.0 carries the ancestral arrangement), the derived allele the RU_1.0 base.
Independent validation (not used to call the training genotypes): the base in each assembly, located by 12-nt
anchors on both sides at 0/3/6/10 nt (same and opposite strand, exact spacing, so indels next to the SNP give
"not found"). Ancestral-only assemblies (from the set-A junction products, script 56): IsoJpt1.0, Yantai, WT3_pri,
WT3_v01, Italy; derived-only: RU_1.0, UK_pri, UK_alt, Romania, WT3_alt; ICDPP has both and is reported only.
A SNP is "concordant" if >= 4 ancestral and >= 4 derived assemblies are found and every found one carries its
arrangement's allele. Fly reads (IsoJpt1.0 alignments; samtools mpileup -B -q 20 -Q 20) give the derived-allele read
fraction per script-35 genotype class and in the 9 Chengdu flies (all ancestral, script 37). These classes were
called from the same SNPs, so this is a consistency check, not independent evidence.

Primers: primer3-py with the script-29 settings (s29.P3_GLOBAL). Flank primers: single-primer candidates in their
windows, soft-masked bases excluded. SNP amplicons: primer pairs, product 380-700 nt, SNP +-110 nt kept free of
primers (SEQUENCE_TARGET; Sanger reads start ~40 nt after the primer). Every primer: script-56 checks (binding sites
with the 3'-terminal 12 nt exact and <= 3 mismatches in 11 assemblies; site located in each assembly with anchors;
reads of 225 flies and 9 pools; classes strict / relaxed / fail as script 56). Rules here: exactly one exact site in
IsoJpt1.0, RU_1.0, UK_pri, Yantai and WT3_pri; <= 3 binding sites in every assembly; no assembly difference in the
3'-terminal 5 nt; 3'-terminal self-complementarity <= 4 nt (primer 3_707_D2 failed for this reason); homodimer and heterodimer
dG with reaction partners > -7 kcal/mol (primer3 thermodynamic model). SNP pairs: exactly one product in each of the
five main assemblies, within 30 nt of the IsoJpt1.0 size. J3 is checked as in script 56 (reads of flies homozygous
for derived In(3R)B on RU_1.0; specificity: no J3-D3 product in ancestral-only assemblies, and the J3 site absent
there or different at >= 3 of its 3'-terminal 8 nt).

Restriction enzymes: commonly stocked enzymes with simple sites (list ENZ). An enzyme is usable for a SNP if one
allele creates a site and the other does not, the cutting allele has <= 4 sites in the amplicon, the two new
fragments are >= 70 nt, and every fragment that differs between the alleles is >= 25 nt from every other fragment
of a mixed (both-allele) sample. Ranked: common enzyme, exactly one constant site (internal control for complete
digestion), larger smallest fragment. Fragment sizes assume a cut in the middle of the site (+-3 nt). Predicted
digests are also computed on the real amplicon of every assembly.

Run from Dsuz_inversions/ (about 25 min on 2 CPUs; memory about 6 GB):
  unset LD_LIBRARY_PATH; <venv with primer3-py 2.4.0>/bin/python scripts/58_inv3RB_confirmation_primers.py
  (versions used: Python 3.9.6, numpy 1.21.1, pandas 1.3.1,
  primer3-py 2.4.0.) No random steps.
Outputs (results/): DsuzINV_inv3RB_confirm_primers.tsv, _confirm_reactions.tsv (every reaction in every
assembly, with digests), _confirm_snps.tsv (all candidate SNPs), _confirm_candidates.tsv, _confirm.log
"""
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import primer3

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('s56', os.path.join(P, 'scripts', '56_pcr_primer_check_backup.py'))
s56 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s56)
s29 = s56.s29
rc, K, log, code_of = s29.rc, s56.K, s56.log, s56.code_of
RES = s56.RES
OUT = os.path.join(RES, 'DsuzINV_inv3RB_confirm')
INVK = '3-83.5'
CHROM, B1, B2 = s29.INV[INVK][:3]          # IsoJpt1.0 breakpoints (ancestral order)
RU_CHROM, RU_B0, RU_B1 = 'NC_089022.1', 5_460_974, 9_701_264
ANC_ASM = ['IsoJpt1.0', 'Yantai', 'WT3_pri', 'WT3_v01', 'Italy']
DER_ASM = ['RU_1.0', 'UK_pri', 'UK_alt', 'Romania', 'WT3_alt']
MAIN5 = ['IsoJpt1.0', 'RU_1.0', 'UK_pri', 'Yantai', 'WT3_pri']
J3_SEQ, J3_START, J3_END = 'ACGCTAATTTGACGGACATGTC', 5_452_921, 5_452_942
DG_MIN = -7.0
COMP = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}

# restriction enzymes (NEB names; sites 5'->3'); COMMON = usually stocked in fly laboratories
ENZ = {'AluI': 'AGCT', 'HaeIII': 'GGCC', 'MspI': 'CCGG', 'RsaI': 'GTAC', 'TaqI': 'TCGA', 'HhaI': 'GCGC',
       'MseI': 'TTAA', 'DpnII': 'GATC', 'NlaIII': 'CATG', 'HinfI': 'GANTC', 'DdeI': 'CTNAG', 'HpyCH4IV': 'ACGT',
       'HpyCH4V': 'TGCA', 'BstUI': 'CGCG', 'MluCI': 'AATT', 'EcoRI': 'GAATTC', 'HindIII': 'AAGCTT',
       'BamHI': 'GGATCC', 'XbaI': 'TCTAGA', 'PstI': 'CTGCAG', 'SacI': 'GAGCTC', 'KpnI': 'GGTACC', 'EcoRV': 'GATATC',
       'BglII': 'AGATCT', 'NdeI': 'CATATG', 'SspI': 'AATATT', 'DraI': 'TTTAAA', 'HpaI': 'GTTAAC', 'ScaI': 'AGTACT',
       'SpeI': 'ACTAGT', 'XhoI': 'CTCGAG', 'NcoI': 'CCATGG', 'NheI': 'GCTAGC', 'ClaI': 'ATCGAT', 'SalI': 'GTCGAC',
       'ApoI': 'RAATTY', 'Sau96I': 'GGNCC', 'AvaII': 'GGWCC', 'ScrFI': 'CCNGG', 'BstNI': 'CCWGG', 'Fnu4HI': 'GCNGC',
       'Cac8I': 'GCNNGC', 'BsaJI': 'CCNNGG', 'BfaI': 'CTAG', 'CviQI': 'GTAC', 'HpyCH4III': 'ACNGT', 'Tsp45I': 'GTSAC'}
COMMON = {'AluI', 'HaeIII', 'MspI', 'RsaI', 'TaqI', 'HhaI', 'MseI', 'DpnII', 'NlaIII', 'HinfI', 'DdeI', 'EcoRI',
          'HindIII', 'BamHI', 'XbaI', 'PstI', 'EcoRV', 'BglII', 'DraI', 'SspI', 'BfaI'}
IUPAC = {'A': 'A', 'C': 'C', 'G': 'G', 'T': 'T', 'R': '[AG]', 'Y': '[CT]', 'W': '[AT]', 'S': '[CG]', 'N': '[ACGT]'}
IUPAC_C = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'R': 'Y', 'Y': 'R', 'W': 'W', 'S': 'S', 'N': 'N'}
ENZ_RE = {}
for _e, _s in ENZ.items():
    _r = ''.join(IUPAC_C[c] for c in reversed(_s))
    ENZ_RE[_e] = [re.compile('(?=' + ''.join(IUPAC[c] for c in x) + ')') for x in {_s, _r}]


def enzyme_sites(seq, e):
    return sorted({m.start() for pat in ENZ_RE[e] for m in pat.finditer(seq)})


def fragments(n, starts, L):
    cuts = sorted(s + L // 2 for s in starts)
    b = [0] + cuts + [n]
    return sorted((b[i + 1] - b[i] for i in range(len(b) - 1)), reverse=True)


def rflp_options(anc, der, si):
    """Enzymes that distinguish the alleles of a SNP at index si of amplicons anc / der (same length)."""
    out = []
    for e, site in ENZ.items():
        L = len(site)
        sa, sd = enzyme_sites(anc, e), enzyme_sites(der, e)
        ov = lambda s: s <= si < s + L
        oa, od = [s for s in sa if ov(s)], [s for s in sd if ov(s)]
        if bool(oa) == bool(od):
            continue
        cut_allele = 'ancestral' if oa else 'derived'
        cut_sites = sa if oa else sd
        const = [s for s in cut_sites if not ov(s)]
        if len(cut_sites) > 4:
            continue
        fa, fd = fragments(len(anc), sa, L), fragments(len(der), sd, L)
        inf = sorted(set(fa) ^ set(fd))
        new = [f for f in (fa if oa else fd) if f not in (fd if oa else fa)]
        if not new or min(new) < 70:
            continue
        allf = sorted(set(fa) | set(fd))
        sep = min((abs(x - y) for x in inf for y in allf if y != x), default=999)
        if sep < 25:
            continue
        out.append(dict(enzyme=e, site=site, cut_allele=cut_allele, n_const=len(const), frag_anc=fa, frag_der=fd,
                        min_new=min(new), sep=sep, common=e in COMMON))
    out.sort(key=lambda o: (not o['common'], o['n_const'] != 1, o['n_const'] > 1, -o['min_new']))
    return out


def self3(p):
    b = 0
    for n in range(3, len(p)):
        if rc(p[-n:]) in p:
            b = n
        else:
            break
    return b


def dimer_ok(seq, partners=()):
    if self3(seq) > 4 or primer3.calc_homodimer(seq).dg / 1000 <= DG_MIN:
        return False
    return all(primer3.calc_heterodimer(seq, p).dg / 1000 > DG_MIN for p in partners)


def allele_counts(fa, bams, chrom, pos):
    """Per BAM: read counts of A, C, G, T at chrom:pos (samtools mpileup -B -q 20 -Q 20)."""
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as fh:
        fh.write('\n'.join(bams) + '\n')
        lst = fh.name
    q = subprocess.run([s56.SAMT, 'mpileup', '-a', '-B', '-q', '20', '-Q', '20', '-f', fa, '-r',
                        f'{chrom}:{pos}-{pos}', '-b', lst], capture_output=True, text=True)
    os.unlink(lst)
    assert q.returncode == 0, q.stderr[-1000:]
    out = np.zeros((len(bams), 4), np.int64)
    lines = q.stdout.splitlines()
    if not lines:
        return out
    f = lines[0].split('\t')
    ref = f[2].upper()
    for k in range(len(bams)):
        b = f[4 + 3 * k]
        i = 0
        while i < len(b):
            ch = b[i]
            if ch == '^':
                i += 2
                continue
            if ch in '+-':
                j = i + 1
                while j < len(b) and b[j].isdigit():
                    j += 1
                i = j + int(b[i + 1:j])
                continue
            if ch in '.,':
                out[k, 'ACGT'.index(ref)] += 1
            elif ch.upper() in 'ACGT':
                out[k, 'ACGT'.index(ch.upper())] += 1
            i += 1
    return out


SNP_OFFS = (0, 3, 6, 10)


def snp_anchors(ref, x0):
    out = []
    for d in SNP_OFFS:
        la, ra = ref[x0 - d - K:x0 - d], ref[x0 + 1 + d:x0 + 1 + d + K]
        if len(la) == K and len(ra) == K and set(la + ra) <= set('ACGT'):
            out.append((d, la, ra))
    return out


def snp_base(G, hits, ref, x0):
    """Base(s) at the SNP in assembly G, in reference orientation; '' if not found."""
    for d, la, ra in snp_anchors(ref, x0):
        found = set()
        R = set(hits.get(code_of(ra), []))
        for nm, p in hits.get(code_of(la), []):
            if (nm, p + K + 2 * d + 1) in R:
                found.add(G[nm][p + K + d])
        Lr = set(hits.get(code_of(rc(la)), []))
        for nm, p in hits.get(code_of(rc(ra)), []):
            if (nm, p + K + 2 * d + 1) in Lr:
                found.add(COMP.get(G[nm][p + K + d], 'N'))
        if found:
            return ''.join(sorted(found))
    return ''


def main():
    t0 = time.time()
    log(f'DsuzINV script 58. primer3-py {primer3.__version__}; numpy {np.__version__}; pandas '
        f'{pd.__version__}; python {sys.version.split()[0]}; samtools {s56.SAMT}')
    iso = s29.read_fasta(s56.ASM['IsoJpt1.0'])
    ru = s29.read_fasta(s56.ASM['RU_1.0'])
    REF = {'IsoJpt1.0': iso, 'RU_1.0': ru}
    s56.REFSTR = REF
    masked = ''
    with open(s56.ASM['IsoJpt1.0']) as fh:
        name, buf = None, []
        for line in fh:
            if line.startswith('>'):
                if name == CHROM:
                    break
                name = line[1:].split()[0]
            elif name == CHROM:
                buf.append(line.strip())
        masked = ''.join(buf)
    assert len(masked) == len(iso[CHROM])

    def soft_excl(a, b):
        """soft-masked or N intervals of IsoJpt1.0 CHROM [a, b) (0-based), as (offset, length) from a."""
        s, out, i = masked[a:b], [], 0
        while i < len(s):
            if s[i].islower() or s[i] in 'Nn':
                j = i
                while j < len(s) and (s[j].islower() or s[j] in 'Nn'):
                    j += 1
                out.append((i, j - i))
                i = j
            else:
                i += 1
        return out

    old = pd.read_csv(os.path.join(RES, 'DsuzINV_pcr_final_primers.tsv'), sep='\t')
    old = old[old.inv == INVK]
    fam = {s: old[(old.site == s) & (old.ref == 'IsoJpt1.0')] for s in 'ABCD'}
    log(f'Earlier In(3R)B primers (IsoJpt1.0): ' + ', '.join(f'{r["name"]} {r.start}-{r.end}' for _, r in old.iterrows()
                                                            if r.ref == 'IsoJpt1.0'))
    lim = {'A': int(fam['A'].start.min()), 'B': int(fam['B'].end.max()), 'C': int(fam['C'].start.min()),
           'D': int(fam['D'].end.max())}

    cand = []

    def add(rec):
        rec['id'] = len(cand)
        sref = REF[rec['ref']][rec['chrom']][rec['start'] - 1:rec['end']]
        assert (sref == rec['seq']) if rec['orient'] == 'forward' else (rc(sref) == rec['seq']), rec
        cand.append(rec)
        return rec

    # ---------------- 1. new flank primers A3-D3 (IsoJpt1.0)
    for site in 'ABCD':
        left = site in 'AC'
        for lo_, hi_ in ((100, 720), (100, 1200)):
            if left:
                a, b = lim[site] - hi_, lim[site] - lo_          # primer inside [a, b) (1-based start a)
            else:
                a, b = lim[site] + lo_, lim[site] + hi_
            s0 = a - 2000
            tmpl = iso[CHROM][s0 - 1:b + 2000]
            got = s56.p3_single(tmpl, (a - s0, b - s0), left, soft_excl(s0 - 1, b + 2000), 60)
            for x in got:
                st = s0 + x['off']
                add(dict(set='N', slot=f'3_835_{site}3', inv=INVK, site=site, orient='forward' if left else 'reverse',
                         ref='IsoJpt1.0', chrom=CHROM, start=st, end=st + x['len'] - 1, seq=x['seq'], len=x['len'],
                         tm=x['tm'], gc=x['gc'], p3_penalty=x['p3_penalty'],
                         dist_old=(lim[site] - (st + x['len'] - 1)) if left else (st - lim[site]), window=hi_))
            if got:
                break
    # ---------------- 2. J3 (RU_1.0)
    J3 = add(dict(set='J', slot='3_835_J3', inv=INVK, site='J3', orient='reverse', ref='RU_1.0', chrom=RU_CHROM,
                  start=J3_START, end=J3_END, seq=J3_SEQ, len=len(J3_SEQ), tm=s56.tm(J3_SEQ), gc=s56.gc(J3_SEQ),
                  p3_penalty=np.nan, dist_old=np.nan, window=np.nan))

    # ---------------- 3. SNPs and amplicon primer pairs
    d = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_diagnostic_snps.tsv.gz'), sep='\t')
    d['diff'] = (d.p_anc - d.p_der).abs()
    d['bp_side'] = np.where((d.ru_pos - RU_B0).abs() < (d.ru_pos - RU_B1).abs(), 'RU 5.46 Mb', 'RU 9.70 Mb')
    d['dist_bp'] = np.minimum((d.ru_pos - RU_B0).abs(), (d.ru_pos - RU_B1).abs())
    d = d[(d.ru_pos > RU_B0) & (d.ru_pos < RU_B1) & (d.dist_bp <= 200_000) & (d['diff'] >= 0.85)]
    d = d.sort_values('diff', ascending=False).groupby('bp_side').head(30).sort_values('ru_pos')
    log(f'\nCandidate SNPs: {len(d)} ({d.bp_side.value_counts().to_dict()})')
    r3, i3 = ru[RU_CHROM], iso[CHROM]
    off = B1 - 200_000
    reg = i3[off:B2 + 200_000]
    snps = []
    for _, r in d.iterrows():
        x = int(r.ru_pos) - 1
        L, R, rb = r3[x - 30:x], r3[x + 1:x + 31], r3[x]
        hits = []
        for strand, a_, b_ in (('+', L, R), ('-', rc(R), rc(L))):
            p = reg.find(a_)
            while p >= 0:
                if reg[p + 31:p + 61] == b_:
                    hits.append((strand, off + p + 30))      # 0-based SNP index in IsoJpt1.0 CHROM
                p = reg.find(a_, p + 1)
        rec = dict(ru_pos=int(r.ru_pos), p_anc=r.p_anc, p_der=r.p_der, diff=round(r['diff'], 3), bp_side=r.bp_side,
                   dist_bp=int(r.dist_bp), ru_base=rb, n_iso_hits=len(hits))
        if len(hits) == 1:
            strand, xi = hits[0]
            rec.update(iso_pos=xi + 1, iso_strand=strand, der_allele=rb if strand == '+' else COMP[rb],
                       anc_allele=i3[xi])
        snps.append(rec)
    S = pd.DataFrame(snps)
    S['mapped'] = (S.n_iso_hits == 1) & (S.anc_allele != S.der_allele)
    log(f'SNPs mapped uniquely to IsoJpt1.0 with an IsoJpt1.0 base different from RU_1.0: {int(S.mapped.sum())} '
        f'of {len(S)}')

    pairs = []
    S['snp_softmasked'] = False
    for k, r in S[S.mapped].iterrows():
        xi = int(r.iso_pos) - 1
        if masked[xi].islower():
            S.loc[k, 'snp_softmasked'] = True          # SNP in repeat-masked sequence: not used
            continue
        a = xi - 800
        tmpl = i3[a:xi + 801]
        T0, T1 = 800 - 110, 800 + 111                   # target (no primer): SNP +- 110 nt
        excl = []
        for e0, ln in soft_excl(a, xi + 801):            # exclusions clipped to outside the target
            e1 = e0 + ln
            for x0, x1 in ((e0, min(e1, T0)), (max(e0, T1), e1)):
                if x1 > x0:
                    excl.append([x0, x1 - x0])
        g = dict(s29.P3_GLOBAL)
        g.update(PRIMER_PRODUCT_SIZE_RANGE=[[380, 700]], PRIMER_NUM_RETURN=12)
        try:
            res = primer3.bindings.design_primers(dict(
                SEQUENCE_ID='s', SEQUENCE_TEMPLATE=tmpl, SEQUENCE_TARGET=[T0, T1 - T0],
                SEQUENCE_EXCLUDED_REGION=excl, PRIMER_TASK='generic', PRIMER_PICK_LEFT_PRIMER=1,
                PRIMER_PICK_RIGHT_PRIMER=1, PRIMER_PICK_INTERNAL_OLIGO=0), g)
        except OSError as err:
            log(f'  primer3 failed for SNP RU {r.ru_pos}: {err}')
            continue
        for j in range(res.get('PRIMER_PAIR_NUM_RETURNED', 0)):
            lp, ll = res[f'PRIMER_LEFT_{j}']
            rp_, rl = res[f'PRIMER_RIGHT_{j}']
            lseq, rseq = res[f'PRIMER_LEFT_{j}_SEQUENCE'], res[f'PRIMER_RIGHT_{j}_SEQUENCE']
            L1 = add(dict(set='S', slot=f'snp{k}', inv=INVK, site='F', orient='forward', ref='IsoJpt1.0', chrom=CHROM,
                          start=a + lp + 1, end=a + lp + ll, seq=lseq, len=ll, tm=s56.tm(lseq), gc=s56.gc(lseq),
                          p3_penalty=round(res[f'PRIMER_LEFT_{j}_PENALTY'], 2), dist_old=np.nan, window=np.nan))
            R1 = add(dict(set='S', slot=f'snp{k}', inv=INVK, site='R', orient='reverse', ref='IsoJpt1.0', chrom=CHROM,
                          start=a + rp_ - rl + 2, end=a + rp_ + 1, seq=rseq, len=rl, tm=s56.tm(rseq), gc=s56.gc(rseq),
                          p3_penalty=round(res[f'PRIMER_RIGHT_{j}_PENALTY'], 2), dist_old=np.nan, window=np.nan))
            pairs.append(dict(snp=k, pair=j, F=L1['id'], R=R1['id'], iso_size=R1['end'] - L1['start'] + 1,
                              snp_from_F=xi + 1 - L1['end'], snp_from_R=R1['start'] - (xi + 1),
                              pair_penalty=round(res[f'PRIMER_PAIR_{j}_PENALTY'], 2)))
    log(f'Primer records: {pd.Series([c["set"] for c in cand]).value_counts().to_dict()}; SNP pairs {len(pairs)} '
        f'({time.time() - t0:.0f} s)')

    # ---------------- seed scan over 11 assemblies
    seeds = set()
    for c in cand:
        seeds.add(code_of(c['seq'][-K:]))
        seeds.add(code_of(rc(c['seq'])[:K]))
        for dl, dr, la, ra in s56.anchor_sets(REF[c['ref']][c['chrom']], c['start'] - 1, c['end']):
            for x in (la, ra, rc(la), rc(ra)):
                seeds.add(code_of(x))
    for _, r in S[S.mapped].iterrows():
        for _, la, ra in snp_anchors(i3, int(r.iso_pos) - 1):
            for x in (la, ra, rc(la), rc(ra)):
                seeds.add(code_of(x))
    log(f'Seeds: {len(seeds)}')
    useqs = sorted({c['seq'] for c in cand})
    lens = {c['seq']: c['len'] for c in cand}
    SITES, SC, SCDIV, SEEDH = {}, defaultdict(dict), defaultdict(dict), {}
    SNPB = defaultdict(dict)
    AMP = {}                     # (assembly, pair index) -> list of (size, amplicon sequence in F->R orientation)
    for an, path in s56.ASM.items():
        t1 = time.time()
        G = iso if an == 'IsoJpt1.0' else (ru if an == 'RU_1.0' else s29.read_fasta(path))
        hits = s56.scan_genome(G, seeds)
        SITES[an] = {s: s56.sites_for(s, G, hits) for s in useqs}
        SEEDH[an] = s56.seed_hits3(J3_SEQ, hits)
        for c in cand:
            loc = s56.locate_site(G, hits, REF[c['ref']][c['chrom']], c['start'] - 1, c['end'], c['orient'])
            good = [x for x in loc if len(x[3]) <= s56.MAXDIFF]
            SC[c['id']][an] = good if good else None
            SCDIV[c['id']][an] = len(loc) - len(good)
        for k, r in S[S.mapped].iterrows():
            SNPB[k][an] = snp_base(G, hits, i3, int(r.iso_pos) - 1)
        for pi, pr in enumerate(pairs):
            f, rv = cand[pr['F']], cand[pr['R']]
            if SITES[an][f['seq']] is None or SITES[an][rv['seq']] is None:
                AMP[an, pi] = None
                continue
            prods = s56.find_products({'F': SITES[an][f['seq']], 'R': SITES[an][rv['seq']]},
                                      {'F': f['len'], 'R': rv['len']}, maxprod=3000)
            out = []
            for p in prods:
                seg = G[p['seq']][p['start'] - 1:p['end']]
                if {p['fwd'], p['rev']} == {'F', 'R'}:
                    # the intended product; stored from F to R (IsoJpt1.0 orientation) whatever the assembly strand
                    out.append((p['size'], seg if p['fwd'] == 'F' else rc(seg), 'FR'))
                else:
                    out.append((p['size'], seg, p['fwd'] + p['rev']))
            AMP[an, pi] = out
        log(f'  {an}: {len(G)} sequences scanned in {time.time() - t1:.0f} s')
        if an not in REF:
            del G
        del hits

    def sc_summary(c):
        parts, nf, nd, n3 = [], 0, 0, 0
        for an in s56.ASM:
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
              for an in s56.ASM}
        ns = {an: (len(SITES[an][c['seq']]) if SITES[an][c['seq']] is not None else 9999) for an in s56.ASM}
        c.update({f'n_{an}': ex[an] for an in s56.ASM})
        c['max_sites'] = max(ns.values())
        c['self3'] = self3(c['seq'])
        c['homodimer_dg'] = round(primer3.calc_homodimer(c['seq']).dg / 1000, 2)
        c['ok_asm'] = (all(c[f'n_{a}'] == 1 for a in MAIN5) and c['max_sites'] <= 3 and c['asm_diff_3p5'] == 0
                       and c['self3'] <= 4 and c['homodimer_dg'] > DG_MIN)

    # ---------------- SNP validation in assemblies and reads
    flies = s56.LEW + s56.CHD
    runs = [os.path.basename(b).replace('.bam', '') for b in flies]
    gt = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t').set_index('run')
    cls = np.array([('Chengdu' if r.startswith('SRR265447') else gt.inv3RB_call.get(r, 'none')) for r in runs])
    for k, r in S[S.mapped].iterrows():
        a_ok = [an for an in ANC_ASM if SNPB[k].get(an)]
        d_ok = [an for an in DER_ASM if SNPB[k].get(an)]
        conc = (len(a_ok) >= 4 and len(d_ok) >= 4 and all(SNPB[k][an] == r.anc_allele for an in a_ok)
                and all(SNPB[k][an] == r.der_allele for an in d_ok))
        S.loc[k, 'asm_alleles'] = ' '.join(f'{an}:{SNPB[k].get(an) or "-"}' for an in s56.ASM)
        S.loc[k, 'n_anc_found'], S.loc[k, 'n_der_found'] = len(a_ok), len(d_ok)
        S.loc[k, 'concordant'] = conc
    S['concordant'] = S['concordant'].fillna(False).astype(bool)
    log(f'SNPs concordant in assemblies: {int(S.concordant.sum())} of {int(S.mapped.sum())} mapped')
    fa = s56.ASM['IsoJpt1.0']
    for k, r in S[S.concordant].iterrows():
        cnt = allele_counts(fa, flies, CHROM, int(r.iso_pos))
        ia, idd = 'ACGT'.index(r.anc_allele), 'ACGT'.index(r.der_allele)
        other = cnt.sum(1) - cnt[:, ia] - cnt[:, idd]
        for lab, key in (('ref/ref', 'anc_hom'), ('ref/alt', 'het'), ('alt/alt', 'der_hom'), ('Chengdu', 'chengdu')):
            m = cls == lab
            tot = cnt[m][:, [ia, idd]].sum()
            S.loc[k, f'derfrac_{key}'] = round(cnt[m][:, idd].sum() / tot, 3) if tot else np.nan
            S.loc[k, f'n_{key}'] = int(m.sum())
        S.loc[k, 'third_allele_frac'] = round(other.sum() / max(cnt.sum(), 1), 4)

    # ---------------- choose flank primers (A3, B3, C3, D3)
    final = {}
    log('\n== New flank primers: candidates, pass assembly rules, read-checked, strict, relaxed, chosen')
    for site in 'ABCD':
        slot = f'3_835_{site}3'
        cs_ = [c for c in cand if c['slot'] == slot]
        cs_.sort(key=lambda c: (not c['ok_asm'], c['asm_diff'], c['p3_penalty']))
        chk, win = 0, None
        for c in cs_:
            if not c['ok_asm'] or chk >= 10:
                continue
            c.update(s56.read_check(c))
            c['check_class'] = s56.classify(c, SC[c['id']])
            chk += 1
            if c['check_class'] == 'strict' and dimer_ok(c['seq'], [f['seq'] for f in final.values()]):
                win = c
                break
        if win is None:
            ok = [c for c in cs_ if c.get('check_class') == 'relaxed'
                  and dimer_ok(c['seq'], [f['seq'] for f in final.values()])]
            win = ok[0] if ok else None
        log(f'  {slot}: {len(cs_)}, {sum(c["ok_asm"] for c in cs_)}, {chk}, '
            f'{sum(c.get("check_class") == "strict" for c in cs_)}, '
            f'{sum(c.get("check_class") == "relaxed" for c in cs_)}, '
            + (f'{win["seq"]} ({win["check_class"]}, {win["dist_old"]} nt beyond the earlier primers)' if win
               else 'NONE'))
        if win:
            win['name'] = slot
            final[slot] = win

    # ---------------- J3 checks
    J3.update(s56.read_check(J3, runs=s56.DERHOM[INVK]))
    J3['check_class'] = s56.classify_J(J3)
    J3['name'] = '3_835_J3'
    log(f'\n== J3 {J3_SEQ}: read check in {J3["fly_assessable"]} assessable derived-homozygous flies (RU_1.0): '
        f'class {J3["check_class"]}; flies with a variant {J3["fly_var_any"]} (3\'-terminal 5 nt '
        f'{J3["fly_var_3p5"]}); self 3\' complementarity {J3["self3"]} nt; homodimer {J3["homodimer_dg"]} kcal/mol')
    j3_spec = True
    for an in ANC_ASM:
        x = SC[J3['id']][an]
        if x is not None and any(sum(1 for dd, kk in s[3] if dd <= 8) < 3 for s in x):
            j3_spec = False
            log(f'  J3 site present with < 3 differences in the 3\'-terminal 8 nt in ancestral assembly {an}')
    log(f'  J3 site in assemblies: {J3["asm_detail"]}')
    final['3_835_J3'] = J3

    # ---------------- reactions of the new junction set in every assembly
    RX = [('A3+B3', '3_835_A3', '3_835_B3', 'ancestral'), ('C3+D3', '3_835_C3', '3_835_D3', 'ancestral'),
          ('J3+D3', '3_835_J3', '3_835_D3', 'derived (short)'), ('A3+C3', '3_835_A3', '3_835_C3', 'derived (long)'),
          ('B3+D3', '3_835_B3', '3_835_D3', 'derived (long)')]
    rows = []
    for an in s56.ASM:
        for rx, p1, p2, prod in RX:
            if p1 not in final or p2 not in final:
                continue
            a_, b_ = final[p1], final[p2]
            pr = s56.find_products({p1: SITES[an][a_['seq']] or [], p2: SITES[an][b_['seq']] or []},
                                   {p1: a_['len'], p2: b_['len']})
            want = [p for p in pr if {p['fwd'], p['rev']} == {p1, p2}]
            other = [p for p in pr if {p['fwd'], p['rev']} != {p1, p2}]
            rows.append(dict(kind='junction', reaction=rx, product_of=prod, assembly=an,
                             size='/'.join(str(p['size']) for p in want) or '-',
                             other_products='/'.join(f"{p['fwd']}+{p['rev']}:{p['size']}" for p in other)))
    RXT = pd.DataFrame(rows)
    if len(RXT):
        log('\n== New junction reactions, predicted product (bp) per assembly')
        piv = RXT.pivot(index='assembly', columns='reaction', values='size').reindex(list(s56.ASM))
        log(piv[[r[0] for r in RX if r[0] in piv.columns]].to_string())
        if 'J3+D3' in piv.columns:
            for an in ANC_ASM:
                assert piv.loc[an, 'J3+D3'] == '-', f'J3+D3 product in ancestral assembly {an}'

    # ---------------- choose SNP amplicons
    PR = pd.DataFrame(pairs)
    PR['concordant'] = PR.snp.map(S.concordant)
    log('\n== SNP amplicons')
    chosen = []
    for side in ('RU 5.46 Mb', 'RU 9.70 Mb'):
        ks = S[S.concordant & (S.bp_side == side)].sort_values(['diff', 'dist_bp'], ascending=[False, True]).index
        n_side = 0
        for k in ks:
            if n_side >= 2:
                break
            if any(abs(S.loc[k, 'ru_pos'] - S.loc[c_['snp'], 'ru_pos']) < 10_000 for c_ in chosen):
                continue
            best = None
            for pi in PR[PR.snp == k].sort_values('pair_penalty').index:
                f, rv = cand[PR.loc[pi, 'F']], cand[PR.loc[pi, 'R']]
                if not (f['ok_asm'] and rv['ok_asm']):
                    continue
                if primer3.calc_heterodimer(f['seq'], rv['seq']).dg / 1000 <= DG_MIN:
                    continue
                okp = True
                for an in MAIN5:
                    amp = AMP.get((an, pi))
                    fr = [x for x in (amp or []) if x[2] == 'FR']
                    if amp is None or len(amp) != 1 or len(fr) != 1 or abs(fr[0][0] - PR.loc[pi, 'iso_size']) > 30:
                        okp = False
                if not okp:
                    continue
                for c in (f, rv):
                    if 'check_class' not in c:
                        c.update(s56.read_check(c))
                        c['check_class'] = s56.classify(c, SC[c['id']])
                if 'fail' in (f['check_class'], rv['check_class']):
                    continue
                amp_i = iso[CHROM][f['start'] - 1:rv['end']]
                si = int(S.loc[k, 'iso_pos']) - f['start']
                assert amp_i[si] == S.loc[k, 'anc_allele']
                amp_d = amp_i[:si] + S.loc[k, 'der_allele'] + amp_i[si + 1:]
                opts = rflp_options(amp_i, amp_d, si)
                score = ((f['check_class'], rv['check_class']).count('strict'), bool(opts),
                         bool(opts) and opts[0]['common'])
                if best is None or score > best[0]:
                    best = (score, pi, opts)
                if score == (2, True, True):
                    break
            if best is None:
                continue
            _, pi, opts = best
            chosen.append(dict(snp=k, pair=pi, opts=opts))
            n_side += 1
        log(f'  {side}: {n_side} SNP amplicons chosen')

    # ---------------- outputs
    snp_rows, prim_rows = [], []
    for i, ch in enumerate(chosen, 1):
        k, pi, opts = ch['snp'], ch['pair'], ch['opts']
        f, rv = cand[PR.loc[pi, 'F']], cand[PR.loc[pi, 'R']]
        nm = f'3_835_S{i}'
        f['name'], rv['name'] = nm + 'F', nm + 'R'
        final[nm + 'F'], final[nm + 'R'] = f, rv
        r = S.loc[k]
        e = opts[0] if opts else None
        sz = int(PR.loc[pi, 'iso_size'])
        log(f'  {nm}: SNP RU_1.0 3R:{r.ru_pos} = IsoJpt1.0 {CHROM}:{int(r.iso_pos)} ({r.bp_side}, '
            f'{r.dist_bp / 1e3:.0f} kb inside); ancestral {r.anc_allele} / derived {r.der_allele} (IsoJpt1.0 strand); '
            f'training |p_anc - p_der| {r["diff"]}; assemblies {r.asm_alleles}')
        log(f'      derived-allele read fraction: ref/ref (ancestral) {r.derfrac_anc_hom} (n {int(r.n_anc_hom)}), '
            f'ref/alt {r.derfrac_het} (n {int(r.n_het)}), alt/alt (derived) {r.derfrac_der_hom} (n {int(r.n_der_hom)}), '
            f'Chengdu {r.derfrac_chengdu} (n {int(r.n_chengdu)}); third allele {r.third_allele_frac}')
        log(f'      primers {f["seq"]} ({f["check_class"]}) / {rv["seq"]} ({rv["check_class"]}); product {sz} bp; '
            f'SNP {PR.loc[pi, "snp_from_F"]} nt after F, {PR.loc[pi, "snp_from_R"]} nt before R')
        if e:
            log(f'      {e["enzyme"]} ({e["site"]}) cuts the {e["cut_allele"]} allele; ancestral {e["frag_anc"]}, '
                f'derived {e["frag_der"]}; constant sites {e["n_const"]}; other options: '
                + ', '.join(o['enzyme'] for o in opts[1:6]))
        else:
            log('      no restriction enzyme in the list distinguishes the alleles: read by Sanger sequencing')
        for an in s56.ASM:
            amp = AMP.get((an, pi)) or []
            fr = [x for x in amp if x[2] == 'FR']
            if not fr:
                rows.append(dict(kind='snp', reaction=nm, product_of='SNP amplicon', assembly=an, size='-',
                                 other_products=''))
                continue
            seq = fr[0][1]
            # allele in this assembly's amplicon: compare with IsoJpt1.0 around the SNP (anchors 10 nt)
            si = int(r.iso_pos) - f['start']
            ctx_l = iso[CHROM][int(r.iso_pos) - 11:int(r.iso_pos) - 1]
            ctx_r = iso[CHROM][int(r.iso_pos):int(r.iso_pos) + 10]
            m = re.search(re.escape(ctx_l) + '([ACGT])' + re.escape(ctx_r), seq)
            allele = m.group(1) if m else '?'
            dig = ''
            if e:
                dig = '+'.join(str(x) for x in fragments(len(seq), enzyme_sites(seq, e['enzyme']), len(e['site'])))
            rows.append(dict(kind='snp', reaction=nm, product_of='SNP amplicon', assembly=an, size=str(len(seq)),
                             other_products='', allele=allele,
                             arrangement=('ancestral' if allele == r.anc_allele else 'derived' if allele == r.der_allele
                                          else '?'),
                             enzyme=e['enzyme'] if e else '', digest=dig))
        snp_rows.append(dict(name=nm, ru_pos=r.ru_pos, iso_pos=int(r.iso_pos), side=r.bp_side, dist_bp=r.dist_bp,
                             anc_allele=r.anc_allele, der_allele=r.der_allele, train_diff=r['diff'], size=sz,
                             enzyme=e['enzyme'] if e else 'Sanger', site=e['site'] if e else '',
                             cut_allele=e['cut_allele'] if e else '', frag_anc=e['frag_anc'] if e else '',
                             frag_der=e['frag_der'] if e else '', alt_enzymes=', '.join(o['enzyme'] for o in opts[1:6])))
    RXT = pd.DataFrame(rows)
    RXT.to_csv(OUT + '_reactions.tsv', sep='\t', index=False)
    S.to_csv(OUT + '_snps.tsv', sep='\t', index=False)
    pd.DataFrame(snp_rows).to_csv(OUT + '_snp_assays.tsv', sep='\t', index=False)
    keep = ['name', 'set', 'slot', 'orient', 'seq', 'len', 'tm', 'gc', 'ref', 'chrom', 'start', 'end', 'dist_old',
            'self3', 'homodimer_dg', 'check_class', 'asm_found', 'asm_diff', 'asm_diff_3p5', 'asm_detail',
            'fly_assessable', 'fly_var_any', 'fly_var_3p5', 'fly_freq_max', 'pool_max', 'read_detail', 'max_sites']
    F = pd.DataFrame([{k_: c.get(k_, '') for k_ in keep} for c in final.values()])
    F.to_csv(OUT + '_primers.tsv', sep='\t', index=False)
    pd.DataFrame([{k_: c.get(k_, '') for k_ in keep + ['ok_asm', 'p3_penalty']} for c in cand]).to_csv(
        OUT + '_candidates.tsv', sep='\t', index=False)
    log('\n== Final primers')
    log(F[['name', 'seq', 'len', 'tm', 'check_class', 'self3', 'homodimer_dg', 'asm_detail']].to_string(index=False))
    # cross-reaction screen of all final primers (heterodimers)
    names = list(final)
    worst = sorted(((round(primer3.calc_heterodimer(final[a]['seq'], final[b]['seq']).dg / 1000, 2), a, b)
                    for i, a in enumerate(names) for b in names[i + 1:]))[:5]
    log('Most stable heterodimers among the final primers (kcal/mol): ' + '; '.join(f'{a}+{b} {g}' for g, a, b in worst))
    log(f'finished in {time.time() - t0:.0f} s')
    open(OUT + '.log', 'w').write('\n'.join(s56.LOG) + '\n')


if __name__ == '__main__':
    main()
