#!/usr/bin/env python3
"""DsuzINV script 64: short-product primers for In(3R)B, with the design of script 60 (In(3R)A).

Design: every arrangement gives its own short
product at both junctions (half-junction PCR with a primer in the junction repeat), plus SNP amplicons inside the
inversion read by Sanger sequencing.

Junction structure (script 63; RU_1.0 = WT10, derived In(3R)B; NC_089022.1):
  A-C derived junction (RU 9.70 Mb): 3_835_C2 site 9,700,520 | C flank (763 nt) | insert 9,701,283-9,707,516
     (6,234 bp; transposable-element copies) | A flank (471 nt) | 3_835_A site ...9,707,987.
  B-D derived junction (RU 5.45 Mb): 3_835_D site 5,452,587 | D flank (335 nt) | insert 5,452,922-5,460,899 (7,978 bp)
     | B flank | 3_835_B site ...5,461,668. 3_835_J2 (set C, 5,460,908) spans the insert/B-flank boundary.
  The first 2,592 nt of the A-C insert (C side) are identical to the last part of the B-D insert (B side), inverted;
  the first ~1.37 kb of both inserts (C side and D side) are 96% identical in the same orientation. Insert boundaries
  are BLAST estimates (+- a few nt).
Primers designed here (the flank primers A, B, C2, D and J2 worked in the first laboratory run and are kept):
  T  reverse primers 30-450 nt into the A-C insert from the C flank, pointing to C. By the sequence identities above,
     T may also bind next to the D flank (pointing to D) and next to the B flank (pointing to B).
  V  reverse primers 30-450 nt into the B-D insert from the D flank, pointing to D (used if T does not cover D).
  U  forward primers in the last 30-450 nt of the A-C insert, pointing to the A flank (a low-copy part of the insert).
  Checks as script 60, product-based: intended products (<= 2.5 kb) in every assembly with that derived junction
  assembled; no product of the repeat primer with any In(3R)B primer in the ancestral-only assemblies (IsoJpt1.0,
  Yantai, WT3_pri, Italy; script 58); products of the repeat primer alone <= 3 kb; 3'-end self-complementarity
  <= 4 nt; homodimer dG > -7 kcal/mol. U also gets the read check of set-C primers (reads of derived-homozygous flies
  on RU_1.0, script 56 classify_J).
  S  SNP amplicons: diagnostic SNPs (|dp| >= 0.9) from genotypes/snp/inv_3R83.dos.gz inside the inversion, within
     200 kb of each junction (run 2: 60 kb at B-D; few near-fixed SNPs lie within 60 kb of A-C in
     the script-35 SNP table). Training: unrelated wild flies (in_main) with In(3R)B calls of script 35
     (ref/ref = ancestral, alt/alt = DERIVED; IsoJpt1.0 carries the ancestral arrangement). Alleles: derived = RU_1.0
     base, ancestral = majority base in reads of ancestral homozygotes (LabRef BAMs on RU_1.0). Further checks: base
     in each assembly; derived-allele read fraction per class, in the 9 Chengdu flies (all ancestral In(3R)B), and in
     flies homozygous for derived In(3R)A but heterozygous for In(3R)B (expected about 0.5 if the SNP follows In(3R)B;
     about 1.0 if it follows the linked In(3R)A). The In(3R)B calls were made from SNPs of this region, so agreement
     with them is a consistency check, not independent evidence. Amplicon numbering starts at S3 (script 58 used S1, S2).
Reactions in every assembly: in-silico PCR rule of script 29 (3'-terminal 12 nt exact, <= 3 mismatches, <= 20 kb).

Run from Dsuz_inversions/ (about 10 min, 1 CPU, about 6 GB):
  unset LD_LIBRARY_PATH; <venv with primer3-py 2.4.0>/bin/python scripts/64_inv3RB_short_assay_primers.py
  (versions used: Python 3.9.6, numpy 1.21.1, pandas 1.3.1, primer3-py 2.4.0.)
Revisions: run 1 chose T by coverage, then site count; every family
(T, V, U) contained primers that give the intended product at all four sides, because both inserts carry the same
element end, in inverted orientation, at both of their ends. Run 2 chooses one primer for all four sides: full
coverage in every derived assembly and exact sites at all four RU_1.0 sides, then fewest products of the primer
alone (<= 3 kb), then the shortest longest RU_1.0 product, then 3'-end self-complementarity. V and U are no longer
chosen separately. The chosen primer keeps the name 3_835_T whatever family it came from.
Run 2: the only B-D amplicon (3_835_S3, 46.4 kb inside) differs from
Yantai by 17 indels, so a heterozygote gives a mixed Sanger trace at its SNPs. Run 3 searches 200 kb
inside the B-D junction as well and ranks first amplicons of identical length in RU_1.0, IsoJpt1.0 and Yantai.
No random steps. Outputs (results/): DsuzINV_inv3RB_short_{primers,reactions,snps,amplicons,
repeat_candidates}.tsv, DsuzINV_inv3RB_short.log
"""
import gzip
import importlib.util
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import primer3

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('s60', os.path.join(P, 'scripts', '60_inv3RA_short_assay_primers.py'))
s60 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s60)
s58, s56, s29 = s60.s58, s60.s56, s60.s29
rc, K, log, code_of = s29.rc, s56.K, s56.log, s56.code_of
counts_at = s60.counts_at
RES = s56.RES
OUT = os.path.join(RES, 'DsuzINV_inv3RB_short')
CH, ISO_CH = 'NC_089022.1', 'NC_092082.1'
AC = dict(C2=9_700_520, ins=(9_701_283, 9_707_516), A_end=9_707_987)
BD = dict(D=5_452_587, ins=(5_452_922, 5_460_899), B_end=5_461_668, J2=5_460_908)
INNER = (5_461_668, 9_700_520)               # between the inner primer sites B and C2
WIN = {'B-D': 200_000, 'A-C': 200_000}      # run 2: B-D 60 kb
DER_JX = {'A-C': ['RU_1.0', 'UK_pri', 'Romania', 'WT3_alt', 'ICDPP'],
          'B-D': ['RU_1.0', 'UK_pri', 'UK_alt', 'Romania', 'WT3_alt', 'ICDPP']}
ANC_ONLY = ['IsoJpt1.0', 'Yantai', 'WT3_pri', 'Italy']
SNP_DER_ASM = ['RU_1.0', 'UK_pri', 'UK_alt', 'Romania', 'WT3_alt']
SNP_ANC_ASM = ['IsoJpt1.0', 'Yantai', 'WT3_pri', 'Italy']
MAIN5 = s56.MAIN5
DG_MIN = -7.0
# flank primer(s) for each side of the derived junctions; the repeat primer is called X
SIDES = {'C': ('A-C', [('3_835_C2', 'X')]), 'A': ('A-C', [('X', '3_835_A'), ('X', '3_835_A2')]),
         'D': ('B-D', [('3_835_D', 'X'), ('3_835_D2', 'X')]), 'B': ('B-D', [('X', '3_835_B'), ('X', '3_835_B2')])}
FLANK = ['3_835_A', '3_835_A2', '3_835_B', '3_835_B2', '3_835_C2', '3_835_D', '3_835_D2', '3_835_J2']


def diag_snps():
    """Per-SNP |dp| for In(3R)B near both junctions (script 35 calls; alt = derived)."""
    samples = [s.strip() for s in open(os.path.join(P, 'genotypes/snp/samples.txt'))]
    G3 = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t').set_index('run')
    main = set(G3.index[G3.in_main.astype(bool)])
    der = np.array([s in main and G3.inv3RB_call.get(s) == 'alt/alt' for s in samples])
    anc = np.array([s in main and G3.inv3RB_call.get(s) == 'ref/ref' for s in samples])
    pos, G = [], []
    with gzip.open(os.path.join(P, 'genotypes/snp/inv_3R83.dos.gz'), 'rt') as fh:
        for line in fh:
            p, g = line.split()
            p = int(p)
            if not (INNER[0] < p <= INNER[0] + WIN['B-D'] or INNER[1] - WIN['A-C'] <= p < INNER[1]):
                continue
            assert len(g) == len(samples)
            pos.append(p)
            G.append(np.frombuffer(g.encode(), dtype=np.uint8) - 48)
    pos, G = np.array(pos), np.vstack(G)

    def fr(c):
        g = G[:, c]
        ok = g != 9
        return np.where(ok, g, 0).sum(1) / np.maximum(2 * ok.sum(1), 1), ok.sum(1)
    pd_, nd = fr(der)
    pa, na = fr(anc)
    D = pd.DataFrame(dict(ru_pos=pos, p_der=pd_, p_anc=pa, n_der=nd, n_anc=na))
    D['dp'] = (D.p_der - D.p_anc).abs()
    D['junction'] = np.where(D.ru_pos - INNER[0] < INNER[1] - D.ru_pos, 'B-D', 'A-C')
    D['dist'] = np.where(D.junction == 'B-D', D.ru_pos - INNER[0], INNER[1] - D.ru_pos)
    log(f'Training flies (in_main): derived/derived {der.sum()}, ancestral/ancestral {anc.sum()}')
    D = D[(D.n_der >= 5) & (D.n_anc >= 5) & (D.dp >= 0.9)].reset_index(drop=True)
    return D, G3


def main():
    t0 = time.time()
    log(f'DsuzINV script 64. primer3-py {primer3.__version__}; numpy {np.__version__}; pandas '
        f'{pd.__version__}; python {sys.version.split()[0]}; samtools {s56.SAMT}')
    iso = s29.read_fasta(s56.ASM['IsoJpt1.0'])
    ru = s29.read_fasta(s56.ASM['RU_1.0'])
    REF = {'IsoJpt1.0': iso, 'RU_1.0': ru}
    s56.REFSTR = REF
    with open(s56.ASM['RU_1.0']) as fh:          # soft-masked RU_1.0 chromosome
        name, buf = None, []
        for line in fh:
            if line.startswith('>'):
                if name == CH:
                    break
                name = line[1:].split()[0]
            elif name == CH:
                buf.append(line.strip())
        masked = ''.join(buf)
    r3 = ru[CH]
    assert len(masked) == len(r3)

    def soft_excl(a, b):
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

    # existing primers (positions checked on RU_1.0)
    old = pd.read_csv(os.path.join(RES, 'DsuzINV_pcr_final_primers.tsv'), sep='\t')
    EX = {r['name']: dict(name=r['name'], seq=r.seq, len=len(r.seq), set='existing', orient=r.orient, ref=r.ref,
                          chrom=r.chrom, start=int(r.start), end=int(r.end), check_class=r.check_class,
                          tm=s56.tm(r.seq), gc=s56.gc(r.seq))
          for _, r in old.iterrows() if r['name'] in FLANK + ['CTL_F', 'CTL_R1k']}
    assert set(EX) == set(FLANK + ['CTL_F', 'CTL_R1k']), set(EX)
    for nm, site in (('3_835_D', BD['D']), ('3_835_C2', AC['C2']), ('3_835_J2', BD['J2'])):
        assert r3[site - 1:site - 1 + EX[nm]['len']] == EX[nm]['seq'], nm
    assert rc(r3[BD['B_end'] - EX['3_835_B']['len']:BD['B_end']]) == EX['3_835_B']['seq']
    assert rc(r3[AC['A_end'] - EX['3_835_A']['len']:AC['A_end']]) == EX['3_835_A']['seq']

    cand = []

    def add(rec):
        rec['id'] = len(cand)
        sref = REF[rec['ref']][rec['chrom']][rec['start'] - 1:rec['end']]
        assert (sref == rec['seq']) if rec['orient'] == 'forward' else (rc(sref) == rec['seq']), rec
        cand.append(rec)
        return rec

    # ---------------- 1. repeat primers T, V (reverse, next to the C / D flank) and U (forward, next to the A flank)
    for slot, ins0 in (('T', AC['ins'][0]), ('V', BD['ins'][0])):
        a = ins0 - 1
        s0 = a - 400
        got = s56.p3_single(r3[s0:a + 900], (400 + 30, 400 + 450), False, [], 80)
        for x in got:
            st = s0 + x['off'] + 1
            add(dict(set='R', slot=slot, orient='reverse', ref='RU_1.0', chrom=CH, start=st, end=st + x['len'] - 1,
                     seq=x['seq'], len=x['len'], tm=x['tm'], gc=x['gc'], p3_penalty=x['p3_penalty'],
                     ins_offset=st - ins0 + 1))
    e = AC['ins'][1]                              # 1-based last insert base = 0-based end (exclusive)
    s0 = e - 900
    got = s56.p3_single(r3[s0:e + 400], (900 - 450, 900 - 30), True, [], 80)
    for x in got:
        st = s0 + x['off'] + 1
        add(dict(set='R', slot='U', orient='forward', ref='RU_1.0', chrom=CH, start=st, end=st + x['len'] - 1,
                 seq=x['seq'], len=x['len'], tm=x['tm'], gc=x['gc'], p3_penalty=x['p3_penalty'],
                 ins_offset=e - (st + x['len'] - 1) + 1))
    # ---------------- 2. SNP clusters and amplicon pairs
    D, G3 = diag_snps()
    log(f'\nDiagnostic SNPs (|dp| >= 0.9) inside In(3R)B, within {WIN} of a junction: {len(D)} '
        f'({D.junction.value_counts().to_dict()})')
    D = D.sort_values('ru_pos').reset_index(drop=True)
    clusters, cur = [], [0]
    for i in range(1, len(D)):
        if D.ru_pos[i] - D.ru_pos[cur[-1]] <= 450 and D.junction[i] == D.junction[cur[0]] and \
                D.ru_pos[i] - D.ru_pos[cur[0]] <= 420:
            cur.append(i)
        else:
            clusters.append(cur)
            cur = [i]
    clusters.append(cur)
    pairs = []
    for ci, cl in enumerate(clusters):
        x0, x1 = int(D.ru_pos[cl[0]]) - 1, int(D.ru_pos[cl[-1]]) - 1
        if any(masked[x].islower() for x in range(x0, x1 + 1)):
            continue
        a = x0 - 800
        tmpl = r3[a:x1 + 801]
        T0, T1 = x0 - a - 50, x1 - a + 51
        excl = []
        for e0, ln in soft_excl(a, x1 + 801):
            e1 = e0 + ln
            for y0, y1 in ((e0, min(e1, T0)), (max(e0, T1), e1)):
                if y1 > y0:
                    excl.append([y0, y1 - y0])
        g = dict(s29.P3_GLOBAL)
        g.update(PRIMER_PRODUCT_SIZE_RANGE=[[400, 750]], PRIMER_NUM_RETURN=4)
        try:
            res = primer3.bindings.design_primers(dict(
                SEQUENCE_ID='s', SEQUENCE_TEMPLATE=tmpl, SEQUENCE_TARGET=[T0, T1 - T0], SEQUENCE_EXCLUDED_REGION=excl,
                PRIMER_TASK='generic', PRIMER_PICK_LEFT_PRIMER=1, PRIMER_PICK_RIGHT_PRIMER=1,
                PRIMER_PICK_INTERNAL_OLIGO=0), g)
        except OSError as err:
            log(f'  primer3 failed for cluster at RU {x0 + 1}: {err}')
            continue
        for j in range(res.get('PRIMER_PAIR_NUM_RETURNED', 0)):
            lp, ll = res[f'PRIMER_LEFT_{j}']
            rp_, rl = res[f'PRIMER_RIGHT_{j}']
            lseq, rseq = res[f'PRIMER_LEFT_{j}_SEQUENCE'], res[f'PRIMER_RIGHT_{j}_SEQUENCE']
            L1 = add(dict(set='S', slot=f'cl{ci}', orient='forward', ref='RU_1.0', chrom=CH, start=a + lp + 1,
                          end=a + lp + ll, seq=lseq, len=ll, tm=s56.tm(lseq), gc=s56.gc(lseq),
                          p3_penalty=round(res[f'PRIMER_LEFT_{j}_PENALTY'], 2)))
            R1 = add(dict(set='S', slot=f'cl{ci}', orient='reverse', ref='RU_1.0', chrom=CH, start=a + rp_ - rl + 2,
                          end=a + rp_ + 1, seq=rseq, len=rl, tm=s56.tm(rseq), gc=s56.gc(rseq),
                          p3_penalty=round(res[f'PRIMER_RIGHT_{j}_PENALTY'], 2)))
            pairs.append(dict(cluster=ci, pair=j, F=L1['id'], R=R1['id'], ru_size=R1['end'] - L1['start'] + 1,
                              snps=[int(D.ru_pos[i]) for i in cl], junction=D.junction[cl[0]],
                              dist_kb=round(float(D.dist[cl].min()) / 1e3, 1),
                              pair_penalty=round(res[f'PRIMER_PAIR_{j}_PENALTY'], 2)))
    log(f'SNP clusters {len(clusters)}; primer pairs {len(pairs)}; primer records '
        f'{pd.Series([c["set"] for c in cand]).value_counts().to_dict()} ({time.time() - t0:.0f} s)')

    # ---------------- seed scan over 11 assemblies
    allp = list(EX.values()) + cand
    seeds = set()
    for c in allp:
        seeds.add(code_of(c['seq'][-K:]))
        seeds.add(code_of(rc(c['seq'])[:K]))
    for c in cand:
        if c['set'] == 'S' or c['slot'] == 'U':
            for dl, dr, la, ra in s56.anchor_sets(REF[c['ref']][c['chrom']], c['start'] - 1, c['end']):
                for x in (la, ra, rc(la), rc(ra)):
                    seeds.add(code_of(x))
    snp_all = sorted({p for pr in pairs for p in pr['snps']})
    for p in snp_all:
        for _, la, ra in s58.snp_anchors(r3, p - 1):
            for x in (la, ra, rc(la), rc(ra)):
                seeds.add(code_of(x))
    log(f'Seeds: {len(seeds)}')
    useqs = sorted({c['seq'] for c in allp})
    SITES, SC, SCDIV, SNPB = {}, defaultdict(dict), defaultdict(dict), defaultdict(dict)
    AMPSEQ = {}
    for an, path in s56.ASM.items():
        t1 = time.time()
        G = iso if an == 'IsoJpt1.0' else (ru if an == 'RU_1.0' else s29.read_fasta(path))
        hits = s56.scan_genome(G, seeds)
        SITES[an] = {s: s56.sites_for(s, G, hits) for s in useqs}
        for c in cand:
            if c['set'] == 'R' and c['slot'] != 'U':
                continue
            loc = s56.locate_site(G, hits, REF[c['ref']][c['chrom']], c['start'] - 1, c['end'], c['orient'])
            good = [x for x in loc if len(x[3]) <= s56.MAXDIFF]
            SC[c['id']][an] = good if good else None
            SCDIV[c['id']][an] = len(loc) - len(good)
        for p in snp_all:
            SNPB[p][an] = s58.snp_base(G, hits, r3, p - 1)
        for pi, pr in enumerate(pairs):
            f, rv = cand[pr['F']], cand[pr['R']]
            if SITES[an][f['seq']] is None or SITES[an][rv['seq']] is None:
                AMPSEQ[an, pi] = None
                continue
            prods = s56.find_products({'F': SITES[an][f['seq']], 'R': SITES[an][rv['seq']]},
                                      {'F': f['len'], 'R': rv['len']}, maxprod=3000)
            out = []
            for p in prods:
                seg = G[p['seq']][p['start'] - 1:p['end']]
                if {p['fwd'], p['rev']} == {'F', 'R'}:
                    out.append((p['size'], seg if p['fwd'] == 'F' else rc(seg), 'FR'))
                else:
                    out.append((p['size'], seg, p['fwd'] + p['rev']))
            AMPSEQ[an, pi] = out
        log(f'  {an}: {len(G)} sequences scanned in {time.time() - t1:.0f} s')
        if an not in REF:
            del G
        del hits

    def products(an, prim):
        """All in-silico products of the given primer records in assembly an."""
        sl = {p['name']: (SITES[an][p['seq']] or []) for p in prim}
        return s56.find_products(sl, {p['name']: p['len'] for p in prim})

    for c in cand:
        c.setdefault('name', f"{c['slot']}#{c['id']}")
        c['self3'] = s58.self3(c['seq'])
        c['homodimer_dg'] = round(primer3.calc_homodimer(c['seq']).dg / 1000, 2)

    # ---------------- evaluate repeat primers
    FL = {k: EX[k] for k in FLANK}
    trows = []
    for c in [c for c in cand if c['set'] == 'R']:
        if any(SITES[an][c['seq']] is None for an in s56.ASM):
            continue
        X = dict(c, name='X')
        rec = dict(id=c['id'], slot=c['slot'], seq=c['seq'], ins_offset=c['ins_offset'], self3=c['self3'],
                   homodimer_dg=c['homodimer_dg'], p3_penalty=c['p3_penalty'], tm=c['tm'],
                   n_sites_RU=len(SITES['RU_1.0'][c['seq']]),
                   n_exact_RU=sum(1 for s in SITES['RU_1.0'][c['seq']] if s[3] == 0))
        cover = {k: 0 for k in SIDES}
        anc_bad, xx, ru_sz = 0, 0, {}
        for an in s56.ASM:
            pr = products(an, list(FL.values()) + [X])
            for side, (jx, combos) in SIDES.items():
                hit = [p for p in pr for a_, b_ in combos if {p['fwd'], p['rev']} == {a_, b_} and p['size'] <= 2500]
                if an in DER_JX[jx]:
                    cover[side] += bool(hit)
                    rec[f'{an}|{side}'] = '/'.join(sorted({str(p['size']) for p in hit})) or '-'
                if an == 'RU_1.0':
                    ru_sz[side] = [(p['size'], p['mm_fwd'] if p['fwd'] == 'X' else p['mm_rev']) for p in hit]
            if an in ANC_ONLY:
                anc_bad += sum(1 for p in pr if 'X' in (p['fwd'], p['rev']) and (p['fwd'], p['rev']) != ('X', 'X'))
            xx += sum(1 for p in pr if p['fwd'] == 'X' and p['rev'] == 'X' and p['size'] <= 3000)
        for side in SIDES:
            rec[f'cover_{side}'] = cover[side]
            rec[f'RU_{side}'] = '/'.join(f'{s}({m})' for s, m in ru_sz.get(side, [])) or '-'
        rec.update(anc_products=anc_bad, XX_le3kb=xx)
        trows.append(rec)
    TR = pd.DataFrame(trows)
    nmax = {s: len(DER_JX[j]) for s, (j, _) in SIDES.items()}
    for s in SIDES:
        TR[f'full_{s}'] = TR[f'cover_{s}'] == nmax[s]
        TR[f'exact_{s}'] = TR[f'RU_{s}'].str.contains(r'\(0\)')
    TR['base_ok'] = (TR.anc_products == 0) & (TR.self3 <= 4) & (TR.homodimer_dg > DG_MIN)
    TR['n_full_CDB'] = TR[['full_C', 'full_D', 'full_B']].sum(1)
    TR.to_csv(OUT + '_repeat_candidates.tsv', sep='\t', index=False)
    cols = ['slot', 'seq', 'ins_offset', 'base_ok', 'cover_C', 'cover_D', 'cover_B', 'cover_A', 'RU_C', 'RU_D', 'RU_B',
            'RU_A', 'anc_products', 'XX_le3kb', 'n_sites_RU', 'n_exact_RU', 'self3', 'homodimer_dg']
    log(f'\n== Repeat-primer candidates with <= {s56.MAXHITS} seed hits: ' + ', '.join(
        f'{k} {v}' for k, v in TR.slot.value_counts().items()) + f'; passing ancestral/dimer rules {int(TR.base_ok.sum())}'
        f'; maximum per side: C {nmax["C"]}, D {nmax["D"]}, B {nmax["B"]}, A {nmax["A"]} assemblies')
    final = {}
    # T: one repeat primer for all four derived junction sides if possible (run 2 rule, see Revisions)
    TR['max_RU'] = [max([int(x) for sd in SIDES for x in re.findall(r'(\d+)\(', str(r[f'RU_{sd}']))] or [0])
                    for _, r in TR.iterrows()]
    TR['exact_all'] = TR[[f'exact_{s}' for s in SIDES]].all(1) & ~TR[[f'RU_{s}' for s in SIDES]].apply(
        lambda col: col.str.contains(r'\([1-9]\)')).any(1)
    TR['full_all'] = TR[[f'full_{s}' for s in SIDES]].all(1)
    tt = TR[TR.base_ok & TR.full_all & TR.exact_all].drop_duplicates('seq').sort_values(
        ['XX_le3kb', 'max_RU', 'self3', 'n_sites_RU', 'p3_penalty'])
    log(f'\nT: candidates with the intended product at all four sides in every derived assembly and exact sites in '
        f'RU_1.0: {len(tt)} (unique sequences)')
    log(tt[cols + ['max_RU']].head(12).to_string(index=False))
    assert len(tt), 'no repeat primer covers all four sides'
    T = cand[int(tt.id.iloc[0])]
    T['name'] = '3_835_T'
    final['3_835_T'] = T
    der_runs = list(G3.index[G3.inv3RB_call == 'alt/alt'])
    T.update(s56.read_check(T, runs=der_runs))
    log(f"  T read check (reads of derived/derived flies at the RU_1.0 site {T['start']:,}-{T['end']:,}; multi-copy "
        f"site, so many reads fail the mapping-quality filter): assessable flies {T['fly_assessable']}, with a variant "
        f"{T['fly_var_any']}, in the 3'-terminal 5 nt {T['fly_var_3p5']}")
    # products of T alone: location relative to the derived junction segments of script 63
    SEGS = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_junction_structure_segments.tsv'), sep='\t')
    for an in s56.ASM:
        pr = [p for p in products(an, [dict(T, name='T')]) if p['size'] <= 20000]
        for p in pr:
            inj = SEGS[(SEGS.assembly == an) & (SEGS.seq == p['seq']) & (SEGS.start <= p['end']) &
                       (SEGS.end >= p['start'])]
            log(f"  T alone, {an}: {p['size']} bp at {p['seq']}:{p['start']:,}-{p['end']:,} "
                f"({'inside derived junction ' + inj.junction.iloc[0] if len(inj) else 'outside the derived junctions'})")

    def ok_asm(c):
        ex = {an: (sum(1 for s in SITES[an][c['seq']] if s[3] == 0) if SITES[an][c['seq']] is not None else 99)
              for an in s56.ASM}
        ns = {an: (len(SITES[an][c['seq']]) if SITES[an][c['seq']] is not None else 9999) for an in s56.ASM}
        d3p5 = any(any(any(dd <= 5 for dd, _ in s[3]) for s in v) for v in SC[c['id']].values() if v)
        return all(ex[a] == 1 for a in MAIN5 if a != 'WT3_pri') and ex['WT3_pri'] in (1, 2) and \
            max(ns.values()) <= 3 and not d3p5 and c['self3'] <= 4 and c['homodimer_dg'] > DG_MIN

    def asm_detail(c):
        parts = []
        for an in s56.ASM:
            x = SC[c['id']].get(an)
            if x is None:
                parts.append(f'{an}:' + ('divergent' if SCDIV[c['id']].get(an) else 'nf'))
                continue
            worst = max(x, key=lambda s: len(s[3]))
            parts.append(f'{an}:' + ('/'.join(f'{k}{dd}' for dd, k in worst[3]) if worst[3] else 'ok') +
                         (f'(x{len(x)})' if len(x) > 1 else ''))
        return ' '.join(parts)

    # ---------------- SNP alleles, reads, assemblies
    flies = s56.LABREF
    runs = [os.path.basename(b).replace('.bam', '') for b in flies]
    callB = np.array([G3.inv3RB_call.get(r, 'none') if r in G3.index else 'none' for r in runs])
    callA = np.array([G3.inv3RA_call.get(r, 'none') if r in G3.index else 'none' for r in runs])
    cnt = {}
    for jx in ('B-D', 'A-C'):
        ps = sorted({p for pr in pairs if pr['junction'] == jx for p in pr['snps']})
        if ps:
            cnt.update(counts_at(s56.LABREF_FA, flies, CH, ps))
    CLS = (('anc_hom', callB == 'ref/ref'), ('het', callB == 'ref/alt'), ('der_hom', callB == 'alt/alt'),
           ('Ader_Bhet', (callA == 'ref/ref') & (callB == 'ref/alt')))
    srows = []
    for p in snp_all:
        c = cnt[p]
        der_b = r3[p - 1]
        anc_tot = c[callB == 'ref/ref'].sum(0)
        oth = [(anc_tot[i], b) for i, b in enumerate('ACGT') if b != der_b]
        n_anc_b, anc_b = max(oth)
        rec = dict(ru_pos=p, der_allele=der_b, anc_allele=anc_b,
                   anc_major_frac=round(n_anc_b / max(anc_tot.sum(), 1), 3))
        ia, idd = 'ACGT'.index(anc_b), 'ACGT'.index(der_b)
        for key, m in CLS:
            tot = c[m][:, [ia, idd]].sum()
            rec[f'derfrac_{key}'] = round(c[m][:, idd].sum() / tot, 3) if tot else np.nan
            rec[f'n_{key}'] = int(m.sum())
        rec['asm'] = ' '.join(f'{an}:{SNPB[p].get(an) or "-"}' for an in s56.ASM)
        a_ok = [an for an in SNP_ANC_ASM if SNPB[p].get(an)]
        d_ok = [an for an in SNP_DER_ASM if SNPB[p].get(an)]
        rec['concordant'] = bool({'IsoJpt1.0', 'Yantai'} <= set(a_ok) and len(d_ok) >= 3 and
                                 all(SNPB[p][an] == anc_b for an in a_ok) and all(SNPB[p][an] == der_b for an in d_ok))
        drow = D[D.ru_pos == p].iloc[0]
        rec.update(dp=round(drow.dp, 3), junction=drow.junction, dist_bp=int(drow.dist))
        srows.append(rec)
    SN = pd.DataFrame(srows).set_index('ru_pos')
    # Chengdu: lift to IsoJpt1.0 by unique 30-nt flanks within the In(3R)B region
    reg0 = 83_000_000
    reg = iso[ISO_CH][reg0:88_300_000]
    for p in SN.index:
        x = p - 1
        L, R = r3[x - 30:x], r3[x + 1:x + 31]
        hits = []
        for strand, a_, b_ in (('+', L, R), ('-', rc(R), rc(L))):
            q = reg.find(a_)
            while q >= 0:
                if reg[q + 31:q + 61] == b_:
                    hits.append((strand, reg0 + q + 30))
                q = reg.find(a_, q + 1)
        if len(hits) == 1:
            SN.loc[p, 'iso_pos'] = hits[0][1] + 1
            SN.loc[p, 'iso_strand'] = hits[0][0]
    lifted = SN[SN.iso_pos.notna()] if 'iso_pos' in SN else SN.iloc[:0]
    if len(lifted):
        cc = counts_at(s56.ASM['IsoJpt1.0'], s56.CHD, ISO_CH, [int(x) for x in lifted.iso_pos])
        for p, r in lifted.iterrows():
            tr = (lambda b: b) if r.iso_strand == '+' else (lambda b: s58.COMP[b])
            ia, idd = 'ACGT'.index(tr(r.anc_allele)), 'ACGT'.index(tr(r.der_allele))
            c = cc[int(r.iso_pos)]
            tot = c[:, [ia, idd]].sum()
            SN.loc[p, 'derfrac_chengdu'] = round(c[:, idd].sum() / tot, 3) if tot else np.nan
            SN.loc[p, 'chengdu_flies_der'] = int(((c[:, idd] >= 2) & (c.sum(1) >= 3)).sum())
    log(f'\nSNPs in candidate amplicons: {len(SN)}; concordant in assemblies {int(SN.concordant.sum())}; '
        f'lifted to IsoJpt1.0 {int(SN.get("iso_pos", pd.Series(dtype=float)).notna().sum())}')

    # ---------------- choose SNP amplicons: per junction the best two, >= 5 kb apart
    PR = pd.DataFrame(pairs)

    def follows_B(p):
        v = SN.derfrac_Ader_Bhet.get(p, np.nan)
        return v == v and 0.25 <= v <= 0.75

    chosen = []
    for jx in ('B-D', 'A-C'):
        scored = []
        nfilt = defaultdict(int)
        for pi in PR[PR.junction == jx].index:
            nfilt['pairs'] += 1
            f, rv = cand[PR.F[pi]], cand[PR.R[pi]]
            if not (ok_asm(f) and ok_asm(rv)) or primer3.calc_heterodimer(f['seq'], rv['seq']).dg / 1000 <= DG_MIN:
                continue
            nfilt['primers'] += 1
            okp = True
            for an in MAIN5:
                amp = AMPSEQ.get((an, pi))
                fr = [x for x in (amp or []) if x[2] == 'FR']
                nmx = 2 if an == 'WT3_pri' else 1
                if amp is None or not 1 <= len(amp) <= nmx or len(fr) != len(amp) or \
                        any(abs(x[0] - PR.ru_size[pi]) > 60 for x in fr):
                    okp = False
            if not okp:
                continue
            nfilt['products'] += 1
            good = [p for p in PR.snps[pi] if SN.concordant.get(p, False) and follows_B(p)]
            china = [p for p in good if not (SN.derfrac_chengdu.get(p, np.nan) > 0.05)] \
                if 'derfrac_chengdu' in SN else []
            if good:
                nfilt['concordant SNP following In(3R)B'] += 1
            same = all(x[0] == PR.ru_size[pi] for an in ('IsoJpt1.0', 'Yantai') for x in AMPSEQ[(an, pi)])
            if same:
                nfilt['same size in RU_1.0, IsoJpt1.0, Yantai'] += 1
            scored.append((len(good) > 0, same, len(china), len(good), -PR.dist_kb[pi], -PR.pair_penalty[pi], pi,
                           good))
        scored.sort(reverse=True)
        log(f'  {jx} amplicon filters: ' + ', '.join(f'{k} {v}' for k, v in nfilt.items()))
        n = 0
        for _, _, _, ng, _, _, pi, good in scored:
            if n >= 2 or ng == 0:
                break
            if any(abs(PR.snps[pi][0] - PR.snps[c_['pair']][0]) < 5000 for c_ in chosen):
                continue
            f, rv = cand[PR.F[pi]], cand[PR.R[pi]]
            for c in (f, rv):
                if 'check_class' not in c:
                    c.update(s56.read_check(c))
                    c['check_class'] = s56.classify(c, SC[c['id']])
            if 'fail' in (f['check_class'], rv['check_class']):
                continue
            chosen.append(dict(pair=pi, good=good))
            n += 1
    amp_rows = []
    for i, ch in enumerate(chosen, 3):
        pi = ch['pair']
        f, rv = cand[PR.F[pi]], cand[PR.R[pi]]
        nm = f'3_835_S{i}'
        f['name'], rv['name'] = nm + 'F', nm + 'R'
        final[nm + 'F'], final[nm + 'R'] = f, rv
        der_amp = r3[f['start'] - 1:rv['end']]
        yant = [x for x in AMPSEQ[('Yantai', pi)] if x[2] == 'FR'][0][1]
        snps_in = PR.snps[pi]
        enz = []
        for p in snps_in:
            if not (SN.concordant[p] and follows_B(p)):
                continue
            si = p - f['start']
            assert der_amp[si] == SN.der_allele[p]
            anc_syn = der_amp[:si] + SN.anc_allele[p] + der_amp[si + 1:]
            for o in s58.rflp_options(anc_syn, der_amp, si):
                ys = s58.fragments(len(yant), s58.enzyme_sites(yant, o['enzyme']), len(o['site']))
                enz.append(dict(o, snp=p, pos=si + 1, yantai=ys))
        enz.sort(key=lambda o: (not o['common'], o['n_const'] != 1, o['n_const'] > 1, -o['min_new']))
        rel = [(p - f['start'] + 1) for p in snps_in]
        isoa = [x for x in AMPSEQ[('IsoJpt1.0', pi)] if x[2] == 'FR'][0][1]
        amp_rows.append(dict(name=nm, junction=PR.junction[pi], dist_kb=PR.dist_kb[pi], F=f['seq'], R=rv['seq'],
                             ru_start=f['start'], ru_end=rv['end'], size_RU=len(der_amp), size_Yantai=len(yant),
                             size_IsoJpt=len(isoa),
                             snps=','.join(map(str, snps_in)), snp_pos_in_amplicon=','.join(map(str, rel)),
                             der_alleles=''.join(SN.der_allele[p] for p in snps_in),
                             anc_alleles=''.join(SN.anc_allele[p] for p in snps_in),
                             concordant=','.join('y' if SN.concordant[p] else 'n' for p in snps_in),
                             follows_B=','.join('y' if follows_B(p) else 'n' for p in snps_in),
                             dp=','.join(f'{SN.dp[p]:.3f}' for p in snps_in),
                             enzyme=(f"{enz[0]['enzyme']} ({enz[0]['site']}) at SNP {enz[0]['pos']} nt cuts the "
                                     f"{enz[0]['cut_allele']} allele: derived {enz[0]['frag_der']}, ancestral "
                                     f"{enz[0]['frag_anc']}; Yantai amplicon {enz[0]['yantai']}") if enz else 'Sanger',
                             alt_enzymes=', '.join(o['enzyme'] for o in enz[1:6])))
    AM = pd.DataFrame(amp_rows)
    log('\n== SNP amplicons')
    for _, r in AM.iterrows():
        log(f"  {r['name']}: {r.junction} junction, {r.dist_kb} kb inside; RU_1.0 {CH}:{r.ru_start:,}-{r.ru_end:,}; "
            f"{r.size_RU} bp (Yantai {r.size_Yantai}); SNPs {r.snps} (positions in amplicon {r.snp_pos_in_amplicon}); "
            f"derived {r.der_alleles} / ancestral {r.anc_alleles}; concordant {r.concordant}; follows In(3R)B "
            f"{r.follows_B}; |dp| {r.dp}; read-out: {r.enzyme}; other enzymes: {r.alt_enzymes}")
    for p in sorted({int(x) for s in AM.snps for x in s.split(',')}) if len(AM) else []:
        r = SN.loc[p]
        log(f'    SNP {p:,}: der {r.der_allele} anc {r.anc_allele} (major {r.anc_major_frac}); derived-allele read '
            f'fraction anc/anc {r.derfrac_anc_hom} (n {r.n_anc_hom}), het {r.derfrac_het} (n {r.n_het}), der/der '
            f'{r.derfrac_der_hom} (n {r.n_der_hom}), In(3R)A der/der + In(3R)B het {r.derfrac_Ader_Bhet} '
            f'(n {r.n_Ader_Bhet}), Chengdu {r.get("derfrac_chengdu", np.nan)}; {r.asm}')

    # ---------------- reactions in every assembly
    for k in ('3_835_A', '3_835_B', '3_835_C2', '3_835_D', '3_835_D2', '3_835_J2', 'CTL_F', 'CTL_R1k'):
        final.setdefault(k, EX[k])
    dprim = '3_835_T'
    RX = [('R1a', '3_835_A', '3_835_B', 'ancestral', 'A-B ancestral junction'),
          ('R1b', '3_835_C2', '3_835_D', 'ancestral', 'C-D ancestral junction'),
          ('R2a', '3_835_J2', '3_835_B', 'derived', 'B-D derived junction, B side (set C)'),
          ('R2b', '3_835_D', dprim, 'derived', 'B-D derived junction, D side'),
          ('R2b2', '3_835_D2', dprim, 'derived', 'B-D derived junction, D side (strict D2)'),
          ('R2c', '3_835_C2', '3_835_T', 'derived', 'A-C derived junction, C side'),
          ('R2d', '3_835_T', '3_835_A', 'derived', 'A-C derived junction, A side'),
          ('R2e', '3_835_T', '3_835_B', 'derived', 'B-D derived junction, B side (T)'),
          ('CTL', 'CTL_F', 'CTL_R1k', 'control', '2L DNA control')]
    RX += [(r['name'], r['name'] + 'F', r['name'] + 'R', 'SNP amplicon', f"{r.junction} junction, {r.dist_kb} kb inside")
           for _, r in AM.iterrows()]
    rows = []
    for an in s56.ASM:
        for rx, p1, p2, kind, desc in RX:
            if p1 not in final or p2 not in final:
                continue
            a_, b_ = dict(final[p1], name=p1), dict(final[p2], name=p2)
            if SITES[an][a_['seq']] is None or SITES[an][b_['seq']] is None:
                rows.append(dict(reaction=rx, primers=f'{p1} + {p2}', product_of=kind, description=desc, assembly=an,
                                 size='?', other_products='too many sites'))
                continue
            pr = products(an, [a_, b_])
            wantp = [p for p in pr if {p['fwd'], p['rev']} == {p1, p2}]
            other = [p for p in pr if {p['fwd'], p['rev']} != {p1, p2}]
            rows.append(dict(reaction=rx, primers=f'{p1} + {p2}', product_of=kind, description=desc, assembly=an,
                             size='/'.join(str(p['size']) for p in sorted(wantp, key=lambda q: q['size'])) or '-',
                             other_products='/'.join(f"{p['fwd']}+{p['rev']}:{p['size']}"
                                                     for p in sorted(other, key=lambda q: q['size']))))
    RXT = pd.DataFrame(rows)
    piv = RXT.pivot(index='reaction', columns='assembly', values='size').reindex(
        [r[0] for r in RX if r[1] in final and r[2] in final])
    log('\n== Reactions: intended product (bp) per assembly')
    log(piv[list(s56.ASM)].to_string())
    oth = RXT[RXT.other_products != '']
    log('\nOther products (any primer orientation, <= 20 kb):')
    for _, r in oth.iterrows():
        log(f'  {r.reaction} {r.assembly}: {r.other_products}')
    for an in MAIN5:
        pr = products(an, [dict(final[k], name=k) for k in ('3_835_A', '3_835_B', 'CTL_F', 'CTL_R1k')])
        log(f'  tube R1a+CTL, {an}: ' + ', '.join(f"{p['fwd']}+{p['rev']} {p['size']}" for p in pr))

    # ---------------- outputs
    for c in final.values():
        if c.get('set') == 'S' and 'asm_detail' not in c:
            c['asm_detail'] = asm_detail(c)
        c['n_sites'] = ' '.join(f"{an}:{len(SITES[an][c['seq']]) if SITES[an][c['seq']] is not None else '>'}"
                                for an in s56.ASM)
        c['n_exact'] = ' '.join(f"{an}:{sum(1 for s in SITES[an][c['seq']] if s[3] == 0)}"
                                if SITES[an][c['seq']] is not None else f'{an}:>' for an in s56.ASM)
        c['self3'] = s58.self3(c['seq'])
        c['homodimer_dg'] = round(primer3.calc_homodimer(c['seq']).dg / 1000, 2)
    keep = ['name', 'set', 'orient', 'seq', 'len', 'tm', 'gc', 'ref', 'chrom', 'start', 'end', 'check_class', 'self3',
            'homodimer_dg', 'asm_detail', 'n_sites', 'n_exact', 'fly_assessable', 'fly_var_any', 'fly_var_3p5',
            'fly_freq_max', 'read_detail', 'ins_offset']
    FP = pd.DataFrame([{k_: c.get(k_, '') for k_ in keep} for c in final.values()])
    FP.to_csv(OUT + '_primers.tsv', sep='\t', index=False)
    RXT.to_csv(OUT + '_reactions.tsv', sep='\t', index=False)
    SN.reset_index().to_csv(OUT + '_snps.tsv', sep='\t', index=False)
    AM.to_csv(OUT + '_amplicons.tsv', sep='\t', index=False)
    log('\n== Final primers')
    log(FP[['name', 'seq', 'len', 'tm', 'check_class', 'self3', 'homodimer_dg', 'ins_offset']].to_string(index=False))
    names = list(final)
    worst = sorted(((round(primer3.calc_heterodimer(final[a]['seq'], final[b]['seq']).dg / 1000, 2), a, b)
                    for i, a in enumerate(names) for b in names[i + 1:]))[:6]
    log('Most stable heterodimers (kcal/mol): ' + '; '.join(f'{a}+{b} {g}' for g, a, b in worst))
    log(f'finished in {time.time() - t0:.0f} s')
    open(OUT + '.log', 'w').write('\n'.join(s56.LOG) + '\n')


if __name__ == '__main__':
    main()
