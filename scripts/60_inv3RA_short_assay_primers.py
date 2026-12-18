#!/usr/bin/env python3
"""DsuzINV script 60: short-product primers for In(3R)A.

Purpose: the long derived In(3R)A products cross near-perfect palindromes (script 59), and a
missing long product is not evidence of absence. List primers, reactions, expected sizes and their meaning.

Design (RU_1.0 = WT10, derived arrangement; NC_089022.1). Derived junctions (script 59): A-B junction = 3_707_B site
23,046,243 | arm1 23,046,314-23,048,121 | spacer | arm2 23,048,302-23,050,109 | 3_707_A site ...23,050,400;
C-D junction = 3_707_D site 16,297,655 | arm1 16,299,407-16,300,526 | spacer | arm2 16,300,936-16,302,055 |
3_707_C2 site ...16,302,150. The outer ~650 nt of the arms are shared by both junctions (99.1%, same orientation
relative to the flank).
  T  (arm primer): one reverse primer in the outer part of arm1 (30-450 nt from the arm end), pointing towards the
     flank. By symmetry it binds the mirror arm pointing towards the other flank. With a unique flank primer it gives
     a short product from derived chromosomes only: B+T, T+A (A-B junction), D3+T, T+C2 (C-D junction). It binds many
     sites (transposable-element copies); the checks are therefore product-based: (i) the four intended products in
     RU_1.0; (ii) the intended product(s) in every other assembly with that derived junction assembled; (iii) no
     product of T with any In(3R)A flank primer in the ancestral-only assemblies (Yantai, Italy); (iv) products of T
     alone <= 3 kb in each assembly; (v) 3'-end self-complementarity <= 4 nt and homodimer dG > -7 kcal/mol.
  D3 (new flank primer, D side, forward): unique sequence 100-460 nt before arm1 (RU 16,298,950-16,299,310). On
     derived chromosomes D3+T is short; on ancestral chromosomes the D flank faces the B flank, so B+D3 is a short
     ancestral product. Checks as script 58 (single exact site in IsoJpt1.0, RU_1.0, UK_pri, Yantai, WT3_pri; <= 3
     sites in every assembly; no assembly difference in the 3'-terminal 5 nt; reads of 216 Lewald flies on RU_1.0).
     [run 2: WT3_pri may have 2 sites, see Revisions]
  S  (SNP amplicons): diagnostic SNPs inside In(3R)A within 60 kb of a junction (dosages genotypes/snp/inv_3R70.dos.gz;
     training = unrelated wild homozygotes, script 28 rule; |dp| >= 0.9). Clusters (gap <= 450 nt, span <= 420 nt)
     are targets; primer3 pairs 400-750 nt with the cluster +- 50 nt free of primers. Alleles: derived = RU_1.0 base;
     ancestral = majority base in reads of ancestral homozygotes (LabRef BAMs on RU_1.0). Checks: base in each
     assembly (derived: IsoJpt1.0, RU_1.0, UK_pri, UK_alt, ICDPP; ancestral: Yantai, Italy), derived-allele
     read fraction per genotype class and in the 9 Chengdu flies (IsoJpt1.0 alignments, after unique lift-over by
     30-nt flanks); primers as D3; exactly one product in each of the five main assemblies. Digests: enzymes whose
     fragment pattern differs between the RU_1.0 and Yantai amplicons and groups the assemblies by arrangement.
Reactions in every assembly (in-silico PCR rule of script 29: 3'-terminal 12 nt exact, <= 3 mismatches, products
<= 20 kb), including the existing A-C2 ancestral reaction and the 2L DNA control CTL_F + CTL_R1k.

Run from Dsuz_inversions/ (about 10 min, 1 CPU, about 6 GB):
  unset LD_LIBRARY_PATH; <venv with primer3-py 2.4.0>/bin/python scripts/60_inv3RA_short_assay_primers.py
  (versions used: Python 3.9.6, numpy 1.21.1, pandas 1.3.1, primer3-py 2.4.0.)
Revisions: run 1 required exactly one site in WT3_pri and used WT3_v01 as an
ancestral assembly; no D3 and no A-B SNP amplicon passed. WT3_pri contains both arrangements next to the junctions
(two copies; mixed bases at SNPs), so 1-2 sites/products are now accepted there; WT3_v01 shows both alleles at several
SNPs and is reported only. The D3 window moved from 16,298,950-16,299,310 to 16,298,450-16,299,120 (sites closer to
the arm are absent from Yantai or variable in 30% of fly reads). Amplicons are ranked first by SNPs that are also
fixed in the 9 Chengdu flies (derived-allele read fraction <= 0.05). Run 2 chose digest enzymes from any RU_1.0 vs Yantai
difference (one not at a diagnostic SNP); run 3 accepts only sites created or destroyed by a concordant SNP.
No random steps. Outputs (results/): DsuzINV_inv3RA_short_{primers,reactions,snps,amplicons}.tsv, _short.log
"""
import gzip
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import primer3

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('s58', os.path.join(P, 'scripts', '58_inv3RB_confirmation_primers.py'))
s58 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s58)
s56, s29 = s58.s56, s58.s29
rc, K, log, code_of = s29.rc, s56.K, s56.log, s56.code_of
RES = s56.RES
OUT = os.path.join(RES, 'DsuzINV_inv3RA_short')
CH, ISO_CH = 'NC_089022.1', 'NC_092082.1'
AB = dict(B=23_046_243, arm1=(23_046_314, 23_048_121), arm2=(23_048_302, 23_050_109), A_end=23_050_400)
CD = dict(D=16_297_655, arm1=(16_299_407, 16_300_526), arm2=(16_300_936, 16_302_055), C2_end=16_302_150)
INNER = (16_302_150, 23_046_243)                 # inside the inversion (script 59)
DER_JX = {'A-B': ['IsoJpt1.0', 'RU_1.0', 'UK_pri', 'Romania', 'WT3_pri', 'ICDPP', 'WT3_v01'],
          'C-D': ['IsoJpt1.0', 'RU_1.0', 'UK_pri', 'UK_alt', 'Romania', 'WT3_pri', 'ICDPP']}
ANC_ONLY = ['Yantai', 'Italy']
SNP_DER_ASM = ['IsoJpt1.0', 'RU_1.0', 'UK_pri', 'UK_alt', 'ICDPP']
SNP_ANC_ASM = ['Yantai', 'Italy']     # WT3_v01 (2013 short-read assembly of a strain) shows both alleles: report only
MAIN5 = s56.MAIN5
DG_MIN = -7.0


def counts_at(fa, bams, chrom, positions):
    """Read counts (A,C,G,T) per BAM at each 1-based position (samtools mpileup -B -q 20 -Q 20)."""
    positions = sorted(set(positions))
    groups, cur = [], [positions[0]]
    for p in positions[1:]:
        if p - cur[-1] > 200_000:
            groups.append(cur)
            cur = [p]
        else:
            cur.append(p)
    groups.append(cur)
    if len(groups) > 1:
        out = {}
        for g in groups:
            out.update(counts_at(fa, bams, chrom, g))
        return out
    with tempfile.TemporaryDirectory() as td:
        bed, lst = os.path.join(td, 'p.bed'), os.path.join(td, 'b.txt')
        open(bed, 'w').write(''.join(f'{chrom}\t{p - 1}\t{p}\n' for p in positions))
        open(lst, 'w').write('\n'.join(bams) + '\n')
        q = subprocess.run([s56.SAMT, 'mpileup', '-a', '-B', '-q', '20', '-Q', '20', '-f', fa, '-l', bed, '-r',
                            f'{chrom}:{positions[0]}-{positions[-1]}', '-b', lst], capture_output=True, text=True)
    assert q.returncode == 0, q.stderr[-800:]
    out = {p: np.zeros((len(bams), 4), np.int64) for p in positions}
    for line in q.stdout.splitlines():
        f = line.split('\t')
        p, ref = int(f[1]), f[2].upper()
        if p not in out:
            continue
        for k in range(len(bams)):
            b, i = f[4 + 3 * k], 0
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
                if ch in '.,' and ref in 'ACGT':
                    out[p][k, 'ACGT'.index(ref)] += 1
                elif ch.upper() in 'ACGT':
                    out[p][k, 'ACGT'.index(ch.upper())] += 1
                i += 1
    return out


def diag_snps():
    """Per-SNP |dp| for In(3R)A from the genotype dosages (script 59 rule)."""
    samples = [s.strip() for s in open(os.path.join(P, 'genotypes/snp/samples.txt'))]
    S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run')
    F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
    F = F[F.inversion == '3 70.69-77.06'].set_index('run')
    main = set(S.index[S.in_main])
    der = np.array([s in main and F.loc[s, 'final_call'] == 'ref/ref' for s in samples])
    anc = np.array([s in main and F.loc[s, 'final_call'] == 'alt/alt' for s in samples])
    pos, G = [], []
    with gzip.open(os.path.join(P, 'genotypes/snp/inv_3R70.dos.gz'), 'rt') as fh:
        for line in fh:
            p, g = line.split()
            p = int(p)
            if not (INNER[0] < p <= INNER[0] + 60_000 or INNER[1] - 60_000 <= p < INNER[1]):
                continue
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
    D['junction'] = np.where(D.ru_pos < 20_000_000, 'C-D', 'A-B')
    D['dist'] = np.where(D.junction == 'C-D', D.ru_pos - INNER[0], INNER[1] - D.ru_pos)
    D = D[(D.n_der >= 5) & (D.n_anc >= 5) & (D.dp >= 0.9)].reset_index(drop=True)
    return D, F


def main():
    t0 = time.time()
    log(f'DsuzINV script 60. primer3-py {primer3.__version__}; numpy {np.__version__}; pandas '
        f'{pd.__version__}; python {sys.version.split()[0]}; samtools {s56.SAMT}')
    iso = s29.read_fasta(s56.ASM['IsoJpt1.0'])
    ru = s29.read_fasta(s56.ASM['RU_1.0'])
    REF = {'IsoJpt1.0': iso, 'RU_1.0': ru}
    s56.REFSTR = REF
    masked = ''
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

    # existing primers
    old = pd.read_csv(os.path.join(RES, 'DsuzINV_pcr_final_primers.tsv'), sep='\t')
    EX = {r['name']: dict(name=r['name'], seq=r.seq, len=len(r.seq), set='existing', orient=r.orient, ref=r.ref,
                          chrom=r.chrom, start=int(r.start), end=int(r.end), check_class=r.check_class,
                          tm=s56.tm(r.seq), gc=s56.gc(r.seq))
          for _, r in old.iterrows() if r['name'] in ('3_707_A', '3_707_B', '3_707_C2', '3_707_D', '3_707_A2',
                                                      '3_707_B2', 'CTL_F', 'CTL_R1k')}
    for nm, site in (('3_707_B', AB['B']), ('3_707_D', CD['D'])):
        assert r3[site - 1:site - 1 + EX[nm]['len']] == EX[nm]['seq'], nm
    assert rc(r3[AB['A_end'] - EX['3_707_A']['len']:AB['A_end']]) == EX['3_707_A']['seq']
    assert rc(r3[CD['C2_end'] - EX['3_707_C2']['len']:CD['C2_end']]) == EX['3_707_C2']['seq']

    cand = []

    def add(rec):
        rec['id'] = len(cand)
        sref = REF[rec['ref']][rec['chrom']][rec['start'] - 1:rec['end']]
        assert (sref == rec['seq']) if rec['orient'] == 'forward' else (rc(sref) == rec['seq']), rec
        cand.append(rec)
        return rec

    # ---------------- 1. arm primer T: reverse primers in the outer part of arm1 (both junctions)
    for jn, J in (('A-B', AB), ('C-D', CD)):
        a = J['arm1'][0] - 1                                   # 0-based arm start
        s0 = a - 400
        tmpl = r3[s0:a + 900]
        got = s56.p3_single(tmpl, (400 + 30, 400 + 450), False, [], 80)
        for x in got:
            st = s0 + x['off'] + 1
            add(dict(set='T', slot='3_707_T', orient='reverse', ref='RU_1.0', chrom=CH, start=st,
                     end=st + x['len'] - 1, seq=x['seq'], len=x['len'], tm=x['tm'], gc=x['gc'],
                     p3_penalty=x['p3_penalty'], arm_offset=st - J['arm1'][0] + 1, design_jx=jn))
    # ---------------- 2. D3: forward flank primer before arm1 of the C-D junction
    a, b = 16_298_450, 16_299_120          # run 1 used 16,298,950-16,299,310 (no candidate passed)
    s0 = a - 1500
    tmpl = r3[s0 - 1:b + 1500]
    got = s56.p3_single(tmpl, (a - s0, b - s0), True, soft_excl(s0 - 1, b + 1500), 60)
    for x in got:
        st = s0 + x['off']
        add(dict(set='N', slot='3_707_D3', orient='forward', ref='RU_1.0', chrom=CH, start=st, end=st + x['len'] - 1,
                 seq=x['seq'], len=x['len'], tm=x['tm'], gc=x['gc'], p3_penalty=x['p3_penalty'],
                 dist_arm=CD['arm1'][0] - (st + x['len'] - 1)))
    # ---------------- 3. SNP clusters and amplicon pairs
    D, FG = diag_snps()
    log(f'\nDiagnostic SNPs (|dp| >= 0.9) within 60 kb inside a junction: {len(D)} '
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
        g.update(PRIMER_PRODUCT_SIZE_RANGE=[[400, 750]], PRIMER_NUM_RETURN=8)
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
        if c['set'] != 'T':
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
    SITES, SC, SCDIV, SNPB, GLEN = {}, defaultdict(dict), defaultdict(dict), defaultdict(dict), {}
    AMPSEQ = {}
    for an, path in s56.ASM.items():
        t1 = time.time()
        G = iso if an == 'IsoJpt1.0' else (ru if an == 'RU_1.0' else s29.read_fasta(path))
        hits = s56.scan_genome(G, seeds)
        SITES[an] = {s: s56.sites_for(s, G, hits) for s in useqs}
        for c in cand:
            if c['set'] == 'T':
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

    # ---------------- choose T
    FL = {k: EX[k] for k in ('3_707_A', '3_707_B', '3_707_C2', '3_707_D', '3_707_A2', '3_707_B2')}
    want = {('3_707_B', 'T'): 'A-B', ('T', '3_707_A'): 'A-B', ('3_707_D', 'T'): 'C-D', ('T', '3_707_C2'): 'C-D'}
    trows = []
    for c in [c for c in cand if c['set'] == 'T']:
        if any(SITES[an][c['seq']] is None for an in s56.ASM):
            continue
        T = dict(c, name='T')
        rec = dict(id=c['id'], seq=c['seq'], arm_offset=c['arm_offset'], design_jx=c['design_jx'], self3=c['self3'],
                   homodimer_dg=c['homodimer_dg'], p3_penalty=c['p3_penalty'],
                   n_sites_RU=len(SITES['RU_1.0'][c['seq']]),
                   n_exact_RU=sum(1 for s in SITES['RU_1.0'][c['seq']] if s[3] == 0))
        der_ok, anc_bad, tt, ru_mm = 0, 0, 0, []
        for an in s56.ASM:
            pr = products(an, list(FL.values()) + [T])
            for (p1, p2), jx in want.items():
                hit = [p for p in pr if {p['fwd'], p['rev']} == {p1, p2} and p['size'] <= 2500]
                if an in DER_JX[jx]:
                    der_ok += bool(hit)
                    rec[f'{an}|{p1}+{p2}'] = '/'.join(str(p['size']) for p in hit) or '-'
                if an == 'RU_1.0':
                    ru_mm += [p['mm_fwd'] if p['fwd'] == 'T' else p['mm_rev'] for p in hit]
            if an in ANC_ONLY:
                anc_bad += sum(1 for p in pr if 'T' in (p['fwd'], p['rev']))
            tt += sum(1 for p in pr if p['fwd'] == 'T' and p['rev'] == 'T' and p['size'] <= 3000)
        rec.update(der_ok=der_ok, der_max=sum(2 * len(v) for v in DER_JX.values()), anc_products=anc_bad,
                   TT_le3kb=tt, ru_mm=max(ru_mm) if ru_mm else 9,
                   ru_exact4=all(rec.get(f'RU_1.0|{a}+{b}', '-') != '-' for a, b in want) and max(ru_mm or [9]) == 0)
        trows.append(rec)
    TR = pd.DataFrame(trows)
    TR['ok'] = (TR.ru_exact4 & (TR.anc_products == 0) & (TR.self3 <= 4) & (TR.homodimer_dg > DG_MIN))
    TR = TR.sort_values(['ok', 'der_ok', 'TT_le3kb', 'n_sites_RU', 'p3_penalty'],
                        ascending=[False, False, True, True, True]).reset_index(drop=True)
    log(f'\n== T candidates: {len(TR)} with <= {s56.MAXHITS} seed hits; passing RU/ancestral/dimer rules {int(TR.ok.sum())}')
    log(TR[['seq', 'arm_offset', 'design_jx', 'ok', 'der_ok', 'der_max', 'anc_products', 'TT_le3kb', 'n_sites_RU',
            'n_exact_RU', 'self3', 'homodimer_dg']].head(12).to_string(index=False))
    tbest = cand[int(TR.id[0])]
    tbest['name'] = '3_707_T'
    assert bool(TR.ok[0]), 'no T candidate passes'

    # ---------------- choose D3
    final = {'3_707_T': tbest}

    def ok_asm(c):
        ex = {an: (sum(1 for s in SITES[an][c['seq']] if s[3] == 0) if SITES[an][c['seq']] is not None else 99)
              for an in s56.ASM}
        ns = {an: (len(SITES[an][c['seq']]) if SITES[an][c['seq']] is not None else 9999) for an in s56.ASM}
        d3p5 = any(any(any(dd <= 5 for dd, _ in s[3]) for s in v) for v in SC[c['id']].values() if v)
        # WT3_pri carries both In(3R)A arrangements next to the junctions (two copies of these regions)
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

    d3s = [c for c in cand if c['slot'] == '3_707_D3']
    d3s.sort(key=lambda c: (not ok_asm(c), c['p3_penalty']))
    win, chk = None, 0
    for c in d3s:
        if not ok_asm(c) or chk >= 10:
            continue
        if any(primer3.calc_heterodimer(c['seq'], o).dg / 1000 <= DG_MIN for o in (tbest['seq'], EX['3_707_B']['seq'])):
            continue
        c.update(s56.read_check(c))
        c['check_class'] = s56.classify(c, SC[c['id']])
        chk += 1
        if c['check_class'] == 'strict':
            win = c
            break
        if c['check_class'] == 'relaxed' and win is None:
            win = c
    pd.DataFrame([{k_: c.get(k_, '') for k_ in ('seq', 'start', 'end', 'p3_penalty', 'dist_arm', 'check_class',
                                                 'fly_assessable', 'fly_var_any', 'fly_var_3p5', 'fly_freq_max',
                                                 'read_detail')} | {'ok_asm': ok_asm(c), 'asm': asm_detail(c)}
                  for c in d3s]).to_csv(OUT + '_D3_candidates.tsv', sep='\t', index=False)
    log(f'\n== D3 candidates {len(d3s)}, pass assembly rules {sum(ok_asm(c) for c in d3s)}, read-checked {chk}; '
        f'chosen: ' + (f"{win['seq']} ({win['check_class']}, {win['dist_arm']} nt before arm1)" if win else 'NONE'))
    if win:
        win['name'] = '3_707_D3'
        final['3_707_D3'] = win

    # ---------------- SNP alleles, reads, assemblies
    flies = s56.LABREF
    runs = [os.path.basename(b).replace('.bam', '') for b in flies]
    cls = np.array([FG.final_call.get(r, 'none') if r in FG.index else 'none' for r in runs])
    cnt = {}
    for jx in ('A-B', 'C-D'):
        ps = sorted({p for pr in pairs if pr['junction'] == jx for p in pr['snps']})
        if ps:
            cnt.update(counts_at(s56.LABREF_FA, flies, CH, ps))
    srows = []
    for p in snp_all:
        c = cnt[p]
        der_b = r3[p - 1]
        anc_tot = c[cls == 'alt/alt'].sum(0)
        oth = [(anc_tot[i], b) for i, b in enumerate('ACGT') if b != der_b]
        n_anc_b, anc_b = max(oth)
        rec = dict(ru_pos=p, der_allele=der_b, anc_allele=anc_b,
                   anc_major_frac=round(n_anc_b / max(anc_tot.sum(), 1), 3))
        ia, idd = 'ACGT'.index(anc_b), 'ACGT'.index(der_b)
        for lab, key in (('alt/alt', 'anc_hom'), ('ref/alt', 'het'), ('ref/ref', 'der_hom')):
            m = cls == lab
            tot = c[m][:, [ia, idd]].sum()
            rec[f'derfrac_{key}'] = round(c[m][:, idd].sum() / tot, 3) if tot else np.nan
            rec[f'n_{key}'] = int(m.sum())
        rec['asm'] = ' '.join(f'{an}:{SNPB[p].get(an) or "-"}' for an in s56.ASM)
        a_ok = [an for an in SNP_ANC_ASM if SNPB[p].get(an)]
        d_ok = [an for an in SNP_DER_ASM if SNPB[p].get(an)]
        rec['concordant'] = bool('Yantai' in a_ok and len(d_ok) >= 3 and all(SNPB[p][an] == anc_b for an in a_ok)
                                 and all(SNPB[p][an] == der_b for an in d_ok))
        drow = D[D.ru_pos == p].iloc[0]
        rec.update(dp=round(drow.dp, 3), junction=drow.junction, dist_bp=int(drow.dist))
        srows.append(rec)
    SN = pd.DataFrame(srows).set_index('ru_pos')
    # Chengdu: lift to IsoJpt1.0 by unique 30-nt flanks within the In(3R)A region
    reg0 = 70_300_000
    reg = iso[ISO_CH][reg0:77_500_000]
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
    lifted = SN[SN.iso_pos.notna()]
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
        f'lifted to IsoJpt1.0 {int(SN.iso_pos.notna().sum())}')

    # ---------------- choose SNP amplicons: per junction the best two, >= 5 kb apart
    PR = pd.DataFrame(pairs)
    chosen = []
    for jx in ('A-B', 'C-D'):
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
                nmax = 2 if an == 'WT3_pri' else 1
                if amp is None or not 1 <= len(amp) <= nmax or len(fr) != len(amp) or \
                        any(abs(x[0] - PR.ru_size[pi]) > 60 for x in fr):
                    okp = False
            if not okp:
                continue
            nfilt['products'] += 1
            good = [p for p in PR.snps[pi] if SN.concordant.get(p, False)]
            china = [p for p in good if not (SN.derfrac_chengdu.get(p, np.nan) > 0.05)]
            if good:
                nfilt['concordant SNP'] += 1
            scored.append((len(china), len(good), -PR.dist_kb[pi], -PR.pair_penalty[pi], pi, good))
        scored.sort(reverse=True)
        log(f'  {jx} amplicon filters: ' + ', '.join(f'{k} {v}' for k, v in nfilt.items()))
        n = 0
        for _, ng, _, _, pi, good in scored:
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
    for i, ch in enumerate(chosen, 1):
        pi = ch['pair']
        f, rv = cand[PR.F[pi]], cand[PR.R[pi]]
        nm = f'3_707_S{i}'
        f['name'], rv['name'] = nm + 'F', nm + 'R'
        final[nm + 'F'], final[nm + 'R'] = f, rv
        der_amp = r3[f['start'] - 1:rv['end']]
        yant = [x for x in AMPSEQ[('Yantai', pi)] if x[2] == 'FR'][0][1]
        snps_in = PR.snps[pi]
        # enzymes whose site is created or destroyed by a concordant diagnostic SNP (script 58 rule, one SNP at a time:
        # synthetic ancestral amplicon = RU_1.0 amplicon with the ancestral base at that SNP); the Yantai amplicon is
        # digested in silico as a check
        enz = []
        for p in snps_in:
            if not SN.concordant[p]:
                continue
            si = p - f['start']
            assert der_amp[si] == SN.der_allele[p]
            anc_syn = der_amp[:si] + SN.anc_allele[p] + der_amp[si + 1:]
            for o in s58.rflp_options(anc_syn, der_amp, si):
                ys = s58.fragments(len(yant), s58.enzyme_sites(yant, o['enzyme']), len(o['site']))
                enz.append(dict(o, snp=p, pos=si + 1, yantai=ys))
        enz.sort(key=lambda o: (not o['common'], o['n_const'] != 1, o['n_const'] > 1, -o['min_new']))
        rel = [(p - f['start'] + 1) for p in snps_in]
        amp_rows.append(dict(name=nm, junction=PR.junction[pi], dist_kb=PR.dist_kb[pi], F=f['seq'], R=rv['seq'],
                             ru_start=f['start'], ru_end=rv['end'], size_RU=len(der_amp), size_Yantai=len(yant),
                             snps=','.join(map(str, snps_in)), snp_pos_in_amplicon=','.join(map(str, rel)),
                             der_alleles=''.join(SN.der_allele[p] for p in snps_in),
                             anc_alleles=''.join(SN.anc_allele[p] for p in snps_in),
                             concordant=','.join('y' if SN.concordant[p] else 'n' for p in snps_in),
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
            f"derived {r.der_alleles} / ancestral {r.anc_alleles}; concordant {r.concordant}; |dp| {r.dp}; "
            f"read-out: {r.enzyme}; other enzymes: {r.alt_enzymes}")
    for p in sorted({int(x) for s in AM.snps for x in s.split(',')}):
        r = SN.loc[p]
        log(f'    SNP {p:,}: der {r.der_allele} anc {r.anc_allele} (major {r.anc_major_frac}); derived-allele read '
            f'fraction anc/anc {r.derfrac_anc_hom} (n {r.n_anc_hom}), het {r.derfrac_het} (n {r.n_het}), der/der '
            f'{r.derfrac_der_hom} (n {r.n_der_hom}), Chengdu {r.get("derfrac_chengdu", np.nan)}; {r.asm}')

    # ---------------- reactions in every assembly
    for k in ('3_707_A', '3_707_B', '3_707_C2', 'CTL_F', 'CTL_R1k') + (() if '3_707_D3' in final else ('3_707_D',)):
        final.setdefault(k, EX[k])
    RX = [('R1a', '3_707_A', '3_707_C2', 'ancestral', 'A-C2 ancestral junction'),
          ('R1b', '3_707_B', '3_707_D3', 'ancestral', 'B-D ancestral junction (short)'),
          ('R2a', '3_707_B', '3_707_T', 'derived', 'A-B derived junction, B side'),
          ('R2b', '3_707_T', '3_707_A', 'derived', 'A-B derived junction, A side'),
          ('R2c', '3_707_D3', '3_707_T', 'derived', 'C-D derived junction, D side'),
          ('R2d', '3_707_T', '3_707_C2', 'derived', 'C-D derived junction, C side'),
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
    piv = RXT.pivot(index='reaction', columns='assembly', values='size').reindex([r[0] for r in RX])
    log('\n== Reactions: intended product (bp) per assembly')
    log(piv[list(s56.ASM)].to_string())
    oth = RXT[RXT.other_products != '']
    log('\nOther products (any primer orientation, <= 20 kb):')
    for _, r in oth.iterrows():
        log(f'  {r.reaction} {r.assembly}: {r.other_products}')
    # multiplex check: R1a + CTL in one tube
    for an in MAIN5:
        pr = products(an, [dict(final[k], name=k) for k in ('3_707_A', '3_707_C2', 'CTL_F', 'CTL_R1k')])
        log(f'  tube R1a+CTL, {an}: ' + ', '.join(f"{p['fwd']}+{p['rev']} {p['size']}" for p in pr))

    # ---------------- outputs
    for c in final.values():
        if c.get('set') in ('T', 'N', 'S') and 'asm_detail' not in c:
            c['asm_detail'] = asm_detail(c) if c['set'] != 'T' else ''
        c['n_sites'] = ' '.join(f"{an}:{len(SITES[an][c['seq']]) if SITES[an][c['seq']] is not None else '>'}"
                                for an in s56.ASM)
        c['self3'] = s58.self3(c['seq'])
        c['homodimer_dg'] = round(primer3.calc_homodimer(c['seq']).dg / 1000, 2)
    keep = ['name', 'set', 'orient', 'seq', 'len', 'tm', 'gc', 'ref', 'chrom', 'start', 'end', 'check_class', 'self3',
            'homodimer_dg', 'asm_detail', 'n_sites', 'fly_assessable', 'fly_var_any', 'fly_var_3p5', 'fly_freq_max',
            'read_detail', 'arm_offset', 'dist_arm']
    FP = pd.DataFrame([{k_: c.get(k_, '') for k_ in keep} for c in final.values()])
    FP.to_csv(OUT + '_primers.tsv', sep='\t', index=False)
    RXT.to_csv(OUT + '_reactions.tsv', sep='\t', index=False)
    SN.reset_index().to_csv(OUT + '_snps.tsv', sep='\t', index=False)
    AM.to_csv(OUT + '_amplicons.tsv', sep='\t', index=False)
    TR.to_csv(OUT + '_T_candidates.tsv', sep='\t', index=False)
    log('\n== Final primers')
    log(FP[['name', 'seq', 'len', 'tm', 'check_class', 'self3', 'homodimer_dg']].to_string(index=False))
    names = list(final)
    worst = sorted(((round(primer3.calc_heterodimer(final[a]['seq'], final[b]['seq']).dg / 1000, 2), a, b)
                    for i, a in enumerate(names) for b in names[i + 1:]))[:6]
    log('Most stable heterodimers (kcal/mol): ' + '; '.join(f'{a}+{b} {g}' for g, a, b in worst))
    log(f'finished in {time.time() - t0:.0f} s')
    open(OUT + '.log', 'w').write('\n'.join(s56.LOG) + '\n')


if __name__ == '__main__':
    main()
