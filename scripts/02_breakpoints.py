#!/usr/bin/env python3
"""DsuzINV script 02: breakpoint evidence for the inversions. Outputs: Dsuz_inversions/results/DsuzINV_*.
Options: --part local (assembly + HiFi + regions, no pool genotyping needed; this is the part used in the paper) and
--geno (pool genotype table; geno3pool.inv.tsv = three-pool sites of script 01).

Breakpoint evidence for the nine D. suzukii candidate inversion regions (frequency scan,
scripts 110/110c), from the outputs of job script 127. Parts (default: all):

pool   Delly junction calls genotyped jointly in the four pools (sv_dsuz/geno.inv.tsv). Read support: split reads
       (RV of RR + RV) for PRECISE calls, discordant pairs (DV of DR + DV) otherwise; frequency of the inverted
       junction f = support / (support + reference reads), per pool. Candidates: major chromosome, >= 10 kb,
       >= 4 supporting reads over the four pools. The two junctions of one inversion (3to3 and 5to5) are paired
       when both ends lie within 5 kb. Repeat fraction +/- 500 bp around each breakpoint (RepeatMasker mask of
       IsoJpt1.0, masks_sites/Dsuz.npz). Tier 'robust' (fixed before looking at the regions): both junctions,
       both breakpoints < 50% repeat, length >= 100 kb, >= 10 supporting reads over the four pools and >= 2 in each
       of the two pools without the same-strand library artefact (JP-Sap, JP-Tok; JP-Kan 12.5% and JP-Sap2 4.1%
       same-strand pairs).
asm    IsoJpt1.0 against Dsuz_RU_1.0 (minimap2 asm5) and against RU_Dsub_v1.1 / RU_DBia_V1.1 (asm20), primary
       alignments >= 5 kb (RU1) or >= 1 kb (Dsub, Dbia) with mapping quality >= 20. Collinear segments with the
       rules of script 91 (gap 100 kb, segments >= 50 kb; >= 1 block instead of >= 3, because minimap2 alignments are long), in IsoJpt1.0 coordinates. An
       IsoJpt1.0-RU_1.0 inversion = a run of segments in the minority orientation of that target sequence, flanked
       on both sides by segments in the majority orientation. Polarization of each breakpoint x: collinear with
       the outgroup if x lies inside an outgroup segment with >= 100 kb on both sides; breakpoint if within 100 kb
       of an outgroup segment boundary; otherwise unassigned. Outgroups: D. subpulchrella (PROmer segments of
       script 91 and minimap2 segments) and D. biarmipes (minimap2 segments).
hifi   PacBio HiFi reads of the assembly line (SRR29552229, sv_dsuz/pb/IsoJap_hifi.bam). Identity check from the
       job log. Delly lr discovery calls. Direct read counts at each breakpoint pair (bp1 < bp2): inverted-junction
       reads = reads with one alignment within W = 5 kb of bp1 and another within W of bp2 on the opposite strand
       (mapping quality >= 20, primary or supplementary); spanning reads = an alignment covering bp +/- 1 kb.
regions  Per region: robust pool events whose breakpoints both lie within 1 Mb of the region edges and whose
       interval covers >= 50% of the region ('edge-matched'); chance level from 1,000 random placements of each
       region on its chromosome (seed 20261104); agreement of the per-pool junction frequency with the cluster MAF;
       HiFi counts, IsoJpt1.0-RU_1.0 inversions and existing synteny (script 128) at the same place.
Outputs: results/INV_Dsuz_*.tsv and results/INV_Dsuz_breakpoints.log.
Python: anaconda3/envs/jupyter-ml (pandas, numpy); samtools 1.21 (envs/te), bcftools (envs/sv).
"""
import argparse
import os
import re
import subprocess
from collections import defaultdict

import numpy as np
import pandas as pd

PRJ = '/ru-auth/local/home/lzhao/vscode_projects/suzukii'
RES = f'{PRJ}/results'                       # inputs from the manuscript project
OUT = f'{PRJ}/Dsuz_inversions/results'        # DsuzINV outputs
GENO = 'geno.inv.tsv'
QC = '/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC'
O = f'{QC}/sv_dsuz'
ST = f'{PRJ}/envs/te/bin/samtools'
BCF = f'{PRJ}/envs/sv/bin/bcftools'
HIFI = f'{O}/pb/IsoJap_hifi.bam'
MAJOR = ['NC_092080.1', 'NC_092081.1', 'NC_092082.1', 'NC_092084.1']
ARM = {'NC_092080.1': '2L', 'NC_092081.1': '2R', 'NC_092082.1': '3', 'NC_092084.1': 'X'}
LEN = {'NC_092080.1': 26_650_000, 'NC_092081.1': 24_272_511, 'NC_092082.1': 93_255_888, 'NC_092084.1': 32_723_399}
POOLS = ['JP-Kan', 'JP-Sap', 'JP-Sap2', 'JP-Tok']
CLEAN = ['JP-Sap', 'JP-Tok']
SEED = 20261104
TOL = 100_000
EDGE = 1_000_000
W = 5_000
LOG = []
os.environ.pop('LD_LIBRARY_PATH', None)


def P(*a):
    s = ' '.join(str(x) for x in a)
    LOG.append(s)
    print(s, flush=True)


def regions():
    R = pd.read_csv(f'{RES}/INV_Dsuz_synteny_existing.tsv', sep='\t')
    assert len(R) == 9
    cl = pd.read_csv(f'{RES}/INV_cluster_summary.tsv', sep='\t', keep_default_na=False)
    for p in POOLS:   # cluster MAF of each pool inside the region (unflagged clusters only)
        v = []
        for r in R.itertuples():
            c = cl[(cl['pool'] == p) & (cl['chrom'] == r.chrom) & (cl['start'] <= r.end) & (cl['end'] >= r.start)
                   & (cl['flag'] == '')]
            v.append(','.join(f'{x:.3f}' for x in sorted(set(c.band_maf))) if len(c) else '')
        R[f'maf_{p.replace("-", "_")}'] = v
    return R


# ------------------------------------------------------------------------------------------------ pool
def part_pool():
    P('== 1. Delly inversion junctions in the four D. suzukii pools (merged sites, joint genotyping)')
    P(f'genotype table: {GENO}')
    g = pd.read_csv(f'{O}/{GENO}', sep='\t')
    names = [re.sub(r'^#?\s*\[\d+\]', '', c) for c in g.columns]
    fixed = ['chrom', 'pos', 'end', 'id', 'filter', 'ct', 'pe', 'sr', 'precise', 'qual']
    samp = names[len(fixed):]
    assert len(samp) == 16, names
    snames = [s.split(':')[0] for s in samp[::4]]
    P('sample columns (BAM order JP-Kan, JP-Sap, JP-Sap2, JP-Tok):', snames)
    cols = fixed + [f'{p}_{k}' for p in POOLS for k in ('dr', 'dv', 'rr', 'rv')]
    g.columns = cols
    for c in cols[6:8] + cols[10:]:
        g[c] = pd.to_numeric(g[c], errors='coerce').fillna(0).astype(int)
    g['precise'] = g['precise'].astype(str).isin(['1', 'True'])
    g['length'] = g['end'] - g['pos']
    for p in POOLS:
        g[f'{p}_sup'] = np.where(g['precise'], g[f'{p}_rv'], g[f'{p}_dv'])
        g[f'{p}_ref'] = np.where(g['precise'], g[f'{p}_rr'], g[f'{p}_dr'])
        g[f'{p}_f'] = g[f'{p}_sup'] / (g[f'{p}_sup'] + g[f'{p}_ref']).clip(lower=1)
    g['sup_total'] = g[[f'{p}_sup' for p in POOLS]].sum(1)
    P(f'junction calls: {len(g)}; on major chromosomes and >= 10 kb: '
      f'{(g.chrom.isin(MAJOR) & (g.length >= 10_000)).sum()}')
    big = g[g.chrom.isin(MAJOR) & (g.length >= 10_000)]
    P('same-strand artefact check, calls >= 10 kb with >= 2 supporting reads in the pool / median f of those calls:')
    for p in POOLS:
        x = big[big[f'{p}_sup'] >= 2]
        P(f'  {p}: {len(x)} calls, median f {x[f"{p}_f"].median():.3f}')
    c = g[g.chrom.isin(MAJOR) & (g.length >= 10_000) & (g.sup_total >= 4)].copy()
    P(f'candidates (>= 4 supporting reads over the four pools): {len(c)}; >= 100 kb: {(c.length >= 100_000).sum()}')
    c['pair'] = ''
    a, b = c[c.ct == '3to3'], c[c.ct == '5to5']
    for i, r in a.iterrows():
        mm = b[(b.chrom == r.chrom) & ((b.pos - r.pos).abs() <= 5000) & ((b.end - r.end).abs() <= 5000)]
        if len(mm):
            c.loc[i, 'pair'] = ','.join(mm.id)
            for j in mm.index:
                c.loc[j, 'pair'] = (c.loc[j, 'pair'] + ',' if c.loc[j, 'pair'] else '') + r.id
    ms = np.load(f'{QC}/masks_sites/Dsuz.npz')
    rm = {ch: ms[f'{ch}|rm'] for ch in c.chrom.unique()}
    c['repeat_frac_max_bp'] = [max(rm[r.chrom][max(1, r.pos - 500):r.pos + 501].mean(),
                                   rm[r.chrom][max(1, r.end - 500):r.end + 501].mean()) for r in c.itertuples()]
    clean_ok = np.all([c[f'{p}_sup'] >= 2 for p in CLEAN], axis=0)
    c['tier'] = np.where((c.pair != '') & (c.repeat_frac_max_bp < 0.5) & (c.length >= 100_000) &
                         (c.sup_total >= 10) & clean_ok, 'robust', 'other')
    P(f'paired junction calls: {(c.pair != "").sum()}; robust junction calls: {(c.tier == "robust").sum()}')
    c = c.sort_values(['chrom', 'pos'])
    c.to_csv(f'{OUT}/DsuzINV_pool_candidates.tsv', sep='\t', index=False)
    rb = c[c.tier == 'robust']
    # one row per event (3to3 + 5to5): keep the 3to3 junction coordinates, sum nothing (report both)
    ev = []
    for _, r in rb[rb.ct == '3to3'].iterrows():
        mates = rb[(rb.ct == '5to5') & rb.id.isin(r['pair'].split(','))]
        if not len(mates):
            continue
        m = mates.iloc[0]      # if several 5to5 calls pair with this 3to3 call, the first (lowest position) is used
        d = dict(chrom=r.chrom, start=int(min(r.pos, m.pos)), end=int(max(r.end, m.end)), id_3to3=r.id, id_5to5=m.id,
                 n_5to5_mates=len(mates), length=int(max(r.end, m.end) - min(r.pos, m.pos)),
                 precise_3to3=r.precise, precise_5to5=m.precise,
                 repeat_frac=max(r.repeat_frac_max_bp, m.repeat_frac_max_bp))
        for p in POOLS:      # both junctions together
            d[f'{p}_sup'] = int(r[f'{p}_sup'] + m[f'{p}_sup'])
            d[f'{p}_ref'] = int(r[f'{p}_ref'] + m[f'{p}_ref'])
            d[f'{p}_f'] = d[f'{p}_sup'] / max(1, d[f'{p}_sup'] + d[f'{p}_ref'])
        ev.append(d)
    E = pd.DataFrame(ev)
    P(f'robust events (3to3 + 5to5 both robust): {len(E)}; per chromosome: '
      + (', '.join(f'{ARM[k]} {v}' for k, v in E.chrom.value_counts().items()) if len(E) else 'none'))
    if len(E):
        E['f_clean_mean'] = E[[f'{p}_f' for p in CLEAN]].mean(1)
        for p in ['JP-Kan', 'JP-Sap2']:
            ratio = (E[f'{p}_f'] / E['f_clean_mean'].clip(lower=1e-9)).median()
            P(f'  median f({p}) / mean f(JP-Sap, JP-Tok) over robust events: {ratio:.2f}')
    E.to_csv(f'{OUT}/DsuzINV_robust_events.tsv', sep='\t', index=False)
    return g, c, E


# ------------------------------------------------------------------------------------------------ asm
def chain(seg, gap, back=20_000):
    out, cur = [], None
    for s in seg.itertuples(index=False):
        if cur is not None and s.ori == cur['ori'] and s.rs - cur['re'] <= gap:
            if s.ori > 0:
                ok = s.qs >= cur['qe'] - back and s.qs - cur['qe'] <= gap
            else:
                ok = s.qe <= cur['qs'] + back and cur['qs'] - s.qe <= gap
            if ok:
                cur['re'] = max(cur['re'], s.re)
                cur['qs'], cur['qe'] = min(cur['qs'], s.qs), max(cur['qe'], s.qe)
                cur['n'] += s.n
                continue
        if cur is not None:
            out.append(cur)
        cur = dict(rs=s.rs, re=s.re, qs=s.qs, qe=s.qe, ori=s.ori, n=s.n)
    if cur is not None:
        out.append(cur)
    return pd.DataFrame(out)


def segments(blocks, gap=100_000, min_seg=50_000, min_n=1):
    """min_n: minimum number of alignment blocks per segment (3 for short PROmer blocks in script 91; 1 for
    minimap2 assembly alignments, which are long)."""
    s = blocks[['rs', 're', 'qs', 'qe', 'ori']].assign(n=1).sort_values('rs')
    s = chain(s, gap)
    while True:
        keep = s[((s.re - s.rs) >= min_seg) & (s.n >= min_n)].sort_values('rs')
        new = chain(keep, gap * 5)
        if len(new) == len(keep):
            return new
        s = new


def paf_segments(name, min_len):
    """IsoJpt1.0 is the minimap2 query: rs/re = IsoJpt coordinates (PAF cols 3-4), qs/qe = target coordinates."""
    t = pd.read_csv(f'{O}/asm/IsoJpt_vs_{name}.paf', sep='\t', header=None, usecols=range(12),
                    names=['iso', 'ilen', 'rs', 're', 'strand', 'tgt', 'tlen', 'qs', 'qe', 'nm', 'alen', 'mapq'])
    t = t[(t.mapq >= 20) & (t.alen >= min_len) & t.iso.isin(MAJOR)]
    t['ori'] = np.where(t.strand == '+', 1, -1)
    rows = []
    for (iso, tgt), b in t.groupby(['iso', 'tgt']):
        if b.alen.sum() < 1_000_000:
            continue
        s = segments(b)
        if not len(s):
            continue
        s['iso'], s['tgt'] = iso, tgt
        rows.append(s)
    S = pd.concat(rows, ignore_index=True)
    return t, S


def outgroup_status(S, chrom, x):
    s = S[S.iso == chrom] if 'iso' in S else S
    if ((s.rs <= x - TOL) & (s.re >= x + TOL)).any():
        return 'collinear'
    b = np.concatenate([s.rs.values, s.re.values])
    if len(b) and np.min(np.abs(b - x)) <= TOL:
        return 'breakpoint'
    return 'unassigned'


def part_asm():
    P('\n== 3. IsoJpt1.0 against Dsuz_RU_1.0 (strain WT10), polarized with D. subpulchrella and D. biarmipes')
    t, S = paf_segments('RU1', 5_000)
    P(f'RU_1.0: {len(t)} alignments >= 5 kb, MAPQ >= 20 on IsoJpt1.0 major chromosomes; '
      f'{len(S)} collinear segments on {S.groupby(["iso", "tgt"]).ngroups} chromosome-target pairs')
    for iso, g in S.groupby('iso'):
        P(f'  {ARM[iso]}: segment span {((g.re - g.rs).sum()) / 1e6:.1f} Mb of {LEN[iso] / 1e6:.1f} Mb; targets '
          + ', '.join(f'{k} {v / 1e6:.1f} Mb' for k, v in (g.assign(L=g.re - g.rs).groupby('tgt').L.sum()
                                                           .sort_values(ascending=False).items())))
    _, SD = paf_segments('Dsub', 1_000)
    _, SB = paf_segments('Dbia', 1_000)
    SEG = pd.read_csv(f'{RES}/synteny_segments.tsv', sep='\t')
    SP = SEG[(SEG['params'] == 'main') & (SEG['comp'] == 'Dsuz_vs_Dsub')].rename(columns={'ref': 'iso'})
    P(f'outgroup segments: Dsub minimap2 {len(SD)}, Dsub PROmer {len(SP)}, Dbia minimap2 {len(SB)}; '
      f'span Dsub minimap2 {(SD.re - SD.rs).sum() / 1e6:.0f} Mb, Dbia minimap2 {(SB.re - SB.rs).sum() / 1e6:.0f} Mb')
    inv = []
    for (iso, tgt), g in S.groupby(['iso', 'tgt']):
        g = g.sort_values('rs').reset_index(drop=True)
        major = 1 if (g.re - g.rs)[g.ori > 0].sum() >= (g.re - g.rs)[g.ori < 0].sum() else -1
        i = 0
        while i < len(g):
            if g.ori[i] != major:
                j = i
                while j + 1 < len(g) and g.ori[j + 1] != major:
                    j += 1
                if i > 0 and j < len(g) - 1:
                    bp1, bp2 = (g.re[i - 1] + g.rs[i]) / 2, (g.re[j] + g.rs[j + 1]) / 2
                    d = dict(chrom=iso, target=tgt, inv_start=int(g.rs[i]), inv_end=int(g.re[j]),
                             bp1=int(bp1), bp2=int(bp2), bp1_gap_kb=round((g.rs[i] - g.re[i - 1]) / 1e3, 1),
                             bp2_gap_kb=round((g.rs[j + 1] - g.re[j]) / 1e3, 1), length=int(g.re[j] - g.rs[i]))
                    for nm, X in (('Dsub_promer', SP), ('Dsub_mm2', SD), ('Dbia_mm2', SB)):
                        d[f'{nm}_bp1'] = outgroup_status(X, iso, bp1)
                        d[f'{nm}_bp2'] = outgroup_status(X, iso, bp2)
                    inv.append(d)
                i = j + 1
            else:
                i += 1
    I = pd.DataFrame(inv)

    def verdict(r):
        st = [r.Dsub_promer_bp1, r.Dsub_promer_bp2, r.Dsub_mm2_bp1, r.Dsub_mm2_bp2, r.Dbia_mm2_bp1, r.Dbia_mm2_bp2]
        if 'breakpoint' not in st and st.count('collinear') >= 3 and \
                'collinear' in (r.Dsub_promer_bp1, r.Dsub_mm2_bp1) and 'collinear' in (r.Dsub_promer_bp2, r.Dsub_mm2_bp2):
            return 'IsoJpt ancestral-like (RU_1.0 derived or RU_1.0 assembly error)'
        if 'collinear' not in st and st.count('breakpoint') >= 3:
            return 'IsoJpt derived-like (outgroups break at the same place)'
        return 'unresolved'
    if len(I):
        I['polarity'] = [verdict(r) for r in I.itertuples()]
        I = I.sort_values(['chrom', 'bp1'])
    P(f'IsoJpt1.0-RU_1.0 inversions (minority-orientation runs flanked by majority segments): {len(I)}')
    for r in I.itertuples():
        P(f'  {ARM[r.chrom]} {r.bp1 / 1e6:.3f}-{r.bp2 / 1e6:.3f} Mb ({r.length / 1e6:.2f} Mb; target {r.target}; '
          f'unaligned gap at bp1/bp2 {r.bp1_gap_kb}/{r.bp2_gap_kb} kb); {r.polarity}')
    I.to_csv(f'{OUT}/DsuzINV_assembly_inversions.tsv', sep='\t', index=False)
    S.to_csv(f'{OUT}/DsuzINV_IsoJpt_vs_RU1_segments.tsv', sep='\t', index=False)
    return I


# ------------------------------------------------------------------------------------------------ hifi
def cigar_reflen(c):
    return sum(int(n) for n, op in re.findall(r'(\d+)([MDN=X])', c))


def hifi_alignments(chrom, lo, hi):
    """All primary/supplementary alignments (MAPQ >= 20) overlapping chrom:lo-hi, with the read's SA alignments."""
    out = subprocess.run([ST, 'view', '-q', '20', '-F', '0x104', HIFI, f'{chrom}:{max(1, int(lo))}-{int(hi)}'],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    reads = defaultdict(list)
    for line in out:
        f = line.split('\t')
        flag, pos, cig = int(f[1]), int(f[3]), f[5]
        alns = [(f[2], pos, pos + cigar_reflen(cig), '-' if flag & 16 else '+')]
        for tag in f[11:]:
            if tag.startswith('SA:Z:'):
                for sa in tag[5:].strip(';').split(';'):
                    rn, sp, strand, sc, mq, _ = sa.split(',')
                    if int(mq) >= 20:
                        alns.append((rn, int(sp), int(sp) + cigar_reflen(sc), strand))
        reads[f[0]].extend(alns)
    return reads


def hifi_counts(chrom, bp1, bp2):
    r1 = hifi_alignments(chrom, bp1 - W, bp1 + W)
    r2 = hifi_alignments(chrom, bp2 - W, bp2 + W)
    junction = 0
    for q in set(r1) | set(r2):
        al = set(r1.get(q, []) + r2.get(q, []))
        a1 = [a for a in al if a[0] == chrom and a[1] <= bp1 + W and a[2] >= bp1 - W]
        a2 = [a for a in al if a[0] == chrom and a[1] <= bp2 + W and a[2] >= bp2 - W]
        if any(x[3] != y[3] for x in a1 for y in a2 if x != y):
            junction += 1

    def span(reads, bp):
        return sum(any(a[0] == chrom and a[1] <= bp - 1000 and a[2] >= bp + 1000 for a in al) for al in reads.values())
    s1, s2 = span(r1, bp1), span(r2, bp2)
    return dict(hifi_junction_reads=junction, hifi_span_bp1=s1, hifi_span_bp2=s2,
                hifi_f=round(junction / max(1, junction + (s1 + s2) / 2), 3))


def part_hifi():
    P('\n== 4. PacBio HiFi reads of the assembly line (SRR29552229)')
    lg = sorted(f for f in os.listdir(f'{PRJ}/logs') if f.startswith('127_dsuz_inv.') and f.endswith('.out'))[-1]
    txt = open(f'{PRJ}/logs/{lg}').read()
    m = re.search(r'identity check.*?\n((?:\s*\d+ \S+\n)+)', txt)
    P('identity check (2L 5-7 Mb, variant genotypes QUAL >= 30):', m.group(1).split('\n') if m else 'not found')
    fl = open(f'{O}/pb/IsoJap_hifi.flagstat').read().splitlines()
    P('HiFi BAM:', '; '.join(x for x in fl if 'primary' in x and ('mapped' in x or x.endswith('primary'))))
    hdr = subprocess.run([BCF, 'view', '-h', f'{O}/pb/IsoJap_hifi.inv.bcf'], capture_output=True, text=True,
                         check=True).stdout
    fmt = [k for k in ('GT', 'DR', 'DV', 'RR', 'RV') if f'##FORMAT=<ID={k},' in hdr]
    q = '%CHROM\t%POS\t%INFO/END\t%ID\t%FILTER\t%INFO/CT\t%QUAL[\t' + '\t'.join(f'%{k}' for k in fmt) + ']\n'
    L = subprocess.run([BCF, 'query', '-f', q, f'{O}/pb/IsoJap_hifi.inv.bcf'], capture_output=True, text=True,
                       check=True).stdout.splitlines()
    H = pd.DataFrame([x.split('\t') for x in L], columns=['chrom', 'pos', 'end', 'id', 'filter', 'ct', 'qual'] + fmt)
    for k in ['pos', 'end'] + [k for k in fmt if k != 'GT']:
        H[k] = pd.to_numeric(H[k], errors='coerce')
    H['length'] = H.end - H.pos
    Hb = H[H.chrom.isin(MAJOR) & (H.length >= 10_000)].copy()
    if 'DV' in fmt and 'RV' in fmt:
        Hb['alt'] = Hb[['DV', 'RV']].max(1)
        Hb['refr'] = Hb[['DR', 'RR']].max(1)
        Hb['f'] = Hb.alt / (Hb.alt + Hb.refr).clip(lower=1)
    P(f'Delly lr inversion calls: {len(H)}; on major chromosomes and >= 10 kb: {len(Hb)} '
      f'(PASS {(Hb["filter"] == "PASS").sum()})')
    Hb.to_csv(f'{OUT}/DsuzINV_hifi_delly_calls.tsv', sep='\t', index=False)
    return Hb


# ------------------------------------------------------------------------------------------------ regions
def part_regions(R, E, I, Hb):
    P('\n== Regions: breakpoint evidence for the nine frequency-scan regions')
    rng = np.random.default_rng(SEED)

    def matched(ev, chrom, s, e):
        x = ev[ev.chrom == chrom]
        ov = (np.minimum(x.end, e) - np.maximum(x.start, s)).clip(lower=0)
        return x[((x.start - s).abs() <= EDGE) & ((x.end - e).abs() <= EDGE) & (ov >= 0.5 * (e - s))]
    rows = []
    for r in R.itertuples():
        L = r.end - r.start
        m = matched(E, r.chrom, r.start, r.end) if len(E) else pd.DataFrame()
        null = [len(matched(E, r.chrom, s0, s0 + L)) > 0 if len(E) else False
                for s0 in rng.integers(1, LEN[r.chrom] - L, 1000)]
        d = dict(region=r.region, maf_band=f'{r.maf_lo:.3f}-{r.maf_hi:.3f}', n_edge_matched=len(m),
                 chance_any_edge_matched=round(float(np.mean(null)), 3))
        if len(m):
            best = m.assign(dist=(m.start - r.start).abs() + (m.end - r.end).abs()).sort_values('dist').iloc[0]
            d.update(event=f'{best.start / 1e6:.3f}-{best.end / 1e6:.3f}', event_length_Mb=round(best.length / 1e6, 2),
                     **{f'f_{p}': round(best[f'{p}_f'], 3) for p in POOLS},
                     **{f'sup_{p}': int(best[f'{p}_sup']) for p in POOLS},
                     **{f'maf_cluster_{p}': getattr(r, f'maf_{p.replace("-", "_")}') for p in POOLS})
            d.update(hifi_counts(r.chrom, int(best.start), int(best.end)))
            hb = Hb[(Hb.chrom == r.chrom) & ((Hb.pos - best.start).abs() <= 50_000) & ((Hb.end - best.end).abs() <= 50_000)]
            d['hifi_delly_calls_same_event'] = len(hb)
        ii = I[(I.chrom == r.chrom) & (I.bp1 <= r.end + EDGE) & (I.bp2 >= r.start - EDGE)] if len(I) else I
        d['IsoJpt_RU1_inversions_near'] = ';'.join(f'{x.bp1 / 1e6:.2f}-{x.bp2 / 1e6:.2f} ({x.polarity.split(" (")[0]})'
                                                   for x in ii.itertuples()) if len(ii) else ''
        hh = Hb[(Hb.chrom == r.chrom) & (Hb.pos <= r.end + EDGE) & (Hb.end >= r.start - EDGE) & (Hb.length >= 100_000)]
        d['hifi_delly_calls_100kb_near'] = len(hh)
        d['synteny_edges_matched'] = int(r.left_match) + int(r.right_match)
        rows.append(d)
    T = pd.DataFrame(rows)
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 60)
    P(T.to_string(index=False))
    T.to_csv(f'{OUT}/DsuzINV_regions.tsv', sep='\t', index=False)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='all', choices=['all', 'pool', 'asm', 'hifi', 'local'])
    ap.add_argument('--geno', default='geno.inv.tsv', help='pool genotype table in sv_dsuz/')
    a = ap.parse_args()
    global GENO
    GENO = a.geno
    R = regions()
    if a.part == 'local':     # no pool genotypes: assembly comparison, HiFi calls, per-region summary
        I = part_asm()
        Hb = part_hifi()
        part_regions(R, pd.DataFrame(), I, Hb)
        rows = [dict(source='IsoJpt_vs_RU1', chrom=r.chrom, bp1=r.bp1, bp2=r.bp2, polarity=r.polarity,
                     **hifi_counts(r.chrom, r.bp1, r.bp2)) for r in I.itertuples()]
        pd.DataFrame(rows).to_csv(f'{OUT}/DsuzINV_hifi_counts_local.tsv', sep='\t', index=False)
        open(f'{OUT}/DsuzINV_local.log', 'w').write('\n'.join(LOG) + '\n')
        return
    if a.part == 'asm':
        part_asm(); return
    if a.part == 'pool':
        part_pool(); return
    if a.part == 'hifi':
        part_hifi(); return
    g, c, E = part_pool()
    I = part_asm()
    Hb = part_hifi()
    T = part_regions(R, E, I, Hb)
    # HiFi counts at every IsoJpt1.0-RU_1.0 inversion and every robust pool event (genome-wide)
    rows = []
    for r in I.itertuples():
        rows.append(dict(source='IsoJpt_vs_RU1', chrom=r.chrom, bp1=r.bp1, bp2=r.bp2, polarity=r.polarity,
                         **hifi_counts(r.chrom, r.bp1, r.bp2)))
    for r in E.itertuples():
        rows.append(dict(source='pool_robust', chrom=r.chrom, bp1=r.start, bp2=r.end, polarity='',
                         **hifi_counts(r.chrom, r.start, r.end)))
    X = pd.DataFrame(rows)
    X.to_csv(f'{OUT}/DsuzINV_hifi_counts.tsv', sep='\t', index=False)
    P('\nHiFi read counts at every IsoJpt1.0-RU_1.0 inversion and every robust pool event: '
      'results/INV_Dsuz_hifi_counts.tsv')
    for s, x in X.groupby('source'):
        P(f'  {s}: {len(x)} events; with >= 2 inverted-junction reads: {(x.hifi_junction_reads >= 2).sum()}; '
          f'with HiFi f >= 0.8 (all reads inverted: assembly orientation): {(x.hifi_f >= 0.8).sum()}')
    open(f'{OUT}/DsuzINV_breakpoints.log', 'w').write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
