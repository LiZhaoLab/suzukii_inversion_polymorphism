#!/usr/bin/env python3
"""DsuzINV script 38: genes at the inversion breakpoints (plan B3; Corbett-Detig & Hartl 2012, Table S7).

Question: does any breakpoint interrupt a gene or separate a gene from its upstream sequence, and do breakpoints fall in
genes more or less often than random breakpoints of the same inversion lengths on the same arms?

Annotations: NCBI RefSeq GCF_043229965.1-RS_2025_01 (IsoJpt1.0) and GCF_037355615.1-RS_2024_06 (RU_1.0), GFF files in
/ru-auth/local/home/asato/scratch/genome/. Gene symbols that are not LOC numbers are NCBI names given from the
D. melanogaster ortholog.

Breakpoint intervals (script 15, results/DsuzINV_IsoJpt_vs_RU1_segments.tsv):
- Ancestral arrangement = the breakpoint is a single point in the sequence (unique flanks 0-1.3 kb apart): In(2R)A and
  In(X)A in RU_1.0; In(3R)B in IsoJpt1.0 (gap between the alignment blocks).
- Derived arrangement = each junction is a 2.6-11.9 kb repeat segment (script 29a): In(2R)A, In(3R)A, In(X)A in
  IsoJpt1.0 (interval between the Delly 3to3 and 5to5 junction coordinates of script 15); In(3R)B in RU_1.0.
- In(3R)A: the ancestral arrangement is assembled only in Yantai, which has no annotation. Its derived junctions in
  IsoJpt1.0 are used instead, so for In(3R)A "in a gene" means that a gene span overlaps a derived junction segment.
Per breakpoint interval: overlapping genes (all biotypes; exon or intron), and the nearest protein-coding gene on each
side (distance; whether the interval lies within 5 kb upstream of its transcription start = gene start on the + strand,
gene end on the - strand).

Permutation test (as C-D&H): statistic 1 = number of the 8 breakpoint intervals (ancestral arrangement where annotated,
In(3R)A derived junctions) that overlap a protein-coding gene span; statistic 2 = number within 5 kb upstream of a
protein-coding transcription start without overlapping a gene. Null: each inversion placed at a uniformly random start
on its arm with the observed length, breakpoint intervals of the observed widths at both ends; 10,000 replicates, seed
20261113. Arms: RU_1.0 2R (NC_089020.1) and X (NC_089024.1), whole sequences; IsoJpt1.0 3R = NC_092082.1
59,641,886-93,252,305 (the part aligned to RU_1.0 3R). One-sided P (>= observed) and P (<= observed). With 8
breakpoints the test has little power; the result is reported as observed and expected counts, not a conclusion.

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/38_breakpoint_genes.py
Outputs: results/DsuzINV_breakpoint_genes.{tsv,log}
"""
import gzip
import os
import re
import urllib.parse

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
OUT = os.path.join(RES, 'DsuzINV_breakpoint_')
G = '/ru-auth/local/home/asato/scratch/genome'
GFF = {'IsoJpt1.0': f'{G}/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.gff.gz',
       'RU_1.0': f'{G}/Dsuz_RU_1.0/GCF_037355615.1_Dsuz_RU_1.0_genomic.gff.gz'}
SEED, NPERM, UP = 20261113, 10_000, 5_000
LOG = []

# inversion, assembly, arrangement, side, chrom, start, end, source
BPS = [
    ('In(2R)A', 'RU_1.0', 'ancestral', 'left', 'NC_089020.1', 6_669_608, 6_669_704, 'script 02 (gap between blocks)'),
    ('In(2R)A', 'RU_1.0', 'ancestral', 'right', 'NC_089020.1', 16_933_057, 16_933_059, 'script 02'),
    ('In(2R)A', 'IsoJpt1.0', 'derived', 'A-B', 'NC_092081.1', 7_407_027, 7_412_630, 'script 15 3to3-5to5'),
    ('In(2R)A', 'IsoJpt1.0', 'derived', 'C-D', 'NC_092081.1', 17_589_103, 17_594_900, 'script 15 3to3-5to5'),
    ('In(3R)A', 'IsoJpt1.0', 'derived', 'A-B', 'NC_092082.1', 70_692_434, 70_695_775, 'script 15 3to3-5to5'),
    ('In(3R)A', 'IsoJpt1.0', 'derived', 'C-D', 'NC_092082.1', 77_056_632, 77_059_511, 'script 15 3to3-5to5'),
    ('In(3R)B', 'IsoJpt1.0', 'ancestral', 'left', 'NC_092082.1', 83_509_329, 83_509_410, 'segments (gap between blocks)'),
    ('In(3R)B', 'IsoJpt1.0', 'ancestral', 'right', 'NC_092082.1', 87_745_823, 87_745_915, 'segments (gap between blocks)'),
    ('In(3R)B', 'RU_1.0', 'derived', 'A-C', 'NC_089022.1', 9_701_264, 9_707_525, 'script 02'),
    ('In(3R)B', 'RU_1.0', 'derived', 'B-D', 'NC_089022.1', 5_452_837, 5_460_974, 'script 02'),
    ('In(X)A', 'RU_1.0', 'ancestral', 'left', 'NC_089024.1', 17_971_075, 17_971_194, 'script 02'),
    ('In(X)A', 'RU_1.0', 'ancestral', 'right', 'NC_089024.1', 21_907_563, 21_907_586, 'script 02'),
    ('In(X)A', 'IsoJpt1.0', 'derived', 'A-B', 'NC_092084.1', 17_939_532, 17_942_409, 'script 15 3to3-5to5'),
    ('In(X)A', 'IsoJpt1.0', 'derived', 'C-D', 'NC_092084.1', 21_880_435, 21_883_065, 'script 15 3to3-5to5'),
]
# permutation set: (inversion, assembly, arm chrom, arm start, arm end)
PERM = {'In(2R)A': ('RU_1.0', 'NC_089020.1', 0, 24_806_867),
        'In(3R)A': ('IsoJpt1.0', 'NC_092082.1', 59_641_886, 93_252_305),
        'In(3R)B': ('IsoJpt1.0', 'NC_092082.1', 59_641_886, 93_252_305),
        'In(X)A': ('RU_1.0', 'NC_089024.1', 0, 27_232_943)}
PERM_ARR = {'In(2R)A': 'ancestral', 'In(3R)A': 'derived', 'In(3R)B': 'ancestral', 'In(X)A': 'ancestral'}


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def attrs(s):
    return {k: urllib.parse.unquote(v) for k, v in (x.split('=', 1) for x in s.strip().split(';') if '=' in x)}


def read_gff(path):
    genes, rna2gene, exons, cds = [], {}, [], []
    with gzip.open(path, 'rt') as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            f = line.rstrip('\n').split('\t')
            if len(f) < 9:
                continue
            t = f[2]
            a = attrs(f[8])
            if t in ('gene', 'pseudogene'):
                genes.append(dict(id=a['ID'], chrom=f[0], start=int(f[3]), end=int(f[4]), strand=f[6],
                                  symbol=a.get('Name', a['ID']), biotype=a.get('gene_biotype', t),
                                  description=a.get('description', ''),
                                  geneid=re.search(r'GeneID:(\d+)', a.get('Dbxref', '')).group(1)
                                  if 'GeneID:' in a.get('Dbxref', '') else ''))
            elif 'Parent' in a and a['Parent'].startswith('gene-') and t not in ('exon', 'CDS'):
                rna2gene[a['ID']] = a['Parent']
            elif t == 'exon':
                exons.append((a.get('Parent', ''), f[0], int(f[3]), int(f[4])))
            elif t == 'CDS':
                cds.append((a.get('Parent', ''), f[0], int(f[3]), int(f[4])))
    g = pd.DataFrame(genes)
    ex = pd.DataFrame(exons, columns=['parent', 'chrom', 'start', 'end'])
    ex['gene'] = ex.parent.map(lambda p: p if p.startswith('gene-') else rna2gene.get(p, ''))
    assert (ex.gene != '').mean() > 0.99, 'exons without gene'
    cd = pd.DataFrame(cds, columns=['parent', 'chrom', 'start', 'end'])
    cd['gene'] = cd.parent.map(lambda p: p if p.startswith('gene-') else rna2gene.get(p, ''))
    ex.attrs['cds'] = cd
    return g, ex


def describe(g, ex, chrom, s, e):
    """Genes overlapping [s, e]; nearest protein-coding genes on each side."""
    gc = g[g.chrom == chrom]
    ov = gc[(gc.start <= e) & (gc.end >= s)]
    items = []
    cd = ex.attrs['cds']
    for r in ov.itertuples():
        exo = ex[(ex.gene == r.id) & (ex.start <= e) & (ex.end >= s)]
        part = 'exon' if len(exo) else 'intron'
        # per transcript: CDS, UTR exon, intron (5' or 3' of the CDS), or outside the transcript
        detail = []
        for t, te in ex[ex.gene == r.id].groupby('parent'):
            tc = cd[cd.parent == t]
            ts, tend = te.start.min(), te.end.max()
            if tend < s or ts > e:
                k = 'outside'
            elif len(tc) and ((tc.start <= e) & (tc.end >= s)).any():
                k = 'CDS'
            elif ((te.start <= e) & (te.end >= s)).any():
                k = 'UTR exon' if len(tc) else 'exon'
            else:
                k = 'intron'
            if k in ('UTR exon', 'intron') and len(tc):
                five = (e < tc.start.min()) if r.strand == '+' else (s > tc.end.max())
                k += " 5'" if five else " 3'"
            aa = int((tc.end - tc.start + 1).sum() // 3 - 1) if len(tc) else 0
            detail.append(f'{t.replace("rna-", "")}: {k}' + (f' ({aa} aa)' if aa else ''))
        items.append(f'{r.symbol} ({r.biotype}, {r.strand}, {part}; {r.description}; transcripts: {", ".join(detail)})')
    pc = gc[gc.biotype == 'protein_coding']
    left = pc[pc.end < s].sort_values('end').tail(1)
    right = pc[pc.start > e].sort_values('start').head(1)
    near = {}
    for side, x in (('left', left), ('right', right)):
        if not len(x):
            near[side] = ('', np.nan, '', False)
            continue
        r = x.iloc[0]
        dist = s - r.end if side == 'left' else r.start - e
        # interval upstream of TSS: right-side gene on + strand (TSS = start), left-side gene on - strand (TSS = end)
        upstream = (side == 'right' and r.strand == '+') or (side == 'left' and r.strand == '-')
        near[side] = (f'{r.symbol} ({r.strand}; {r.description})', int(dist), r.strand, bool(upstream and dist <= UP))
    return items, near, ov


def interval_mask(iv, lo, hi):
    n = hi - lo + 1
    c = np.zeros(n + 1, np.int32)
    for a, b in iv:
        a, b = max(a, lo), min(b, hi)
        if a <= b:
            c[a - lo] += 1
            c[b - lo + 1] -= 1
    return np.cumsum(c)[:n] > 0


def cds_mask(ex, g, chrom, lo, hi):
    pcid = set(g.id[(g.chrom == chrom) & (g.biotype == 'protein_coding')])
    cd = ex.attrs['cds']
    cd = cd[(cd.chrom == chrom) & cd.gene.isin(pcid)]
    return interval_mask(zip(cd.start, cd.end), lo, hi)


def gene_masks(g, chrom, lo, hi, UP=UP):
    pc = g[(g.chrom == chrom) & (g.biotype == 'protein_coding')]
    n = hi - lo + 1
    cover = np.zeros(n + 1, np.int32)
    for r in pc.itertuples():
        a, b = max(r.start, lo), min(r.end, hi)
        if a <= b:
            cover[a - lo] += 1
            cover[b - lo + 1] -= 1
    in_gene = np.cumsum(cover)[:n] > 0
    up = np.zeros(n + 1, np.int32)
    for r in pc.itertuples():
        if r.strand == '+':
            a, b = r.start - UP, r.start - 1
        else:
            a, b = r.end + 1, r.end + UP
        a, b = max(a, lo), min(b, hi)
        if a <= b:
            up[a - lo] += 1
            up[b - lo + 1] -= 1
    in_up = np.cumsum(up)[:n] > 0
    return in_gene, in_up


def main():
    log(f'DsuzINV script 38, {pd.Timestamp.now():%Y-%m-%d %H:%M}; numpy {np.__version__}, pandas {pd.__version__}; '
        f'seed {SEED}; {NPERM:,} permutations; upstream window {UP:,} bp.')
    ann = {}
    for asm, path in GFF.items():
        with gzip.open(path, 'rt') as fh:
            src = [l.strip() for _, l in zip(range(10), fh) if l.startswith('#!annotation-source')]
        g, ex = read_gff(path)
        ann[asm] = (g, ex)
        log(f'{asm}: {src[0] if src else "?"}; genes {len(g):,} (protein-coding {(g.biotype == "protein_coding").sum():,}); '
            f'exons {len(ex):,}')

    rows = []
    log('\n== Genes at each breakpoint interval')
    for inv, asm, arr, side, chrom, s, e, srcn in BPS:
        g, ex = ann[asm]
        items, near, ov = describe(g, ex, chrom, s, e)
        pc_ov = ov[ov.biotype == 'protein_coding']
        rows.append(dict(inversion=inv, assembly=asm, arrangement=arr, junction=side, chrom=chrom, start=s, end=e,
                         width=e - s + 1, source=srcn, overlapping=' | '.join(items) if items else '',
                         n_overlap_protein_coding=len(pc_ov),
                         nearest_left=near['left'][0], dist_left=near['left'][1],
                         left_tss_within_5kb_upstream=near['left'][3],
                         nearest_right=near['right'][0], dist_right=near['right'][1],
                         right_tss_within_5kb_upstream=near['right'][3]))
        log(f'  {inv} {asm} {arr} {side} {chrom}:{s:,}-{e:,} ({e - s + 1:,} bp)')
        log(f'    overlapping: {"; ".join(items) if items else "none"}')
        for sd in ('left', 'right'):
            nm, d, st, upf = near[sd]
            log(f'    nearest protein-coding gene {sd}: {nm}, {d:,.0f} bp away'
                + ('; breakpoint within 5 kb upstream of its start' if upf else ''))
    T = pd.DataFrame(rows)

    # ---- permutation test ----
    def perm(window, invs, rng):
        """Observed and null counts: gene span, CDS, upstream-only (window) for the inversions in invs."""
        obs = np.zeros(3, int)
        null = np.zeros((3, NPERM), int)
        lines = []
        for inv in invs:
            asm, chrom, lo, hi = PERM[inv]
            arr = PERM_ARR[inv]
            b = T[(T.inversion == inv) & (T.assembly == asm) & (T.arrangement == arr)].sort_values('start')
            assert len(b) == 2, (inv, len(b))
            g, ex = ann[asm]
            in_gene, in_up = gene_masks(g, chrom, lo, hi, window)
            in_cds = cds_mask(ex, g, chrom, lo, hi)
            # statistic 3 (as fixed before the first run): some position of the interval within the upstream window
            # AND no overlap with any protein-coding gene span
            masks = [in_gene, in_cds, in_up]
            w1, w2 = int(b.width.iloc[0]), int(b.width.iloc[1])
            L = int(b.start.iloc[1] - b.start.iloc[0])
            o = np.zeros(3, int)
            for r in b.itertuples():
                a3 = [m[r.start - lo:r.end - lo + 1].any() for m in masks]
                o += [a3[0], a3[1], a3[2] and not a3[0]]
            starts = rng.integers(0, (hi - lo + 1) - (L + w2), size=NPERM)
            c = np.zeros((3, NPERM), int)
            cms = [np.concatenate([[0], np.cumsum(m)]) for m in masks]
            for off, w in ((0, w1), (L, w2)):
                x = starts + off
                hit = [(cm[x + w] - cm[x]) > 0 for cm in cms]
                c[0] += hit[0]; c[1] += hit[1]; c[2] += hit[2] & ~hit[0]
            obs += o
            null += c
            lines.append(f'  {inv} ({asm}, {arr}; arm {chrom}:{lo:,}-{hi:,}; gene spans cover {in_gene.mean():.3f}, CDS '
                         f'{in_cds.mean():.3f}, upstream window outside genes {(in_up & ~in_gene).mean():.3f} of the arm; length {L:,} bp, widths '
                         f'{w1:,}/{w2:,} bp): gene {o[0]}/2 (exp {c[0].mean():.2f}), CDS {o[1]}/2 (exp {c[1].mean():.2f}), '
                         f'upstream {o[2]}/2 (exp {c[2].mean():.2f})')
        return obs, null, lines

    names = ['overlapping a protein-coding gene span', 'overlapping protein-coding CDS',
             'upstream of a protein-coding start only (not in a gene span)']
    log('\n== Permutation test (pre-specified in this script before the first run: gene span; upstream window 5 kb)')
    for label, invs in (('All 8 breakpoints (In(3R)A = derived junctions)', list(PERM)),
                        ('6 ancestral breakpoints (without In(3R)A)', [k for k in PERM if k != 'In(3R)A'])):
        obs, null, lines = perm(UP, invs, np.random.default_rng(SEED))
        log(f' {label}, window {UP:,} bp:')
        for l in lines:
            log(l)
        for i, nm in enumerate(names):
            if i == 1:
                nm += ' [added after the first run]'
            log(f'   {nm}: observed {obs[i]}, expected {null[i].mean():.2f} (null 95% range '
                f'{np.percentile(null[i], 2.5):.0f}-{np.percentile(null[i], 97.5):.0f}); '
                f'P(>= obs) {max((null[i] >= obs[i]).mean(), 1 / NPERM) if (null[i] >= obs[i]).any() else f"< {1 / NPERM:g}"}, '
                f'P(<= obs) {(null[i] <= obs[i]).mean():.4f}')
    log('\n== Upstream window sensitivity (added after the first run; 6 ancestral breakpoints)')
    for wdw in (1_000, 2_000, 10_000):
        obs, null, _ = perm(wdw, [k for k in PERM if k != 'In(3R)A'], np.random.default_rng(SEED))
        ge = (null[2] >= obs[2]).mean()
        log(f'  window {wdw:,} bp: upstream-only observed {obs[2]}, expected {null[2].mean():.2f}; P(>= obs) '
            + (f'{ge:.4f}' if ge > 0 else f'< {1 / NPERM:g}'))

    # distance from each breakpoint interval to the nearest protein-coding gene start (gene level)
    log('\n== Distance to the nearest protein-coding gene start (gene-level start: + strand start, - strand end)')
    for r in T.itertuples():
        g = ann[r.assembly][0]
        pc = g[(g.chrom == r.chrom) & (g.biotype == 'protein_coding')]
        tss = np.where(pc.strand == '+', pc.start, pc.end)
        d = np.where(tss < r.start, r.start - tss, np.where(tss > r.end, tss - r.end, 0))
        i = int(np.argmin(d))
        T.loc[r.Index, 'nearest_start_gene'] = pc.symbol.iloc[i]
        T.loc[r.Index, 'nearest_start_dist'] = int(d[i])
        log(f'  {r.inversion} {r.assembly} {r.arrangement} {r.junction}: {pc.symbol.iloc[i]} ({pc.strand.iloc[i]}), '
            f'{int(d[i]):,} bp')

    T.to_csv(OUT + 'genes.tsv', sep='\t', index=False)
    with open(OUT + 'genes.log', 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
