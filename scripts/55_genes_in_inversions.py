#!/usr/bin/env python3
"""DsuzINV script 55: number of protein-coding genes inside each inversion (Results).

Question: how many protein-coding genes does each inverted segment contain? (Used to state, for non-specialist readers,
how much of the genome each arrangement carries as one unit.)

Annotations: as script 38 (NCBI RefSeq GCF_043229965.1-RS_2025_01 for IsoJpt1.0, GCF_037355615.1-RS_2024_06 for
RU_1.0). Gene records with gene_biotype=protein_coding only.
Inverted segment = the sequence between the two breakpoint intervals of script 38 (inner edges): for a derived junction
interval (a repeat segment of 2.6-11.9 kb), the inner edge is the end of the left interval and the start of the right
interval. In(3R)A has no annotated assembly of the ancestral order, so it is counted in IsoJpt1.0 (derived order); gene
content does not depend on the orientation of the segment.
Counted: genes entirely inside the segment ("inside") and genes that cross a breakpoint interval ("crossing").
Both assemblies are reported where both are annotated, as a check (they should agree closely).

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/55_genes_in_inversions.py
Output: results/DsuzINV_genes_in_inversions.log
"""
import gzip
import os
import re
import sys

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(P, 'results', 'DsuzINV_genes_in_inversions.log')
G = '/ru-auth/local/home/asato/scratch/genome'
GFF = {'IsoJpt1.0': f'{G}/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.gff.gz',
       'RU_1.0': f'{G}/Dsuz_RU_1.0/GCF_037355615.1_Dsuz_RU_1.0_genomic.gff.gz'}

# inversion, assembly, chrom, left breakpoint interval, right breakpoint interval (script 38, BPS)
SEGMENTS = [
    ('In(2R)A', 'IsoJpt1.0', 'NC_092081.1', (7_407_027, 7_412_630), (17_589_103, 17_594_900)),
    ('In(2R)A', 'RU_1.0', 'NC_089020.1', (6_669_608, 6_669_704), (16_933_057, 16_933_059)),
    ('In(3R)A', 'IsoJpt1.0', 'NC_092082.1', (70_692_434, 70_695_775), (77_056_632, 77_059_511)),
    ('In(3R)B', 'IsoJpt1.0', 'NC_092082.1', (83_509_329, 83_509_410), (87_745_823, 87_745_915)),
    ('In(3R)B', 'RU_1.0', 'NC_089022.1', (5_452_837, 5_460_974), (9_701_264, 9_707_525)),
    ('In(X)A', 'IsoJpt1.0', 'NC_092084.1', (17_939_532, 17_942_409), (21_880_435, 21_883_065)),
    ('In(X)A', 'RU_1.0', 'NC_089024.1', (17_971_075, 17_971_194), (21_907_563, 21_907_586)),
]


def protein_coding_genes(path):
    out = []
    with gzip.open(path, 'rt') as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            f = line.rstrip('\n').split('\t')
            if len(f) < 9 or f[2] != 'gene' or 'gene_biotype=protein_coding' not in f[8]:
                continue
            name = re.search(r'Name=([^;]+)', f[8])
            out.append((f[0], int(f[3]), int(f[4]), name.group(1) if name else ''))
    return out


def main():
    log = [f'DsuzINV script 55, python {sys.version.split()[0]}; protein-coding genes inside each inverted segment',
           'Annotations: ' + '; '.join(f'{k}: {os.path.basename(v)}' for k, v in GFF.items())]
    genes = {asm: protein_coding_genes(path) for asm, path in GFF.items()}
    for asm, g in genes.items():
        assert len(g) > 10_000, f'too few protein-coding genes in {asm}: {len(g)}'
        log.append(f'  {asm}: {len(g):,} protein-coding genes')
    log.append('inversion\tassembly\tchrom\tsegment_start\tsegment_end\tlength_Mb\tinside\tcrossing_breakpoint\tgenes_per_Mb')
    iso_inside = 0
    for inv, asm, chrom, (l0, l1), (r0, r1) in SEGMENTS:
        s, e = l1, r0                          # inner edges of the two breakpoint intervals
        assert s < e
        inside = [x for x in genes[asm] if x[0] == chrom and x[1] > s and x[2] < e]
        crossing = [x for x in genes[asm] if x[0] == chrom and x[1] <= e and x[2] >= s and x not in inside
                    and ((x[1] <= l1 and x[2] >= l0) or (x[1] <= r1 and x[2] >= r0))]
        mb = (e - s) / 1e6
        if asm == 'IsoJpt1.0':
            iso_inside += len(inside)
        log.append(f'{inv}\t{asm}\t{chrom}\t{s}\t{e}\t{mb:.2f}\t{len(inside)}\t{len(crossing)}\t{len(inside) / mb:.0f}'
                   + (f'\t(crossing: {", ".join(x[3] for x in crossing)})' if crossing else ''))
    # genome-wide density on the chromosomes of the inversions, for comparison
    log.append('genome-wide protein-coding genes per Mb (IsoJpt1.0, chromosomes 2L, 2R, 3, 4 and X = NC_092080-NC_092084):')
    chroms = {f'NC_0920{n}.1' for n in range(80, 85)}
    n = sum(1 for x in genes['IsoJpt1.0'] if x[0] in chroms)
    log.append(f'  {n:,} genes on these sequences')
    log.append(f'  inside all four inversions (IsoJpt1.0): {iso_inside:,} = {100 * iso_inside / n:.1f}% of {n:,}')
    text = '\n'.join(log)
    print(text)
    with open(OUT, 'w') as fh:
        fh.write(text + '\n')


if __name__ == '__main__':
    main()
