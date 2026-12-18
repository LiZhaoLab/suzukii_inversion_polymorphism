#!/usr/bin/env python3
"""Reference files for the independent TE analysis (independent of the TE pipeline of Sato et al.).

Writes to $TE/ref (TE = Data_scratch/zhao/suzukii_QC/te):
  {sp}.fa      genome FASTA with sequence IDs only (EDTA limits IDs to 15 characters; the longest
               here has 14). D. suzukii: the mitochondrial genome NC_060762.1 is excluded.
  {sp}.cds.fa  CDS of every RefSeq transcript with a one-chromosome, one-strand CDS model (for the
               EDTA option --cds, which removes gene-derived sequences from the TE library).
Then (shell, after this script): samtools faidx and bwa index of each genome FASTA.
"""
import importlib.util
import os

PROJ = '/ru-auth/local/home/lzhao/vscode_projects/suzukii'
TE = '/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/te'
spec = importlib.util.spec_from_file_location('pm', f'{PROJ}/scripts/60_polarized_mk.py')
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)
COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
EXCLUDE = {'NC_060762.1'}
os.makedirs(f'{TE}/ref', exist_ok=True)

for sp in ('Dsub', 'Dsuz'):
    seqs, name, buf = {}, None, []
    for line in open(pm.FNA[sp]):
        if line.startswith('>'):
            if name:
                seqs[name] = ''.join(buf)
            name, buf = line[1:].split()[0], []
        else:
            buf.append(line.strip())
    seqs[name] = ''.join(buf)
    assert max(len(k) for k in seqs) <= 15
    with open(f'{TE}/ref/{sp}.fa', 'w') as f:
        for k, v in seqs.items():
            if k in EXCLUDE:
                continue
            f.write(f'>{k}\n')
            for i in range(0, len(v), 80):
                f.write(v[i:i + 80] + '\n')
    models = pm.cds_models(pm.GFF[sp], set(seqs) - EXCLUDE)
    n = 0
    with open(f'{TE}/ref/{sp}.cds.fa', 'w') as f:
        for tx, (chrom, pos, strand) in models.items():
            s = ''.join(seqs[chrom][p - 1] for p in sorted(pos))
            if strand == '-':
                s = s.translate(COMP)[::-1]
            f.write(f'>{tx}\n{s}\n')
            n += 1
    print(sp, 'sequences', len(seqs) - len(EXCLUDE & set(seqs)), 'bases',
          sum(len(v) for k, v in seqs.items() if k not in EXCLUDE), 'CDS', n)
