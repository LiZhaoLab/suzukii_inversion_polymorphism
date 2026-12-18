#!/usr/bin/env python3
"""DsuzINV script 46: which species contaminates the pools CN-Nin (>= 9.7% of reads) and JP-Tok (>= 1.4%)?

Question: identify the contaminating species, measure its read fraction, and remove its reads from the inversion regions
so that the CN-Nin (and JP-Tok) arrangement frequencies can be re-estimated with the unchanged estimator (scripts 33/36).
Prediction from script 42: the contaminant is not D. subpulchrella (ratio of excess at D. subpulchrella-only sites to
both-outgroup sites 0.62-0.65 < 1), so probably another melanogaster-group species.

Design (competitive mapping; controls = clean pools CN-Bei, CN-Lia, JP-Sap from the same two studies):
  mito    Download all complete Drosophilidae mitochondrial genomes from NCBI nuccore (one per species, longest).
  sample  2 M read pairs per pool (samtools --subsample, seed 20261114) from the IsoJpt1.0 BAMs (unmapped reads kept;
          secondary/supplementary removed). Pools: CN-Nin, JP-Tok, CN-Bei, CN-Lia, JP-Sap.
  smito   minimap2 -ax sr to the mito panel. A read is assigned to a species if its primary alignment has MAPQ >= 10,
          aligned length >= 0.8 x read length and mismatches (NM) / aligned length <= 0.10.
  nuclear Nuclear panel = D. suzukii IsoJpt1.0 + a fixed list of candidate species (melanogaster group relatives,
          D. immigrans, D. hydei, Zaprionus indianus) + the 6 species with the largest mito excess in CN-Nin or
          JP-Tok over the controls that have an NCBI reference assembly. minimap2 -ax sr; a read is assigned to a
          species if its primary alignment has MAPQ >= 20.
  clean   Contaminant(s) = non-suzukii species whose nuclear read fraction in CN-Nin (or JP-Tok) exceeds the mean of the
          controls by >= 0.5 percentage points (and >= 2 x the control mean). Reads of the 4 inversion regions (+-50
          kb) from every pool are re-mapped to IsoJpt1.0 + contaminant genome(s); read pairs with a primary alignment
          (either mate) on a contaminant contig with MAPQ >= 20 are removed from the ORIGINAL bwa-mem2 BAM
          (samtools view -N ^names). The controls give the rate of false removal.
  report  Tables and log.
The arrangement frequencies themselves are re-estimated afterwards (scripts 33/36 with the cleaned BAMs).

Run: scripts/46_contaminant_id.sbatch (all stages) or
     ~/anaconda3/envs/jupyter-ml/bin/python scripts/46_contaminant_id.py <stage> [--test]
Outputs: contam/ (work), results/DsuzINV_contaminant{.log,_mito.tsv,_nuclear.tsv,_clean.tsv}
"""
import gzip
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter

import pandas as pd
import pysam

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(P, 'contam')
RES = os.path.join(P, 'results')
OUT = os.path.join(RES, 'DsuzINV_contaminant')
TEST = '--test' in sys.argv
if TEST:
    W = os.path.join(P, 'contam_test')
    OUT = os.path.join(W, 'TEST_contaminant')
SAM = os.path.join(os.path.dirname(P), 'envs', 'align', 'bin', 'samtools')  # 1.24
MM = '/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/minimap2'      # 2.30-r1287
ISO = os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa')
T = int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))
SEED = 20261114
NPAIRS = 20_000 if TEST else 2_000_000
JPDIR = '/ru-auth/local/home/asato/scratch/population_polymorphism/reanalysis_20260821/bam_rmdup'
POOLS = {'CN-Nin': f'{P}/realigned_public/IsoJpt1.0/SRR10260027.bam', 'JP-Tok': f'{JPDIR}/JP-Tok.rmdup.bam',
         'CN-Bei': f'{P}/realigned_public/IsoJpt1.0/SRR10260017.bam', 'CN-Lia': f'{P}/realigned_public/IsoJpt1.0/SRR10260016.bam',
         'JP-Sap': f'{JPDIR}/JP-Sap.rmdup.bam'}
CASES, CONTROLS = ['CN-Nin', 'JP-Tok'], ['CN-Bei', 'CN-Lia', 'JP-Sap']
LOCAL = {'Drosophila_suzukii': ISO,
         'Drosophila_subpulchrella': '/ru-auth/local/home/asato/scratch/genome/Dsub_v1.1/GCF_014743375.2_RU_Dsub_v1.1_genomic.fna',
         'Drosophila_biarmipes': '/ru-auth/local/home/asato/scratch/genome/Dbia/GCF_025231255.1_RU_DBia_V1.1_genomic.fna'}
FIXED = ['Drosophila takahashii', 'Drosophila melanogaster', 'Drosophila simulans', 'Drosophila immigrans',
         'Zaprionus indianus', 'Drosophila kikkawai', 'Drosophila ficusphila', 'Drosophila eugracilis',
         'Drosophila rhopaloa', 'Drosophila elegans', 'Drosophila pseudotakahashii', 'Drosophila hydei']
# inversion regions in IsoJpt1.0, +-50 kb
INV = [('NC_092081.1', 7_410_000, 17_590_000), ('NC_092082.1', 70_690_000, 77_060_000),
       ('NC_092082.1', 83_510_000, 87_750_000), ('NC_092084.1', 17_940_000, 21_880_000)]
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)
    with open(OUT + '.log', 'a') as fh:
        fh.write(s + '\n')


def run(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, executable='/bin/bash')
    if r.returncode != 0:
        raise RuntimeError(f'{cmd}\n{r.stderr[-3000:]}')
    return r.stdout


def fetch(url, tries=5):
    for i in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=300).read()
        except Exception as e:  # network errors: retry
            if i == tries - 1:
                raise
            time.sleep(10 * (i + 1))


def sp_tag(name):
    return '_'.join(name.split()[:2])


# ---------------------------------------------------------------- mito
def stage_mito():
    os.makedirs(W, exist_ok=True)
    fa = os.path.join(W, 'mito_panel.fa')
    if os.path.exists(fa):
        return
    eu = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
    term = 'Drosophilidae[Organism] AND mitochondrion[filter] AND complete genome[title]'
    r = fetch(eu + 'esearch.fcgi?' + urllib.parse.urlencode({'db': 'nuccore', 'term': term, 'retmax': 5000})).decode()
    ids = re.findall(r'<Id>(\d+)</Id>', r)
    assert ids, r[:500]
    seqs = {}
    for i in range(0, len(ids), 100):
        txt = fetch(eu + 'efetch.fcgi?' + urllib.parse.urlencode({'db': 'nuccore', 'id': ','.join(ids[i:i + 100]),
                                                                 'rettype': 'fasta', 'retmode': 'text'})).decode()
        for rec in txt.split('>')[1:]:
            head, *lines = rec.strip().split('\n')
            acc, desc = head.split(' ', 1)
            m = re.match(r'(?:UNVERIFIED: )?([A-Z][a-z]+ [a-z]+)', desc)
            if not m or ' sp' in m.group(1)[-3:]:
                continue
            sp = sp_tag(m.group(1))
            s = ''.join(lines)
            if sp not in seqs or len(s) > len(seqs[sp][1]):
                seqs[sp] = (acc, s)
        time.sleep(0.4)
    assert 'Drosophila_suzukii' in seqs, 'no D. suzukii mitochondrial genome in the panel'
    with open(fa + '.tmp', 'w') as fh:
        for sp, (acc, s) in sorted(seqs.items()):
            fh.write(f'>mt|{sp}|{acc}\n{s}\n')
    os.replace(fa + '.tmp', fa)
    log(f'mito panel: {len(ids)} records, {len(seqs)} species (longest record per species); {fa}')


# ---------------------------------------------------------------- sample
def stage_sample():
    os.makedirs(W, exist_ok=True)
    for p, bam in POOLS.items():
        r1 = os.path.join(W, f'{p}_1.fq.gz')
        if os.path.exists(r1):
            continue
        tot = sum(int(l.split('\t')[2]) + int(l.split('\t')[3]) for l in run(f'{SAM} idxstats {bam}').strip().split('\n'))
        frac = min(1.0, 2 * NPAIRS / tot * 1.05)
        tmp = os.path.join(W, f'{p}.collate')
        run(f'{SAM} view -u -F 0x900 --subsample {frac:.6f} --subsample-seed {SEED} {bam} | {SAM} collate -O -u - {tmp} '
            f'| {SAM} fastq -n -1 {r1}.tmp.gz -2 {W}/{p}_2.fq.gz -0 /dev/null -s /dev/null -')
        os.replace(r1 + '.tmp.gz', r1)
        n = int(run(f'zcat {r1} | wc -l')) // 4
        log(f'sample {p}: {tot:,} reads in BAM; fraction {frac:.5f}; {n:,} pairs')


# ---------------------------------------------------------------- mapping and counting
def map_count(ref, tag, min_mapq, ident=None):
    """Map the sampled pairs of every pool to ref; count reads per species (contig name 'x|Species|...')."""
    rows = []
    for p in POOLS:
        bam = os.path.join(W, f'{tag}_{p}.bam')
        if not os.path.exists(bam):
            run(f'{MM} -ax sr -t {T} --secondary=no {ref} {W}/{p}_1.fq.gz {W}/{p}_2.fq.gz 2> {bam}.log '
                f'| {SAM} view -b -F 0x900 -o {bam}.tmp -')
            os.replace(bam + '.tmp', bam)
        c = Counter()
        n = 0
        with pysam.AlignmentFile(bam) as fh:
            for r in fh.fetch(until_eof=True):
                n += 1
                if r.is_unmapped or r.mapping_quality < min_mapq:
                    continue
                if ident is not None:
                    al = r.query_alignment_length
                    if al < 0.8 * r.query_length or r.get_tag('NM') / al > ident:
                        continue
                c[r.reference_name.split('|')[1]] += 1
        for sp, k in c.items():
            rows.append(dict(pool=p, species=sp, reads=k, total_reads=n, frac=k / n))
    D = pd.DataFrame(rows)
    return D


def excess_table(D):
    W_ = D.pivot_table(index='species', columns='pool', values='frac', fill_value=0.0)
    for p in POOLS:
        if p not in W_:
            W_[p] = 0.0
    W_['control_mean'] = W_[CONTROLS].mean(1)
    W_['control_max'] = W_[CONTROLS].max(1)
    for p in CASES:
        W_[f'excess_{p}'] = W_[p] - W_.control_mean
    return W_.sort_values('excess_CN-Nin', ascending=False)


def stage_smito():
    stage_mito()
    D = map_count(os.path.join(W, 'mito_panel.fa'), 'mito', 10, ident=0.10)
    X = excess_table(D)
    X.to_csv(OUT + '_mito.tsv', sep='\t', float_format='%.6g')
    log('\n== mitochondrial screen: reads assigned per species (fraction of all sampled reads); top 12 by CN-Nin excess')
    log(X.head(12).to_string(float_format=lambda v: f'{v:.5f}'))
    log('top 6 by JP-Tok excess:\n' + X.sort_values('excess_JP-Tok', ascending=False).head(6).to_string(
        float_format=lambda v: f'{v:.5f}'))


def ncbi_refs():
    f = os.path.join(P, 'data', 'drosophilidae_reference_assemblies.json')
    if not os.path.exists(f):
        rows, tok = [], None
        while True:
            q = {'filters.reference_only': 'true', 'page_size': '1000'}
            if tok:
                q['page_token'] = tok
            d = json.loads(fetch('https://api.ncbi.nlm.nih.gov/datasets/v2/genome/taxon/7214/dataset_report?'
                                 + urllib.parse.urlencode(q)))
            for r in d.get('reports', []):
                rows.append([r['accession'], r['organism']['organism_name'], r['assembly_info'].get('assembly_name'),
                             int(r['assembly_stats'].get('total_sequence_length', 0))])
            tok = d.get('next_page_token')
            if not tok:
                break
        json.dump(rows, open(f, 'w'))
    return {sp_tag(r[1]): r for r in json.load(open(f))}


def genome_path(sp, refs):
    if sp in LOCAL:
        return LOCAL[sp]
    acc, org, asm, _ = refs[sp]
    asm_ = re.sub(r'[ /,]', '_', asm)
    d = os.path.join(W, 'genomes')
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f'{acc}_{asm_}_genomic.fna.gz')
    if not os.path.exists(out):
        a = acc.split('_')[1].split('.')[0]
        url = (f'https://ftp.ncbi.nlm.nih.gov/genomes/all/{acc[:3]}/{a[0:3]}/{a[3:6]}/{a[6:9]}/{acc}_{asm_}/'
               f'{acc}_{asm_}_genomic.fna.gz')
        data = fetch(url)
        with open(out + '.tmp', 'wb') as fh:
            fh.write(data)
        os.replace(out + '.tmp', out)
    return out


def build_ref(species, refs, name):
    fa = os.path.join(W, f'{name}.fa')
    if os.path.exists(fa):
        return fa
    with open(fa + '.tmp', 'w') as out:
        for sp in species:
            path = genome_path(sp, refs)
            op = gzip.open if path.endswith('.gz') else open
            with op(path, 'rt') as fh:
                for line in fh:
                    if line.startswith('>'):
                        out.write(f'>nu|{sp}|{line[1:].split()[0]}\n')
                    else:
                        out.write(line)
    os.replace(fa + '.tmp', fa)
    return fa


def stage_nuclear():
    refs = ncbi_refs()
    X = pd.read_csv(OUT + '_mito.tsv', sep='\t', index_col=0)
    top = []
    for p in CASES:
        for sp in X.sort_values(f'excess_{p}', ascending=False).index:
            if sp != 'Drosophila_suzukii' and sp in refs and sp not in top:
                top.append(sp)
            if len([s for s in top]) >= (3 if p == 'CN-Nin' else 6):
                break
    fixed = [sp_tag(s) for s in FIXED]
    if TEST:  # small panel for the test run: local genomes, one download, one mito species
        fixed, top = ['Drosophila_takahashii'], top[:1]
    missing = [s for s in fixed if s not in refs and s not in LOCAL]
    panel = list(dict.fromkeys(list(LOCAL) + [s for s in fixed if s in refs or s in LOCAL] + top))
    log(f'\n== nuclear panel ({len(panel)} genomes): {", ".join(panel)}; from the mito screen: {", ".join(top)}; '
        f'fixed species without NCBI reference assembly: {missing or "none"}')
    for sp in panel:
        if sp not in LOCAL:
            log(f'  {sp}: {refs[sp][0]} {refs[sp][2]} ({refs[sp][3] / 1e6:.1f} Mb)')
    fa = build_ref(panel, refs, 'nuclear_panel')
    D = map_count(fa, 'nuclear', 20)
    Y = excess_table(D)
    Y.to_csv(OUT + '_nuclear.tsv', sep='\t', float_format='%.6g')
    log('\n== nuclear screen: reads with MAPQ >= 20 per species (fraction of all sampled reads)')
    log(Y.to_string(float_format=lambda v: f'{v:.5f}'))


# ---------------------------------------------------------------- clean
def stage_clean():
    refs = ncbi_refs()
    Y = pd.read_csv(OUT + '_nuclear.tsv', sep='\t', index_col=0)
    Y = Y[Y.index != 'Drosophila_suzukii']
    cont = []
    for p in CASES:
        sel = Y[(Y[f'excess_{p}'] >= 0.005) & (Y[p] >= 2 * Y.control_mean)]
        cont += [s for s in sel.index if s not in cont]
    log(f'\n== clean: contaminant species (excess >= 0.5 percentage points and >= 2 x control mean in CN-Nin or JP-Tok): '
        f'{cont or "none"}')
    if TEST and not cont:
        cont = [Y.sort_values('excess_CN-Nin', ascending=False).index[0]]
        log(f'TEST: contaminant forced to {cont}')
    if not cont:
        log('no contaminant species identified in the nuclear panel; no cleaned BAMs written')
        return
    # [After two test runs] Rules fixed before the real run. Test 1: removing a pair when either
    # mate had a MAPQ >= 20 hit on the contaminant in a competitive reference removed 6-10% of reads in the CLEAN
    # control pools. Test 2: a pair-sum alignment-score margin still removed 4-6% in controls; 70% of those pairs had
    # only one mate aligned to IsoJpt1.0 (structural variation, soft clips), not contamination. Now each mate is compared
    # separately (mapped to IsoJpt1.0 alone and to the contaminant genome(s) alone; mismatches NM, aligned length):
    #   R1: both mates aligned in both references, each mate NM_con <= NM_suz - 3
    #   R2: as R1 with NM_con <= NM_suz - 5
    #   R3: R1 and each mate NM_con / aligned length <= 0.01 (near-identical to the contaminant)
    # The rule used for the cleaned BAMs: the largest (CN-Nin removal - mean control removal) among rules with control
    # removal <= 0.01; if none qualifies, the rule with the lowest control removal (flagged in the log).
    RULES = ['R1', 'R2', 'R3']
    cfa = build_ref(cont, refs, 'clean_contaminant')
    idx = {}
    for name, fa_ in [('suz', ISO), ('con', cfa)]:
        idx[name] = os.path.join(W, f'clean_{name}.mmi')
        if not os.path.exists(idx[name]):
            run(f'{MM} -x sr -t {T} -d {idx[name]} {fa_} 2> {idx[name]}.log')
    reg = ' '.join(f'{c}:{max(1, s - 50_000)}-{e + 50_000}' for c, s, e in INV)
    if TEST:
        reg = f'{INV[0][0]}:{INV[0][1]}-{INV[0][1] + 200_000}'

    def mate_stats(bam):
        a = {}
        with pysam.AlignmentFile(bam) as fh:
            for r in fh.fetch(until_eof=True):
                if not r.is_unmapped:
                    a[(r.query_name, r.is_read1)] = (r.get_tag('NM'), r.query_alignment_length)
        return a

    removal, sizes = {}, {}
    for p, bam in POOLS.items():
        tmp = os.path.join(W, f'clean_{p}')
        if all(os.path.exists(f'{tmp}.{ru}.remove.txt') for ru in RULES):
            continue
        run(f'{SAM} view -u -F 0x900 {bam} {reg} | {SAM} collate -O -u - {tmp}.col | {SAM} fastq -n -1 {tmp}_1.fq.gz '
            f'-2 {tmp}_2.fq.gz -0 /dev/null -s /dev/null -')
        st = {}
        for name in ['suz', 'con']:
            run(f'{MM} -ax sr -t {T} --secondary=no {idx[name]} {tmp}_1.fq.gz {tmp}_2.fq.gz 2> {tmp}.{name}.log '
                f'| {SAM} view -b -F 0x900 -o {tmp}.{name}.bam -')
            st[name] = mate_stats(f'{tmp}.{name}.bam')
        qn = {q for q, _ in st['suz']} | {q for q, _ in st['con']}
        sel = {ru: [] for ru in RULES}
        for q in qn:
            m = [(st['suz'].get((q, r1)), st['con'].get((q, r1))) for r1 in (True, False)]
            if any(a is None or b is None for a, b in m):
                continue
            d = [a[0] - b[0] for a, b in m]
            if min(d) >= 3:
                sel['R1'].append(q)
                if all(b[0] / max(b[1], 1) <= 0.01 for _, b in m):
                    sel['R3'].append(q)
            if min(d) >= 5:
                sel['R2'].append(q)
        for ru in RULES:
            with open(f'{tmp}.{ru}.remove.txt', 'w') as fh:
                fh.write('\n'.join(sorted(sel[ru])) + ('\n' if sel[ru] else ''))
        with open(f'{tmp}.pairs.txt', 'w') as fh:
            fh.write(str(len(qn)))
        for f in [f'{tmp}_1.fq.gz', f'{tmp}_2.fq.gz', f'{tmp}.suz.bam', f'{tmp}.con.bam']:
            os.remove(f)
    rows = []
    for p in POOLS:
        tmp = os.path.join(W, f'clean_{p}')
        npairs = int(open(f'{tmp}.pairs.txt').read())
        for ru in RULES:
            k = sum(1 for _ in open(f'{tmp}.{ru}.remove.txt'))
            rows.append(dict(pool=p, rule=ru, pairs_tested=npairs, pairs_removed=k, frac_pairs_removed=k / npairs))
    R = pd.DataFrame(rows)
    X = R.pivot(index='rule', columns='pool', values='frac_pairs_removed')
    X['control_mean'] = X[CONTROLS].mean(1)
    X['control_max'] = X[CONTROLS].max(1)
    X['excess_CN-Nin'] = X['CN-Nin'] - X.control_mean
    log('\n== clean: fraction of read pairs of the inversion regions removed, per rule and pool')
    log(X.to_string(float_format=lambda v: f'{v:.5f}'))
    ok = X[X.control_max <= 0.01]
    if len(ok):
        rule = ok['excess_CN-Nin'].idxmax()
        log(f'rule used: {rule} (control removal <= 0.01)')
    else:
        rule = X.control_max.idxmin()
        log(f'WARNING: no rule keeps control removal <= 0.01; rule used: {rule} (lowest control removal '
            f'{X.loc[rule, "control_max"]:.4f}); cleaned frequencies must be compared with cleaned controls')
    for p, bam in POOLS.items():
        tmp = os.path.join(W, f'clean_{p}')
        out = os.path.join(W, f'clean_{p}.inv.bam')
        if not os.path.exists(out + '.bai'):
            run(f'{SAM} view -b -F 0x900 -N ^{tmp}.{rule}.remove.txt -o {out} {bam} {reg} && {SAM} index {out}')
        log(f'  {p}: cleaned BAM {out}')
    R['rule_used'] = rule
    R.to_csv(OUT + '_clean.tsv', sep='\t', index=False, float_format='%.6g')


if __name__ == '__main__':
    st = [a for a in sys.argv[1:] if not a.startswith('--')]
    stages = {'mito': stage_mito, 'sample': stage_sample, 'smito': stage_smito, 'nuclear': stage_nuclear,
              'clean': stage_clean}
    todo = st or list(stages)
    os.makedirs(W, exist_ok=True)
    log(f'\n#### script 46 {" ".join(todo)} ({time.strftime("%Y-%m-%d %H:%M")}); minimap2 '
        + run(f'{MM} --version').strip() + '; samtools ' + run(f'{SAM} --version').split('\n')[0].split()[-1]
        + f'; pysam {pysam.__version__}; CPUs {T}; pairs per pool {NPAIRS:,}; seed {SEED}' + (' TEST' if TEST else ''))
    for s in todo:
        stages[s]()
    log(f'done {time.strftime("%Y-%m-%d %H:%M")}')
