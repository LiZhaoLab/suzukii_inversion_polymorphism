#!/usr/bin/env python3
"""DsuzINV script 82: McDonald-Kreitman (MK) tests for each arrangement of the four inversions, from the
individually sequenced US flies.

Question (follow-up of script 81): did adaptive amino-acid changes accumulate on one arrangement
(derived or ancestral) of an inversion since the two arrangements separated?

Flies: script 53 groups (genotypes/angsd/c1/groups.tsv, seed 20261116): for each inversion 20 unrelated US females
homozygous for the derived arrangement (<inv>_der) and 20 homozygous for the ancestral arrangement (<inv>_anc), plus
20 random US females (mixed). Females only, so X is diploid; equal group sizes, so polymorphism counts are comparable.
Allele frequencies: EM estimate from the beagle genotype likelihoods of the 225-fly campaign (script 40; ANGSD 0.940,
IsoJpt1.0, SNPs with P < 1e-6 and overall MAF >= 0.01, >= 113 flies with data) for the flies of each group (em_freq
copied from script 53). A site is used for a pair of groups only if >= MIN_IND of the 20 flies in each group have data.
Sites: coding positions of the 12,622 transcripts of the pool MK tests (../results/polarized_mk_excl), IsoJpt1.0 CDS
models (GCF_043229965.1, RS_2025_01). Transcripts whose CDS length is not a multiple of 3, whose first CDS has a phase
other than 0, or whose translation has an internal stop are excluded; positions in the CDS of more than one transcript
are excluded. Synonymous or nonsynonymous: the ancestral and the derived base are placed in the reference codon (other
codon positions from IsoJpt1.0); a change to a stop codon counts as nonsynonymous; sites whose ancestral codon is a
stop are excluded.
Polarization: ancestral base where D. subpulchrella and D. biarmipes agree (asm/outgroup/ancestral_Dsub_Dbia_IsoJpt1.0.fa,
script 41b); it must be one of the two alleles. x = derived-allele frequency in a group.

Classes for inversion I, derived group D and ancestral group A (primary thresholds HI = 0.9, LO = 0.1):
  derived-branch change (Dbr):   x_D >= HI and x_A <= LO   (arose or became fixed on the derived arrangement)
  ancestral-branch change (Abr): x_A >= HI and x_D <= LO
  polymorphism in G:             0.15 <= x_G < HI          (derived allele frequency >= 15%, as in the pool MK)
  frequency bins per group:      rare 0.025-0.15 (1-5 of 40 copies), intermediate 0.15-0.5, common 0.5-HI
  species divergence (sp):       CDS positions where IsoJpt1.0 differs from the ancestral base and that are not GL SNPs
                                 (D. suzukii-lineage fixed differences; positions without reads cannot be told apart)
Statistics (ratio of sums over genes; N/S = nonsynonymous / synonymous count):
  branch MK:      alpha_Dbr = 1 - (N/S polymorphism in D) / (N/S Dbr); same for A; Fisher test on the 2x2 table
  branch contrast: (N/S Dbr) / (N/S Abr); Fisher test
  arrangement MK: alpha_G = 1 - (N/S polymorphism in G) / (N/S sp); the two arrangements differ only through
                  polymorphism, so the contrast is (N/S polymorphism in D) / (N/S polymorphism in A); Fisher test
  95% intervals: bootstrap of 250-kb blocks (gene start), 2,000 replicates, seed 20261211.
Expectation without selection on the arrangements: a new arrangement descends from one chromosome. The derived alleles
it carried that were rare in the population become derived-branch changes; rare alleles are enriched for slightly
deleterious nonsynonymous changes, so N/S Dbr is expected to be HIGHER than N/S of common polymorphisms, which can look
like adaptation. Ancestral-branch changes come mainly from derived alleles that were already common (low N/S). Each
branch is therefore compared with the N/S of the polymorphism frequency bins as well.
Controls (same pair of groups, same classification): genes on an arm of the other major autosome (no known inversion;
3L for In(2R)A, 2L for In(3R)A and In(3R)B) for the autosomal inversions; X genes outside In(X)A and more than 1 Mb from its breakpoints for In(X)A. There both groups sample the same
population, so "branch changes" there measure the error rate of the classification, and N/S of polymorphism should not
differ between the groups.

Run from Dsuz_inversions/ (node184, nice): ~/anaconda3/envs/jupyter-ml/bin/python scripts/82_arrangement_mk.py
Outputs: results/DsuzINV_arrangement_mk{.log,_summary.tsv,_sites.tsv.gz,_branch_changes.tsv};
cache results/cache/arrangement_mk_glsites.tsv.gz (delete to re-read the beagle files).
"""
import collections
import gzip
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
from io import StringIO

import numpy as np
import pandas as pd
import pysam
from scipy.stats import fisher_exact

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUZ = os.path.dirname(P)
RES = os.path.join(P, 'results')
GLD = os.path.join(P, 'genotypes', 'angsd', 'gl225')
GROUPS = os.path.join(P, 'genotypes', 'angsd', 'c1', 'groups.tsv')
BAMS = os.path.join(P, 'genotypes', 'angsd', 'bams_225.txt')
REGIONS = os.path.join(P, 'data', 'angsd_regions_2Mb.txt')
REF = os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa')
ANC = os.path.join(P, 'asm', 'outgroup', 'ancestral_Dsub_Dbia_IsoJpt1.0.fa')
TXLIST = os.path.join(SUZ, 'results', 'polarized_mk_excl', 'JP-Sap.genes.tsv')
GFF = '/ru-auth/local/home/asato/scratch/genome/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.gff.gz'
OUT = os.path.join(RES, 'DsuzINV_arrangement_mk')
CACHE = os.path.join(RES, 'cache', 'arrangement_mk_glsites.tsv.gz')
SEED = 20261211
NBOOT = 2000
BLOCK = 250_000
MIN_IND = 15
NGRP = 20
THRESH = [(0.9, 0.1), (0.95, 0.05), (0.8, 0.2)]           # (HI, LO); first = primary
INVS = {'In2RA': 'In(2R)A', 'In3RA': 'In(3R)A', 'In3RB': 'In(3R)B', 'InXA': 'In(X)A'}
GROUP_NAMES = [f'{i}_{a}' for i in INVS for a in ('der', 'anc')] + ['mixed']
BASES = 'ACGT'                                            # ANGSD beagle allele codes 0-3
COMP = str.maketrans('ACGT', 'TGCA')
CODE = {a + b + c: 'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'[16 * i + 4 * j + k]
        for i, a in enumerate('TCAG') for j, b in enumerate('TCAG') for k, c in enumerate('TCAG')}

spec = importlib.util.spec_from_file_location('s81', os.path.join(P, 'scripts', '81_inversion_mk_fst_enrichment.py'))
s81 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s81)          # INV, INV_ARM, arm_of, region_of (same gene assignment as script 81)

log = []


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def em_freq(gl, has, iters=50):
    """Copied from script 53: ML minor-allele frequency per site from GLs (sites x flies x 3); flies without data
    (has False) are skipped."""
    nd = has.sum(1)
    f = np.full(gl.shape[0], 0.2)
    for _ in range(iters):
        pr = np.stack([(1 - f) ** 2, 2 * f * (1 - f), f ** 2], 1)[:, None, :] * gl
        pr /= pr.sum(2, keepdims=True)
        e = ((pr[:, :, 1] + 2 * pr[:, :, 2]) * has).sum(1) / (2 * np.maximum(nd, 1))
        if np.max(np.abs(e - f)) < 1e-6:
            f = e
            break
        f = e
    return f, nd


# ------------------------------------------------------------------ CDS models
def build_cds():
    tx = set(pd.read_csv(TXLIST, sep='\t').gene)
    ex, mrna = collections.defaultdict(list), {}
    with gzip.open(GFF, 'rt') as fh:
        for line in fh:
            if line[0] == '#':
                continue
            f = line.rstrip('\n').split('\t')
            if len(f) < 9 or f[2] not in ('CDS', 'mRNA'):
                continue
            if f[2] == 'CDS':
                m = re.search(r'Parent=rna-([^;]+)', f[8])
                if m and m.group(1) in tx:
                    ex[m.group(1)].append((f[0], int(f[3]), int(f[4]), f[6], int(f[7])))
            else:
                m = re.search(r'ID=rna-([^;]+)', f[8])
                if m and m.group(1) in tx:
                    g = re.search(r'gene=([^;]+)', f[8])
                    mrna[m.group(1)] = (f[0], int(f[3]), int(f[4]), g.group(1) if g else '')
    ref = pysam.FastaFile(REF)
    anc = pysam.FastaFile(ANC)
    models, bad = {}, collections.Counter()
    for t, e in ex.items():
        chrom, strand = e[0][0], e[0][3]
        if any(x[0] != chrom or x[3] != strand for x in e):
            bad['mixed chromosome or strand'] += 1
            continue
        e = sorted(e, key=lambda x: x[1], reverse=(strand == '-'))
        if e[0][4] != 0:
            bad['first CDS phase not 0'] += 1
            continue
        pos = np.concatenate([np.arange(a, b + 1) if strand == '+' else np.arange(b, a - 1, -1) for _, a, b, _, _ in e])
        seg = [(ref.fetch(chrom, a - 1, b).upper(), anc.fetch(chrom, a - 1, b).upper()) for _, a, b, _, _ in e]
        if strand == '+':
            rs, an = ''.join(s for s, _ in seg), ''.join(s for _, s in seg)
        else:
            rs = ''.join(s[::-1].translate(COMP) for s, _ in seg)
            an = ''.join(s[::-1].translate(COMP) for _, s in seg)
        an = ''.join(c if c in 'ACGT' else 'N' for c in an)
        if len(rs) % 3:
            bad['length not multiple of 3'] += 1
            continue
        prot = ''.join(CODE.get(rs[i:i + 3], 'X') for i in range(0, len(rs), 3))
        if '*' in prot[:-1]:
            bad['internal stop'] += 1
            continue
        c, s, en, sym = mrna[t]
        models[t] = dict(chrom=chrom, strand=strand, pos=pos, ref=rs, anc=an, start=s, end=en, symbol=sym,
                         arm=s81.arm_of(c, s, en), region=s81.region_of(c, s, en))
    say(f'CDS models: {len(models):,} of {len(tx):,} transcripts kept; excluded: {dict(bad)}')
    # positions in more than one CDS
    cnt = collections.Counter()
    for m in models.values():
        cnt.update(zip([m['chrom']] * len(m['pos']), m['pos'].tolist()))
    dup = {k for k, v in cnt.items() if v > 1}
    say(f'coding positions: {len(cnt):,}; in more than one transcript (excluded): {len(dup):,}')
    return models, dup


# ------------------------------------------------------------------ GL frequencies at coding SNPs
def gl_sites(models, dup):
    if os.path.exists(CACHE):
        say(f'reading cached GL site table {CACHE}')
        return pd.read_csv(CACHE, sep='\t')
    G = pd.read_csv(GROUPS, sep='\t')
    bams = [os.path.basename(x.strip()).replace('.bam', '') for x in open(BAMS) if x.strip()]
    idx = {r: i for i, r in enumerate(bams)}
    grp = {g: np.array([idx[r] for r in d.run]) for g, d in G.groupby('group')}
    assert set(grp) == set(GROUP_NAMES) and all(len(v) == NGRP for v in grp.values())
    keys = collections.defaultdict(set)
    for m in models.values():
        for p in m['pos'].tolist():
            if (m['chrom'], p) not in dup:
                keys[m['chrom']].add(p)
    rows = []
    regs = [x.strip() for x in open(REGIONS) if x.strip()]
    for reg in regs:
        c, se = reg.split(':')
        s, e = map(int, se.split('-'))
        kp = sorted(p for p in keys.get(c, ()) if s <= p <= e)
        if not kp:
            continue
        tag = reg.replace(':', '_').replace('-', '_')
        with tempfile.NamedTemporaryFile('w', suffix='.keys', delete=False) as kf:
            kf.write('\n'.join(f'{c}_{p}' for p in kp) + '\n')
        cmd = (f"zcat {GLD}/{tag}.beagle.gz | awk -F'\\t' 'NR==FNR{{k[$1];next}} FNR==1 || ($1 in k)' {kf.name} -")
        txt = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, check=True).stdout
        os.unlink(kf.name)
        df = pd.read_csv(StringIO(txt), sep='\t')
        if df.empty:
            continue
        pos = df.marker.str.rsplit('_', n=1).str[1].astype(int).values
        assert (df.marker.str.rsplit('_', n=1).str[0] == c).all()
        g3 = df.iloc[:, 3:].values.astype(np.float64).reshape(len(df), -1, 3)
        assert g3.shape[1] == len(bams)
        out = pd.DataFrame({'chrom': c, 'pos': pos, 'major': [BASES[i] for i in df.allele1],
                            'minor': [BASES[i] for i in df.allele2]})
        for g, ix in grp.items():
            gl = g3[:, ix, :]
            has = ~(np.abs(gl - 1 / 3).max(2) < 1e-4)
            f, nd = em_freq(gl, has)
            out[f'f_{g}'] = np.round(f, 4)
            out[f'nd_{g}'] = nd
        rows.append(out)
        print(f'{reg}: {len(kp):,} coding positions, {len(df):,} GL SNPs', flush=True)
    t = pd.concat(rows, ignore_index=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    t.to_csv(CACHE, sep='\t', index=False)
    return t


# ------------------------------------------------------------------ annotation
def annotate(models, dup, gl):
    """One row per coding SNP with ancestral base known: transcript, effect (N/S), derived-allele frequency per group."""
    glset = set(zip(gl.chrom, gl.pos))
    where = {}
    for t, m in models.items():
        for i, p in enumerate(m['pos'].tolist()):
            if (m['chrom'], p) in glset and (m['chrom'], p) not in dup:
                where[(m['chrom'], p)] = (t, i)
    rows, skip = [], collections.Counter()
    for r in gl.itertuples(index=False):
        t, i = where[(r.chrom, r.pos)]
        m = models[t]
        a = m['anc'][i]
        if a not in 'ACGT':
            skip['no ancestral base'] += 1
            continue
        al = {r.major, r.minor}
        if m['strand'] == '-':
            al = {x.translate(COMP) for x in al}
        if a not in al:
            skip['ancestral base is neither allele'] += 1
            continue
        d = (al - {a}).pop()
        k, cp = i // 3, i % 3
        cod = m['ref'][3 * k:3 * k + 3]
        ca, cd = cod[:cp] + a + cod[cp + 1:], cod[:cp] + d + cod[cp + 1:]
        if CODE[ca] == '*':
            skip['ancestral codon is a stop'] += 1
            continue
        eff = 'S' if CODE[ca] == CODE[cd] else 'N'
        d_genome = d.translate(COMP) if m['strand'] == '-' else d
        x = {g: (1 - getattr(r, f'f_{g}')) if d_genome == r.major else getattr(r, f'f_{g}') for g in GROUP_NAMES}
        row = dict(tx=t, symbol=m['symbol'], chrom=r.chrom, pos=r.pos, arm=m['arm'], region=m['region'],
                   gene_start=m['start'], effect=eff, anc=a, der=d, codon_anc=ca, codon_der=cd,
                   aa=f'{CODE[ca]}>{CODE[cd]}')
        row.update({f'x_{g}': round(x[g], 4) for g in GROUP_NAMES})
        row.update({f'nd_{g}': getattr(r, f'nd_{g}') for g in GROUP_NAMES})
        rows.append(row)
    say(f'coding GL SNPs: {len(gl):,}; annotated: {len(rows):,}; skipped: {dict(skip)}')
    return pd.DataFrame(rows)


def species_divergence(models, dup, glpos):
    """D. suzukii-lineage fixed differences per transcript: IsoJpt1.0 base differs from the ancestral base and the
    position is not a GL SNP. Returns DataFrame tx -> sp_N, sp_S."""
    out = {}
    for t, m in models.items():
        n = s = 0
        rs, an = m['ref'], m['anc']
        for i in range(len(rs)):
            a = an[i]
            if a == 'N' or a == rs[i]:
                continue
            p = int(m['pos'][i])
            if (m['chrom'], p) in dup or (m['chrom'], p) in glpos:
                continue
            k, cp = i // 3, i % 3
            cod = rs[3 * k:3 * k + 3]
            ca = cod[:cp] + a + cod[cp + 1:]
            if CODE[ca] == '*':
                continue
            if CODE[ca] == CODE[cod]:
                s += 1
            else:
                n += 1
        out[t] = (n, s)
    return pd.DataFrame.from_dict(out, orient='index', columns=['sp_N', 'sp_S'])


# ------------------------------------------------------------------ statistics
CLASSES = ['Dbr', 'Abr', 'polyD', 'polyA', 'rareD', 'rareA', 'interD', 'interA', 'commonD', 'commonA',
           'polyMix', 'sp']


def classify(s, inv, hi, lo):
    gd, ga = f'{inv}_der', f'{inv}_anc'
    ok = (s[f'nd_{gd}'] >= MIN_IND) & (s[f'nd_{ga}'] >= MIN_IND)
    xd, xa, xm = s[f'x_{gd}'], s[f'x_{ga}'], s['x_mixed']
    c = {'Dbr': ok & (xd >= hi) & (xa <= lo), 'Abr': ok & (xa >= hi) & (xd <= lo),
         'polyD': ok & (xd >= 0.15) & (xd < hi), 'polyA': ok & (xa >= 0.15) & (xa < hi),
         'rareD': ok & (xd >= 0.025) & (xd < 0.15), 'rareA': ok & (xa >= 0.025) & (xa < 0.15),
         'interD': ok & (xd >= 0.15) & (xd < 0.5), 'interA': ok & (xa >= 0.15) & (xa < 0.5),
         'commonD': ok & (xd >= 0.5) & (xd < hi), 'commonA': ok & (xa >= 0.5) & (xa < hi),
         'polyMix': (s['nd_mixed'] >= MIN_IND) & (xm >= 0.15) & (xm < hi)}
    return c


def block_counts(s, sp, txset, inv, hi, lo):
    """Counts per 250-kb block (gene start) for each class and effect; sp from species_divergence."""
    sub = s[s.tx.isin(txset)]
    c = classify(sub, inv, hi, lo)
    blk = sub.chrom + ':' + (sub.gene_start // BLOCK).astype(str)
    d = {}
    for k, m in c.items():
        for e in 'NS':
            d[f'{k}_{e}'] = (m & (sub.effect == e)).groupby(blk).sum()
    t = pd.DataFrame(d).fillna(0)
    spx = sp.loc[sorted(txset & set(sp.index))].copy()
    spx['blk'] = [models[x]['chrom'] + ':' + str(models[x]['start'] // BLOCK) for x in spx.index]
    t = t.join(spx.groupby('blk')[['sp_N', 'sp_S']].sum(), how='outer').fillna(0)
    return t, c, sub


def stats_from(v):
    """v: dict or Series of class sums -> statistics."""
    def r(k):
        return v[f'{k}_N'] / v[f'{k}_S'] if v[f'{k}_S'] > 0 else np.nan
    o = {f'NS_{k}': r(k) for k in CLASSES}
    o['alpha_Dbr'] = 1 - o['NS_polyD'] / o['NS_Dbr'] if o['NS_Dbr'] else np.nan
    o['alpha_Abr'] = 1 - o['NS_polyA'] / o['NS_Abr'] if o['NS_Abr'] else np.nan
    o['alpha_D'] = 1 - o['NS_polyD'] / o['NS_sp']
    o['alpha_A'] = 1 - o['NS_polyA'] / o['NS_sp']
    o['branch_ratio'] = o['NS_Dbr'] / o['NS_Abr'] if o['NS_Abr'] else np.nan
    o['poly_ratio'] = o['NS_polyD'] / o['NS_polyA']
    return o


def analyse(s, sp, txset, inv, hi, lo, rng, label):
    t, c, sub = block_counts(s, sp, txset, inv, hi, lo)
    tot = t.sum()
    st = stats_from(tot)
    row = dict(inversion=INVS[inv], set=label, HI=hi, LO=lo, transcripts=len(txset), blocks=len(t),
               snps_annotated=len(sub))
    row.update({k: int(v) for k, v in tot.items()})
    row.update(st)
    # Fisher tests (sites treated as independent)
    def fp(a, b):
        tab = [[int(tot[f'{a}_N']), int(tot[f'{a}_S'])], [int(tot[f'{b}_N']), int(tot[f'{b}_S'])]]
        return fisher_exact(tab)[1] if min(sum(tab[0]), sum(tab[1])) > 0 else np.nan
    row.update(P_MK_Dbr=fp('Dbr', 'polyD'), P_MK_Abr=fp('Abr', 'polyA'), P_branch=fp('Dbr', 'Abr'),
               P_poly=fp('polyD', 'polyA'))
    # block bootstrap
    vals = t.values
    cols = list(t.columns)
    bs = collections.defaultdict(list)
    for _ in range(NBOOT):
        smp = vals[rng.integers(0, len(vals), len(vals))].sum(0)
        o = stats_from(dict(zip(cols, smp)))
        for k in ('NS_Dbr', 'NS_Abr', 'NS_polyD', 'NS_polyA', 'NS_sp', 'alpha_Dbr', 'alpha_Abr', 'alpha_D',
                  'alpha_A', 'branch_ratio', 'poly_ratio'):
            bs[k].append(o[k])
    for k, v in bs.items():
        v = np.array(v, float)
        row[f'{k}_lo'] = np.nanpercentile(v, 2.5) if np.isfinite(v).sum() > NBOOT / 2 else np.nan
        row[f'{k}_hi'] = np.nanpercentile(v, 97.5) if np.isfinite(v).sum() > NBOOT / 2 else np.nan
    return row, c, sub


def main():
    global models
    rng = np.random.default_rng(SEED)
    say(f'DsuzINV script 82; python {sys.version.split()[0]}, pandas {pd.__version__}, numpy '
        f'{np.__version__}, pysam {pysam.__version__}; seed {SEED}; MIN_IND {MIN_IND} of {NGRP}; block {BLOCK:,} bp')
    say('Reference IsoJpt1.0 (GCF_043229965.1), annotation RS_2025_01; GLs: campaign dsuzinv_gl225 (ANGSD 0.940)')
    models, dup = build_cds()
    gl = gl_sites(models, dup)
    glpos = set(zip(gl.chrom, gl.pos))
    s = annotate(models, dup, gl)
    sp = species_divergence(models, dup, glpos)
    say(f'species divergence: {int(sp.sp_N.sum()):,} nonsynonymous, {int(sp.sp_S.sum()):,} synonymous D. suzukii-'
        f'lineage fixed differences in {len(sp):,} transcripts')
    G = pd.read_csv(GROUPS, sep='\t')
    say('group median coverage: ' + ', '.join(f'{g} {d.coverage.median():.1f}x' for g, d in G.groupby('group')))
    xchrom = 'NC_092084.1'
    xinv = [x for x in s81.INV if x[0] == 'In(X)A'][0]
    rows, branch_rows = [], []
    for inv, name in INVS.items():
        inside = {t for t, m in models.items() if m['region'] == name}
        if inv == 'InXA':
            l0, r1 = xinv[2][0], xinv[3][1]
            ctrl = {t for t, m in models.items() if m['arm'] == 'X' and m['region'] == 'out'
                    and (m['end'] < l0 - 1_000_000 or m['start'] > r1 + 1_000_000)}
        else:   # an arm of the other major autosome, so that the control is not linked to the inversion
            carm = '3L' if inv == 'In2RA' else '2L'
            ctrl = {t for t, m in models.items() if m['arm'] == carm and m['region'] == 'out'}
        for hi, lo in THRESH:
            for label, txset in (('inside', inside), ('control', ctrl)):
                row, c, sub = analyse(s, sp, txset, inv, hi, lo, rng, label)
                rows.append(row)
                if label == 'inside' and (hi, lo) == THRESH[0]:
                    for br in ('Dbr', 'Abr'):
                        b = sub[c[br]].copy()
                        b.insert(0, 'branch', 'derived' if br == 'Dbr' else 'ancestral')
                        b.insert(0, 'inversion', name)
                        branch_rows.append(b[['inversion', 'branch', 'tx', 'symbol', 'chrom', 'pos', 'effect',
                                              'aa', 'codon_anc', 'codon_der', f'x_{inv}_der', f'x_{inv}_anc',
                                              'x_mixed']].rename(columns={f'x_{inv}_der': 'x_derived_group',
                                                                          f'x_{inv}_anc': 'x_ancestral_group'}))
    res = pd.DataFrame(rows)
    res.to_csv(OUT + '_summary.tsv', sep='\t', index=False, float_format='%.4g')
    s.to_csv(OUT + '_sites.tsv.gz', sep='\t', index=False)
    br = pd.concat(branch_rows)
    br.to_csv(OUT + '_branch_changes.tsv', sep='\t', index=False)

    pd.set_option('display.width', 250)
    f3 = lambda x: f'{x:.3g}'
    for hi, lo in THRESH:
        r = res[(res.HI == hi)]
        say(f'\n== Thresholds: branch change if x >= {hi} in one group and <= {lo} in the other; polymorphism 0.15 <= x < {hi}')
        say('-- counts (N, S)')
        say(r[['inversion', 'set', 'transcripts', 'Dbr_N', 'Dbr_S', 'Abr_N', 'Abr_S', 'polyD_N', 'polyD_S', 'polyA_N',
               'polyA_S', 'sp_N', 'sp_S']].to_string(index=False))
        say('-- N/S ratios with 95% block-bootstrap intervals; Fisher P (sites independent)')
        for x in r.itertuples():
            say(f'  {x.inversion:8s} {x.set:8s} Dbr {x.NS_Dbr:.3f} [{x.NS_Dbr_lo:.3f}-{x.NS_Dbr_hi:.3f}]  '
                f'Abr {x.NS_Abr:.3f} [{x.NS_Abr_lo:.3f}-{x.NS_Abr_hi:.3f}]  polyD {x.NS_polyD:.3f} '
                f'[{x.NS_polyD_lo:.3f}-{x.NS_polyD_hi:.3f}]  polyA {x.NS_polyA:.3f} [{x.NS_polyA_lo:.3f}-'
                f'{x.NS_polyA_hi:.3f}]  sp {x.NS_sp:.3f}  | P_MK_Dbr {x.P_MK_Dbr:.2g}  P_MK_Abr {x.P_MK_Abr:.2g}  '
                f'P_branch {x.P_branch:.2g}  P_poly {x.P_poly:.2g}')
        say('-- alpha (branch MK: own-arrangement polymorphism vs branch changes; arrangement MK: vs species divergence)')
        for x in r.itertuples():
            say(f'  {x.inversion:8s} {x.set:8s} alpha_Dbr {x.alpha_Dbr:+.3f} [{x.alpha_Dbr_lo:+.3f} to '
                f'{x.alpha_Dbr_hi:+.3f}]  alpha_Abr {x.alpha_Abr:+.3f} [{x.alpha_Abr_lo:+.3f} to {x.alpha_Abr_hi:+.3f}]'
                f'  | alpha_D {x.alpha_D:.3f} [{x.alpha_D_lo:.3f}-{x.alpha_D_hi:.3f}]  alpha_A {x.alpha_A:.3f} '
                f'[{x.alpha_A_lo:.3f}-{x.alpha_A_hi:.3f}]  polyD/polyA {x.poly_ratio:.3f} [{x.poly_ratio_lo:.3f}-'
                f'{x.poly_ratio_hi:.3f}]  Dbr/Abr {x.branch_ratio:.3f} [{x.branch_ratio_lo:.3f}-{x.branch_ratio_hi:.3f}]')
        if (hi, lo) == THRESH[0]:
            say('-- N/S by derived-allele frequency bin (rare 0.025-0.15, intermediate 0.15-0.5, common 0.5-0.9) '
                'and polymorphism of the mixed group')
            say(r[['inversion', 'set', 'NS_rareD', 'NS_interD', 'NS_commonD', 'NS_rareA', 'NS_interA', 'NS_commonA',
                   'NS_polyMix', 'NS_Dbr', 'NS_Abr']].to_string(index=False, float_format=f3))
            say('-- counts by frequency bin (N/S)')
            say(r[['inversion', 'set'] + [f'{k}_{e}' for k in ('rareD', 'interD', 'commonD', 'rareA', 'interA',
                                                              'commonA') for e in 'NS']].to_string(index=False))
    say('\n== Nonsynonymous branch changes inside the inversions (primary thresholds): genes')
    nb = br[br.effect == 'N']
    for (inv, b), h in nb.groupby(['inversion', 'branch'], sort=False):
        say(f'  {inv} {b} branch: {len(h)} changes in {h.tx.nunique()} genes: '
            + ', '.join(f'{sym or tx} {aa}' for sym, tx, aa in zip(h.symbol, h.tx, h.aa)))
    with open(OUT + '.log', 'w') as fh:
        fh.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
