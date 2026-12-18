#!/usr/bin/env python3
"""DsuzINV script 88: do ancestral chromosomes in Japan and South Korea carry the alleles of the derived
arrangement more often than ancestral chromosomes in China? (Follow-up of scripts 84 and 85.)

Background. The derived arrangements are at 0.68-0.90 in the Japanese pools and 0.01-0.11 in the Chinese pools (S5).
Under the local-adaptation model of Kirkpatrick and Barton (2006), the derived arrangement captured alleles that are
favoured where it is common; those alleles are then also favoured on ancestral chromosomes there. Under neutral gene
flux (gene conversion and double crossovers in heterokaryotypes), ancestral chromosomes acquire derived-arrangement
alleles at a rate proportional to the frequency of the derived arrangement, so they also do so faster in Japan and
Korea than in China. Both models therefore predict the same direction. The size of the excess is compared with the
neutral gene-flux simulations of script 89; this script measures it.

Data (all on disk; nothing new downloaded):
- SNPs: the GL SNPs of script 84 (results/cache/DsuzINV_inv_glsnps.tsv.gz) between the inner breakpoint edges,
  with >= 15 of 20 flies with data in the US derived and the US ancestral group (script 53 groups), and
  |x_der - x_anc| >= 0.5 (US groups). Allele D = the allele more frequent on derived chromosomes; d, a = its
  frequency in the US derived and ancestral group (clipped to 0.01-0.99).
- Chromosomes of the ancestral arrangement:
  * South Korea: wild flies (Lewald et al. 2021, in_main), ancestral homokaryotypes and heterokaryotypes.
  * Japan: the five Ehime laboratory-strain flies (kept since 2002; pairwise kinship 0.42, so they are counted as ONE
    unit, the mean of their estimates), and the hifiasm haplotypes of the IsoJpt1.0 isofemale line (script 32) where
    the haplotype carries the ancestral arrangement (hap2 at In(2R)A; hap1 and hap2 at In(3R)B).
  * China: the nine wild Chengdu flies (Camus et al. 2025; all ancestral homokaryotypes, script 37) and the China
    Yantai assembly GCA_050084665.1 (ancestral at all four; In(X)A by the partner rule, with an extra 0.64-Mb segment).
  * Reference levels: US flies not used to choose the SNPs (in_main, not in the script-53 groups of that inversion,
    not Hawaii). Their h is > 0 because SNPs were selected for a large difference in the US groups (regression to
    the mean); native groups are compared with each other, which removes this shared bias.
  * Method checks: derived homokaryotypes (US held-out, Korea, Ehime) and assemblies with the derived arrangement
    (expected h near 1).
  * X: females only (male X GLs are unreliable); all Korean, Ehime and Chengdu flies are female.
- Assembly alleles: contigs aligned to the IsoJpt1.0 interior of the inversion (minimap2 2.30 -cx asm5 --cs
  --secondary=no); alignment pieces with MAPQ >= 20 and >= 2 kb on the reference (haplotypes that differ from the
  reference break into many pieces at large insertions and deletions); positions covered by two pieces with different
  bases, or deleted in the assembly, are set to missing. [Changed before any result was used: the
  first version required >= 20 kb per alignment and kept only 2-3% of the interior of ancestral haplotypes.]

Statistic. For one chromosome, h is the position of its alleles between the US ancestral (h = 0) and US derived
(h = 1) frequencies: each of its alleles is D with probability q_i(h) = a_i + h (d_i - a_i), clipped to 0.005-0.995.
Composite log-likelihood over SNPs, using the genotype likelihoods (GLs):
  ancestral homokaryotype: genotype ~ Binomial(2, q_i(h)); h of the mean of its two ancestral chromosomes;
  heterokaryotype: one derived chromosome (D with probability d_i) plus one ancestral chromosome (q_i(h));
  haploid assembly: allele ~ Bernoulli(q_i(h)).
Maximum likelihood over a grid h = -0.5 to 1.5 (step 0.01), for the whole interior and per 250-kb window. 95% interval
of the interior estimate: 1,000 bootstrap resamples of 500-kb blocks of SNPs (seed 20261211). A composite likelihood
ignores linkage between SNPs, so only the bootstrap intervals are used.

Comparisons (pre-specified): per inversion, unit means of h for Japan, Korea and China (each fly, the Ehime set and
each assembly haplotype = one unit). Delta_JP = mean h(Japan) - mean h(China); Delta_KR = mean h(Korea) - mean
h(China). One-sided permutation test (Delta > 0) of the region labels among the units of the two regions (all
combinations). BH FDR over the 8 tests. Technically matched contrast (no GLs): IsoJpt-line haplotypes vs Yantai.
Secondary, descriptive: the per-window profile of Delta along each inversion, and its mean in the windows of the
test-1 candidate peaks (script 84) and the test-2 windows (script 85) versus all other windows.

Known limits (stated before the run): few native ancestral chromosomes (Japan: 1-3 units per inversion, Ehime only
a laboratory strain; Korea: 1-6 chromosomes from one site); Chengdu flies have 2 x 250-bp reads and a different
library type than the Lewald flies, so their genotype errors differ (checked with the haploid assemblies, which have no
GLs, and with the correlation of h with depth among US held-out flies).

Run from Dsuz_inversions/: nice ~/anaconda3/envs/jupyter-ml/bin/python scripts/88_native_ancestral_chromosomes.py
Outputs: results/DsuzINV_native_ancestral{.log,_units.tsv,_windows.tsv,_tests.tsv}; caches in
results/cache/DsuzINV_native_gl.npz and results/native_anc/ (alignments).
"""
import gzip
import importlib.util
import itertools
import os
import subprocess

import numpy as np
import pandas as pd
import pysam

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
GLD = os.path.join(P, 'genotypes', 'angsd', 'gl225')
OUT = os.path.join(RES, 'DsuzINV_native_ancestral')
GLCACHE = os.path.join(RES, 'cache', 'DsuzINV_native_gl.npz')
WD = os.path.join(RES, 'native_anc')
REF = os.path.join(P, 'data', 'ref', 'IsoJpt1.0.fa')
MM2 = '/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/minimap2'
SEED = 20261211
DMIN = 0.5
MIN_ND = 15
WINDOW = 250_000
BLOCK = 500_000
MIN_PIECE = 2_000
NBOOT = 1000
H = np.round(np.arange(-0.5, 1.5001, 0.01), 2)
PUB = os.path.join(P, 'public_data', 'A_assemblies')
ASM = {  # name: (region, kind, sequence file, PAF of IsoJpt1.0 (query) vs the assembly (target))
    'JP IsoJpt-line hap1': ('Japan', 'gfa', 'asm/hifiasm_IsoJap/IsoJap.bp.hap1.p_ctg.gfa', 'asm/IsoJpt_vs_hifiasm_hap1.paf'),
    'JP IsoJpt-line hap2': ('Japan', 'gfa', 'asm/hifiasm_IsoJap/IsoJap.bp.hap2.p_ctg.gfa', 'asm/IsoJpt_vs_hifiasm_hap2.paf'),
    'CN Yantai': ('China', 'fa', f'{PUB}/GCA_050084665.1/ncbi_dataset/data/GCA_050084665.1/GCA_050084665.1_ASM5008466v1_genomic.fna',
                  'asm/IsoJpt_vs_Yantai.paf'),
    'UK primary': ('Europe', 'fa', f'{PUB}/GCA_986694505.1/ncbi_dataset/data/GCA_986694505.1/GCA_986694505.1_idDroSuzu1.1_genomic.fna',
                   'asm/IsoJpt_vs_UKpri.paf'),
    'UK alternate': ('Europe', 'fa', f'{PUB}/GCA_986694565.1/ncbi_dataset/data/GCA_986694565.1/GCA_986694565.1_idDroSuzu1.1_alternate_haplotype_genomic.fna',
                     'asm/IsoJpt_vs_UKalt.paf'),
    'Romania': ('Europe', 'fa', f'{PUB}/GCA_037074645.2/ncbi_dataset/data/GCA_037074645.2/GCA_037074645.2_Dsuzukii_GB_ls_coga_4_min_genomic.fna',
                'asm/IsoJpt_vs_Romania.paf'),
}
# arrangement of each assembly (results/DsuzINV_assembly_arrangements.tsv; DsuzINV_hifiasm_arrangements.tsv,
# hap2 In(2R)A by the partner rule; Yantai In(X)A by the partner rule); unresolved ones left out
ASM_ARR = {'JP IsoJpt-line hap1': {'In(2R)A': 'der', 'In(3R)B': 'anc', 'In(X)A': 'der'},
           'JP IsoJpt-line hap2': {'In(2R)A': 'anc', 'In(3R)A': 'der', 'In(3R)B': 'anc'},
           'CN Yantai': {'In(2R)A': 'anc', 'In(3R)A': 'anc', 'In(3R)B': 'anc', 'In(X)A': 'anc'},
           'UK primary': {'In(2R)A': 'anc', 'In(3R)A': 'der', 'In(3R)B': 'der', 'In(X)A': 'anc'},
           'UK alternate': {'In(2R)A': 'anc', 'In(3R)B': 'der'},
           'Romania': {'In(3R)A': 'der', 'In(3R)B': 'der'}}
LAB = {'In(2R)A': '2R 7.41-17.59', 'In(3R)A': '3 70.69-77.06', 'In(X)A': 'X 17.94-21.88'}
BASES = 'ACGT'

spec = importlib.util.spec_from_file_location('s84', os.path.join(P, 'scripts', '84_arrangement_differentiation_profile.py'))
s84 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s84)
LOG = []


def say(s=''):
    print(s, flush=True)
    LOG.append(str(s))


def snp_table():
    inv = s84.inv_table()
    s = pd.read_csv(s84.CACHE, sep='\t')
    out = []
    for _, v in inv.iterrows():
        t = s[(s.inv == v.inv) & (s.pos > v.bl) & (s.pos < v.br) & (s.nd_der >= MIN_ND) & (s.nd_anc >= MIN_ND)].copy()
        t['delta'] = t.x_der - t.x_anc
        t = t[t.delta.abs() >= DMIN].copy()
        t['D_is_minor'] = t.delta > 0
        t['d'] = np.where(t.D_is_minor, t.x_der, 1 - t.x_der).clip(0.01, 0.99)
        t['a'] = np.where(t.D_is_minor, t.x_anc, 1 - t.x_anc).clip(0.01, 0.99)
        t['D'] = [BASES[int(m if dm else j)] for m, j, dm in zip(t.minor, t.major, t.D_is_minor)]
        t['notD'] = [BASES[int(j if dm else m)] for m, j, dm in zip(t.minor, t.major, t.D_is_minor)]
        t['bl'], t['br'], t['tag'] = v.bl, v.br, v.tag
        out.append(t)
    return pd.concat(out, ignore_index=True), inv


def fly_sets(inv):
    S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run')
    F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
    B = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t').set_index('run')
    q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run')
    C = pd.read_csv(os.path.join(RES, 'DsuzINV_chengdu_genotypes.tsv'), sep='\t')
    C = C[C.group == 'Chengdu']                                  # the table also holds Lewald control flies
    assert C.run.nunique() == 9
    G = pd.read_csv(s84.GROUPS, sep='\t')
    assert (C.snp_best == 'anc/anc').all() and (C.sex == 'female').all()
    chengdu = sorted(C.run.unique())
    kr = [r for r in S.index[S.in_main] if q.loc[r, 'population'] == 'SouthKorea']
    ehime = [r for r in q.index if str(q.loc[r, 'population']).startswith('Japan')]
    us = [r for r in S.index[S.in_main] if str(q.loc[r, 'population']).startswith('USA') and q.loc[r, 'population'] != 'USA_Hawaii']
    female = {r: q.loc[r, 'xa_iso'] >= 0.90 for r in kr + ehime + us}
    sets = {}
    for _, v in inv.iterrows():
        if v.inv == 'In(3R)B':
            call = {r: {'ref/ref': 'anc', 'ref/alt': 'het', 'alt/alt': 'der'}.get(B.inv3RB_call.get(r)) for r in kr + ehime + us}
        else:
            d = F[F.inversion == LAB[v.inv]].set_index('run')
            call = {r: {'alt/alt': 'anc', 'ref/alt': 'het', 'ref/ref': 'der'}.get(d.loc[r, 'final_call']) for r in kr + ehime + us}
        grp = set(G.run[G.group.isin([f'{v.tag}_der', f'{v.tag}_anc'])])
        ok = (lambda r: v.inv != 'In(X)A' or female[r])
        rows = []
        for r in kr:
            if ok(r) and call[r]:
                rows.append((r, 'South Korea', call[r]))
        for r in ehime:
            if ok(r) and call[r]:
                rows.append((r, 'Japan (Ehime lab strain)', call[r]))
        for r in chengdu:
            rows.append((r, 'China (Chengdu)', 'anc'))
        for r in us:
            if r not in grp and ok(r) and call[r] in ('anc', 'der'):
                rows.append((r, 'US held-out', call[r]))
        sets[v.inv] = pd.DataFrame(rows, columns=['run', 'region', 'call'])
    return sets


def read_gls(snps, sets):
    """GLs (SNPs x flies x 3, beagle order: major/major, major/minor, minor/minor) for the selected SNPs."""
    flies_all = set(itertools.chain.from_iterable(s.run for s in sets.values()))
    bams = [os.path.basename(x.strip()).replace('.bam', '') for x in open(s84.BAMS) if x.strip()]
    idx = {r: i for i, r in enumerate(bams)}
    fi = np.array(sorted(idx[r] for r in flies_all))       # file order: usecols returns columns in file order
    order = [bams[i] for i in fi]
    if os.path.exists(GLCACHE):
        z = np.load(GLCACHE, allow_pickle=True)
        if list(z['flies']) == order and np.array_equal(z['key'], snps.chrom.str.cat(snps.pos.astype(str), sep='_').values.astype('U')):
            say(f'reading cached GLs {GLCACHE}')
            return z['gl'], order
    regs = [x.strip() for x in open(s84.REGIONS) if x.strip()]
    gl = np.full((len(snps), len(order), 3), np.nan)
    key = {(c, p): k for k, (c, p) in enumerate(zip(snps.chrom, snps.pos))}
    for reg in regs:
        c, se = reg.split(':')
        s0, e0 = map(int, se.split('-'))
        sub = snps[(snps.chrom == c) & (snps.pos >= s0) & (snps.pos <= e0)]
        if sub.empty:
            continue
        f = os.path.join(GLD, reg.replace(':', '_').replace('-', '_') + '.beagle.gz')
        cols = [0, 1, 2] + [3 + 3 * i + k for i in fi for k in range(3)]
        df = pd.read_csv(f, sep='\t', usecols=cols, dtype={0: str})
        pos = df.iloc[:, 0].str.rsplit('_', n=1).str[1].astype(int).values
        want = set(sub.pos)
        rows = [k for k, p in enumerate(pos) if p in want]
        for k in rows:
            j = key[(c, pos[k])]
            assert int(df.iloc[k, 1]) == snps.major.iat[j] and int(df.iloc[k, 2]) == snps.minor.iat[j]
        g = df.iloc[rows, 3:].values.astype(np.float64).reshape(len(rows), len(order), 3)
        gl[[key[(c, pos[k])] for k in rows]] = g
        print(f'{reg}: {len(rows):,} of {len(sub):,} SNPs', flush=True)
    assert not np.isnan(gl).any()
    np.savez_compressed(GLCACHE, gl=gl, flies=np.array(order), key=snps.chrom.str.cat(snps.pos.astype(str), sep='_').values.astype('U'))
    return gl, order


def contigs_for(paf, chrom, lo, hi):
    names = set()
    for line in open(os.path.join(P, paf)):
        f = line.split('\t')
        if f[0] == chrom and int(f[3]) > lo and int(f[2]) < hi and int(f[10]) >= 50_000 and int(f[11]) >= 5:
            names.add(f[5])
    return sorted(names)


def write_contigs(kind, path, names, out):
    if kind == 'gfa':
        want = set(names)
        with open(path) as fh, open(out, 'w') as fo:
            for line in fh:
                if line.startswith('S\t'):
                    f = line.split('\t', 3)
                    if f[1] in want:
                        fo.write(f'>{f[1]}\n{f[2]}\n')
    else:
        fa = pysam.FastaFile(path)
        with open(out, 'w') as fo:
            for n in names:
                fo.write(f'>{n}\n{fa.fetch(n)}\n')


def assembly_alleles(name, inv_row, snps_inv):
    """1 = D allele, 0 = other allele of the SNP, -1 = missing/conflict/third base. minimap2 PAF with the cs tag
    (cs is written on the reference strand, so reverse-strand pieces need no conversion). Divergent haplotypes align
    in many pieces (breaks at large indels), so pieces >= MIN_PIECE bp with MAPQ >= 20 are used."""
    import re
    region, kind, path, paf = ASM[name]
    path = path if os.path.isabs(path) else os.path.join(P, path)
    os.makedirs(WD, exist_ok=True)
    tagn = f"{name.replace(' ', '_')}_{inv_row.tag}"
    out = os.path.join(WD, tagn + '.cs.paf.gz')
    lo, hi = int(inv_row.bl), int(inv_row.br)
    rf = os.path.join(WD, f'IsoJpt_{inv_row.tag}_interior.fa')
    if not os.path.exists(rf):
        seq = pysam.FastaFile(REF).fetch(inv_row.chrom, lo - 1, hi)
        open(rf, 'w').write(f'>interior\n{seq}\n')
    if not os.path.exists(out):
        names = contigs_for(paf, inv_row.chrom, lo, hi)
        assert names, (name, inv_row.inv)
        qf = os.path.join(WD, tagn + '_contigs.fa')
        if not os.path.exists(qf):
            write_contigs(kind, path, names, qf)
        tmp = out + '.tmp'
        with open(tmp, 'wb') as fo, open(os.path.join(WD, tagn + '.mm2.log'), 'w') as fl:
            p1 = subprocess.Popen([MM2, '-cx', 'asm5', '--cs', '--secondary=no', '-t', '2', rf, qf], stdout=subprocess.PIPE, stderr=fl)
            p2 = subprocess.Popen(['gzip', '-c'], stdin=p1.stdout, stdout=fo)
            p1.stdout.close()
            assert p2.wait() == 0 and p1.wait() == 0
        os.replace(tmp, out)
    refseq = np.frombuffer(pysam.FastaFile(rf).fetch('interior').upper().encode(), np.uint8)
    n = hi - lo + 1
    assert len(refseq) == n
    base = np.zeros(n, np.uint8)              # 0 = none, 1 = conflict or deleted in the assembly, else ASCII base
    covered, pieces = 0, 0
    tok = re.compile(r'(:[0-9]+)|(\*[a-z][a-z])|(\+[a-z]+)|(-[a-z]+)')

    def put(r0, b):
        cur = base[r0:r0 + len(b)]
        clash = (cur > 1) & (cur != b)
        new0 = cur == 0
        cur[new0] = b[new0]
        cur[clash] = 1
        base[r0:r0 + len(b)] = cur

    with gzip.open(out, 'rt') as fh:
        for line in fh:
            f = line.rstrip('\n').split('\t')
            t0, t1, mq = int(f[7]), int(f[8]), int(f[11])
            if t1 - t0 < MIN_PIECE or mq < 20:
                continue
            cs = next(x[5:] for x in f[12:] if x.startswith('cs:Z:'))
            r = t0
            for m in tok.finditer(cs):
                g = m.group(0)
                if g[0] == ':':
                    ln = int(g[1:])
                    put(r, refseq[r:r + ln])
                    r += ln
                elif g[0] == '*':
                    put(r, np.array([ord(g[2].upper())], np.uint8))
                    r += 1
                elif g[0] == '-':
                    ln = len(g) - 1
                    base[r:r + ln] = 1
                    r += ln
            assert r == t1, (name, r, t1)
            covered += t1 - t0
            pieces += 1
    i = snps_inv.pos.values - lo
    b = np.array([chr(x) if x > 1 else 'N' for x in base[i]])
    al = np.where(b == snps_inv.D.values, 1, np.where(b == snps_inv.notD.values, 0, -1))
    return al, covered / n, pieces


def loglik_curves(kind, gl, d, a):
    """Per-SNP log-likelihood over the grid H. gl: SNPs x 3 GLs ordered by number of D alleles (0, 1, 2), or the
    haploid allele (1/0/-1) for kind 'hap'."""
    q = np.clip(a[:, None] + H[None, :] * (d - a)[:, None], 0.005, 0.995)
    if kind == 'hap':
        x = gl
        ll = np.where(x[:, None] == 1, np.log(q), np.log(1 - q))
        ll[x < 0] = 0.0
        return ll
    if kind == 'anc':
        p0, p1, p2 = (1 - q) ** 2, 2 * q * (1 - q), q ** 2
    elif kind == 'het':
        dd = d[:, None]
        p0, p1, p2 = (1 - dd) * (1 - q), dd * (1 - q) + (1 - dd) * q, dd * q
    elif kind == 'der':        # method check: derived homokaryotype, same model as 'anc'
        p0, p1, p2 = (1 - q) ** 2, 2 * q * (1 - q), q ** 2
    ll = np.log(gl[:, 0, None] * p0 + gl[:, 1, None] * p1 + gl[:, 2, None] * p2)
    nodata = np.abs(gl - 1 / 3).max(1) < 1e-4
    ll[nodata] = 0.0
    return ll


def ml(ll):
    return H[np.argmax(ll.sum(0))]


def main():
    say(f'DsuzINV script 88 (native ancestral chromosomes), {pd.Timestamp.now():%Y-%m-%d %H:%M}; numpy {np.__version__}, '
        f'pandas {pd.__version__}, pysam {pysam.__version__}; minimap2 '
        f'{subprocess.run([MM2, "--version"], capture_output=True, text=True).stdout.strip()}; seed {SEED}; '
        f'|delta| >= {DMIN}; window {WINDOW:,}; bootstrap block {BLOCK:,}, {NBOOT} resamples')
    rng = np.random.default_rng(SEED)
    snps, inv = snp_table()
    sets = fly_sets(inv)
    gl_all, flies = read_gls(snps, sets)
    col = {r: k for k, r in enumerate(flies)}
    units, wrows, trows = [], [], []
    for _, v in inv.iterrows():
        sv = snps[snps.inv == v.inv].reset_index(drop=True)
        rowsel = np.where(snps.inv.values == v.inv)[0]
        d, a = sv.d.values, sv.a.values
        win = ((sv.pos.values - v.bl) // WINDOW).astype(int)
        blk = ((sv.pos.values - v.bl) // BLOCK).astype(int)
        say(f'\n== {v.inv} ({v.chrom}:{v.bl:,}-{v.br:,}): {len(sv):,} SNPs with |delta| >= {DMIN}; '
            f'{(sv.D_is_minor).mean():.2f} with D = minor allele; windows {win.max() + 1}')
        fs = sets[v.inv]
        say('   flies: ' + '; '.join(f'{rg} {c} {((fs.region == rg) & (fs.call == c)).sum()}'
                                       for rg in fs.region.unique() for c in ('anc', 'het', 'der')
                                       if ((fs.region == rg) & (fs.call == c)).sum()))
        cand = []
        for _, f in fs.iterrows():
            g = gl_all[rowsel][:, col[f.run], :]
            g = np.where(sv.D_is_minor.values[:, None], g, g[:, ::-1])     # order by number of D alleles
            cand.append((f.run, f.region, f.call, loglik_curves(f.call, g, d, a)))
        for name, arr in ASM_ARR.items():
            if v.inv in arr:
                al, cov, npc = assembly_alleles(name, v, sv)
                say(f'   assembly {name} ({arr[v.inv]}): {npc} alignment pieces; interior covered {cov:.2f} (sum of piece lengths / interior); '
                    f'SNPs with an allele {(al >= 0).mean():.3f} (D {(al == 1).sum():,}, other {(al == 0).sum():,}); '
                    f'third base or conflict at covered SNPs {((al < 0)).sum():,}')
                cand.append((name, ASM[name][0] + ' assembly', 'hap-' + arr[v.inv], loglik_curves('hap', al, d, a)))
        for run, region, call, ll in cand:
            h = ml(ll)
            bl_ll = np.array([ll[blk == b].sum(0) for b in range(blk.max() + 1)])
            boot = H[np.argmax(bl_ll[rng.integers(0, len(bl_ll), (NBOOT, len(bl_ll)))].sum(1), axis=1)]
            nsnp = int((ll != 0).any(1).sum())
            units.append(dict(inv=v.inv, unit=run, region=region, call=call, h=h, lo95=np.percentile(boot, 2.5),
                              hi95=np.percentile(boot, 97.5), snps_with_data=nsnp))
            for w in range(win.max() + 1):
                m = win == w
                if m.sum() >= 20:
                    wrows.append(dict(inv=v.inv, unit=run, region=region, call=call, w=w,
                                      start=v.bl + w * WINDOW, h=ml(ll[m]), snps=int(m.sum())))
        U = pd.DataFrame([u for u in units if u['inv'] == v.inv])
        for (rg, c), t in U.groupby(['region', 'call']):
            say(f'   {rg:28s} {c:8s} n {len(t):3d}  h mean {t.h.mean():+.3f} (range {t.h.min():+.2f} to {t.h.max():+.2f})')
    U = pd.DataFrame(units)
    W = pd.DataFrame(wrows)
    # ---- unit definitions for the native comparison (ancestral chromosomes only)
    def native_units(inv_name):
        t = U[U.inv == inv_name]
        out = {'Japan': [], 'South Korea': [], 'China': []}
        e = t[(t.region == 'Japan (Ehime lab strain)') & t.call.isin(['anc', 'het'])]
        if len(e):
            out['Japan'].append(('Ehime set', e.h.mean()))
        for _, r in t[(t.region == 'Japan assembly') & (t.call == 'hap-anc')].iterrows():
            out['Japan'].append((r.unit, r.h))
        for _, r in t[(t.region == 'South Korea') & t.call.isin(['anc', 'het'])].iterrows():
            out['South Korea'].append((r.unit, r.h))
        for _, r in t[t.region == 'China (Chengdu)'].iterrows():
            out['China'].append((r.unit, r.h))
        for _, r in t[(t.region == 'China assembly') & (t.call == 'hap-anc')].iterrows():
            out['China'].append((r.unit, r.h))
        return out
    say('\n== Native comparison: mean h of ancestral chromosomes (units), Delta vs China, one-sided permutation P')
    for name in inv.inv:
        nu = native_units(name)
        cn = np.array([h for _, h in nu['China']])
        for rg in ('Japan', 'South Korea'):
            x = np.array([h for _, h in nu[rg]])
            if not len(x):
                say(f'   {name} {rg}: no ancestral chromosome')
                trows.append(dict(inv=name, region=rg, n_units=0, n_china=len(cn)))
                continue
            obs = x.mean() - cn.mean()
            allh = np.concatenate([x, cn])
            combs = list(itertools.combinations(range(len(allh)), len(x)))
            null = np.array([allh[list(c)].mean() - np.delete(allh, list(c)).mean() for c in combs])
            p = (null >= obs - 1e-12).mean()
            say(f'   {name} {rg}: {len(x)} units (' + ', '.join(f'{u} {h:+.3f}' for u, h in nu[rg]) + f'); China '
                f'{len(cn)} units mean {cn.mean():+.3f} (range {cn.min():+.3f} to {cn.max():+.3f}); Delta {obs:+.3f}; '
                f'P {p:.4g} ({len(combs)} label sets)')
            trows.append(dict(inv=name, region=rg, n_units=len(x), mean_h=x.mean(), n_china=len(cn), mean_h_china=cn.mean(),
                              delta=obs, p_perm=p, n_label_sets=len(combs)))
    T = pd.DataFrame(trows)
    ok = T.p_perm.notna()
    T.loc[ok, 'q_bh'] = s84_bh(T.loc[ok, 'p_perm'].values)
    say('   BH over the tests with units: ' + ', '.join(f'{r.inv} {r.region} q {r.q_bh:.3g}' for _, r in T[ok].iterrows()))
    # ---- technically matched contrast: assemblies only
    say('\n== Assemblies only (no genotype likelihoods): h of ancestral haplotypes')
    for name in inv.inv:
        t = U[(U.inv == name) & U.region.str.endswith('assembly')]
        say(f'   {name}: ' + '; '.join(f'{r.unit} [{r.call}] {r.h:+.3f} ({r.lo95:+.2f} to {r.hi95:+.2f})' for _, r in t.iterrows()))
    # ---- technical check: h vs depth among US held-out ancestral flies
    q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run')
    say('\n== Check: Spearman correlation of h with mapped reads among US held-out ancestral homokaryotypes')
    from scipy.stats import spearmanr
    for name in inv.inv:
        t = U[(U.inv == name) & (U.region == 'US held-out') & (U.call == 'anc')]
        rr = spearmanr(t.h, q.loc[t.unit, 'reads_iso'].values)
        say(f'   {name}: n {len(t)}, rho {rr.correlation:+.2f}, P {rr.pvalue:.3g}')
    # ---- windows: Delta profile and candidate windows
    say('\n== Windows (250 kb): mean h of ancestral units per region; Delta vs China in candidate windows (tests 1 and 2)')
    pk = pd.read_csv(os.path.join(RES, 'DsuzINV_arrangement_profile_peaks.tsv'), sep='\t')
    pw = pd.read_csv(os.path.join(RES, 'DsuzINV_pool_residual_windows.tsv'), sep='\t')
    prow = []
    for name in inv.inv:
        v = inv.set_index('inv').loc[name]
        t = W[W.inv == name].copy()
        t['grp'] = np.select([t.region.eq('Japan (Ehime lab strain)') & t.call.isin(['anc', 'het']),
                              t.region.eq('Japan assembly') & t.call.eq('hap-anc'),
                              t.region.eq('South Korea') & t.call.isin(['anc', 'het']),
                              t.region.isin(['China (Chengdu)']) | (t.region.eq('China assembly') & t.call.eq('hap-anc'))],
                             ['JP-Ehime', 'JP-asm', 'KR', 'CN'], '')
        t = t[t.grp != '']
        piv = t[~t.grp.isin(['JP-Ehime', 'JP-asm'])].groupby(['w', 'grp']).h.mean().unstack()
        jp_cols = {}
        if (t.grp == 'JP-Ehime').any():
            jp_cols['Ehime set'] = t[t.grp == 'JP-Ehime'].groupby('w').h.mean()     # Ehime flies = one unit
        for u, g in t[t.grp == 'JP-asm'].groupby('unit'):
            jp_cols[u] = g.set_index('w').h
        piv['JP'] = pd.DataFrame(jp_cols).reindex(piv.index).mean(1) if jp_cols else np.nan
        piv['start'] = v.bl + piv.index * WINDOW
        piv['dJP'] = piv['JP'] - piv['CN']
        piv['dKR'] = piv['KR'] - piv['CN'] if 'KR' in piv else np.nan
        cw = set()
        for _, r in pk[pk.inv == name].iterrows():
            cw |= set(range(int((r.start - v.bl) // WINDOW), int((r.end - 1 - v.bl) // WINDOW) + 1))
        z2 = pw[(pw.inv == name) & pw.interior]
        hits = z2[((z2.al_z_A >= 3) & (z2.al_z_B >= 3)) | ((z2.sq_z_A >= 3) & (z2.sq_z_B >= 3))]   # script 85 rule
        for _, r in hits.iterrows():
            cw.add(int((r.start - v.bl) // WINDOW))
        inside = piv.index.isin(sorted(cw))
        for col_ in ('dJP', 'dKR'):
            if piv[col_].notna().any():
                say(f'   {name} {col_}: all windows mean {piv[col_].mean():+.3f} (SD {piv[col_].std():.3f}, n {piv[col_].notna().sum()}); '
                    f'candidate windows ({inside.sum()}) mean {piv.loc[inside, col_].mean():+.3f}; others {piv.loc[~inside, col_].mean():+.3f}')
        piv['inv'] = name
        piv['candidate'] = inside
        prow.append(piv.reset_index())
    PW = pd.concat(prow, ignore_index=True)
    U.to_csv(OUT + '_units.tsv', sep='\t', index=False, float_format='%.4g')
    PW.to_csv(OUT + '_windows.tsv', sep='\t', index=False, float_format='%.4g')
    W.to_csv(OUT + '_unit_windows.tsv.gz', sep='\t', index=False, float_format='%.4g')
    T.to_csv(OUT + '_tests.tsv', sep='\t', index=False, float_format='%.4g')
    open(OUT + '.log', 'w').write('\n'.join(LOG) + '\n')


def s84_bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    r = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(r)
    q[o] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1)
    return q


if __name__ == '__main__':
    main()
