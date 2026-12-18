#!/usr/bin/env python3
"""DsuzINV script 51: heterokaryotype frequencies and Hardy-Weinberg tests of the four inversions (analysis
plan E4).

Question. Do wild flies carry heterokaryotypes (one chromosome of each arrangement) more or less often than expected
under Hardy-Weinberg equilibrium (HWE)? An excess in adults is consistent with heterokaryotype advantage (overdominance)
or with disassortative mating; a deficit with selection against heterokaryotypes, inbreeding, population structure or
genotyping error (heterokaryotypes called as homokaryotypes).

Flies. Unrelated wild flies (in_main, 173: USA 154, South Korea 8, Europe 6, Brazil 5). X: females only (males are
hemizygous). Calls: script 22 final calls (In(2R)A, In(3R)A, In(X)A) and script 35 (In(3R)B); 'uncertain'/'unclear'
calls are excluded and counted. The Ehime laboratory strain and the 9 Chengdu flies are reported for frequencies only.

Test. Populations differ in arrangement frequency, so pooling flies from different sites would create a heterokaryotype
deficit (Wahlund effect). The test is therefore done within sampling sites (SRA geo_loc_name; 2-9 flies per site) and
combined: for each site the exact conditional distribution of the number of heterokaryotypes given the allele counts
(Levene 1949; Wigginton et al. 2005); the distribution of the total number over sites is the convolution of these
distributions. P(excess) = P(H >= H_obs), P(deficit) = P(H <= H_obs), two-sided P = min(1, 2 min(...)). Benjamini-
Hochberg FDR over the 4 inversions (primary set: all wild sites). F_IS = 1 - H_obs / E[H], with E[H] the sum of the
exact conditional expectations (n_A n_D / (2n - 1) per site); 95% interval from a delete-one-site jackknife. Sites with one fly or with one arrangement only contribute nothing.

Assumptions checked: (1) Flies are unrelated (in_main: NgsRelate/KING filter of scripts 22/45). (2) Genotype error:
sensitivity analysis with flies whose junction and SNP calls agree (script 22 source 'junction+snp'; not available for
In(3R)B, whose calls use SNPs only) and with flies of coverage >= 8x. (3) Genome-wide baseline: per-fly inbreeding
coefficients from PCAngsd 1.36.4 (--inbreed-samples; individual allele frequencies from 2 or 4 principal components) on
the autosomal SNPs of the masked genome-wide GL file (script 45; inversions +- 2 Mb removed), 173 in_main flies.
[After the first run] The GLs of script 40 come from BAMs whose overlapping mates were NOT clipped; ANGSD
counts both mates, which makes heterozygotes look homozygous in flies with short inserts. First run: mean F 0.22-0.24 in
the 52 flies with median insert < 200 bp, 0.02-0.05 in the others (Spearman rho(F, insert) -0.46). The baseline is
therefore reported for flies with median insert >= 200 bp only. The inversion genotypes do not depend on these GLs.
Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/51_hwe_heterokaryotypes.py [baseline]
Outputs: results/DsuzINV_hwe{.log,.tsv,_sites.tsv,_frequencies.tsv,_baseline.tsv}
"""
import gzip
import os
import subprocess
import sys
from math import lgamma, log

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
OUT = os.path.join(RES, 'DsuzINV_hwe')
E = os.path.join(os.path.dirname(P), 'envs', 'inv_popgen', 'bin')
WB = os.path.join(P, 'genotypes', 'angsd', 'hwe_baseline')
SEED = 20261116
NBOOT = 10_000
LAB = {'In2RA': '2R 7.41-17.59', 'In3RA': '3 70.69-77.06', 'InXA': 'X 17.94-21.88'}
INVS = ['In2RA', 'In3RA', 'In3RB', 'InXA']
LOG = []


def log_(s=''):
    print(s, flush=True)
    LOG.append(s)


# ---------------------------------------------------------------- data
def load():
    S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run')
    F = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
    B = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t').set_index('run')
    M = pd.read_csv(os.path.join(P, 'WGS_Data_Suzukii', 'SRAMetadata.txt'), sep='\t', dtype=str).set_index('Run')
    one = F.drop_duplicates('run').set_index('run')
    rows = []
    for r in one.index:
        base = dict(run=r, population=one.loc[r, 'population'], region=one.loc[r, 'region'], sex=one.loc[r, 'sex'],
                    coverage=one.loc[r, 'coverage'], in_main=bool(S.loc[r, 'in_main']), lab=bool(S.loc[r, 'lab']),
                    site=M.loc[r, 'geo_loc_name'].strip('"').replace('\\,', ','))
        for n, lab in LAB.items():
            x = F[(F.run == r) & (F.inversion == lab)].iloc[0]
            g = {'ref/ref': 'DD', 'alt/alt': 'AA', 'ref/alt': 'AD', 'ref': 'D', 'alt': 'A'}.get(x.final_call, 'unclear')
            rows.append(dict(base, inversion=n, geno=g, source=x.final_source))
        g = {'alt/alt': 'DD', 'ref/ref': 'AA', 'ref/alt': 'AD'}.get(B.inv3RB_call.get(r), 'unclear')
        rows.append(dict(base, inversion='In3RB', geno=g, source='snp (script 35)'))
    D = pd.DataFrame(rows)
    # Chengdu flies (script 37): all four inversions; frequencies only
    C = pd.read_csv(os.path.join(RES, 'DsuzINV_chengdu_genotypes.tsv'), sep='\t')
    C = C[C.group == 'Chengdu']          # the table also holds 43 Lewald control flies (group 'control')
    assert C.run.nunique() == 9, C.run.nunique()
    cmap = {'In(2R)A': 'In2RA', 'In(3R)A': 'In3RA', 'In(3R)B': 'In3RB', 'In(X)A': 'InXA'}
    crow = [dict(run=x.run, population='Chengdu', region='China (Chengdu)', sex=x.sex, coverage=x.median_depth,
                 in_main=False, lab=False, site='China:Chengdu', inversion=cmap[x.inv],
                 geno={'anc/anc': 'AA', 'anc/der': 'AD', 'der/der': 'DD', 'anc': 'A', 'der': 'D'}.get(x.final_call,
                                                                                                      'unclear'),
                 source=x.final_source) for x in C.itertuples()]
    return pd.concat([D, pd.DataFrame(crow)], ignore_index=True)


# ---------------------------------------------------------------- exact HWE
def het_dist(n, na):
    """Exact conditional distribution of the number of heterozygotes among n diploids with na copies of allele A
    (Levene 1949). Returns (h values, probabilities)."""
    nb = 2 * n - na
    hs = np.arange(na % 2, min(na, nb) + 1, 2)
    lp = np.array([lgamma(n + 1) + lgamma(na + 1) + lgamma(nb + 1) + h * log(2) - lgamma((na - h) // 2 + 1)
                   - lgamma(h + 1) - lgamma((nb - h) // 2 + 1) - lgamma(2 * n + 1) for h in hs])
    p = np.exp(lp - lp.max())
    return hs, p / p.sum()


def combined_test(counts):
    """counts: list of (nAA, nAD, nDD) per site. Returns H_obs, E[H], P_excess, P_deficit, n flies, n informative."""
    dist = np.array([1.0])
    h_obs = e_h = 0.0
    n_tot = n_inf = 0
    for aa, ad, dd in counts:
        n = aa + ad + dd
        n_tot += n
        na = 2 * aa + ad
        if n < 2 or na == 0 or na == 2 * n:
            continue
        n_inf += n
        hs, p = het_dist(n, na)
        assert abs((hs * p).sum() - na * (2 * n - na) / (2 * n - 1)) < 1e-8
        full = np.zeros(hs.max() + 1)
        full[hs] = p
        dist = np.convolve(dist, full)
        h_obs += ad
        e_h += (hs * p).sum()
    h = int(h_obs)
    p_ex = dist[h:].sum() if h < len(dist) else 0.0
    p_de = dist[:h + 1].sum()
    return h_obs, e_h, min(1.0, p_ex), min(1.0, p_de), n_tot, n_inf


def fis_jack(d):
    """F_IS 95% interval: delete-one-site jackknife (replaces resampling flies within sites, which is
    biased for sites of 2-9 flies)."""
    per = []
    for _, g in d.groupby('site'):
        aa, ad, dd = (g.geno == 'AA').sum(), (g.geno == 'AD').sum(), (g.geno == 'DD').sum()
        n = aa + ad + dd
        na = 2 * aa + ad
        if n >= 2 and 0 < na < 2 * n:
            per.append((ad, na * (2 * n - na) / (2 * n - 1)))
    per = np.array(per, float)
    if len(per) < 3:
        return np.nan, np.nan
    tot = per.sum(0)
    reps = np.array([1 - (tot[0] - h) / (tot[1] - e) for h, e in per])
    g = len(reps)
    se = np.sqrt((g - 1) / g * ((reps - reps.mean()) ** 2).sum())
    f = 1 - tot[0] / tot[1]
    return f - 1.96 * se, f + 1.96 * se


def test_set(D, label, sel, rng, sens=None):
    rows = []
    for n in INVS:
        d = D[(D.inversion == n) & sel]
        if n == 'InXA':
            d = d[d.sex == 'female']
        n_unclear = int((~d.geno.isin(['AA', 'AD', 'DD'])).sum())
        d = d[d.geno.isin(['AA', 'AD', 'DD'])]
        if sens == 'agree':
            if n == 'In3RB':
                continue
            d = d[d.source == 'junction+snp']
        elif sens == 'cov8':
            d = d[d.coverage >= 8]
        cnt = [((g.geno == 'AA').sum(), (g.geno == 'AD').sum(), (g.geno == 'DD').sum()) for _, g in d.groupby('site')]
        h, eh, pex, pde, ntot, ninf = combined_test(cnt)
        lo, hi = fis_jack(d)
        p_der = (2 * (d.geno == 'DD').sum() + (d.geno == 'AD').sum()) / (2 * len(d))
        rows.append(dict(set=label, inversion=n, flies=ntot, flies_informative=ninf, unclear_excluded=n_unclear,
                         sites=d.site.nunique(), AA=int((d.geno == 'AA').sum()), AD=int((d.geno == 'AD').sum()),
                         DD=int((d.geno == 'DD').sum()), derived_freq=p_der, het_obs=h, het_exp=eh,
                         F_IS=1 - h / eh, F_IS_lo=lo, F_IS_hi=hi, P_excess=pex, P_deficit=pde,
                         P_two_sided=min(1.0, 2 * min(pex, pde))))
    return rows


# ---------------------------------------------------------------- genome-wide baseline (PCAngsd)
def stage_baseline():
    os.makedirs(WB, exist_ok=True)
    S = pd.read_csv(os.path.join(RES, 'DsuzINV_fly_sets.tsv'), sep='\t').set_index('run')
    bams = [os.path.basename(x.strip()).replace('.bam', '') for x in open(os.path.join(P, 'genotypes', 'angsd',
                                                                                         'bams_225.txt')) if x.strip()]
    keep = [i for i, r in enumerate(bams) if r in S.index and bool(S.loc[r, 'in_main'])]
    assert len(keep) == 173, len(keep)
    cols = [0, 1, 2] + [3 + 3 * i + k for i in keep for k in range(3)]
    src = os.path.join(P, 'genotypes', 'angsd', 'phase1', 'genome_masked.beagle.gz')
    dst = os.path.join(WB, 'autosomes_main173.beagle.gz')
    n = 0
    with gzip.open(src, 'rt') as fi, gzip.open(dst, 'wt', compresslevel=3) as fo:
        for i, line in enumerate(fi):
            f = line.rstrip('\n').split('\t')
            if i > 0 and f[0].startswith('NC_092084.1_'):
                continue
            fo.write('\t'.join(f[j] for j in cols) + '\n')
            n += i > 0
    with open(os.path.join(WB, 'flies.txt'), 'w') as fh:
        fh.write('\n'.join(bams[i] for i in keep) + '\n')
    print(f'autosomal SNPs: {n:,}; flies {len(keep)}')
    for e in (2, 4):
        subprocess.run(f'unset LD_LIBRARY_PATH; {E}/pcangsd -b {dst} -e {e} --inbreed-samples -t 8 '
                       f'-o {WB}/pcangsd_e{e}', shell=True, check=True, executable='/bin/bash')


def baseline_summary():
    flies = [x.strip() for x in open(os.path.join(WB, 'flies.txt')) if x.strip()]
    rows = []
    for e in (2, 4):
        f = os.path.join(WB, f'pcangsd_e{e}.inbreed.samples')
        if not os.path.exists(f):
            continue
        v = np.loadtxt(f)
        assert len(v) == len(flies)
        rows += [dict(eig=e, run=r, F=x) for r, x in zip(flies, v)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    D = load()
    rng = np.random.default_rng(SEED)
    log_('DsuzINV script 51: heterokaryotype frequencies and HWE tests (plan E4)')
    log_(f'seed {SEED}; bootstrap replicates {NBOOT}; python numpy {np.__version__}, pandas {pd.__version__}')
    # frequencies (genotype counts) per region, all flies including lab and Chengdu
    fr = []
    for (reg, lab, pop_), d0 in D.groupby(['region', 'lab', D.population.where(D.lab, '')]):
        for n in INVS:
            d = d0[(d0.inversion == n)]
            if reg != 'China (Chengdu)':
                d = d[d.in_main | d.lab]
            if n == 'InXA':
                d = d[d.sex == 'female']
            d = d[d.geno.isin(['AA', 'AD', 'DD'])]
            if d.empty:
                continue
            k = len(d)
            aa, ad, dd = (d.geno == 'AA').sum(), (d.geno == 'AD').sum(), (d.geno == 'DD').sum()
            p = (2 * dd + ad) / (2 * k)
            fr.append(dict(region=(d.population.iloc[0] + ' (laboratory population)') if lab else reg, inversion=n,
                           flies=k, AA=aa,
                           AD=ad, DD=dd, derived_freq=p, het_freq_obs=ad / k,
                           het_freq_exp=2 * p * (1 - p) * 2 * k / (2 * k - 1) if k > 1 else np.nan))
    FR = pd.DataFrame(fr)
    FR.to_csv(OUT + '_frequencies.tsv', sep='\t', index=False, float_format='%.4g')
    log_('\n== Karyotype counts (wild unrelated flies; X females only; Ehime = laboratory strain; Chengdu all flies)')
    log_('   AA ancestral homokaryotype, AD heterokaryotype, DD derived homokaryotype; het_freq_exp = 2pq x 2n/(2n-1)')
    log_(FR.to_string(index=False, float_format=lambda x: f'{x:.3f}'))

    wild = D.in_main & ~D.lab
    rows = []
    rows += test_set(D, 'all wild (primary)', wild, rng)
    rows += test_set(D, 'USA', wild & (D.region == 'USA'), rng)
    rows += test_set(D, 'South Korea', wild & (D.region == 'South Korea'), rng)
    rows += test_set(D, 'all wild, junction and SNP calls agree', wild, rng, sens='agree')
    rows += test_set(D, 'all wild, coverage >= 8x', wild, rng, sens='cov8')
    R = pd.DataFrame(rows)
    prim = R.set == 'all wild (primary)'
    R['q_BH'] = np.nan
    R.loc[prim, 'q_BH'] = multipletests(R.loc[prim, 'P_two_sided'], method='fdr_bh')[1]
    R.to_csv(OUT + '.tsv', sep='\t', index=False, float_format='%.4g')
    log_('\n== Combined within-site exact HWE tests')
    log_('   het_obs / het_exp: heterokaryotypes observed / expected (sum of exact conditional expectations over sites);')
    log_('   F_IS = 1 - obs/exp (negative = excess); 95% interval from a delete-one-site jackknife (NaN: < 3 sites); q_BH over the 4')
    log_('   inversions of the primary set')
    cols = ['set', 'inversion', 'flies', 'flies_informative', 'sites', 'AA', 'AD', 'DD', 'derived_freq', 'het_obs',
            'het_exp', 'F_IS', 'F_IS_lo', 'F_IS_hi', 'P_excess', 'P_deficit', 'P_two_sided', 'q_BH']
    log_(R[cols].to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    # per site detail
    st = []
    for n in INVS:
        d = D[(D.inversion == n) & wild & D.geno.isin(['AA', 'AD', 'DD'])]
        if n == 'InXA':
            d = d[d.sex == 'female']
        for s, g in d.groupby('site'):
            aa, ad, dd = (g.geno == 'AA').sum(), (g.geno == 'AD').sum(), (g.geno == 'DD').sum()
            k = aa + ad + dd
            na = 2 * aa + ad
            eh = na * (2 * k - na) / (2 * k - 1) if k > 1 else np.nan
            st.append(dict(inversion=n, site=s, region=g.region.iloc[0], flies=k, AA=aa, AD=ad, DD=dd, het_exp=eh))
    pd.DataFrame(st).to_csv(OUT + '_sites.tsv', sep='\t', index=False, float_format='%.4g')
    # baseline
    Bl = baseline_summary()
    if len(Bl):
        log_('\n== Genome-wide baseline: per-fly inbreeding coefficient F (PCAngsd, autosomal SNPs outside inversions +- 2'
             ' Mb; 173 wild unrelated flies)')
        meta = D.drop_duplicates('run').set_index('run')
        ins = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t').drop_duplicates(
            'run').set_index('run').insert_median
        Bl['insert_median'] = Bl.run.map(ins)
        Bl.to_csv(OUT + '_baseline.tsv', sep='\t', index=False, float_format='%.5g')
        for e, g0 in Bl.groupby('eig'):
            v0 = g0.F.values
            log_(f'  {e} PCs, all 173 flies (affected by unclipped overlapping mates): mean F {v0.mean():.4f}; '
                 f'insert < 200 bp ({(g0.insert_median < 200).sum()} flies) mean {g0.F[g0.insert_median < 200].mean():.4f}')
            g = g0[g0.insert_median >= 200]
            v = g.F.values
            log_(f'  {e} PCs, {len(v)} flies with median insert >= 200 bp:')
            bs = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(NBOOT)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            usa = g[g.run.map(meta.region) == 'USA'].F
            log_(f'     mean F {v.mean():.4f} (95% interval {lo:.4f} to {hi:.4f}; bootstrap over flies); median {np.median(v):.4f}; '
                 f'USA mean {usa.mean():.4f}; flies with F > 0.1: {(v > 0.1).sum()}')
    else:
        log_('\n(baseline not computed; run the stage "baseline" first)')
    with open(OUT + '.log', 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'baseline':
        stage_baseline()
    else:
        main()
