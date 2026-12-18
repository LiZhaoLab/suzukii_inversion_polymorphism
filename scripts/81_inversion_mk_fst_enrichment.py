#!/usr/bin/env python3
"""DsuzINV script 81: do the four D. suzukii inversions contain more MK-positive genes than expected,
a higher pooled alpha, or higher FST?

Question: do the inversions harbor a particularly high number of genes with high FST or a
stronger McDonald-Kreitman (MK) signal between D. suzukii and D. subpulchrella, and between D. suzukii and
D. biarmipes?

MK test sets (all genes identified by IsoJpt1.0 RefSeq transcripts; MK-positive = two-sided Fisher P < 0.01 and
alpha > 0, the manuscript definition):
  pol_Dsuz    polarized MK, D. suzukii lineage, fixed differences polymorphic in Dsub_L5_7 removed
              (../results/polarized_mk_excl/{pool}.mk_tests.DAF15.tsv; DAF5 as a sensitivity set)
  unpol_Dsub  cmktest of Sato et al., D. suzukii pool vs D. subpulchrella genome (Dsuz_vs_Dsub_mktest.filtered.csv)
  unpol_Dbia  the same vs D. biarmipes (Dsuz_vs_Dbia_mktest.filtered.csv)
  ctrl_Dsub   control: polarized MK, D. subpulchrella lineage (Dsub_L5_7, DAF15); each Dsub gene is placed at the
              IsoJpt1.0 position of its D. suzukii reciprocal-best-hit (RBH) ortholog. If an excess in the
              D. suzukii tests is a property of the genes (gene content), the same genes should show it on the
              D. subpulchrella lineage too; if it comes from the D. suzukii inversion, they should not.
Pools: JP-Kan, JP-Sap, JP-Sap2, JP-Tok. They share most fixed differences, so they are not independent replicates.
The primary gene status is "MK-positive in at least one pool" (union; the definition of script 64).

Regions: inverted segments = inner edges of the breakpoint intervals (script 55, IsoJpt1.0). A gene is inside if
its mRNA lies entirely inside; mRNAs that overlap a breakpoint interval are excluded (listed in the log).
Arms (IsoJpt1.0): 2L NC_092080.1, 2R NC_092081.1, X NC_092084.1; chromosome 3 NC_092082.1 split at the pericentromere
(3L 1-26,840,220; 3R 59,614,112-93,255,888; the pericentromere between
them is excluded). Chromosome 4 and unplaced scaffolds are excluded.

Power: the chance that a gene is MK-positive depends on its total count of changes. Genes are stratified by
decile of total count (Pn+Ps+Dn+Ds; for the union status the mean over the pools in which the gene was tested;
deciles over all tested genes of the test set) and by arm.
Tests per inversion and test set:
  1. Cochran-Mantel-Haenszel (CMH) odds ratio, inside vs outside on the same arm (genes of the other inversions
     excluded), strata = count deciles. Assumes genes are independent. BH over the 12 primary tests
     (pol_Dsuz DAF15, unpol_Dsub, unpol_Dbia x 4 inversions).
  2. Block permutation (checks the independence assumption; neighbouring genes, e.g. tandem families, are
     correlated): blocks of the same number of consecutive tested genes, at every start position of the circular
     sequence of tested genes outside all inversions on the same chromosome class (autosomes, or X).
     Statistic O - E: O = MK-positive genes in the block; E = sum over the block's genes of the MK-positive rate of
     their (arm, decile) stratum among the remaining outside genes (block left out; strata with < 5 remaining
     genes use the decile rate of the class). Two-sided P = min(1, 2 min(P_hi, P_lo)).
  3. Pooled alpha (ratio of sums, 1 - sum(Ds) sum(Pn) / (sum(Dn) sum(Ps))), inside vs outside on the same arm, per
     pool; 95% intervals from 2,000 gene bootstraps. Also Pn/Ps, Dn/Ds and changes per 1,000 callable codons.
  Added after the first run (same day):
  4. Plausibility filter: genes with Dn+Ds or Pn+Ps above the number of codons are excluded from every test set
     (the Dsuz_vs_Dbia files have rows with Ds ~ 4.2 million; listed in the log).
  5. Sensitivity strata from synonymous counts only (quintile of Ps x quintile of Ds): inside D. suzukii
     inversions synonymous polymorphism is higher, which raises MK power without any change in selection.
  6. Divergence-only lineage contrast (function lineage_contrast): Dn/Ds on the D. suzukii lineage relative to the
     D. subpulchrella lineage for the same genes, inside vs outside; bootstrap and block permutation.
FST (secondary; not between species): pool-seq Hudson FST of Sato et al. among the four Japanese D. suzukii pools in
20-kb windows (grenedalf run 20261012, filtered windows of ../scripts/94; ../results/fst_windows_branches
.tsv.gz). Window value = mean of the six pairs. Statistic: mean inside minus mean outside all inversions on the same
chromosome class; block permutation over windows as above; also the number of genome-wide top-1% windows inside.

Run from Dsuz_inversions/ (node184, nice): ~/anaconda3/envs/jupyter-ml/bin/python scripts/81_inversion_mk_fst_enrichment.py
Outputs: results/DsuzINV_inversion_{mk_enrichment.tsv,mk_alpha.tsv,mk_lineage_divergence.tsv,
         mk_genes.tsv.gz,fst.tsv,mk_fst.log}
Seed: 20261211 (bootstraps only; the permutation is exhaustive).
"""
import gzip
import os
import re
import sys

import numpy as np
import pandas as pd
import scipy
import statsmodels
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUZ = os.path.dirname(P)
RES = os.path.join(P, 'results')
PMK = os.path.join(SUZ, 'results', 'polarized_mk_excl')
MK = '/ru-auth/local/home/asato/scratch/MKtest/reanalysis_longest_fix_20260817'
CMK = f'{MK}/cmktest_results/Dsuz_pairwise'
RBH = f'{MK}/orth_longest/Dsuz_Dsub.direct.RBH.longest.mRNA.tsv'
GFF = '/ru-auth/local/home/asato/scratch/genome/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.gff.gz'
FST = os.path.join(SUZ, 'results', 'fst_windows_branches.tsv.gz')
OUT = os.path.join(RES, 'DsuzINV_inversion_')
POOLS = ['JP-Kan', 'JP-Sap', 'JP-Sap2', 'JP-Tok']
PAIRS = ['JP-Kan:JP-Sap', 'JP-Kan:JP-Sap2', 'JP-Kan:JP-Tok', 'JP-Sap:JP-Sap2', 'JP-Sap:JP-Tok', 'JP-Sap2:JP-Tok']
SEED = 20261211
NBOOT = 2000

# inversion, chrom, left breakpoint interval, right breakpoint interval (IsoJpt1.0; script 55 / script 38)
INV = [('In(2R)A', 'NC_092081.1', (7_407_027, 7_412_630), (17_589_103, 17_594_900)),
       ('In(3R)A', 'NC_092082.1', (70_692_434, 70_695_775), (77_056_632, 77_059_511)),
       ('In(3R)B', 'NC_092082.1', (83_509_329, 83_509_410), (87_745_823, 87_745_915)),
       ('In(X)A', 'NC_092084.1', (17_939_532, 17_942_409), (21_880_435, 21_883_065))]
INV_ARM = {'In(2R)A': '2R', 'In(3R)A': '3R', 'In(3R)B': '3R', 'In(X)A': 'X'}
ARMS = ['2L', '2R', '3L', '3R', 'X']

log = []


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.append(s)


def arm_of(chrom, s, e):
    if chrom == 'NC_092080.1':
        return '2L'
    if chrom == 'NC_092081.1':
        return '2R'
    if chrom == 'NC_092084.1':
        return 'X'
    if chrom == 'NC_092082.1':
        if e <= 26_840_220:
            return '3L'
        if s >= 59_614_112:
            return '3R'
    return None


def region_of(chrom, s, e):
    """'out', an inversion name (inside), or 'crossing' (overlaps a breakpoint interval)."""
    for name, c, (l0, l1), (r0, r1) in INV:
        if c != chrom:
            continue
        if s > l1 and e < r0:
            return name
        if (s <= l1 and e >= l0) or (s <= r1 and e >= r0):
            return 'crossing:' + name
    return 'out'


def read_gff():
    rows = []
    with gzip.open(GFF, 'rt') as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            f = line.split('\t')
            if len(f) < 9 or f[2] != 'mRNA':
                continue
            m = re.search(r'ID=rna-([^;]+)', f[8])
            g = re.search(r'gene=([^;]+)', f[8])
            rows.append((m.group(1), f[0], int(f[3]), int(f[4]), g.group(1) if g else ''))
    t = pd.DataFrame(rows, columns=['tx', 'chrom', 'start', 'end', 'symbol']).drop_duplicates('tx').set_index('tx')
    t['arm'] = [arm_of(c, s, e) for c, s, e in zip(t.chrom, t.start, t.end)]
    t['region'] = [region_of(c, s, e) for c, s, e in zip(t.chrom, t.start, t.end)]
    return t


def bh(p):
    return multipletests(np.asarray(p, float), method='fdr_bh')[1]


def load_sets(gff):
    """dict set_name -> dict pool -> DataFrame(index tx; Pn Ps Dn Ds callable P alpha pos posq)."""
    sets = {}
    for daf in (15, 5):
        d = {}
        for pool in POOLS:
            t = pd.read_csv(f'{PMK}/{pool}.mk_tests.DAF{daf}.tsv', sep='\t').set_index('gene')
            assert t.index.is_unique and set(['Pn', 'Ps', 'Dn', 'Ds', 'P', 'alpha', 'q']) <= set(t.columns)
            t['pos'] = (t.P < 0.01) & (t.alpha > 0)
            t['posq'] = (t.q < 0.05) & (t.alpha > 0)
            d[pool] = t[['Pn', 'Ps', 'Dn', 'Ds', 'callable', 'P', 'alpha', 'pos', 'posq']]
        sets[f'pol_Dsuz_DAF{daf}'] = d
    for og in ('Dsub', 'Dbia'):
        d = {}
        for pool in POOLS:
            t = pd.read_csv(f'{CMK}/{pool}/Dsuz_vs_{og}_mktest.filtered.csv')
            t['tx'] = t.Name.str.replace(r'^rna-', '', regex=True).str.replace(r'\.best$', '', regex=True)
            assert t.tx.is_unique
            t = t.set_index('tx').rename(columns={'Ncodon': 'callable', 'Pvalue': 'P', 'Alpha': 'alpha'})
            t['pos'] = (t.P < 0.01) & (t.alpha > 0)
            t['posq'] = (bh(t.P.values) < 0.05) & (t.alpha > 0)
            d[pool] = t[['Pn', 'Ps', 'Dn', 'Ds', 'callable', 'P', 'alpha', 'pos', 'posq']]
        sets[f'unpol_{og}'] = d
    # control: D. subpulchrella lineage, placed by the D. suzukii RBH ortholog
    o = pd.read_csv(RBH, sep='\t', header=None)
    s2z = dict(zip(o[0].str.replace('rna-', ''), o[1].str.replace('rna-', '')))
    t = pd.read_csv(f'{PMK}/Dsub_L5_7.mk_tests.DAF15.tsv', sep='\t').set_index('gene')
    n0 = len(t)
    t['tx'] = [s2z.get(g) for g in t.index]
    t = t[t.tx.notna()]
    assert t.tx.is_unique
    t['dsub_tx'] = t.index
    t = t.set_index('tx')
    t['pos'] = (t.P < 0.01) & (t.alpha > 0)
    t['posq'] = (t.q < 0.05) & (t.alpha > 0)
    say(f'control Dsub_L5_7 DAF15: {n0} tested genes, {len(t)} with a D. suzukii RBH ortholog')
    sets['ctrl_Dsub_DAF15'] = {'Dsub_L5_7': t[['Pn', 'Ps', 'Dn', 'Ds', 'callable', 'P', 'alpha', 'pos', 'posq']]}
    for name, d in sets.items():
        for pool, t in list(d.items()):
            miss = (~t.index.isin(gff.index)).sum()
            assert miss / len(t) < 0.01, f'{name} {pool}: {miss} genes not in the IsoJpt1.0 GFF'
            # plausibility filter (added after the first run): the Dsuz_vs_Dbia files contain rows
            # with Ds ~ 4.2 million (cmktest output error) and a few rows with more fixed differences than codons
            bad = ((t.Dn + t.Ds) > t.callable) | ((t.Pn + t.Ps) > t.callable)
            if bad.any():
                reg = gff.region.reindex(t.index[bad]).fillna('not_in_gff')
                say(f'  excluded (Dn+Ds or Pn+Ps > codons) {name} {pool}: {int(bad.sum())} genes; '
                    + ', '.join(f'{g} Dn={r.Dn:g} Ds={r.Ds:g} codons={r.callable:g} [{reg[g]}]'
                                for g, r in t[bad].iterrows()))
            d[pool] = t[~bad]
    return sets


def gene_table(d, gff, flag):
    """Union table over pools: tested in >= 1 pool; pos = flag in >= 1 pool; count = mean total count."""
    pos = pd.concat([t[flag].rename(p) for p, t in d.items()], axis=1)
    tot = pd.concat([(t.Pn + t.Ps + t.Dn + t.Ds).rename(p) for p, t in d.items()], axis=1)
    ps = pd.concat([t.Ps.rename(p) for p, t in d.items()], axis=1).mean(axis=1)
    ds = pd.concat([t.Ds.rename(p) for p, t in d.items()], axis=1).mean(axis=1)
    g = pd.DataFrame({'pos': pos.fillna(False).astype(bool).any(axis=1), 'count': tot.mean(axis=1),
                      'Ps_mean': ps, 'Ds_mean': ds, 'n_pools': pos.notna().sum(axis=1)})
    g = g.join(gff[['chrom', 'start', 'end', 'symbol', 'arm', 'region']], how='inner')
    g = g[g.arm.notna() & ~g.region.str.startswith('crossing')].copy()
    g['decile'] = pd.qcut(g['count'].rank(method='first'), 10, labels=False).astype(int)
    g['stratum'] = [f'{a}|{d}' for a, d in zip(g.arm, g.decile)]
    # sensitivity strata: power from synonymous counts only (quintile of Ps x quintile of Ds)
    q1 = pd.qcut(g.Ps_mean.rank(method='first'), 5, labels=False).astype(int)
    q2 = pd.qcut(g.Ds_mean.rank(method='first'), 5, labels=False).astype(int)
    g['syn_stratum'] = q1 * 5 + q2
    return g.sort_values(['chrom', 'start'])


def cmh(g, inv, pos_col='pos', strat_col='decile'):
    """CMH odds ratio inside inv vs outside all inversions on the same arm, strata = count deciles
    (or strat_col; for 'all' the strata are crossed with arm)."""
    arm = INV_ARM[inv] if inv != 'all' else None
    if inv == 'all':
        h = g[g.arm.isin(['2R', '3R', 'X'])]
        ins = h.region != 'out'
        strat = h.arm + '|' + h[strat_col].astype(str)
    else:
        h = g[(g.arm == arm) & g.region.isin([inv, 'out'])]
        ins = h.region == inv
        strat = h[strat_col]
    tabs = []
    for k in sorted(strat.unique()):
        m = strat == k
        a = int(h[pos_col][m & ins].sum())
        b = int((m & ins).sum()) - a
        c = int((h[pos_col][m & ~ins]).sum())
        dd = int((m & ~ins).sum()) - c
        if a + b == 0 or c + dd == 0 or a + c == 0 or b + dd == 0:
            continue
        tabs.append(np.array([[a, b], [c, dd]]))
    st = StratifiedTable(tabs)
    lo, hi = st.oddsratio_pooled_confint()
    return dict(n_in=int(ins.sum()), pos_in=int(h[pos_col][ins].sum()), n_out=int((~ins).sum()),
                pos_out=int(h[pos_col][~ins].sum()), OR=st.oddsratio_pooled, OR_lo=lo, OR_hi=hi,
                P_cmh=st.test_null_odds(correction=True).pvalue)


def block_null(g, inv):
    """Observed O - E and its exhaustive circular block null (see module docstring)."""
    cls_x = INV_ARM[inv] == 'X'
    inside = g[g.region == inv]
    seq = g[(g.region == 'out') & ((g.arm == 'X') == cls_x)].sort_values(['chrom', 'start'])
    seq = pd.concat([seq[seq.arm == a] for a in ARMS])   # arm order 2L 2R 3L 3R X
    n, L = len(inside), len(seq)
    strata = sorted(set(seq.stratum) | set(inside.stratum))
    kidx = {k: i for i, k in enumerate(strata)}
    dec_of = np.array([int(k.split('|')[1]) for k in strata])
    K = len(strata)

    def onehot(df):
        m = np.zeros((len(df), K))
        m[np.arange(len(df)), [kidx[k] for k in df.stratum]] = 1
        return m
    T = onehot(seq)
    Y = T * seq.pos.values[:, None]
    N_k, P_k = T.sum(0), Y.sum(0)
    D = np.zeros((K, 10))
    D[np.arange(K), dec_of] = 1
    # observed
    n_k_obs = onehot(inside).sum(0)
    rate_k = np.where(N_k >= 5, P_k / np.maximum(N_k, 1), ((P_k @ D) / np.maximum(N_k @ D, 1))[dec_of])
    O_obs = int(inside.pos.sum())
    E_obs = float(n_k_obs @ rate_k)
    # null: all L start positions on the doubled sequence
    CT = np.vstack([np.zeros(K), np.cumsum(np.vstack([T, T]), 0)])
    CY = np.vstack([np.zeros(K), np.cumsum(np.vstack([Y, Y]), 0)])
    s = np.arange(L)
    nk = CT[s + n] - CT[s]
    pk = CY[s + n] - CY[s]
    remn, remp = N_k - nk, P_k - pk
    remn_d, remp_d = remn @ D, remp @ D
    rate_d = remp_d / np.maximum(remn_d, 1)
    rate = np.where(remn >= 5, remp / np.maximum(remn, 1), rate_d[:, dec_of])
    null = pk.sum(1) - (nk * rate).sum(1)
    st = O_obs - E_obs
    p_hi = (1 + (null >= st - 1e-9).sum()) / (1 + L)
    p_lo = (1 + (null <= st + 1e-9).sum()) / (1 + L)
    return dict(O=O_obs, E=round(E_obs, 1), fold=O_obs / E_obs if E_obs > 0 else np.nan, block_genes=n,
                class_genes=L, independent_blocks=L // n, null_sd=float(np.std(null)),
                P_block=min(1.0, 2 * min(p_hi, p_lo)), P_block_hi=p_hi)


def pooled_alpha(t):
    return 1 - (t.Ds.sum() * t.Pn.sum()) / (t.Dn.sum() * t.Ps.sum())


def boot_alpha(t, rng):
    v = t[['Pn', 'Ps', 'Dn', 'Ds']].values
    idx = rng.integers(0, len(v), size=(NBOOT, len(v)))
    s = v[idx].sum(1)                      # NBOOT x 4
    return 1 - (s[:, 3] * s[:, 0]) / (s[:, 2] * s[:, 1])


def alpha_rows(sets, gff, rng):
    rows = []
    for name in ('pol_Dsuz_DAF15', 'unpol_Dsub', 'unpol_Dbia', 'ctrl_Dsub_DAF15'):
        for pool, t in sets[name].items():
            t = t.join(gff[['arm', 'region']], how='inner')
            t = t[t.arm.notna() & ~t.region.str.startswith('crossing')]
            for inv, arm in INV_ARM.items():
                a_in = t[(t.arm == arm) & (t.region == inv)]
                a_out = t[(t.arm == arm) & (t.region == 'out')]
                b_in, b_out = boot_alpha(a_in, rng), boot_alpha(a_out, rng)
                diff = b_in - b_out
                r = dict(test_set=name, pool=pool, inversion=inv, arm=arm, genes_in=len(a_in), genes_out=len(a_out),
                         alpha_in=pooled_alpha(a_in), alpha_in_lo=np.percentile(b_in, 2.5),
                         alpha_in_hi=np.percentile(b_in, 97.5), alpha_out=pooled_alpha(a_out),
                         alpha_out_lo=np.percentile(b_out, 2.5), alpha_out_hi=np.percentile(b_out, 97.5),
                         diff=pooled_alpha(a_in) - pooled_alpha(a_out), diff_lo=np.percentile(diff, 2.5),
                         diff_hi=np.percentile(diff, 97.5))
                for lab, x in (('in', a_in), ('out', a_out)):
                    c = x.callable.sum() / 1000
                    r.update({f'PnPs_{lab}': x.Pn.sum() / x.Ps.sum(), f'DnDs_{lab}': x.Dn.sum() / x.Ds.sum(),
                              f'Pn_per_kcodon_{lab}': x.Pn.sum() / c, f'Ps_per_kcodon_{lab}': x.Ps.sum() / c,
                              f'Dn_per_kcodon_{lab}': x.Dn.sum() / c, f'Ds_per_kcodon_{lab}': x.Ds.sum() / c})
                rows.append(r)
    return pd.DataFrame(rows)


def lineage_contrast(gff, rng):
    """Divergence only (no polymorphism): R = (Dn/Ds on the D. suzukii lineage) / (Dn/Ds on the D. subpulchrella
    lineage), ratio of sums over genes. From {pool}.genes.tsv of polarized_mk_excl: Dn_focal_all/Ds_focal_all
    (D. suzukii lineage, no shared-polymorphism exclusion) and Dn_sister/Ds_sister (D. subpulchrella lineage, same
    alignments and codons, no exclusion), both polarized with D. biarmipes, codons polymorphic in the pool skipped.
    If the inversions raised the rate of adaptive amino-acid substitution in D. suzukii, R inside > R outside.
    Observed R_in / R_out on the same arm (bootstrap 95% interval); block permutation of
    log R(block) - log R(rest of class) as for the MK counts."""
    rows = []
    cols = ['Dn_focal_all', 'Ds_focal_all', 'Dn_sister', 'Ds_sister']
    for pool in POOLS:
        t = pd.read_csv(f'{PMK}/{pool}.genes.tsv', sep='\t').set_index('gene')
        t = t[(t.callable > 0) & ((t[cols].sum(axis=1)) > 0)]
        bad = (t.Dn_focal_all + t.Ds_focal_all + t.Dn_sister + t.Ds_sister) > t.callable
        t = t[~bad].join(gff[['start', 'arm', 'region']], how='inner')
        t = t[t.arm.notna() & ~t.region.str.startswith('crossing')]

        def R(x):
            s = x[cols].sum()
            return (s.Dn_focal_all / s.Ds_focal_all) / (s.Dn_sister / s.Ds_sister)

        def Rv(v):          # v: (..., 4) sums
            return (v[..., 0] / v[..., 1]) / (v[..., 2] / v[..., 3])
        for inv, arm in INV_ARM.items():
            a_in = t[(t.arm == arm) & (t.region == inv)]
            a_out = t[(t.arm == arm) & (t.region == 'out')]
            vi, vo = a_in[cols].values, a_out[cols].values
            bi = Rv(vi[rng.integers(0, len(vi), (NBOOT, len(vi)))].sum(1))
            bo = Rv(vo[rng.integers(0, len(vo), (NBOOT, len(vo)))].sum(1))
            # block permutation over the class (autosomes or X)
            seq = t[(t.region == 'out') & ((t.arm == 'X') == (arm == 'X'))]
            seq = pd.concat([seq[seq.arm == a].sort_values('start') for a in ARMS])
            v = seq[cols].values
            n, L = len(a_in), len(seq)
            c = np.vstack([np.zeros(4), np.cumsum(np.vstack([v, v]), 0)])
            s = np.arange(L)
            blk = c[s + n] - c[s]
            null = np.log(Rv(blk)) - np.log(Rv(v.sum(0) - blk))
            obs = np.log(R(a_in)) - np.log(Rv(v.sum(0)))
            p_hi = (1 + (null >= obs).sum()) / (1 + L)
            p_lo = (1 + (null <= obs).sum()) / (1 + L)
            rows.append(dict(pool=pool, inversion=inv, arm=arm, genes_in=len(a_in), genes_out=len(a_out),
                             excluded_implausible=int(bad.sum()),
                             DnDs_suz_in=a_in.Dn_focal_all.sum() / a_in.Ds_focal_all.sum(),
                             DnDs_sub_in=a_in.Dn_sister.sum() / a_in.Ds_sister.sum(),
                             DnDs_suz_out=a_out.Dn_focal_all.sum() / a_out.Ds_focal_all.sum(),
                             DnDs_sub_out=a_out.Dn_sister.sum() / a_out.Ds_sister.sum(),
                             **{f'{c}_per_kcodon_{lab}': 1000 * x[c].sum() / x.callable.sum()
                                for lab, x in (('in', a_in), ('out', a_out)) for c in cols},
                             R_in=R(a_in), R_out=R(a_out), R_in_over_out=R(a_in) / R(a_out),
                             ratio_lo=np.percentile(bi / bo, 2.5), ratio_hi=np.percentile(bi / bo, 97.5),
                             P_block=min(1.0, 2 * min(p_hi, p_lo)), independent_blocks=L // n))
    return pd.DataFrame(rows)


def fst_analysis():
    w = pd.read_csv(FST, sep='\t')
    assert all(p in w.columns for p in PAIRS)
    w['fst'] = w[PAIRS].mean(axis=1)
    w['arm'] = [arm_of(c, s, e) for c, s, e in zip(w.chrom, w.start, w.end)]
    w['region'] = [region_of(c, s, e) for c, s, e in zip(w.chrom, w.start, w.end)]
    n0 = len(w)
    w = w[w.arm.notna() & ~w.region.str.startswith('crossing') & w.fst.notna()].copy()
    say(f'FST windows: {n0} filtered windows (script 94), {len(w)} on assigned arms, not crossing a breakpoint')
    thr = w.fst.quantile(0.99)
    w['top1'] = w.fst >= thr
    rows = []
    for inv, arm in INV_ARM.items():
        cls_x = arm == 'X'
        ins = w[w.region == inv]
        seq = w[(w.region == 'out') & ((w.arm == 'X') == cls_x)]
        seq = pd.concat([seq[seq.arm == a].sort_values('start') for a in ARMS])
        same_arm = w[(w.arm == arm) & (w.region == 'out')]
        n, L = len(ins), len(seq)
        v = seq.fst.values
        c = np.concatenate([[0], np.cumsum(np.concatenate([v, v]))])
        tot = v.sum()
        s = np.arange(L)
        bs = c[s + n] - c[s]
        null = bs / n - (tot - bs) / (L - n)
        obs = ins.fst.mean() - v.mean()
        p_hi = (1 + (null >= obs).sum()) / (1 + L)
        p_lo = (1 + (null <= obs).sum()) / (1 + L)
        exp_top = w.top1.mean() * n
        rows.append(dict(inversion=inv, arm=arm, windows_in=n, fst_in_mean=ins.fst.mean(),
                         fst_in_median=ins.fst.median(), fst_same_arm_out_mean=same_arm.fst.mean(),
                         fst_class_out_mean=v.mean(), diff_vs_class=obs, P_block=min(1.0, 2 * min(p_hi, p_lo)),
                         independent_blocks=L // n, top1_in=int(ins.top1.sum()), top1_expected=exp_top,
                         **{f'mean_{p}_in': ins[p].mean() for p in PAIRS},
                         **{f'mean_{p}_same_arm_out': same_arm[p].mean() for p in PAIRS}))
    return pd.DataFrame(rows), thr


def main():
    rng = np.random.default_rng(SEED)
    say(f'DsuzINV script 81; python {sys.version.split()[0]}, pandas {pd.__version__}, numpy '
        f'{np.__version__}, scipy {scipy.__version__}, statsmodels {statsmodels.__version__}; seed {SEED}')
    say('Reference: D. suzukii CBGP_Dsuzu_IsoJpt1.0 (GCF_043229965.1), annotation ' + os.path.basename(GFF))
    gff = read_gff()
    say(f'IsoJpt1.0 mRNAs: {len(gff):,}; crossing a breakpoint interval: '
        + ', '.join(f'{i} ({r.symbol})' for i, r in gff[gff.region.str.startswith('crossing')].iterrows()))
    sets = load_sets(gff)

    rows, genes_out = [], []
    for name, d in sets.items():
        for flag in ('pos', 'posq'):
            if flag == 'posq' and name not in ('pol_Dsuz_DAF15', 'unpol_Dsub', 'unpol_Dbia'):
                continue
            # union over pools (primary) and each pool separately (consistency)
            variants = [('union', d)] + ([(p, {p: t}) for p, t in d.items()] if len(d) > 1 else [])
            for label, dd in variants:
                g = gene_table(dd, gff, flag)
                if label == 'union' and flag == 'pos':
                    gg = g[['symbol', 'chrom', 'start', 'end', 'arm', 'region', 'pos', 'count', 'n_pools']].copy()
                    gg.insert(0, 'test_set', name)
                    genes_out.append(gg)
                for inv in list(INV_ARM) + ['all']:
                    r = dict(test_set=name, positive=('P<0.01' if flag == 'pos' else 'BH q<0.05') + ' & alpha>0',
                             pools=label, inversion=inv, genes_tested=len(g))
                    r.update(cmh(g, inv))
                    if label == 'union':
                        c2 = cmh(g, inv, strat_col='syn_stratum')
                        r.update(OR_syn=c2['OR'], OR_syn_lo=c2['OR_lo'], OR_syn_hi=c2['OR_hi'], P_cmh_syn=c2['P_cmh'])
                    if label == 'union' and inv != 'all':
                        r.update(block_null(g, inv))
                    rows.append(r)
    res = pd.DataFrame(rows)
    prim = ((res.test_set.isin(['pol_Dsuz_DAF15', 'unpol_Dsub', 'unpol_Dbia'])) & (res.positive.str.startswith('P<'))
            & (res.pools == 'union') & (res.inversion != 'all'))
    assert prim.sum() == 12
    res['q_BH_primary12'] = np.nan
    res.loc[prim, 'q_BH_primary12'] = bh(res.loc[prim, 'P_cmh'])
    res['pct_in'] = 100 * res.pos_in / res.n_in
    res['pct_out'] = 100 * res.pos_out / res.n_out
    res.to_csv(OUT + 'mk_enrichment.tsv', sep='\t', index=False, float_format='%.4g')
    pd.concat(genes_out).to_csv(OUT + 'mk_genes.tsv.gz', sep='\t', float_format='%.4g')

    cols = ['test_set', 'inversion', 'n_in', 'pos_in', 'pct_in', 'n_out', 'pos_out', 'pct_out', 'OR', 'OR_lo',
            'OR_hi', 'P_cmh', 'q_BH_primary12', 'O', 'E', 'fold', 'null_sd', 'P_block', 'independent_blocks']
    say('Columns: OR = CMH odds ratio inside vs outside (same arm); O, E = observed and power-expected MK-positive '
        'genes inside; null_sd = SD of O - E over all block placements; P_block = two-sided block-permutation P')
    pd.set_option('display.width', 250)
    say('\n== Primary: MK-positive (P < 0.01, alpha > 0) in >= 1 pool; inside vs outside on the same arm '
        '(CMH by count decile); block-permutation O/E')
    say(res[(res.pools == 'union') & res.positive.str.startswith('P<')][cols].to_string(
        index=False, float_format=lambda x: f'{x:.3g}'))
    say('\n== Sensitivity: BH q < 0.05 and alpha > 0 (union over pools)')
    say(res[(res.pools == 'union') & res.positive.str.startswith('BH')][cols[:13]].to_string(
        index=False, float_format=lambda x: f'{x:.3g}'))
    say('\n== Sensitivity: strata = quintile of Ps x quintile of Ds (power from synonymous counts only), union, '
        'P < 0.01')
    say(res[(res.pools == 'union') & res.positive.str.startswith('P<')][
        ['test_set', 'inversion', 'OR', 'OR_lo', 'OR_hi', 'P_cmh', 'OR_syn', 'OR_syn_lo', 'OR_syn_hi',
         'P_cmh_syn']].to_string(index=False, float_format=lambda x: f'{x:.3g}'))
    say('\n== Per pool (P < 0.01, alpha > 0): CMH odds ratio [95% CI]')
    pp = res[(res.pools != 'union') & res.positive.str.startswith('P<') & (res.inversion != 'all')]
    for (ts, inv), h in pp.groupby(['test_set', 'inversion'], sort=False):
        say(f'  {ts:15s} {inv:8s} ' + '; '.join(f'{r.pools} {r.OR:.2f} [{r.OR_lo:.2f}-{r.OR_hi:.2f}] P={r.P_cmh:.2g}'
                                             for r in h.itertuples()))

    al = alpha_rows(sets, gff, rng)
    al.to_csv(OUT + 'mk_alpha.tsv', sep='\t', index=False, float_format='%.4g')
    say('\n== Pooled alpha (ratio of sums), inside vs outside on the same arm; 95% gene-bootstrap intervals')
    for r in al.itertuples():
        say(f'  {r.test_set:15s} {r.pool:9s} {r.inversion:8s} in {r.alpha_in:.3f} [{r.alpha_in_lo:.3f}-'
            f'{r.alpha_in_hi:.3f}] (n={r.genes_in}) out {r.alpha_out:.3f} [{r.alpha_out_lo:.3f}-{r.alpha_out_hi:.3f}]'
            f' (n={r.genes_out}) diff {r.diff:+.3f} [{r.diff_lo:+.3f} to {r.diff_hi:+.3f}]; Pn/Ps {r.PnPs_in:.3f} vs '
            f'{r.PnPs_out:.3f}; Dn/Ds {r.DnDs_in:.3f} vs {r.DnDs_out:.3f}; Ps/kcodon {r.Ps_per_kcodon_in:.1f} vs '
            f'{r.Ps_per_kcodon_out:.1f}; Ds/kcodon {r.Ds_per_kcodon_in:.1f} vs {r.Ds_per_kcodon_out:.1f}')

    lc = lineage_contrast(gff, rng)
    lc.to_csv(OUT + 'mk_lineage_divergence.tsv', sep='\t', index=False, float_format='%.4g')
    say('\n== Divergence only: R = (Dn/Ds, D. suzukii lineage) / (Dn/Ds, D. subpulchrella lineage); inside vs outside '
        'on the same arm; 95% bootstrap interval of R_in/R_out; block-permutation P')
    say(lc[['pool', 'inversion', 'genes_in', 'genes_out', 'DnDs_suz_in', 'DnDs_sub_in', 'DnDs_suz_out', 'DnDs_sub_out',
            'R_in', 'R_out', 'R_in_over_out', 'ratio_lo', 'ratio_hi', 'P_block', 'independent_blocks',
            'excluded_implausible']].to_string(index=False, float_format=lambda x: f'{x:.3g}'))
    say('  changes per 1,000 callable codons (suz = D. suzukii lineage, sub = D. subpulchrella lineage):')
    say(lc[['pool', 'inversion'] + [f'{c}_per_kcodon_{lab}' for lab in ('in', 'out') for c in
                                    ('Dn_focal_all', 'Ds_focal_all', 'Dn_sister', 'Ds_sister')]].rename(
        columns=lambda c: c.replace('_focal_all', '_suz').replace('_sister', '_sub').replace('_per_kcodon', '')
    ).to_string(index=False, float_format=lambda x: f'{x:.2f}'))

    fst, thr = fst_analysis()
    fst.to_csv(OUT + 'fst.tsv', sep='\t', index=False, float_format='%.5g')
    say(f'\n== FST among the four Japanese D. suzukii pools (mean of six pairs per 20-kb window); top-1% threshold '
        f'{thr:.4f}')
    say(fst[['inversion', 'windows_in', 'fst_in_mean', 'fst_same_arm_out_mean', 'fst_class_out_mean', 'diff_vs_class',
             'P_block', 'independent_blocks', 'top1_in', 'top1_expected']].to_string(
        index=False, float_format=lambda x: f'{x:.4g}'))
    with open(OUT + 'mk_fst.log', 'w') as fh:
        fh.write('\n'.join(log) + '\n')


if __name__ == '__main__':
    main()
