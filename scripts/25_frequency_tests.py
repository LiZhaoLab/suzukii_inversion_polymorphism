#!/usr/bin/env python3
"""DsuzINV script 25: first frequency tests of the three inversions against matched collinear SNPs.
Specification written before the run (analysis plan, section E0).

T1: Europe (Ireland + Italy) vs USA, |dp|, upper tail. T2: South Korea vs USA, |dp|, upper tail. T3: among US states with
>= 5 flies (Alma Research Farm flies and the two runs of unknown site removed), Weir & Cockerham theta, upper and lower
tails. Null: same statistic at SNPs of 2L + 3L (autosomal inversions) or collinear X (X inversion) in the same flies,
called in >= 90% of the flies of every group, matched on pooled minor-allele frequency (+- 0.02).
Versions: (a) diploid counts (primary for upper tails; conservative there because SNP heterozygotes are under-called),
(b) pseudo-haploid, one random allele per fly per locus (seed 20261112), inversion drawn 200 times, median P (primary for
the T3 lower tail). BH FDR over the 12 primary P values.

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/25_frequency_tests.py
Outputs: results/DsuzINV_frequency_tests.{tsv,log}

Post hoc sensitivity runs (added after the pre-specified run; not part of the specification): environment
variables CALL_MIN, MAF_TOL, X_FEMALES_ONLY=1 (X inversion and X SNPs from females only, because 10.9% of the male X SNP
calls in the 2024 diploid calls are heterozygous) and SUFFIX (appended to the output names).
"""
import gzip
import os

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
SNPDIR = os.path.join(P, 'genotypes', 'snp')
TAG = 'DsuzINV_'
SEED = 20261112
NDRAW = 200
MAF_TOL = float(os.environ.get('MAF_TOL', 0.02))
CALL_MIN = float(os.environ.get('CALL_MIN', 0.90))
X_FEMALES_ONLY = os.environ.get('X_FEMALES_ONLY', '0') == '1'
SUFFIX = os.environ.get('SUFFIX', '')
LOG = []
AR = ['SRR13964077', 'SRR13964224', 'SRR13964235', 'SRR13964246', 'SRR13964257']
SITE_UNKNOWN = ['SRR13964120', 'SRR13964115']
NULL = {'2R 7.41-17.59': ['ctl_2L', 'ctl_3L'], '3 70.69-77.06': ['ctl_2L', 'ctl_3L'], 'X 17.94-21.88': ['ctl_X']}


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def load(name):
    rows = []
    with gzip.open(os.path.join(SNPDIR, f'{name}.dos.gz'), 'rt') as fh:
        for line in fh:
            rows.append(line.rstrip('\n').split('\t')[1])
    return np.frombuffer(''.join(rows).encode(), dtype=np.uint8).reshape(len(rows), -1) - 48


def wc_theta(x, n):
    """Weir & Cockerham (1984) theta from allele counts, haploid form (no heterozygosity term), per locus.
    x, n: arrays (loci x populations) of alt-allele counts and chromosome counts. Returns theta per locus."""
    n = n.astype(float)
    r = (n > 0).sum(1)
    nbar = n.sum(1) / r
    nc = (n.sum(1) - (n ** 2).sum(1) / n.sum(1)) / (r - 1)
    p = np.divide(x, n, out=np.zeros_like(n), where=n > 0)
    pbar = x.sum(1) / n.sum(1)
    msp = (n * (p - pbar[:, None]) ** 2).sum(1) / (r - 1)
    msg = (n * p * (1 - p)).sum(1) / (n.sum(1) - r)
    num = msp - msg
    den = msp + (nc - 1) * msg
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


samples = [s.strip() for s in open(os.path.join(SNPDIR, 'samples.txt'))]
fidx = {s: i for i, s in enumerate(samples)}
S = pd.read_csv(os.path.join(RES, TAG + 'fly_sets.tsv'), sep='\t').set_index('run')
F = pd.read_csv(os.path.join(RES, TAG + 'final_genotypes.tsv'), sep='\t')
q = pd.read_csv(os.path.join(RES, 'DsuzINV_realignment_qc.tsv'), sep='\t').set_index('run')
sex = np.where(q.loc[samples].xa_iso < 0.70, 'male', np.where(q.loc[samples].xa_iso >= 0.90, 'female', 'unclear'))
keep = set(S.index[S.in_main])
pop = q.population
region = {r: ('USA' if pop[r].startswith('USA') else {'Ireland': 'Europe', 'Italy': 'Europe',
                                                         'SouthKorea': 'South Korea', 'Brazil': 'Brazil'}.get(pop[r]))
          for r in keep}
states = pd.Series({r: pop[r] for r in keep if region[r] == 'USA' and r not in AR + SITE_UNKNOWN})
states = states[states.map(states.value_counts()) >= 5]
TESTS = {
    'T1 Europe vs USA': {'Europe': [r for r in keep if region[r] == 'Europe'], 'USA': [r for r in keep if region[r] == 'USA']},
    'T2 South Korea vs USA': {'South Korea': [r for r in keep if region[r] == 'South Korea'],
                              'USA': [r for r in keep if region[r] == 'USA']},
    'T3 among US states': {s: list(states.index[states == s]) for s in sorted(states.unique())},
}
log(f'DsuzINV script 25, {pd.Timestamp.now():%Y-%m-%d %H:%M}; numpy {np.__version__}; seed {SEED}; '
    f'unrelated wild flies {len(keep)}; CALL_MIN {CALL_MIN}; MAF_TOL {MAF_TOL}; X_FEMALES_ONLY {X_FEMALES_ONLY}'
    + ('  [POST HOC SENSITIVITY RUN]' if SUFFIX else ''))
for t, gr in TESTS.items():
    log(f'  {t}: ' + ', '.join(f'{g} {len(v)}' for g, v in gr.items()))

rng = np.random.default_rng(SEED)
CACHE = {}
ALTCOPIES = {'ref/ref': 0, 'ref/alt': 1, 'alt/alt': 2, 'ref': 0, 'alt': 1}
rows = []
for inv in ['2R 7.41-17.59', '3 70.69-77.06', 'X 17.94-21.88']:
    is_x = inv.startswith('X')
    key = tuple(NULL[inv])
    if key not in CACHE:
        CACHE[key] = np.vstack([load(n) for n in NULL[inv]])
    G = CACHE[key]
    fi = F[F.inversion == inv].set_index('run')
    log(f'\n== {inv}: null SNPs {len(G):,} from {", ".join(NULL[inv])}')
    for t, gr0 in TESTS.items():
        gr = {g: [r for r in v if not (is_x and X_FEMALES_ONLY and sex[fidx[r]] != 'female')] for g, v in gr0.items()}
        groups = list(gr)
        # ---- inversion counts per group ----
        inv_alleles = {}   # per group: list of per-fly (alt copies, chromosomes)
        for g in groups:
            lst = []
            for r in gr[g]:
                c = fi.loc[r, 'final_call']
                if c == 'uncertain' or (is_x and fi.loc[r, 'exclude']):
                    continue
                ploidy = 1 if (is_x and fi.loc[r, 'haploid']) else 2
                lst.append((ALTCOPIES[c], ploidy))
            inv_alleles[g] = np.array(lst)
        xi = np.array([inv_alleles[g][:, 0].sum() for g in groups], float)
        ni = np.array([inv_alleles[g][:, 1].sum() for g in groups], float)
        maf_inv = min(xi.sum() / ni.sum(), 1 - xi.sum() / ni.sum())
        # ---- SNP counts per group (diploid; X males haploid, male het -> missing) ----
        X = np.zeros((len(G), len(groups))); N = np.zeros((len(G), len(groups)))
        call_ok = np.ones(len(G), bool)
        XH = np.zeros((len(G), len(groups))); NH = np.zeros((len(G), len(groups)))   # pseudo-haploid
        for j, g in enumerate(groups):
            cols = [fidx[r] for r in gr[g]]
            sub = G[:, cols].astype(np.int16)
            miss = sub == 9
            males = np.array([is_x and sex[fidx[r]] == 'male' for r in gr[g]])
            if is_x:
                miss = miss | (males[None, :] & (sub == 1))
            call_ok &= (~miss).mean(1) >= CALL_MIN
            ploidy = np.where(males, 1, 2)[None, :]
            copies = np.where(males[None, :], sub // 2, sub)
            X[:, j] = np.where(miss, 0, copies).sum(1)
            N[:, j] = np.where(miss, 0, ploidy).sum(1)
            # pseudo-haploid: one allele per fly; het (diploid) -> random allele
            u = rng.random(sub.shape)
            allele = np.where(sub == 2, 1, np.where(sub == 1, (u < 0.5).astype(np.int16), 0))
            XH[:, j] = np.where(miss, 0, allele).sum(1)
            NH[:, j] = (~miss).sum(1)
        pt = X.sum(1) / np.maximum(N.sum(1), 1)
        maf = np.minimum(pt, 1 - pt)
        match = call_ok & (np.abs(maf - maf_inv) <= MAF_TOL) & (N.min(1) > 0)
        Xm, Nm, XHm, NHm = X[match], N[match], XH[match], NH[match]

        def stat(x, n):
            if len(groups) == 2:
                return np.abs(x[:, 0] / n[:, 0] - x[:, 1] / n[:, 1])
            return wc_theta(x, n)

        s_inv = stat(xi[None, :], ni[None, :])[0]
        s_null = stat(Xm, Nm)
        s_null = s_null[np.isfinite(s_null)]
        p_up = (1 + np.sum(s_null >= s_inv)) / (1 + len(s_null))
        p_lo = (1 + np.sum(s_null <= s_inv)) / (1 + len(s_null))
        # pseudo-haploid version
        sh_null = stat(XHm, NHm); sh_null = sh_null[np.isfinite(sh_null)]
        pu, pl, sv = [], [], []
        for _ in range(NDRAW):
            xh = []; nh = []
            for g in groups:
                a = inv_alleles[g]
                # one allele per fly: P(alt) = copies / ploidy
                draw = rng.random(len(a)) < a[:, 0] / a[:, 1]
                xh.append(draw.sum()); nh.append(len(a))
            s = stat(np.array([xh], float), np.array([nh], float))[0]
            sv.append(s)
            pu.append((1 + np.sum(sh_null >= s)) / (1 + len(sh_null)))
            pl.append((1 + np.sum(sh_null <= s)) / (1 + len(sh_null)))
        freqs = ', '.join(f'{g} {xi[j] / ni[j]:.3f} ({int(ni[j])} chr)' for j, g in enumerate(groups))
        log(f'  {t}: alt frequency {freqs}; pooled MAF {maf_inv:.3f}; matched SNPs {len(s_null):,}')
        log(f'    (a) diploid: statistic {s_inv:.4f}; null median {np.median(s_null):.4f}, 95th {np.percentile(s_null, 95):.4f},'
            f' 99th {np.percentile(s_null, 99):.4f}; P upper {p_up:.4g}, P lower {p_lo:.4g}')
        log(f'    (b) pseudo-haploid: statistic median {np.median(sv):.4f} over {NDRAW} draws; null median '
            f'{np.median(sh_null):.4f}, 95th {np.percentile(sh_null, 95):.4f}; P upper median {np.median(pu):.4g} '
            f'(2.5-97.5%: {np.percentile(pu, 2.5):.3g}-{np.percentile(pu, 97.5):.3g}); P lower median {np.median(pl):.4g}')
        base = dict(inversion=inv, test=t, groups='; '.join(groups), freqs=freqs, maf_inv=maf_inv, n_null=len(s_null),
                    stat_diploid=s_inv, null_median=np.median(s_null), null_q95=np.percentile(s_null, 95),
                    stat_haploid_median=np.median(sv), p_upper_diploid=p_up, p_lower_diploid=p_lo,
                    p_upper_haploid=np.median(pu), p_lower_haploid=np.median(pl))
        if t.startswith('T3'):
            rows.append({**base, 'tail': 'upper', 'p_primary': p_up})
            rows.append({**base, 'tail': 'lower', 'p_primary': np.median(pl)})
        else:
            rows.append({**base, 'tail': 'upper', 'p_primary': p_up})

R = pd.DataFrame(rows)
m = len(R)
order = np.argsort(R.p_primary.values)
qv = np.empty(m)
prev = 1.0
for rank, i in reversed(list(enumerate(order, start=1))):
    prev = min(prev, R.p_primary.values[i] * m / rank)
    qv[i] = prev
R['q_bh'] = qv
log(f'\n== Primary P values and Benjamini-Hochberg q over {m} tests (upper tails: diploid; T3 lower tail: pseudo-haploid)')
for r in R.itertuples():
    log(f'  {r.inversion:<14} {r.test:<22} {r.tail:<5}: statistic {r.stat_diploid:.4f}, P {r.p_primary:.4g}, '
        f'q {r.q_bh:.4g}{"  *" if r.q_bh < 0.05 else ""}')
R.to_csv(os.path.join(RES, TAG + 'frequency_tests' + SUFFIX + '.tsv'), sep='\t', index=False, float_format='%.5g')
with open(os.path.join(RES, TAG + 'frequency_tests' + SUFFIX + '.log'), 'w') as fh:
    fh.write('\n'.join(LOG) + '\n')
