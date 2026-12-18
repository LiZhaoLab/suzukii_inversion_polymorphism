#!/usr/bin/env python3
"""DsuzINV script 89: neutral gene-flux simulations (plan D2, coalescent version) - worker.

Purpose: a null distribution, under neutral gene flux, for test 1 (script 84: interior windows with differentiation
above the profile), test 2 (script 85: China-Japan pool residuals) and the native ancestral-chromosome comparison
(script 88: Delta h). This script simulates windows for one inversion, one exchange mode and one gene-flux rate; script
89b assembles simulated inversions and applies the same statistics as the observed data.

Model (msprime structured coalescent, ploidy 1, sizes in chromosomes; each window an independent replicate):
- Four classes of chromosomes: Japan ancestral (JA), Japan derived (JD), China ancestral (CA), China derived (CD).
  Sizes K(1 - p_J), K p_J, K(1 - p_C), K p_C, with K = 2e6 chromosomes per region (pi = 2 K mu = 0.0112, the
  observed collinear diversity) and 1.5e6 for the X. p_J, p_C = derived frequency in the Japanese and Chinese pools
  (script 85, derived_freq: Japan = mean of JP-Sap, JP-Sap2, JP-Kan; China = mean of CN-Bei, CN-Lia, CN-Shi).
  The arrangement frequencies are held constant (the null keeps them as observed; their cause is not modelled).
- Gene flux at rate phi per site per generation per heterokaryotype (grid PHI, 1e-7 to 5.62e-5): a lineage on a derived chromosome moves to the
  ancestral class of its region at rate phi (1 - p) and the reverse at rate phi p (backward in time).
- Migration between regions within each arrangement class, from an island model with m per generation:
  m = 1 / (4 K) x (1 / F - 1) for collinear F_ST(Japan, China) = 0.01 (script 42: 0.006-0.015). Backward rate
  JA->CA = m (1 - p_C) / (1 - p_J), JD->CD = m p_C / p_J, and the reverse ones correspondingly.
- Origin: the derived arrangement arose once, T generations ago: at T - 2 all CD lineages move to JD, at T - 1 all JD
  lineages coalesce (instantaneous bottleneck), at T JD and CD join JA; before T the two regions have size K each;
  exchange between the classes stops at T - 3. T = age of script 52 (breakpoint estimate) x 10 generations per year:
  In(2R)A 2.57e6, In(3R)A 1.84e6, In(3R)B 3.32e6, In(X)A 1.19e6 (the Japanese origin of the derived arrangements is
  an assumption).
- Effective size of the derived classes = c x K x p (constant since the origin). With c = 1 the simulated diversity
  of derived chromosomes next to the breakpoints was 0.6-0.9 of the ancestral one, against 0.05-0.45 observed;
  exponential growth from one chromosome gave 0.03-0.14. c was therefore calibrated (C_CAL below) to the observed
  FST and pi_der / pi_anc next to the breakpoints. A small c stands for anything that reduced the diversity of
  derived chromosomes (recent spread, founder events, linked selection); the model does not distinguish these.
- Recombination within classes r = 5e-9 per bp per generation (1e-8, halved because recombination inside an
  inversion needs a homokaryotype; msprime cannot give the classes different rates). Mutation mu = 2.8e-9
  (Keightley et al. 2014, D. melanogaster), infinite sites (binary model).
- Two exchange modes, because msprime moves the whole simulated segment of a lineage between classes:
  W = one 50-kb segment per window (exchanged tracts as long as the window: double-crossover-like; most window-to-window
  variance); L = 50 independent 1-kb loci per window (short gene-conversion-like tracts; least variance). The real
  process lies between the two.
- Samples per window (chromosomes): US-like groups of 40 derived and 40 ancestral chromosomes
  (US founder model below); Japan pool A and Japan pool B: 100 chromosomes each, drawn
  from JD and JA in proportion p_J; China pool: 100 chromosomes in proportion p_C; 6 JA, 6 JD and 19 CA chromosomes for the
  Delta h statistic. Pool reads: per SNP a depth vector drawn from the real pool depths at the SNPs of the same
  inversion (scripts 85 cache, 6 pools, depth 10-500), binomial read sampling; Japan B = mean of the JP-Sap2 and
  JP-Kan read samples, China = mean of the three Chinese read samples (each pool's reads drawn from the same
  chromosome sample of its region).
- SNPs: sites polymorphic among the 80 US-like chromosomes (as the GL SNPs were called mainly in US flies).

US founder step. A trial without this step gave a Japan-China slope / dF of 0.98, against 0.44 observed:
when the US-like groups are random samples of the Japanese classes, they predict all of the Japan-China pool
difference. The data show that they do not (test 2 slopes 0.4-0.7; script 88: native ancestral chromosomes at h 0.2-0.3
and native derived at 0.83-0.91 instead of 0 and 1). A null without this property would make the test-2 and Delta-h
statistics depart from it for a reason that has nothing to do with selection. The US-like groups are therefore now
sampled from two US classes, UD and UA, founded T_US = 150 generations ago (about 15 years at 10 generations per year)
from JD and JA, with constant sizes N_U p_US and N_U (1 - p_US) chromosomes (p_US = derived frequency among the 154
mainland US flies of the main set: 0.483, 0.594, 0.563, 0.458; X sizes x 0.75). No gene flux in the US classes (150
generations). N_U stands for all US-specific drift (founder events, bottlenecks, admixture of differently composed
sources). It is calibrated (NU_CAL) on one quantity, the mean h of Chinese ancestral chromosomes (script 88: Chengdu
flies 0.314, 0.300, 0.276, 0.197); the slope / dF and the h of native derived chromosomes (6 extra JD chromosomes,
'dx') are then independent checks. N_U = 0 gives the earlier model. Outputs of this version:
results/geneflux_sim_us/.
Usage: python scripts/89_geneflux_sim.py INV MODE PHI_INDEX NREPS [c] [N_U]
"""
import os
import sys
import tempfile
import time

import msprime
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.environ.get('GF_OUT', os.path.join(P, 'results', 'geneflux_sim_us'))   # earlier model: geneflux_sim
SEED = 20261211
PHI = [10 ** (-7 + 0.25 * i) for i in range(12)]   # 1e-7 to 5.6e-5 (indices 10, 11 added later: the US step needs higher rates); calibration runs used [0, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4]
K_A = 2e6
MU = 2.8e-9
R = 5e-9
F_JC = 0.01
WIN = 50_000
LOC = 1_000
GENS_PER_YEAR = 10
AGE_KY = {'In2RA': 257.45, 'In3RA': 183.82, 'In3RB': 332.07, 'InXA': 119.38}   # script 52 medians, breakpoints
C_CAL = {'In2RA': 0.25, 'In3RA': 0.2, 'In3RB': 0.2, 'InXA': 0.1}
# c = effective size of the derived class / its census share. Calibrated (grid c = 1, 0.5, 0.25, 0.1 x phi,
# 10 windows each, mode W) to the observed FST of the windows < 0.25 Mb from the breakpoints and pi_der/pi_anc 100 kb
# inside them (script 47): In(2R)A 0.346 / 0.45, In(3R)A 0.401 / 0.41, In(3R)B 0.446 / 0.39, In(X)A 0.599 / 0.05.
# derived frequencies (script 85 derived_freq; filled in by 89b's check from the result files)
PFREQ = None
N_US, N_POOL, N_JA_EXTRA, N_CA_EXTRA = 40, 100, 6, 19
N_JD_EXTRA = 6
T_US = 150
P_US = {'In2RA': 0.483, 'In3RA': 0.594, 'In3RB': 0.563, 'InXA': 0.458}   # 154 mainland US flies (main set)
NU_CAL = {'In2RA': 1500, 'In3RA': 1500, 'In3RB': 1500, 'InXA': 1500}   # x 0.75 for the X in main(); 0 = no US step
# N_U calibrated (scripts/89_calibrate_us.sh, scripts/89c_calibration_summary.py; table
# results/DsuzINV_geneflux_us_calibration.txt): grid N_U 300-3000 x phi, 30 windows each, mode W. At the
# observed median interior FST, N_U = 1500 gives a mean h of Chinese ancestral chromosomes of 0.30, 0.33, 0.33, 0.16
# (observed 0.31, 0.30, 0.28, 0.20). One value for all four inversions (one invasion history). Checks at the same
# point: slope / dF 0.44, 0.50, 0.44, 0.82 (observed interior 0.42-0.49, 0.53-0.61, 0.43-0.56, 0.62-0.70); h of native
# derived chromosomes 0.76, 0.85, 0.79, 1.00 (observed 0.85, 0.90, 0.88, 0.99). Collinear US / Asian pi expected from
# N_U = 1500 and T_US = 150: exp(-0.1) = 0.90; observed North Carolina / Chengdu individual pi 0.77.
INVNAME = {'In2RA': 'In(2R)A', 'In3RA': 'In(3R)A', 'In3RB': 'In(3R)B', 'InXA': 'In(X)A'}


def derived_freqs():
    """Derived-arrangement frequency per pool, as script 85 derived_freq (script 33 'all' SNPs for In(2R)A, In(3R)A,
    In(X)A, where f_snp is the ANCESTRAL frequency; script 36 for In(3R)B). csv instead of pandas (msprime env)."""
    import csv
    lab = {'In2RA': '2R 7.41-17.59', 'In3RA': '3 70.69-77.06', 'InXA': 'X 17.94-21.88'}
    f = {t: {} for t in INVNAME}
    with open(os.path.join(P, 'results', 'DsuzINV_snp_freq_by_distance.tsv')) as fh:
        for r in csv.DictReader(fh, delimiter='\t'):
            for t, l in lab.items():
                if r['inversion'] == l and r['kind'] == 'pool' and r['distance'] == 'all':
                    f[t][r['sample']] = 1 - float(r['f_snp'])
    with open(os.path.join(P, 'results', 'DsuzINV_inv3RB_pool_freq.tsv')) as fh:
        for r in csv.DictReader(fh, delimiter='\t'):
            if r['kind'] == 'pool':
                f['In3RB'][r['sample']] = float(r['f_derived'])
    out = {}
    for t in INVNAME:
        pj = np.mean([f[t][p] for p in ('JP-Sap', 'JP-Sap2', 'JP-Kan')])
        pc = np.mean([f[t][p] for p in ('CN-Bei', 'CN-Lia', 'CN-Shi')])
        out[t] = (pj, pc, f[t])
    return out


def pool_depths(tag):
    z = np.load(os.path.join(P, 'results', 'cache', f'DsuzINV_pool_counts_{tag}.npz'))
    dp = z['major'] + z['minor']
    ok = ((dp >= 10) & (dp <= 500)).all(1)
    return dp[ok]                         # columns: CN-Bei, CN-Lia, CN-Shi, JP-Sap, JP-Sap2, JP-Kan (script 85 order)


def demography(K, pj, pc, phi, m, T, c, NU=0, pus=None):
    d = msprime.Demography()
    d.add_population(name='JA', initial_size=K * (1 - pj), initially_active=True)   # ancestral in the split, sampled now
    # derived classes: constant effective size c x their census share (c calibrated, see C_CAL)
    d.add_population(name='JD', initial_size=K * pj * c, initially_active=True)
    d.add_population(name='CA', initial_size=K * (1 - pc))
    d.add_population(name='CD', initial_size=max(K * pc * c, 10.0))
    d.set_migration_rate('JA', 'JD', phi * pj)
    d.set_migration_rate('JD', 'JA', phi * (1 - pj))
    d.set_migration_rate('CA', 'CD', phi * pc)
    d.set_migration_rate('CD', 'CA', phi * (1 - pc))
    d.set_migration_rate('JA', 'CA', m * (1 - pc) / (1 - pj))
    d.set_migration_rate('CA', 'JA', m * (1 - pj) / (1 - pc))
    d.set_migration_rate('JD', 'CD', m * pc / pj)
    d.set_migration_rate('CD', 'JD', m * pj / pc)
    for a_, b_ in (('JA', 'JD'), ('JD', 'JA'), ('CA', 'CD'), ('CD', 'CA'), ('JD', 'CD'), ('CD', 'JD')):
        d.add_migration_rate_change(time=T - 3, rate=0, source=a_, dest=b_)   # no exchange before the origin
    d.add_mass_migration(time=T - 2, source='CD', dest='JD', proportion=1.0)
    d.add_instantaneous_bottleneck(time=T - 1, population='JD', strength=100 * K)
    d.add_population_split(time=T, derived=['JD', 'CD'], ancestral='JA')
    d.add_population_parameters_change(time=T, initial_size=K, population='JA')
    d.add_population_parameters_change(time=T, initial_size=K, population='CA')
    if NU > 0:   # US founder step
        d.add_population(name='UA', initial_size=NU * (1 - pus))
        d.add_population(name='UD', initial_size=NU * pus)
        d.add_population_split(time=T_US, derived=['UA'], ancestral='JA')
        d.add_population_split(time=T_US, derived=['UD'], ancestral='JD')
    d.sort_events()
    return d


def main():
    tag, mode, k, nrep = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    assert mode in ('W', 'L') and tag in AGE_KY
    os.makedirs(OUTD, exist_ok=True)
    out = os.path.join(OUTD, f'{tag}_{mode}_{k}.npz')
    t0 = time.time()
    pj, pc, perpool = derived_freqs()[tag]
    K = K_A * (0.75 if tag == 'InXA' else 1.0)
    m = (1 / F_JC - 1) / (4 * K)
    c = float(sys.argv[5]) if len(sys.argv) > 5 else C_CAL[tag]
    T = AGE_KY[tag] * 1000 * GENS_PER_YEAR
    phi = PHI[k]
    NU = float(sys.argv[6]) if len(sys.argv) > 6 else NU_CAL[tag]
    NU = NU * (0.75 if tag == 'InXA' else 1.0)
    us_step = NU > 0
    dem = demography(K, pj, pc, phi, m, T, c, NU, P_US[tag])
    nJD_pool, nCD_pool = int(round(N_POOL * pj)), max(1, int(round(N_POOL * pc)))
    nus = 0 if us_step else N_US          # US-like groups from JD / JA (no US step) or from UD / UA
    samples = {'JD': nus + 2 * nJD_pool + N_JD_EXTRA, 'JA': nus + 2 * (N_POOL - nJD_pool) + N_JA_EXTRA,
               'CD': nCD_pool, 'CA': N_POOL - nCD_pool + N_CA_EXTRA}
    if us_step:
        samples.update({'UA': N_US, 'UD': N_US})
    rng = np.random.default_rng([SEED, list(AGE_KY).index(tag), ord(mode), k])
    depths = pool_depths(tag)
    seed0 = int(rng.integers(1, 2 ** 31 - 1))
    # sample index layout (msprime numbers samples population by population in the order of the dict)
    names = ['JA', 'JD', 'CA', 'CD'] + (['UA', 'UD'] if us_step else [])
    off, start = {}, 0
    for nm in names:
        off[nm] = start
        start += samples[nm]
    jd = np.arange(off['JD'], off['JD'] + samples['JD'])
    ja = np.arange(off['JA'], off['JA'] + samples['JA'])
    ca = np.arange(off['CA'], off['CA'] + samples['CA'])
    cd = np.arange(off['CD'], off['CD'] + samples['CD'])
    if us_step:
        us_a = np.arange(off['UA'], off['UA'] + N_US)
        us_d = np.arange(off['UD'], off['UD'] + N_US)
    else:
        us_d, us_a = jd[:N_US], ja[:N_US]
    poolA = np.concatenate([jd[nus:nus + nJD_pool], ja[nus:nus + N_POOL - nJD_pool]])
    poolB = np.concatenate([jd[nus + nJD_pool:nus + 2 * nJD_pool], ja[nus + N_POOL - nJD_pool:nus + 2 * (N_POOL - nJD_pool)]])
    poolC = np.concatenate([cd, ca[:N_POOL - nCD_pool]])
    ja_x = ja[nus + 2 * (N_POOL - nJD_pool):]
    jd_x = jd[nus + 2 * nJD_pool:]
    ca_x = ca[N_POOL - nCD_pool:]
    assert len(poolA) == len(poolB) == len(poolC) == N_POOL and len(ja_x) == N_JA_EXTRA and len(ca_x) == N_CA_EXTRA
    assert len(jd_x) == N_JD_EXTRA
    popid = {p.name: i for i, p in enumerate(dem.populations)}
    cols = {k_: [] for k_ in ('win', 'xd', 'xa', 'pA', 'pB', 'pC', 'jx', 'cx', 'dx')}
    nseg = 0
    for w in range(nrep):
        if mode == 'W':
            reps = [msprime.sim_ancestry(samples={nm: samples[nm] for nm in names}, demography=dem, ploidy=1,
                                         sequence_length=WIN, recombination_rate=R, random_seed=seed0 + w)]
        else:
            reps = msprime.sim_ancestry(samples={nm: samples[nm] for nm in names}, demography=dem, ploidy=1,
                                        sequence_length=LOC, recombination_rate=R, random_seed=seed0 + w,
                                        num_replicates=WIN // LOC)
        gs = []
        for j, ts in enumerate(reps):
            if w == 0 and j == 0:   # sample layout check: population of every sample node
                sp = ts.tables.nodes.population[ts.samples()]
                for nm in names:
                    assert (sp[off[nm]:off[nm] + samples[nm]] == popid[nm]).all(), nm
            ts = msprime.sim_mutations(ts, rate=MU, model=msprime.BinaryMutationModel(), discrete_genome=False,
                                       random_seed=seed0 + w * 1000 + j + 7)
            if ts.num_sites:
                gs.append(ts.genotype_matrix())
        G = np.vstack(gs) if gs else np.zeros((0, sum(samples.values())), np.int8)
        nseg += len(G)
        xd, xa = G[:, us_d].mean(1), G[:, us_a].mean(1)
        poly = (G[:, np.concatenate([us_d, us_a])].sum(1) > 0) & (G[:, np.concatenate([us_d, us_a])].sum(1) < 2 * N_US)
        G = G[poly]
        xd, xa = xd[poly], xa[poly]
        n = len(G)
        dp = depths[rng.integers(0, len(depths), n)]
        fA, fB, fC = G[:, poolA].mean(1), G[:, poolB].mean(1), G[:, poolC].mean(1)
        rd = lambda f, dcol: rng.binomial(dcol, f) / dcol
        pA = rd(fA, dp[:, 3])
        pB = (rd(fB, dp[:, 4]) + rd(fB, dp[:, 5])) / 2
        pC = (rd(fC, dp[:, 0]) + rd(fC, dp[:, 1]) + rd(fC, dp[:, 2])) / 3
        cols['win'].append(np.full(n, w, np.int32))
        cols['xd'].append(xd.astype(np.float32)); cols['xa'].append(xa.astype(np.float32))
        cols['pA'].append(pA.astype(np.float32)); cols['pB'].append(pB.astype(np.float32)); cols['pC'].append(pC.astype(np.float32))
        cols['jx'].append(np.packbits(G[:, ja_x].astype(bool), axis=1)); cols['cx'].append(np.packbits(G[:, ca_x].astype(bool), axis=1))
        cols['dx'].append(np.packbits(G[:, jd_x].astype(bool), axis=1))
    arr = {k_: np.concatenate(v) for k_, v in cols.items()}
    # Only complete archives can be picked up by the restart and analysis scripts.
    with tempfile.NamedTemporaryFile(dir=OUTD, delete=False) as tmp:
        try:
            np.savez_compressed(tmp, **arr, phi=phi, mode=mode, tag=tag, pj=pj, pc=pc, K=K, m=m, T=T, c=c, nrep=nrep,
                                n_ja_x=N_JA_EXTRA, n_ca_x=N_CA_EXTRA, n_jd_x=N_JD_EXTRA, NU=NU, T_US=T_US, p_us=P_US[tag],
                                msprime=msprime.__version__, seed0=seed0)
        except BaseException:
            os.unlink(tmp.name)
            raise
    os.replace(tmp.name, out)
    print(f'{tag} {mode} phi {phi:g} ({k}): {nrep} windows, {nseg:,} segregating sites, {len(arr["win"]):,} US-polymorphic; '
          f'p_J {pj:.3f} p_C {pc:.3f} K {K:.3g} m {m:.3g} T {T:.3g} c {c:g} N_U {NU:g}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
