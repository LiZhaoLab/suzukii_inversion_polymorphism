#!/usr/bin/env python3
"""DsuzINV script 48: plan D6 demographic comparison. The specification was
written into the analysis plan (section D6) before this script was run.

Is the Japanese population (JP-Sap) derived from northern China (CN-Lia; secondary CN-Bei) through a founder event?
Models M0 (split only), M1 (founder event in J + migration; H1), M2 (unequal constant sizes + migration), M3 (equal sizes
+ migration). Statistics: S1 = pi_J / pi_C, S2 = Hudson F_ST, S3 = psi(J, C) (g = 10 reads), computed with the same
functions on observed pools and on simulated pools (msprime; pool sampling of 100 haploids, read depth from the observed
depth distribution, outgroup polarization error). ABC rejection with a power check (confusion matrix).

Stages: obs | sim MODEL NSIMS | abc. Python: ../envs/inv_popgen/bin/python (msprime 1.3.4, tskit 1.0.4, numpy, scipy).
Run: scripts/48_demography_abc.sbatch. Test: python scripts/48_demography_abc.py obs; ... sim M1 20 --test
Outputs: genotypes/demography/ (work); results/DsuzINV_demography{.log,_obs.tsv,_abc.tsv,_confusion.tsv}
"""
import os
import sys
import time
from multiprocessing import Pool

import msprime
import numpy as np
import scipy
from scipy.special import gammaln

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
TMP = os.path.join(RES, 'tmp_42')
TEST = '--test' in sys.argv
W = os.path.join(P, 'genotypes', 'demography' + ('_test' if TEST else ''))
OUT = os.path.join(RES, 'DsuzINV_demography') if not TEST else os.path.join(W, 'TEST_demography')
T_CPU = int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))
SEED = 20261114
NAMES = ['CN-Bei', 'CN-Lia', 'CN-Nin', 'CN-Shi', 'JP-Sap', 'JP-Tok', 'ES-Bar', 'JP-Sap2', 'JP-Kan']  # tmp_42 order
PAIRS = {'primary': ('CN-Lia', 'JP-Sap'), 'secondary': ('CN-Bei', 'JP-Sap')}
NHAP = 100
G = 10
WIN, STEP = 100_000, 500_000
AUTO = [(c, ws) for c, s, e in [('NC_092080.1', 2_000_000, 24_000_000), ('NC_092082.1', 2_000_000, 22_000_000)]
        for ws in range(s, e - WIN + 1, STEP)]
# simulation constants (scaled population: N = 10,000; theta and rho per bp as in the specification)
N = 10_000
THETA = 0.0175
MU = THETA / (4 * N)
RHO_R = 2.0
REC = RHO_R * MU
NWIN, LWIN = (6, 10_000) if TEST else (24, 25_000)
MODELS = ['M0', 'M1', 'M2', 'M3']
LOG = []


def log(s=''):
    print(s, flush=True)
    LOG.append(s)
    with open(OUT + '.log', 'a') as fh:
        fh.write(s + '\n')


# ---------------------------------------------------------------- statistics (shared by observed and simulated data)
def lcomb(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def p_seen(d, C):
    """Probability that a draw of G reads from C reads contains >= 1 of the d derived reads (hypergeometric)."""
    d = np.asarray(d, float); C = np.asarray(C, float)
    out = np.zeros_like(d)
    ok = C >= G
    nd = C - d
    z = ok & (nd >= G)
    out[z] = 1 - np.exp(lcomb(nd[z], G) - lcomb(C[z], G))
    out[ok & (nd < G)] = 1.0
    return out


def window_sums(dC, cC, dJ, cJ, anc_known):
    """Per-window sums for pi (numerators), F_ST (num, den) and psi (num, den). d = derived (or minor) reads, c = depth."""
    xC, xJ = dC / cC, dJ / cJ
    piC = (2 * xC * (1 - xC) * NHAP / (NHAP - 1) * cC / (cC - 1)).sum()
    piJ = (2 * xJ * (1 - xJ) * NHAP / (NHAP - 1) * cJ / (cJ - 1)).sum()
    corr = sum(x * (1 - x) * (1 / (c - 1) + c / ((c - 1) * (NHAP - 1))) for x, c in [(xC, cC), (xJ, cJ)])
    fn = ((xC - xJ) ** 2 - corr).sum()
    fd = (xC * (1 - xJ) + xJ * (1 - xC)).sum()
    a = anc_known
    PC, PJ = p_seen(dC[a], cC[a]), p_seen(dJ[a], cJ[a])
    keep = ~((xC[a] == 1) & (xJ[a] == 1))
    sn = ((xJ[a] * PC - xC[a] * PJ)[keep]).sum()
    sd = ((PJ * PC)[keep]).sum()
    return np.array([piC, piJ, fn, fd, sn, sd])


def stats_from_sums(S, L):
    """S: windows x 6 sums; L: windows sites. Returns S1, S2, S3."""
    t = S.sum(0)
    return np.array([t[1] / t[0], t[2] / t[3], t[4] / t[5]])


def jackknife(S, L):
    g = len(S)
    est = stats_from_sums(S, L)
    reps = np.array([stats_from_sums(np.delete(S, k, 0), np.delete(L, k)) for k in range(g)])
    se = np.sqrt((g - 1) / g * ((reps - reps.mean(0)) ** 2).sum(0))
    return est, se


# ---------------------------------------------------------------- observed
def stage_obs():
    os.makedirs(W, exist_ok=True)
    anc = np.load(os.path.join(P, 'asm', 'outgroup', 'ancestral_windows.npz'))
    rows = []
    for lab, (pc, pj) in PAIRS.items():
        jc, jj = NAMES.index(pc), NAMES.index(pj)
        dep = {pc: [], pj: []}
        for c, ws in AUTO:
            d = np.load(os.path.join(TMP, f'{c}_{ws}.npz'))['cnt'].astype(np.int64)[[jc, jj]].sum(1)
            dep[pc].append(d[0]); dep[pj].append(d[1])
        lim = {}
        for p in (pc, pj):
            a = np.concatenate(dep[p]); cov = a[a > 0]
            lim[p] = (max(10, int(np.percentile(cov, 5))), int(np.percentile(cov, 99)))
        S, L, depths = [], [], {pc: [], pj: []}
        n_snp = n_anc = 0
        for c, ws in AUTO:
            cnt = np.load(os.path.join(TMP, f'{c}_{ws}.npz'))['cnt'].astype(np.int64)[[jc, jj]]  # 2 x 4 x WIN
            d = cnt.sum(1)
            ok = (d[0] >= lim[pc][0]) & (d[0] <= lim[pc][1]) & (d[1] >= lim[pj][0]) & (d[1] <= lim[pj][1])
            depths[pc].append(d[0][ok]); depths[pj].append(d[1][ok])
            tot = cnt.sum(0)
            order = np.argsort(-tot, axis=0, kind='stable')
            a1, a2 = order[0], order[1]
            idx = np.arange(WIN)
            m2 = tot[a2, idx]
            third = tot.sum(0) - tot[a1, idx] - m2
            ii = np.where(ok & (m2 >= 4) & (third <= 0.01 * tot.sum(0)))[0]
            ab = anc['anc_' + c][ws + ii].astype(np.int64) - 1  # 0-3, -1 unknown
            known = (ab == a1[ii]) | (ab == a2[ii])
            # derived allele = the non-ancestral one where known; else the minor allele (pi, F_ST only)
            der = np.where(ab == a1[ii], a2[ii], np.where(ab == a2[ii], a1[ii], a2[ii]))
            oth = np.where(der == a2[ii], a1[ii], a2[ii])
            dC, dJ = cnt[0, der, ii].astype(float), cnt[1, der, ii].astype(float)
            cC = dC + cnt[0, oth, ii]; cJ = dJ + cnt[1, oth, ii]
            S.append(window_sums(dC, cC, dJ, cJ, known)); L.append(ok.sum())
            n_snp += ii.size; n_anc += int(known.sum())
        S, L = np.array(S), np.array(L, float)
        piC, piJ = S[:, 0].sum() / L.sum(), S[:, 1].sum() / L.sum()
        est, se = jackknife(S, L)
        np.save(os.path.join(W, f'depth_{lab}_C.npy'), np.concatenate(depths[pc]))
        np.save(os.path.join(W, f'depth_{lab}_J.npy'), np.concatenate(depths[pj]))
        np.save(os.path.join(W, f'obs_{lab}.npy'), np.concatenate([est, se]))
        log(f'observed {lab} ({pc} vs {pj}): sites {L.sum():,.0f}; SNPs {n_snp:,} (ancestral known {n_anc:,}); depth '
            f'limits {lim}; pi_C {piC:.5f}, pi_J {piJ:.5f}; S1 pi_J/pi_C {est[0]:.4f} (SE {se[0]:.4f}); S2 F_ST '
            f'{est[1]:.5f} ({se[1]:.5f}); S3 psi(J,C) {est[2]:+.5f} ({se[2]:.5f})')
        rows.append(f'{lab}\t{pc}\t{pj}\t{L.sum():.0f}\t{piC:.6g}\t{piJ:.6g}\t' + '\t'.join(f'{v:.6g}' for v in np.concatenate([est, se])))
    with open(OUT + '_obs.tsv', 'w') as fh:
        fh.write('set\tpool_C\tpool_J\tsites\tpi_C\tpi_J\tS1\tS2\tS3\tS1_se\tS2_se\tS3_se\n' + '\n'.join(rows) + '\n')


# ---------------------------------------------------------------- simulation
def draw_params(model, rng):
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    p = dict(T=lu(1e-4, 2.0), M=0.0, ratio=1.0, F=0.0, b=1.0, eps=float(rng.uniform(0, 0.05)))
    if model in ('M1', 'M2', 'M3'):
        p['M'] = lu(0.01, 100)
    if model == 'M2':
        p['ratio'] = lu(0.1, 10)
    if model == 'M1':
        while True:
            p['F'] = lu(1e-4, 1.0)
            p['b'] = lu(1e-3, 0.5)
            d = p['F'] * 2 * p['b'] * N           # bottleneck duration in generations
            if d < p['T'] * 2 * N:
                break
            p['T'] = lu(1e-4, 2.0)
    return p


def simulate(args):
    model, i, lab = args
    rng = np.random.default_rng([SEED, MODELS.index(model), i, 0 if lab == 'primary' else 1])
    p = draw_params(model, rng)
    T = p['T'] * 2 * N
    dem = msprime.Demography()
    dem.add_population(name='C', initial_size=N)
    dem.add_population(name='J', initial_size=N * p['ratio'])
    dem.add_population(name='A', initial_size=N)
    if p['M'] > 0:
        dem.set_symmetric_migration_rate(['C', 'J'], p['M'] / (4 * N))
    if model == 'M1':
        d = p['F'] * 2 * p['b'] * N
        dem.add_population_parameters_change(time=T - d, population='J', initial_size=N * p['b'])
    dem.add_population_split(time=T, derived=['C', 'J'], ancestral='A')
    dem.sort_events()
    depC = np.load(os.path.join(W, f'depth_{lab}_C.npy'), mmap_mode='r')
    depJ = np.load(os.path.join(W, f'depth_{lab}_J.npy'), mmap_mode='r')
    S, L = [], []
    reps = msprime.sim_ancestry(samples={'C': NHAP // 2, 'J': NHAP // 2}, demography=dem, sequence_length=LWIN,
                                recombination_rate=REC, num_replicates=NWIN, random_seed=int(rng.integers(1, 2 ** 31)))
    for ts in reps:
        ts = msprime.sim_mutations(ts, rate=MU, discrete_genome=False, random_seed=int(rng.integers(1, 2 ** 31)))
        if ts.num_sites == 0:
            S.append(np.zeros(6)); L.append(LWIN); continue
        Gm = ts.genotype_matrix()
        popn = np.array([ts.node(n).population for n in ts.samples()])
        kC = Gm[:, popn == 0].sum(1); kJ = Gm[:, popn == 1].sum(1)
        m = kC.size
        cC = depC[rng.integers(0, len(depC), m)].astype(float)
        cJ = depJ[rng.integers(0, len(depJ), m)].astype(float)
        dC = rng.binomial(cC.astype(int), kC / NHAP).astype(float)
        dJ = rng.binomial(cJ.astype(int), kJ / NHAP).astype(float)
        flip = rng.random(m) < p['eps']
        dC = np.where(flip, cC - dC, dC); dJ = np.where(flip, cJ - dJ, dJ)
        tot_d, tot_c = dC + dJ, cC + cJ
        snp = np.minimum(tot_d, tot_c - tot_d) >= 4
        S.append(window_sums(dC[snp], cC[snp], dJ[snp], cJ[snp], np.ones(int(snp.sum()), bool))); L.append(LWIN)
    st = stats_from_sums(np.array(S), np.array(L, float))
    return [p['T'], p['M'], p['ratio'], p['F'], p['b'], p['eps']] + list(st)


def stage_sim(model, nsims):
    os.makedirs(W, exist_ok=True)
    for lab in PAIRS:
        f = os.path.join(W, f'sims_{lab}_{model}.npy')
        if os.path.exists(f):
            continue
        t0 = time.time()
        with Pool(T_CPU) as pool:
            res = pool.map(simulate, [(model, i, lab) for i in range(nsims)], chunksize=4)
        np.save(f, np.array(res))
        log(f'sim {lab} {model}: {nsims} simulations in {time.time() - t0:.0f} s')


# ---------------------------------------------------------------- ABC
def abc_reject(ref_stats, ref_model, obs, scale, frac):
    d = np.sqrt((((ref_stats - obs) / scale) ** 2).sum(1))
    k = max(1, int(round(frac * len(d))))
    idx = np.argpartition(d, k - 1)[:k]
    return idx, np.array([(ref_model[idx] == m).mean() for m in range(len(MODELS))])


def stage_abc():
    rng = np.random.default_rng(SEED)
    cols = ['T', 'M', 'ratio', 'F', 'b', 'eps', 'S1', 'S2', 'S3']
    out_rows, conf_rows = [], []
    for lab in PAIRS:
        obs = np.load(os.path.join(W, f'obs_{lab}.npy'))[:3]
        X, mlab = [], []
        for mi, m in enumerate(MODELS):
            a = np.load(os.path.join(W, f'sims_{lab}_{m}.npy'))
            a = a[np.isfinite(a).all(1)]
            X.append(a); mlab.append(np.full(len(a), mi))
        X, mlab = np.concatenate(X), np.concatenate(mlab)
        Sx = X[:, 6:9]
        scale = np.median(np.abs(Sx - np.median(Sx, 0)), 0) * 1.4826
        log(f'\n== ABC {lab}: {len(X):,} simulations ({", ".join(f"{m} {(mlab == i).sum()}" for i, m in enumerate(MODELS))}); '
            f'observed S1 {obs[0]:.4f}, S2 {obs[1]:.5f}, S3 {obs[2]:+.5f}; MAD scale {scale.round(5).tolist()}')
        log(f'  simulated ranges (2.5-97.5%): ' + '; '.join(
            f'S{k + 1} {np.percentile(Sx[:, k], 2.5):.4g} to {np.percentile(Sx[:, k], 97.5):.4g}' for k in range(3)))
        # power check: 200 pseudo-observed data sets per model, removed from the reference table
        pod_idx = np.concatenate([rng.choice(np.where(mlab == i)[0], min(200, (mlab == i).sum() // 2), replace=False)
                                  for i in range(len(MODELS))])
        ref = np.setdiff1d(np.arange(len(X)), pod_idx)
        conf = np.zeros((len(MODELS), len(MODELS)))
        for j in pod_idx:
            _, post = abc_reject(Sx[ref], mlab[ref], Sx[j], scale, 0.005)
            conf[mlab[j], int(np.argmax(post))] += 1
        conf /= conf.sum(1, keepdims=True)
        log('  power check (rows: true model; columns: model with the highest posterior; 200 pseudo-observed sets each):')
        log('        ' + '  '.join(f'{m:>6}' for m in MODELS))
        for i, m in enumerate(MODELS):
            log(f'    {m}  ' + '  '.join(f'{v:6.3f}' for v in conf[i]))
            conf_rows.append(f'{lab}\t{m}\t' + '\t'.join(f'{v:.4f}' for v in conf[i]))
        idx, post = abc_reject(Sx, mlab, obs, scale, 0.005)
        log('  model posterior (accepted 0.5%, ' + f'{len(idx)} simulations): ' +
            ', '.join(f'{m} {post[i]:.3f}' for i, m in enumerate(MODELS)))
        recovered = np.diag(conf)
        for i, m in enumerate(MODELS):
            log(f'    {m}: recovered in {recovered[i]:.2f} of its pseudo-observed sets -> posterior '
                + ('interpretable' if recovered[i] >= 0.6 else 'NOT interpretable (rule: >= 0.60)'))
        # parameter posterior under M1 (accepted among M1 simulations only, same tolerance)
        for mi, m in enumerate(MODELS):
            sel = mlab == mi
            ii, _ = abc_reject(Sx[sel], mlab[sel], obs, scale, 0.01)
            A = X[sel][ii]
            q = lambda v: f'{np.median(v):.4g} [{np.percentile(v, 2.5):.4g}-{np.percentile(v, 97.5):.4g}]'
            msg = f'  {m} posterior (closest 1% of {sel.sum()}): T/2N {q(A[:, 0])}'
            if m != 'M0':
                msg += f'; 4Nm {q(A[:, 1])}'
            if m == 'M2':
                msg += f'; N_J/N_C {q(A[:, 2])}'
            if m == 'M1':
                msg += f'; F {q(A[:, 3])}; P(F > 0.01) {(A[:, 3] > 0.01).mean():.3f}; P(F > 0.1) {(A[:, 3] > 0.1).mean():.3f}'
            log(msg)
            out_rows.append(f'{lab}\t{m}\t{post[mi]:.4f}\t{recovered[mi]:.4f}\t' + '\t'.join(
                f'{np.median(A[:, k]):.5g}\t{np.percentile(A[:, k], 2.5):.5g}\t{np.percentile(A[:, k], 97.5):.5g}' for k in range(4)))
    hdr = 'set\tmodel\tposterior\trecovered\t' + '\t'.join(f'{c}_median\t{c}_lo\t{c}_hi' for c in ['T_2N', 'M4Nm', 'ratio', 'F'])
    with open(OUT + '_abc.tsv', 'w') as fh:
        fh.write(hdr + '\n' + '\n'.join(out_rows) + '\n')
    with open(OUT + '_confusion.tsv', 'w') as fh:
        fh.write('set\ttrue\t' + '\t'.join(MODELS) + '\n' + '\n'.join(conf_rows) + '\n')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    os.makedirs(W, exist_ok=True)
    log(f'\n#### script 48 {" ".join(args)} ({time.strftime("%Y-%m-%d %H:%M")}); msprime {msprime.__version__}; numpy '
        f'{np.__version__}; scipy {scipy.__version__}; seed {SEED}; CPUs {T_CPU}; windows {NWIN} x {LWIN} bp; N {N}; '
        f'theta {THETA}; rho/theta {RHO_R}' + (' TEST' if TEST else ''))
    if args[0] == 'obs':
        stage_obs()
    elif args[0] == 'sim':
        stage_sim(args[1], int(args[2]))
    elif args[0] == 'abc':
        stage_abc()
    log(f'done {time.strftime("%Y-%m-%d %H:%M")}')
