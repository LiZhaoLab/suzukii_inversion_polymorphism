#!/usr/bin/env python3
"""DsuzINV script 89b: neutral gene-flux null for test 1 (script 84), test 2 (script 85) and the native
ancestral-chromosome comparison (script 88), from the simulated windows of script 89.

Method (written before the run):
- Simulated windows: script 89, per inversion, exchange mode (W, L) and gene-flux rate phi_k (grid). Window statistics
  are computed exactly as for the data: Hudson FST of the US-like groups (40 + 40 chromosomes) as a ratio of sums;
  SNPs with minor-allele count >= 2 among the 80 US-like chromosomes (the GL SNP calls miss most singletons).
- Matching the observed profile: for every observed interior window of script 84 (>= 20 SNPs), the gene-flux rate
  is the grid value whose mean simulated window FST is nearest to the observed isotonic fit of that window. So the
  null keeps the observed smooth decline of differentiation away from the breakpoints and tests only the
  window-to-window variation around it.
- Test 1 null (2,000 simulated profiles per inversion and mode): window FST = observed fit + a simulated residual
  (standardised residuals, (window FST - mean) / SD at the same rate, pooled over the rates in use and multiplied by
  the SD of the matched rate; pooling avoids cutting the tails at the largest of 400 values); then the
  script-84 statistics (isotonic fit on distance, MAD-based z, candidate = z >= 3 and >= 250 kb from both
  breakpoints). Two versions: (a) coalescent variation only; (b) plus Gaussian noise so that the robust SD of the
  simulated residuals equals the observed one (the data also contain genotype-likelihood noise, variation of gene
  flux along the inversion and other variation beyond the modeled US founder event). Statistic: number of candidate
  windows (observed 1, 1, 2, 0; total 4) and the largest z. P = fraction of simulated profiles with at least as many.
- Test 2 null (500 simulated inversions per inversion and mode): each observed interior window is replaced by a
  random simulated window of the matched rate (all its SNPs); script-85 statistics: dP = P_Japan - P_China regressed
  on delta = x_der - x_anc within the distance classes (< 0.25, 0.25-0.5, 0.5-1, 1-2, >= 2 Mb), beta / dF with dF =
  p_J - p_C of the simulation; aligned residual (|delta| >= 0.3, >= 10 SNPs) and squared residual per window, robust
  z; windows with z >= 3 in both Japanese sets; Spearman correlation of the test-1 z of the same simulated windows
  with the aligned-residual z of Japan A.
- Native comparison null (same 500 simulated inversions): h of ancestral chromosomes (haploid model of script 88,
  SNPs with |delta| >= 0.5 of the simulated US-like groups) for the 6 Japanese and 19 Chinese ancestral chromosomes
  of each window; Delta = mean h of n_JP (or n_KR) Japanese chromosomes - mean h of 10 Chinese chromosomes, with the
  unit numbers of script 88 (one chromosome per unit; the data's homokaryotype units average two chromosomes, so the
  simulated spread is somewhat larger). P (upper) = fraction of simulated Delta >= observed Delta.

Simulations use the model with a US founder step (script 89, folder
geneflux_sim_us; the earlier model without it is in geneflux_sim and can be read with
GF_OUT=results/geneflux_sim). Validation lines added: mean h of the simulated Chinese ancestral, Japanese
ancestral and Japanese derived chromosomes against the observed (script 88: Chengdu flies; native derived = South
Korean and Ehime derived flies and the derived Japanese assembly haplotype), and the slope / dF (already reported).
Environment variables GF_NT1, GF_NT2 are for trial runs only. GF_TAGS, GF_MODES and GF_NULL_OUT select one part
(one inversion and exchange mode) for a Slurm campaign (scripts/89b_run_part.sh); 'python 89b_geneflux_null.py merge'
then joins the parts in results/geneflux_null_parts/ into the final outputs. The random generator is seeded
per inversion and mode ([SEED, inversion index, mode]), so parts and a single whole run give identical results.

Run from Dsuz_inversions/: nice ~/anaconda3/envs/jupyter-ml/bin/python scripts/89b_geneflux_null.py
Outputs: results/DsuzINV_geneflux_null{.log,.tsv,_calibration.tsv}
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
SD = os.environ.get('GF_OUT', os.path.join(RES, 'geneflux_sim_us'))
OUT = os.environ.get('GF_NULL_OUT', os.path.join(RES, 'DsuzINV_geneflux_null'))   # override only for trial runs
SEED = 20261211
TAG = {'In(2R)A': 'In2RA', 'In(3R)A': 'In3RA', 'In(3R)B': 'In3RB', 'In(X)A': 'InXA'}
N_T1, N_T2 = int(os.environ.get('GF_NT1', 2000)), int(os.environ.get('GF_NT2', 500))   # smaller values only for trial runs
NUS = 40
EDGE = 250_000
ZMIN = 3
DELTA_MIN = 0.3
MIN_ALIGNED = 10
H = np.round(np.arange(-0.5, 1.5001, 0.01), 2)
LOG = []


def say(s=''):
    print(s, flush=True)
    LOG.append(str(s))


def rz(x):
    x = np.asarray(x, float)
    m = np.nanmedian(x)
    return (x - m) / (1.4826 * np.nanmedian(np.abs(x - m)))


def load(tag, mode):
    """Per rate k: dict with window FST, window SNP slices and per-window h curves of the extra chromosomes."""
    out = {}
    files = sorted(glob.glob(os.path.join(SD, f'{tag}_{mode}_*.npz')))
    if not files:
        raise FileNotFoundError(f'No simulation files for {tag} {mode} in {SD}')
    if not os.environ.get('GF_OUT'):
        expected = {f'{tag}_{mode}_{k}.npz' for k in range(2, 12)}
        if {os.path.basename(f) for f in files} != expected:
            raise ValueError(f'Expected simulation indices 2 through 11 for {tag} {mode}')
    for f in files:
        z = np.load(f)
        if not os.environ.get('GF_OUT') and int(z['nrep']) != 400:
            raise ValueError(f'Expected 400 windows in {f}')
        k = int(f.rsplit('_', 1)[1][:-4])
        xd, xa = z['xd'].astype(float), z['xa'].astype(float)
        mac = np.minimum((xd + xa) * NUS, 2 * NUS - (xd + xa) * NUS)
        keep = mac >= 1.5
        win = z['win'][keep]
        xd, xa = xd[keep], xa[keep]
        pA, pB, pC = z['pA'][keep].astype(float), z['pB'][keep].astype(float), z['pC'][keep].astype(float)
        nja, nca = int(z['n_ja_x']), int(z['n_ca_x'])
        jx = np.unpackbits(z['jx'][keep], axis=1)[:, :nja]
        cx = np.unpackbits(z['cx'][keep], axis=1)[:, :nca]
        njd = int(z['n_jd_x']) if 'dx' in z else 0                # extra Japanese derived chromosomes (US-step model)
        dx = np.unpackbits(z['dx'][keep], axis=1)[:, :njd] if njd else np.zeros((int(keep.sum()), 0), np.uint8)
        n = NUS
        num = (xd - xa) ** 2 - xd * (1 - xd) / (n - 1) - xa * (1 - xa) / (n - 1)
        den = xd * (1 - xa) + xa * (1 - xd)
        wins = np.unique(win)
        b = np.searchsorted(win, np.append(wins, wins.max() + 1))
        fst = np.array([num[b[i]:b[i + 1]].sum() / den[b[i]:b[i + 1]].sum() for i in range(len(wins))])
        # h curves per window for the extra chromosomes (haploid model of script 88)
        delta = xd - xa
        Dm = delta > 0
        d = np.where(Dm, xd, 1 - xd).clip(0.01, 0.99)
        a = np.where(Dm, xa, 1 - xa).clip(0.01, 0.99)
        alle = np.hstack([jx, cx, dx]).astype(float)
        alle = np.where(Dm[:, None], alle, 1 - alle)           # 1 = D allele
        inf = np.abs(delta) >= 0.5
        curves = np.zeros((len(wins), nja + nca + njd, len(H)))
        for i in range(len(wins)):
            s_ = slice(b[i], b[i + 1])
            m_ = inf[s_]
            if not m_.any():
                continue
            q = np.clip(a[s_][m_, None] + H[None, :] * (d[s_][m_] - a[s_][m_])[:, None], 0.005, 0.995)
            lq, l1q = np.log(q), np.log(1 - q)
            x = alle[s_][m_]
            curves[i] = x.T @ lq + (1 - x).T @ l1q
        out[k] = dict(phi=float(z['phi']), fst=fst, b=b, delta=delta, dA=pA - pC, dB=pB - pC,
                      curves=curves, pj=float(z['pj']), pc=float(z['pc']), c=float(z['c']) if 'c' in z else np.nan,
                      T=float(z['T']), nja=nja, nca=nca, njd=njd, num=num, den=den,
                      NU=float(z['NU']) if 'NU' in z else 0.0)
    return out


def profile_z(dist, fst):
    iso = IsotonicRegression(increasing=False).fit(dist, fst)
    fit = iso.predict(dist)
    res = fst - fit
    mad = 1.4826 * np.median(np.abs(res - np.median(res)))
    return (fst - fit) / mad, fit, mad


def main():
    say(f'DsuzINV script 89b (gene-flux null), {pd.Timestamp.now():%Y-%m-%d %H:%M}; numpy {np.__version__}, pandas '
        f'{pd.__version__}; seed {SEED}; simulations {SD}; test-1 profiles {N_T1}, test-2 / Delta-h inversions {N_T2}')
    t1w = pd.read_csv(os.path.join(RES, 'DsuzINV_arrangement_profile_windows.tsv'), sep='\t')
    t2c = pd.read_csv(os.path.join(RES, 'DsuzINV_pool_residual_classes.tsv'), sep='\t')
    t2w = pd.read_csv(os.path.join(RES, 'DsuzINV_pool_residual_windows.tsv'), sep='\t')
    t88 = pd.read_csv(os.path.join(RES, 'DsuzINV_native_ancestral_tests.tsv'), sep='\t')
    u88 = pd.read_csv(os.path.join(RES, 'DsuzINV_native_ancestral_units.tsv'), sep='\t')
    rows, cal = [], []
    only = os.environ.get('GF_TAGS')                     # trial runs: comma-separated subset of tags
    for inv, tag in TAG.items():
        if only and tag not in only.split(','):
            continue
        w = t1w[(t1w.inv == inv) & t1w.interior & (t1w.snps >= 20)].sort_values('w').reset_index(drop=True)
        dist, fit_obs = w.dist.values, w.fit.values
        obs_mad = 1.4826 * np.median(np.abs((w.fst - w.fit) - np.median(w.fst - w.fit)))
        obs_cand = int(((w.z >= ZMIN) & (w.dist >= EDGE)).sum())
        obs_maxz = w.loc[w.dist >= EDGE, 'z'].max()
        for mode in ('W', 'L'):
            if os.environ.get('GF_MODES') and mode not in os.environ['GF_MODES'].split(','):
                continue
            rng = np.random.default_rng([SEED, list(TAG).index(inv), ord(mode)])
            S = load(tag, mode)
            ks = sorted(S)
            E = np.array([S[k]['fst'].mean() for k in ks])
            SDk = np.array([S[k]['fst'].std() for k in ks])
            for k, e, sd in zip(ks, E, SDk):
                cal.append(dict(inv=inv, mode=mode, k=k, phi=S[k]['phi'], windows=len(S[k]['fst']), fst_mean=e, fst_sd=sd,
                                c=S[k]['c'], T=S[k]['T']))
            kmatch = np.array([ks[int(np.argmin(np.abs(E - f)))] for f in fit_obs])
            say(f'\n== {inv} mode {mode} (US founder size N_U {S[ks[0]]["NU"]:g}): rates ' + ', '.join(f'{S[k]["phi"]:.0e} (FST {e:.3f}, SD {sd:.3f}, n {len(S[k]["fst"])})'
                                                             for k, e, sd in zip(ks, E, SDk)))
            say(f'   observed fit range {fit_obs.min():.3f}-{fit_obs.max():.3f}; windows matched to rates: ' +
                ', '.join(f'{S[k]["phi"]:.0e} {int((kmatch == k).sum())}' for k in ks if (kmatch == k).any()))
            if fit_obs.max() > E.max() + 0.02 or fit_obs.min() < E.min() - 0.02:
                say('   WARNING: observed fit outside the simulated FST range; edge windows use the nearest rate')
            # standardised residuals pooled over the rates in use (400 windows per rate would cut the tails),
            # rescaled by the SD of the matched rate
            used = sorted(set(kmatch.tolist()))
            pool = np.concatenate([(S[k]['fst'] - S[k]['fst'].mean()) / S[k]['fst'].std() for k in used])
            sdm = np.array([S[k]['fst'].std() for k in kmatch])
            say(f'   standardised residual pool {len(pool)} windows from {len(used)} rates; skewness {stats.skew(pool):+.2f}, '
                f'excess kurtosis {stats.kurtosis(pool):+.2f}; fraction > 3 SD {np.mean(pool > 3):.4f}')
            # ---- test 1
            sim_mad_pure = []
            counts = {'a': [], 'b': []}
            maxz = {'a': [], 'b': []}
            for v in ('a', 'b'):
                extra = 0.0
                if v == 'b':
                    sm = np.median(sim_mad_pure)
                    extra = np.sqrt(max(0.0, obs_mad ** 2 - sm ** 2))
                for _ in range(N_T1):
                    r = pool[rng.integers(0, len(pool), len(kmatch))] * sdm
                    f = fit_obs + r + (rng.normal(0, extra, len(r)) if extra > 0 else 0)
                    z, _, mad = profile_z(dist, f)
                    if v == 'a':
                        sim_mad_pure.append(mad)
                    cnt = int(((z >= ZMIN) & (dist >= EDGE)).sum())
                    counts[v].append(cnt)
                    maxz[v].append(z[dist >= EDGE].max())
                cnts = np.array(counts[v])
                pz = (1 + (np.array(maxz[v]) >= obs_maxz).sum()) / (1 + N_T1)
                pc = (1 + (cnts >= obs_cand).sum()) / (1 + N_T1)
                lab = 'coalescent only' if v == 'a' else f'plus Gaussian noise SD {extra:.4f}'
                say(f'   test 1 ({lab}): simulated residual robust SD median {np.median(sim_mad_pure):.4f} (observed {obs_mad:.4f}); '
                    f'candidate windows mean {cnts.mean():.2f} (95th percentile {np.percentile(cnts, 95):.0f}); observed {obs_cand}, '
                    f'P {pc:.3g}; largest z observed {obs_maxz:.2f}, simulated median {np.median(maxz[v]):.2f}, P {pz:.3g}')
                rows.append(dict(inv=inv, mode=mode, test='test1 candidates', version=v, observed=obs_cand, sim_mean=cnts.mean(),
                                 sim_q95=np.percentile(cnts, 95), p=pc, extra_sd=extra))
                rows.append(dict(inv=inv, mode=mode, test='test1 max z', version=v, observed=obs_maxz, sim_mean=np.mean(maxz[v]),
                                 sim_q95=np.percentile(maxz[v], 95), p=pz, extra_sd=extra))
            # ---- test 2 and Delta h: full assembly of SNPs
            ow = t2w[(t2w.inv == inv) & t2w.interior & (t2w.snps >= 20)]
            obs_both = int((((ow.al_z_A >= 3) & (ow.al_z_B >= 3)) | ((ow.sq_z_A >= 3) & (ow.sq_z_B >= 3))).sum())
            m_ = ow.al_z_A.notna() & ow.t1_z.notna()
            obs_rho = stats.spearmanr(ow.loc[m_, 't1_z'], ow.loc[m_, 'al_z_A']).correlation
            obs_beta = t2c[(t2c.inv == inv) & t2c.cls.str.startswith('in')].groupby('japan').apply(
                lambda g: np.average(g.beta_over_dF, weights=g.snps))
            nu = t88[t88.inv == inv].set_index('region')
            cls_edges = [-1, 250e3, 500e3, 1e6, 2e6, 1e9]
            wcls = np.digitize(dist, cls_edges[1:-1], right=True)
            res_both, res_rho, res_beta, res_dh = [], [], [], {'Japan': [], 'South Korea': []}
            res_habs = []
            njd0 = S[ks[0]]['njd']
            for _ in range(N_T2):
                pick = [(k, rng.integers(len(S[k]['fst']))) for k in kmatch]
                parts = {key: [] for key in ('delta', 'dA', 'dB', 'cls', 'win')}
                fstw = np.empty(len(pick))
                curv = np.zeros((S[ks[0]]['nja'] + S[ks[0]]['nca'] + njd0, len(H)))
                for j, (k, i) in enumerate(pick):
                    s = S[k]
                    sl = slice(s['b'][i], s['b'][i + 1])
                    for key in ('delta', 'dA', 'dB'):
                        parts[key].append(s[key][sl])
                    nn = s['b'][i + 1] - s['b'][i]
                    parts['cls'].append(np.full(nn, wcls[j]))
                    parts['win'].append(np.full(nn, j))
                    fstw[j] = s['num'][sl].sum() / s['den'][sl].sum()
                    curv += s['curves'][i]
                A = {key: np.concatenate(v) for key, v in parts.items()}
                dF = S[ks[0]]['pj'] - S[ks[0]]['pc']
                al = {}
                sq = {}
                betas = {}
                for jp in ('A', 'B'):
                    r = np.full(len(A['delta']), np.nan)
                    bsum, bw = 0.0, 0
                    for c in np.unique(A['cls']):
                        mm = A['cls'] == c
                        if mm.sum() < 100:
                            continue
                        lr = stats.linregress(A['delta'][mm], A['d' + jp][mm])
                        r[mm] = A['d' + jp][mm] - lr.intercept - lr.slope * A['delta'][mm]
                        bsum += lr.slope / dF * mm.sum(); bw += mm.sum()
                    betas[jp] = bsum / bw
                    alv = np.where(np.abs(A['delta']) >= DELTA_MIN, r * np.sign(A['delta']), np.nan)
                    df = pd.DataFrame({'w': A['win'], 'al': alv, 'sq': r ** 2})
                    g = df.groupby('w').agg(al=('al', 'mean'), nal=('al', 'count'), sq=('sq', 'mean'))
                    alz = np.where(g.nal >= MIN_ALIGNED, rz(np.where(g.nal >= MIN_ALIGNED, g.al, np.nan)), np.nan)
                    al[jp], sq[jp] = alz, rz(g.sq.values)
                both = int((((al['A'] >= 3) & (al['B'] >= 3)) | ((sq['A'] >= 3) & (sq['B'] >= 3))).sum())
                z1, _, _ = profile_z(dist, fstw)
                ok = ~np.isnan(al['A'])
                res_both.append(both)
                res_rho.append(stats.spearmanr(z1[ok], al['A'][ok]).correlation)
                res_beta.append((betas['A'], betas['B']))
                # Delta h: haploid extra chromosomes
                hh = H[np.argmax(curv, axis=1)]
                nja0, nca0 = S[ks[0]]['nja'], S[ks[0]]['nca']
                hj, hc, hd = hh[:nja0], hh[nja0:nja0 + nca0], hh[nja0 + nca0:]
                res_habs.append((hc.mean(), hj.mean(), hd.mean() if len(hd) else np.nan))
                for rg in ('Japan', 'South Korea'):
                    if rg in nu.index and nu.loc[rg, 'n_units'] > 0:
                        nj = int(nu.loc[rg, 'n_units'])
                        xj = rng.choice(hj, min(nj, len(hj)), replace=False)
                        xc = rng.choice(hc, 10, replace=False)
                        res_dh[rg].append(xj.mean() - xc.mean())
            ha = np.array(res_habs)
            uo = u88[u88.inv == inv]
            o_cn = uo[uo.region == 'China (Chengdu)'].h.mean()
            o_der = uo[uo.call.isin(['der', 'hap-der']) & uo.region.isin(['South Korea', 'Japan (Ehime lab strain)',
                                                                             'Japan assembly'])].h.mean()
            for j, (lab_, ob) in enumerate((('Chinese ancestral (calibration target)', o_cn), ('Japanese ancestral', np.nan),
                                            ('native derived (check)', o_der))):
                if np.isnan(ha[:, j]).all():
                    continue
                say(f'   validation: mean h of simulated {lab_} chromosomes {np.nanmedian(ha[:, j]):+.3f} '
                    f'(2.5-97.5% {np.nanpercentile(ha[:, j], 2.5):+.3f} to {np.nanpercentile(ha[:, j], 97.5):+.3f}); observed {ob:+.3f}')
                rows.append(dict(inv=inv, mode=mode, test=f'validation h {lab_}', version='a', observed=ob,
                                 sim_mean=np.nanmedian(ha[:, j]), sim_q95=np.nanpercentile(ha[:, j], 97.5), p=np.nan))
            rb = np.array(res_both)
            say(f'   test 2: windows with z >= 3 in both Japanese sets: simulated mean {rb.mean():.2f} (95th {np.percentile(rb, 95):.0f}), '
                f'observed {obs_both}, P {(1 + (rb >= obs_both).sum()) / (1 + N_T2):.3g}')
            rows.append(dict(inv=inv, mode=mode, test='test2 windows both sets', version='a', observed=obs_both, sim_mean=rb.mean(),
                             sim_q95=np.percentile(rb, 95), p=(1 + (rb >= obs_both).sum()) / (1 + N_T2)))
            rr = np.array(res_rho)
            say(f'   test 2: Spearman(test-1 z, aligned-residual z, Japan A): simulated median {np.median(rr):+.3f} '
                f'(2.5-97.5% {np.percentile(rr, 2.5):+.3f} to {np.percentile(rr, 97.5):+.3f}); observed {obs_rho:+.3f}, '
                f'P upper {(1 + (rr >= obs_rho).sum()) / (1 + N_T2):.3g}')
            rows.append(dict(inv=inv, mode=mode, test='test2 rho(t1 z, aligned z A)', version='a', observed=obs_rho,
                             sim_mean=np.median(rr), sim_q95=np.percentile(rr, 97.5), p=(1 + (rr >= obs_rho).sum()) / (1 + N_T2)))
            bb = np.array(res_beta)
            for j, jp in enumerate(('A', 'B')):
                ob = obs_beta.get(jp, np.nan)
                say(f'   test 2: beta/dF interior (SNP-weighted) Japan {jp}: simulated median {np.median(bb[:, j]):.3f} '
                    f'(2.5-97.5% {np.percentile(bb[:, j], 2.5):.3f}-{np.percentile(bb[:, j], 97.5):.3f}); observed {ob:.3f}, '
                    f'P lower {(1 + (bb[:, j] <= ob).sum()) / (1 + N_T2):.3g}')
                rows.append(dict(inv=inv, mode=mode, test=f'test2 beta/dF {jp}', version='a', observed=ob, sim_mean=np.median(bb[:, j]),
                                 sim_q95=np.percentile(bb[:, j], 2.5), p=(1 + (bb[:, j] <= ob).sum()) / (1 + N_T2)))
            for rg, v in res_dh.items():
                if not v:
                    continue
                v = np.array(v)
                ob = nu.loc[rg, 'delta']
                say(f'   native Delta h {rg} ({int(nu.loc[rg, "n_units"])} units vs 10): simulated mean {v.mean():+.3f} '
                    f'(2.5-97.5% {np.percentile(v, 2.5):+.3f} to {np.percentile(v, 97.5):+.3f}); observed {ob:+.3f}, '
                    f'P upper {(1 + (v >= ob).sum()) / (1 + N_T2):.3g}')
                rows.append(dict(inv=inv, mode=mode, test=f'Delta h {rg}', version='a', observed=ob, sim_mean=v.mean(),
                                 sim_q95=np.percentile(v, 97.5), p=(1 + (v >= ob).sum()) / (1 + N_T2)))
    pd.DataFrame(rows).to_csv(OUT + '.tsv', sep='\t', index=False, float_format='%.5g')
    pd.DataFrame(cal).to_csv(OUT + '_calibration.tsv', sep='\t', index=False, float_format='%.5g')
    open(OUT + '.log', 'w').write('\n'.join(LOG) + '\n')


def merge():
    """Join the per-part outputs of the Slurm campaign (results/geneflux_null_parts/{tag}_{mode}*)."""
    pd_ = os.path.join(RES, 'geneflux_null_parts')
    parts = [f'{t}_{m}' for t in TAG.values() for m in ('W', 'L')]
    miss = [x for x in parts if not os.path.exists(os.path.join(pd_, x + '.tsv'))]
    assert not miss, f'missing parts: {miss}'
    log = []
    for x in parts:
        log += open(os.path.join(pd_, x + '.log')).read().splitlines() + ['']
    pd.concat([pd.read_csv(os.path.join(pd_, x + '.tsv'), sep='\t') for x in parts]).to_csv(
        OUT + '.tsv', sep='\t', index=False, float_format='%.5g')
    pd.concat([pd.read_csv(os.path.join(pd_, x + '_calibration.tsv'), sep='\t') for x in parts]).to_csv(
        OUT + '_calibration.tsv', sep='\t', index=False, float_format='%.5g')
    open(OUT + '.log', 'w').write('\n'.join(log) + '\n')
    print('merged', len(parts), 'parts into', OUT)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'merge':
        merge()
    else:
        main()
