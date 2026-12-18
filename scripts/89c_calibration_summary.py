#!/usr/bin/env python3
# DsuzINV script 89c: summary of the N_U calibration runs of script 89 (usage: python 89c_calibration_summary.py DIR, where DIR holds nu*/ folders of npz files).
"""Summary of the N_U calibration runs: US FST, h of extra chromosomes (CA, JA, JD), slope/dF (Japan A)."""
import glob, os, sys
import numpy as np
from scipy import stats
D = sys.argv[1]
H = np.round(np.arange(-0.5, 1.5001, 0.01), 2)
NUS = 40
def hcurve(alle, a, d):
    q = np.clip(a[:, None] + H[None, :] * (d - a)[:, None], 0.005, 0.995)
    return alle.T @ np.log(q) + (1 - alle).T @ np.log(1 - q)
print('tag NU k phi windows FST_mean | h CA (mean) h JA h JD | slope/dF A B')
for f in sorted(glob.glob(os.path.join(D, 'nu*', '*.npz'))):
    z = np.load(f)
    xd, xa = z['xd'].astype(float), z['xa'].astype(float)
    mac = np.minimum((xd + xa) * NUS, 2 * NUS - (xd + xa) * NUS)
    keep = mac >= 1.5
    win = z['win'][keep]; xd, xa = xd[keep], xa[keep]
    num = (xd - xa) ** 2 - xd * (1 - xd) / (NUS - 1) - xa * (1 - xa) / (NUS - 1)
    den = xd * (1 - xa) + xa * (1 - xd)
    fst = [num[win == w].sum() / den[win == w].sum() for w in np.unique(win)]
    delta = xd - xa
    Dm = delta > 0
    d = np.where(Dm, xd, 1 - xd).clip(0.01, 0.99); a = np.where(Dm, xa, 1 - xa).clip(0.01, 0.99)
    inf = np.abs(delta) >= 0.5
    hs = {}
    for key, nk in (('cx', 'n_ca_x'), ('jx', 'n_ja_x'), ('dx', 'n_jd_x')):
        x = np.unpackbits(z[key][keep], axis=1)[:, :int(z[nk])].astype(float)
        x = np.where(Dm[:, None], x, 1 - x)[inf]
        c = hcurve(x, a[inf], d[inf])
        hs[key] = H[np.argmax(c, axis=1)]
    dF = float(z['pj'] - z['pc'])
    sl = [stats.linregress(delta, z[p][keep].astype(float) - z['pC'][keep].astype(float)).slope / dF for p in ('pA', 'pB')]
    print(f"{str(z['tag'])} {float(z['NU']):6.0f} {f.rsplit('_',1)[1][:-4]} {float(z['phi']):.1e} {len(fst)} {np.mean(fst):.3f} | "
          f"{hs['cx'].mean():+.3f} ({hs['cx'].min():+.2f}..{hs['cx'].max():+.2f}) {hs['jx'].mean():+.3f} {hs['dx'].mean():+.3f} | "
          f"{sl[0]:.3f} {sl[1]:.3f}  SNPs {keep.sum()} inf {inf.sum()}")
