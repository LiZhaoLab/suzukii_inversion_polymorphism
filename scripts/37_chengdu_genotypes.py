#!/usr/bin/env python3
"""DsuzINV script 37: inversion genotypes of the 9 wild Chengdu flies (Camus et al. 2025, PRJNA1032894,
collected 2014-08-13; 2 x 250 bp; IsoJpt1.0 alignments of campaign dsuzinv_public_native, script 26).

Inversions (IsoJpt1.0 coordinates): In(2R)A 2R 7.41-17.59, In(3R)A 3 70.69-77.06, In(3R)B 3 83.51-87.75, In(X)A X
17.94-21.88 Mb. Genotypes are given as the number of DERIVED copies (anc/anc 0, anc/der 1, der/der 2; males' X 0 or 1).
IsoJpt1.0 carries the derived arrangement of In(2R)A, In(3R)A and In(X)A and the ancestral arrangement of In(3R)B.

1. SNP evidence. Diagnostic SNPs already lifted to IsoJpt1.0: script 28 (In(2R)A, In(3R)A, In(X)A; training = unrelated
   wild Lewald flies homozygous by the script-22 calls) and script 36 (In(3R)B). Per fly and SNP: fragments carrying the
   lifted REF or ALT base (pysam pileup; base quality >= 20, MAPQ >= 20; unmapped, secondary, QC-fail, duplicate and
   supplementary reads excluded; overlapping mates counted once: htslib overlap handling plus one base per read name, the
   fragment dropped if its mates disagree). SNPs with depth > 3 x the fly's median depth over all diagnostic SNPs are
   dropped (collapsed repeats).
   Genotype likelihood (per-chromosome model): each chromosome carries the ALT allele with probability p_der or p_anc
   (training frequency on derived / ancestral chromosomes, clipped to [EPS, 1 - EPS]; EPS = 0.02, sensitivity 0.005 and
   0.05); read error 0.01; P(k | n, g) = sum over the ALT allele count c of P(c | g) Binom(k; n, q_c), q = (0.01, 0.5,
   0.99). Males' X: one chromosome. The product over SNPs ignores linkage disequilibrium, so its likelihood ratios are
   too large; support is the fraction of 1,000 bootstrap replicates of 250-kb blocks (seed 20261113) with the same best
   genotype. SNP call if support >= 0.95, otherwise unclear. Also reported: best genotype in the 0.5 Mb next to each
   breakpoint (edge windows, as script 22 step 4c); pseudo-pool fraction of ancestral chromosomes f_anc (maximum
   likelihood of k ~ Binom(n, (1 - f) p_der + f p_anc); comparable with the script-22 scores); fraction of SNPs with
   depth >= 8 at which both alleles have >= 2 fragments.
2. Junction read pairs (In(2R)A, In(3R)A, In(X)A; independent of the SNPs). Counts with the geometry and filters of
   script 15 at its six junctions: v = same-strand pairs joining the two breakpoints (ancestral arrangement), s1, s2 =
   reference-spanning pairs at bp1 and bp2 (derived arrangement). In(3R)B: no junction test (its derived junctions contain
   3.1-11.9 kb of multi-copy sequence, script 35); SNPs only.
   Calibration: script-15 counts of the 216 Lewald flies (results/DsuzINV_junction_pairs.tsv) against the
   script-22 final calls, flies with insert median >= 200 bp: per junction, P(variant pair) = v / (v + s1 + s2) in
   derived homozygotes (e_d), heterozygotes (h) and ancestral homozygotes (1 - e_a); (x + 0.5) / (n + 1), floor 0.005;
   males' X included as homozygotes. Junction likelihood = product of binomials over the two junctions; call if best /
   second >= 10 (as script 22). The Chengdu inserts (median 360-385 bp) and reads (250 bp) are longer than those of the
   calibration flies, so h is approximate for these flies.
3. Final rule (as script 22 step 4): junction confident and SNP call agrees or is unclear -> junction call; junction
   uncertain and SNP call definite -> SNP call; both definite and different -> SNP call if both edge windows give the
   same genotype as the whole inversion, otherwise uncertain. In(3R)B: SNP call.
Control: the same steps on the 43 Lewald flies outside the unrelated wild set (script 24 in_main False; therefore not
training flies of script 28; includes 5 Ehime and 5 Hawaii laboratory flies), compared with their script-22 and
script-35 calls. Script 35 used 11 of these flies as In(3R)B training flies; they are left out of the In(3R)B control. These flies are 2 x 150 bp and some are related to training flies, so the control tests the method,
not the transfer of within-arrangement allele frequencies from mostly US flies to China.
Sex: X / autosome ratio of mapped reads per bp (samtools idxstats; X vs 2L, 2R, 3), thresholds of script 22 (< 0.70
male, >= 0.90 female).
Frequencies: derived-arrangement frequency in Chengdu (counts of called chromosomes, uncertain flies dropped, Wilson 95%
interval), compared with the SNP estimates for the Chinese pools (scripts 33, 36) and with the South Korean flies (scripts
24, 35). Relatedness among the 9 flies is not known (phase-1 NgsRelate), so the intervals assume independent chromosomes.

Run from Dsuz_inversions/: ~/anaconda3/envs/jupyter-ml/bin/python scripts/37_chengdu_genotypes.py
Per-fly SNP counts are cached in results/tmp_37/ (delete to recount).
Outputs: results/DsuzINV_chengdu_genotypes.{tsv,log}, results/DsuzINV_chengdu_snp_counts.tsv.gz
"""
import os
import subprocess
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pysam
from scipy.special import logsumexp
from scipy.stats import binom

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(P, 'results')
TMP = os.path.join(RES, 'tmp_37')
OUT = os.path.join(RES, 'DsuzINV_chengdu_')
SAMTOOLS = '/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin/samtools'
SEED, NBOOT, BLOCK, EDGE = 20261113, 1000, 250_000, 500_000
EPS_MAIN, EPS_SENS = 0.02, (0.005, 0.05)
ERR = 0.01
SUPPORT_MIN, LR_MIN, MINQ = 0.95, 10, 20
LOG = []

CHENGDU = {'SRR26544762': 'CN-Che01', 'SRR26544761': 'CN-Che02', 'SRR26544760': 'CN-Che03',
           'SRR26544759': 'CN-Che04', 'SRR26544758': 'CN-Che05', 'SRR26544757': 'CN-Che06',
           'SRR26544756': 'CN-Che07', 'SRR26544755': 'CN-Che08', 'SRR26544763': 'CN-Che10'}
# name: (chrom, IsoJpt1.0 start, end, IsoJpt1.0 arrangement, script-22 label or None)
INV = {
    'In(2R)A': ('NC_092081.1', 7_409_839, 17_592_005, 'derived', '2R 7.41-17.59'),
    'In(3R)A': ('NC_092082.1', 70_692_434, 77_059_511, 'derived', '3 70.69-77.06'),
    'In(3R)B': ('NC_092082.1', 83_509_369, 87_745_869, 'ancestral', None),
    'In(X)A': ('NC_092084.1', 17_940_962, 21_881_681, 'derived', 'X 17.94-21.88'),
}
# script 15 junctions: (chrom, ct, bp1, bp2, W, S)
JUNCTIONS = {
    'In(2R)A': {'3to3': ('NC_092081.1', 7407027, 17589103, 1000, 300), '5to5': ('NC_092081.1', 7412630, 17594900, 1000, 300)},
    'In(3R)A': {'3to3': ('NC_092082.1', 70692434, 77056632, 1000, 300), '5to5': ('NC_092082.1', 70695775, 77059511, 1000, 300)},
    'In(X)A': {'3to3': ('NC_092084.1', 17939532, 21880435, 1000, 300), '5to5': ('NC_092084.1', 17942409, 21883065, 1000, 300)},
}
AUTO = ['NC_092080.1', 'NC_092081.1', 'NC_092082.1']
XCHR = 'NC_092084.1'


def log(s=''):
    print(s, flush=True)
    LOG.append(s)


def bam_path(run):
    if run in CHENGDU:
        return os.path.join(P, 'realigned_public', 'IsoJpt1.0', f'{run}.bam')
    return os.path.join(P, 'realigned', 'IsoJpt1.0', f'{run}.bam')


# ---------------- diagnostic SNPs (oriented: p_der / p_anc = frequency of the lifted ALT base) ----------------
def load_snps():
    a = pd.read_csv(os.path.join(RES, 'DsuzINV_diagnostic_snps.tsv.gz'), sep='\t')
    lab = {v[4]: k for k, v in INV.items() if v[4]}
    a['inv'] = a.inversion.map(lab)
    # script 28: ref arrangement = IsoJpt1.0 = derived; alt arrangement = ancestral
    a = a.rename(columns={'p_ref_arr': 'p_der', 'p_alt_arr': 'p_anc'})
    b = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_pool_diagnostic_snps.tsv.gz'), sep='\t')
    b['inv'] = 'In(3R)B'
    cols = ['inv', 'iso_pos', 'ref_base', 'alt_base', 'p_der', 'p_anc']
    S = pd.concat([a[cols], b[cols]], ignore_index=True)
    S['chrom'] = S.inv.map(lambda k: INV[k][0])
    assert S.ref_base.isin(list('ACGT')).all() and S.alt_base.isin(list('ACGT')).all()
    assert (S.ref_base != S.alt_base).all()
    assert S.p_der.between(0, 1).all() and S.p_anc.between(0, 1).all()
    assert ((S.p_der - S.p_anc).abs() >= 0.79).all(), 'diagnostic SNPs should differ by >= 0.8'
    for k, (c, s, e, _, _) in INV.items():
        x = S[S.inv == k]
        assert x.iso_pos.between(s, e).all(), k
    return S.sort_values(['inv', 'iso_pos']).reset_index(drop=True)


def count_fly(args):
    run, snp_file = args
    out = os.path.join(TMP, f'{run}.counts.tsv.gz')
    if os.path.exists(out):
        return out
    S = pd.read_csv(snp_file, sep='\t')
    bam = pysam.AlignmentFile(bam_path(run))
    ks, ns, disagree = [], [], 0
    for r in S.itertuples():
        k = n = 0
        for col in bam.pileup(r.chrom, r.iso_pos - 1, r.iso_pos, truncate=True, min_base_quality=20,
                              min_mapping_quality=MINQ, ignore_overlaps=True, ignore_orphans=False,
                              flag_filter=0xF04, stepper='samtools'):
            frag = {}
            for name, base in zip(col.get_query_names(), col.get_query_sequences(add_indels=False)):
                base = base.upper()
                if base not in (r.ref_base, r.alt_base):
                    continue
                if name in frag and frag[name] != base:
                    frag[name] = None
                    disagree += 1
                elif name not in frag:
                    frag[name] = base
            vals = [b for b in frag.values() if b is not None]
            k, n = sum(b == r.alt_base for b in vals), len(vals)
        ks.append(k); ns.append(n)
    bam.close()
    pd.DataFrame({'k': ks, 'n': ns}).to_csv(out + '.tmp', sep='\t', index=False, compression='gzip')
    os.replace(out + '.tmp', out)
    print(f'  counted {run}; mates disagreeing at {disagree} SNP-fragment pairs', flush=True)
    return out


# ---------------- SNP genotype likelihoods ----------------
def snp_loglik(k, n, pd_, pa_, haploid, eps):
    """Per-SNP log-likelihood for derived-copy number g; columns g = 0..2 (diploid) or 0..1 (haploid)."""
    pd_ = np.clip(pd_, eps, 1 - eps)
    pa_ = np.clip(pa_, eps, 1 - eps)
    if haploid:
        q = np.array([ERR, 1 - ERR])
        lb = binom.logpmf(k[:, None], n[:, None], q[None, :])  # c = 0, 1
        out = []
        for p in (pa_, pd_):  # g = 0 (ancestral), 1 (derived)
            pc = np.stack([1 - p, p], 1)
            out.append(logsumexp(np.log(pc) + lb, axis=1))
        return np.stack(out, 1)
    q = np.array([ERR, 0.5, 1 - ERR])
    lb = binom.logpmf(k[:, None], n[:, None], q[None, :])
    out = []
    for p1, p2 in ((pa_, pa_), (pa_, pd_), (pd_, pd_)):  # g = number of derived copies
        pc = np.stack([(1 - p1) * (1 - p2), p1 * (1 - p2) + (1 - p1) * p2, p1 * p2], 1)
        out.append(logsumexp(np.log(np.maximum(pc, 1e-300)) + lb, axis=1))
    return np.stack(out, 1)


def block_support(L, pos, rng):
    blocks = pos // BLOCK
    ub, inv_idx = np.unique(blocks, return_inverse=True)
    B = np.zeros((len(ub), L.shape[1]))
    np.add.at(B, inv_idx, L)
    best = int(np.argmax(B.sum(0)))
    idx = rng.integers(0, len(ub), size=(NBOOT, len(ub)))
    reps = B[idx].sum(1)
    return best, float((reps.argmax(1) == best).mean()), len(ub)


def f_anc_ml(k, n, pd_, pa_):
    grid = np.linspace(-0.25, 1.25, 1501)
    m = np.clip((1 - grid[:, None]) * pd_[None, :] + grid[:, None] * pa_[None, :], 1e-4, 1 - 1e-4)
    ll = (k[None, :] * np.log(m) + (n - k)[None, :] * np.log(1 - m)).sum(1)
    return float(grid[np.argmax(ll)])


# ---------------- junction pairs (script 15 geometry) ----------------
def good(r):
    return not (r.is_secondary or r.is_supplementary or r.is_duplicate or r.is_qcfail or r.is_unmapped
                or r.mate_is_unmapped) and r.mapping_quality >= MINQ and r.has_tag('MQ') and r.get_tag('MQ') >= MINQ


def jcount(bam, chrom, ct, b1, b2, W, S):
    var = 0
    if ct == '3to3':
        lo, hi, mlo, mhi, rev = b1 - W, b1 + S, b2 - W, b2 + S, False
    else:
        lo, hi, mlo, mhi, rev = b1 - S, b1 + W, b2 - S, b2 + W, True
    for r in bam.fetch(chrom, max(0, lo - 200), hi + 200):
        if not good(r) or r.next_reference_name != chrom:
            continue
        if r.is_reverse != rev or r.mate_is_reverse != rev:
            continue
        if lo <= r.reference_start <= hi and mlo <= r.next_reference_start <= mhi:
            var += 1
    spans = []
    for x in (b1, b2):
        n = 0
        for r in bam.fetch(chrom, max(0, x - W), x):
            if not good(r) or r.next_reference_name != chrom or r.is_reverse or not r.mate_is_reverse:
                continue
            tl = r.template_length
            if 0 < tl <= W and x - W <= r.reference_start <= x - 20 and r.reference_start + tl > x + 20:
                n += 1
        spans.append(n)
    return var, spans[0], spans[1]


def junction_counts(run):
    bam = pysam.AlignmentFile(bam_path(run))
    rows = []
    for inv, jj in JUNCTIONS.items():
        for ct, (chrom, b1, b2, W, S) in jj.items():
            v, s1, s2 = jcount(bam, chrom, ct, b1, b2, W, S)
            rows.append(dict(run=run, inv=inv, ct=ct, v=v, s1=s1, s2=s2))
    bam.close()
    return rows


def sex_and_insert(run):
    st = subprocess.run([SAMTOOLS, 'idxstats', bam_path(run)], capture_output=True, text=True, check=True).stdout
    d = {l.split('\t')[0]: (int(l.split('\t')[1]), int(l.split('\t')[2])) for l in st.strip().split('\n')}
    a = sum(d[c][1] for c in AUTO) / sum(d[c][0] for c in AUTO)
    xa = (d[XCHR][1] / d[XCHR][0]) / a
    bam = pysam.AlignmentFile(bam_path(run))
    tl = []
    for r in bam.fetch('NC_092080.1', 5_000_000, 7_000_000):
        if (r.is_proper_pair and not r.is_reverse and r.template_length > 0 and r.mapping_quality >= MINQ
                and not (r.is_secondary or r.is_supplementary or r.is_duplicate)):
            tl.append(r.template_length)
            if len(tl) >= 20000:
                break
    bam.close()
    sex = 'male' if xa < 0.70 else ('female' if xa >= 0.90 else 'unclear')
    return xa, sex, float(np.median(tl))


def gname(g, hap):
    if hap:
        return ['anc', 'der'][g]
    return ['anc/anc', 'anc/der', 'der/der'][g]


def wilson(x, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    os.makedirs(TMP, exist_ok=True)
    S = load_snps()
    snp_file = os.path.join(TMP, 'snps.tsv')
    S.to_csv(snp_file, sep='\t', index=False)
    log(f'DsuzINV script 37, {pd.Timestamp.now():%Y-%m-%d %H:%M}; pysam {pysam.__version__}, numpy {np.__version__}, '
        f'pandas {pd.__version__}; reference IsoJpt1.0 (GCF_043229965.1); seed {SEED}.')
    log('Diagnostic SNPs (lifted to IsoJpt1.0): ' + ', '.join(f'{k} {v:,}' for k, v in S.inv.value_counts().sort_index().items()))

    # ---- flies ----
    F22 = pd.read_csv(os.path.join(RES, 'DsuzINV_final_genotypes.tsv'), sep='\t')
    B35 = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_genotypes.tsv'), sep='\t')
    ctrl = B35.loc[~B35.in_main, ['run', 'population', 'lab', 'training']].copy()
    assert len(ctrl) == 43, len(ctrl)
    # script 28 trained on in_main flies only; script 35 (In(3R)B) also trained on some non-main flies: excluded below
    train3RB = set(ctrl.run[ctrl.training.notna()])
    log(f'Control flies: {len(ctrl)} (in_main False); {len(train3RB)} of them were In(3R)B training flies of script 35 '
        'and are left out of the In(3R)B control comparison.')
    flies = list(CHENGDU) + list(ctrl.run)
    for f in flies:
        assert os.path.exists(bam_path(f)), bam_path(f)

    # ---- SNP counts (cached; two worker processes) ----
    with Pool(2) as pool:
        files = pool.map(count_fly, [(f, snp_file) for f in flies])
    C = {f: pd.read_csv(p, sep='\t') for f, p in zip(flies, files)}
    for f in flies:
        assert len(C[f]) == len(S), f

    # ---- sex, insert size, junction pairs ----
    meta = {}
    for f in flies:
        meta[f] = sex_and_insert(f)
    sex22 = F22.drop_duplicates('run').set_index('run').sex
    log('\nSex check on control flies (this script idxstats ratio vs script 22): agree '
        f'{sum(meta[f][1] == sex22[f] for f in ctrl.run)} of {len(ctrl)}')
    J = pd.DataFrame([row for f in flies for row in junction_counts(f)])

    # ---- junction calibration from the 216 Lewald flies (script 15 counts x script 22 final calls) ----
    J15 = pd.read_csv(os.path.join(RES, 'DsuzINV_junction_pairs.tsv'), sep='\t')
    lab22 = {v[4]: k for k, v in INV.items() if v[4]}
    J15 = J15[J15.junction.str.rsplit(' ', n=1).str[0].isin(lab22)].copy()
    J15['inv'] = J15.junction.str.rsplit(' ', n=1).str[0].map(lab22)
    fc = F22[['run', 'inversion', 'final_call']].copy()
    fc['inv'] = fc.inversion.map(lab22)
    J15 = J15.merge(fc[['run', 'inv', 'final_call']], on=['run', 'inv'])
    J15 = J15[J15.insert_median >= 200]
    # final_call in script-22 labels: ref = IsoJpt1.0 = derived
    der_copies = {'ref/ref': 'dd', 'ref': 'dd', 'ref/alt': 'het', 'alt/alt': 'aa', 'alt': 'aa'}
    J15['cls'] = J15.final_call.map(der_copies)
    cal = {}
    log('\n== Junction calibration (script-15 counts of Lewald flies with insert median >= 200 bp vs script-22 final '
        'calls); P(variant pair) = v / (v + s1 + s2)')
    for (inv, ct), g in J15.groupby(['inv', 'ct']):
        d = {}
        for cls in ('dd', 'het', 'aa'):
            x = g[g.cls == cls]
            v, n = x.variant_pairs.sum(), (x.variant_pairs + x.span_bp1 + x.span_bp2).sum()
            d[cls] = max((v + 0.5) / (n + 1), 0.005)
            d[cls + '_n'] = (int(v), int(n), len(x))
        d['dd'] = min(d['dd'], 0.5)
        d['aa'] = min(max(d['aa'], 0.5), 0.995)
        cal[(inv, ct)] = d
        log(f'  {inv} {ct}: der/der {d["dd_n"][0]}/{d["dd_n"][1]} ({d["dd_n"][2]} flies) -> {d["dd"]:.4f}; '
            f'het {d["het_n"][0]}/{d["het_n"][1]} ({d["het_n"][2]}) -> {d["het"]:.3f}; '
            f'anc/anc {d["aa_n"][0]}/{d["aa_n"][1]} ({d["aa_n"][2]}) -> {d["aa"]:.3f}')

    def junction_lik(f, inv, hap):
        x = J[(J.run == f) & (J.inv == inv)]
        L = np.zeros(2 if hap else 3)
        for r in x.itertuples():
            d = cal[(inv, r.ct)]
            n = r.v + r.s1 + r.s2
            ps = [d['aa'], d['dd']] if hap else [d['aa'], d['het'], d['dd']]
            L += binom.logpmf(r.v, n, ps)
        srt = np.sort(L)[::-1]
        lr = float(np.exp(min(srt[0] - srt[1], 700)))
        return int(np.argmax(L)), lr, L

    # ---- per fly x inversion ----
    rng = np.random.default_rng(SEED)
    rows = []
    for f in flies:
        xa, sex, ins = meta[f]
        cnt = C[f]
        med = np.median(cnt.n[cnt.n > 0]) if (cnt.n > 0).any() else 0
        for inv, (chrom, s, e, iso_arr, _) in INV.items():
            hap = inv == 'In(X)A' and sex == 'male'
            m = (S.inv == inv).values & (cnt.n.values > 0) & (cnt.n.values <= 3 * med)
            k, n = cnt.k.values[m], cnt.n.values[m]
            pd_, pa_, pos = S.p_der.values[m], S.p_anc.values[m], S.iso_pos.values[m]
            row = dict(run=f, sample=CHENGDU.get(f, ''), group='Chengdu' if f in CHENGDU else 'control', inv=inv,
                       sex=sex, xa=round(xa, 3), insert_median=ins, haploid=hap, snps_with_data=int(m.sum()),
                       median_depth=float(np.median(n)) if len(n) else 0)
            L = snp_loglik(k, n, pd_, pa_, hap, EPS_MAIN)
            best, sup, nb = block_support(L, pos, rng)
            row.update(snp_best=gname(best, hap), snp_support=sup, snp_blocks=nb,
                       snp_call=gname(best, hap) if sup >= SUPPORT_MIN else 'unclear',
                       snp_ll_per_snp=float((np.sort(L.sum(0))[::-1][0] - np.sort(L.sum(0))[::-1][1]) / max(len(k), 1)))
            for eps in EPS_SENS:
                Le = snp_loglik(k, n, pd_, pa_, hap, eps)
                row[f'snp_best_eps{eps}'] = gname(int(np.argmax(Le.sum(0))), hap)
            for side, sel in (('left', pos < s + EDGE), ('right', pos > e - EDGE)):
                row[f'edge_{side}_n'] = int(sel.sum())
                row[f'edge_{side}'] = gname(int(np.argmax(L[sel].sum(0))), hap) if sel.sum() >= 20 else 'NA'
            row['f_anc_pseudopool'] = f_anc_ml(k, n, pd_, pa_)
            dd = n >= 8
            row['het_site_frac'] = float(((k[dd] >= 2) & (n[dd] - k[dd] >= 2)).mean()) if dd.any() else np.nan
            if inv in JUNCTIONS:
                jb, lr, JL = junction_lik(f, inv, hap)
                x = J[(J.run == f) & (J.inv == inv)].set_index('ct')
                row.update(v_3to3=int(x.loc['3to3', 'v']), s_3to3=int(x.loc['3to3', 's1'] + x.loc['3to3', 's2']),
                           v_5to5=int(x.loc['5to5', 'v']), s_5to5=int(x.loc['5to5', 's1'] + x.loc['5to5', 's2']),
                           junction_lr=lr, junction_call=gname(jb, hap) if lr >= LR_MIN else 'uncertain')
                jc, sc = row['junction_call'], row['snp_call']
                if jc != 'uncertain' and (sc == 'unclear' or sc == jc):
                    fin, src = jc, 'junction' + ('+snp' if sc == jc else '')
                elif jc == 'uncertain' and sc != 'unclear':
                    fin, src = sc, 'snp'
                elif jc != 'uncertain' and sc != 'unclear':
                    if row['edge_left'] == sc and row['edge_right'] == sc:
                        fin, src = sc, 'snp (edges agree; junction conflict)'
                    else:
                        fin, src = 'uncertain', 'conflict'
                else:
                    fin, src = 'uncertain', 'none'
            else:
                fin, src = row['snp_call'], 'snp'
            row.update(final_call=fin, final_source=src)
            rows.append(row)
    R = pd.DataFrame(rows)

    # ---- control comparison ----
    to_d = {'ref/ref': 'der/der', 'ref/alt': 'anc/der', 'alt/alt': 'anc/anc', 'ref': 'der', 'alt': 'anc'}
    to_d_3RB = {'ref/ref': 'anc/anc', 'ref/alt': 'anc/der', 'alt/alt': 'der/der'}
    known = {}
    for r in F22.itertuples():
        inv = lab22[r.inversion]
        known[(r.run, inv)] = to_d.get(r.final_call, 'uncertain')
    for r in B35.itertuples():
        known[(r.run, 'In(3R)B')] = to_d_3RB.get(r.inv3RB_call, 'unclear')
    R['known_call'] = [known.get((a, b), '') if g == 'control' else '' for a, b, g in zip(R.run, R.inv, R.group)]
    log('\n== Control: 43 Lewald flies outside the training set (script 24 in_main False), this script vs script 22/35 '
        'calls')
    for inv in INV:
        x = R[(R.group == 'control') & (R.inv == inv)]
        if inv == 'In(3R)B':
            x = x[~x.run.isin(train3RB)]
        kn = x[~x.known_call.isin(['uncertain', 'unclear'])]
        for col in (['snp_call', 'junction_call', 'final_call'] if inv in JUNCTIONS else ['snp_call']):
            called = kn[~kn[col].isin(['unclear', 'uncertain'])]
            agree = (called[col] == called.known_call).sum()
            log(f'  {inv} {col:<13}: {agree} of {len(called)} called flies agree with the known call '
                f'({len(kn) - len(called)} not called; {len(x) - len(kn)} flies with unknown earlier call)')
            bad = called[called[col] != called.known_call]
            for b in bad.itertuples():
                log(f'      disagree {b.run} ({ctrl.set_index("run").population[b.run]}): known {b.known_call}, '
                    f'this {getattr(b, col)}; SNP support {b.snp_support:.2f}, f_anc {b.f_anc_pseudopool:.2f}')
        lab_ = x[x.run.isin(ctrl.run[ctrl.lab])]
        log(f'    laboratory flies (Ehime, Hawaii): SNP call = known {(lab_.snp_call == lab_.known_call).sum()} of {len(lab_)}')
        for g, y in kn.groupby('known_call'):
            log(f'    known {g:<8}: f_anc pseudo-pool median {y.f_anc_pseudopool.median():.3f} '
                f'(range {y.f_anc_pseudopool.min():.3f}-{y.f_anc_pseudopool.max():.3f}); het-site fraction median '
                f'{y.het_site_frac.median():.3f}; {len(y)} flies')

    # ---- Chengdu ----
    Ch = R[R.group == 'Chengdu']
    log('\n== Chengdu flies: sex, insert size, SNPs with data')
    for f in CHENGDU:
        x = Ch[Ch.run == f].iloc[0]
        log(f'  {CHENGDU[f]} {f}: X/A {x.xa:.3f} -> {x.sex}; insert median {x.insert_median:.0f} bp; median depth at '
            'diagnostic SNPs ' + ', '.join(f'{r.inv} {r.median_depth:.0f}' for r in Ch[Ch.run == f].itertuples()))
    log('\n== Chengdu genotypes (der = derived copies; v/s = variant/spanning pairs; support = block bootstrap)')
    for inv in INV:
        log(f'  {inv}:')
        for r in Ch[Ch.inv == inv].itertuples():
            j = (f'junction 3to3 v{r.v_3to3}/s{r.s_3to3}, 5to5 v{r.v_5to5}/s{r.s_5to5} -> {r.junction_call} '
                 f'(LR {r.junction_lr:.3g}); ' if inv in JUNCTIONS else '')
            log(f'    {r.sample}: {j}SNP {r.snp_best} (support {r.snp_support:.3f}, {r.snps_with_data} SNPs, '
                f'{r.snp_blocks} blocks; edges {r.edge_left}/{r.edge_right}); f_anc {r.f_anc_pseudopool:.3f}; '
                f'het sites {r.het_site_frac:.3f} -> FINAL {r.final_call} [{r.final_source}]')
        sens = Ch[Ch.inv == inv]
        ch = sum((sens[f'snp_best_eps{e}'] != sens.snp_best).sum() for e in EPS_SENS)
        log(f'    sensitivity: SNP best genotype changes with EPS 0.005 or 0.05 in {ch} fly-settings')

    log('\n== Derived-arrangement frequency (counts of called chromosomes, Wilson 95%)')
    pools = pd.read_csv(os.path.join(RES, 'DsuzINV_snp_freq_by_distance.tsv'), sep='\t')
    pools = pools[(pools.kind == 'pool') & (pools.distance == 'all') & pools['sample'].str.startswith('CN-')]
    p3b = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_pool_freq.tsv'), sep='\t')
    p3b = p3b[p3b['sample'].str.startswith('CN-')]
    fu = pd.read_csv(os.path.join(RES, 'DsuzINV_frequencies_unrelated.tsv'), sep='\t')
    fu = fu[(fu['set'] == 'main') & (fu['group'] == 'South Korea')]
    f3b = pd.read_csv(os.path.join(RES, 'DsuzINV_inv3RB_frequencies.tsv'), sep='\t')
    for inv in INV:
        x = Ch[(Ch.inv == inv) & ~Ch.final_call.isin(['uncertain', 'unclear'])]
        der = sum(c.count('der') for c in x.final_call)
        chrom_n = sum(1 if h else 2 for h in x.haploid)
        lo, hi = wilson(der, chrom_n)
        if inv == 'In(3R)B':
            cp = p3b.f_derived.values
            sk = f3b[f3b.group == 'South Korea']
            skt = f'{sk.f_derived.iloc[0]:.3f} [{sk.lo.iloc[0]:.3f}-{sk.hi.iloc[0]:.3f}]'
        else:
            lab = INV[inv][4]
            cp = 1 - pools[pools.inversion == lab].f_snp.values  # script 33 gives the ancestral (alt) frequency
            sk = fu[fu.inversion == lab].iloc[0]
            skt = f'{1 - sk.f_alt_counts:.3f} [{1 - sk.wilson_hi:.3f}-{1 - sk.wilson_lo:.3f}]'
        assert len(cp) == 4, (inv, len(cp))
        log(f'  {inv}: Chengdu derived {der} of {chrom_n} chromosomes = {der / max(chrom_n, 1):.3f} [{lo:.3f}-{hi:.3f}] '
            f'({len(x)} flies called, {9 - len(x)} uncertain); 4 Chinese pools (SNP estimate) {cp.min():.3f}-'
            f'{cp.max():.3f}; South Korean flies {skt}')

    R.to_csv(OUT + 'genotypes.tsv', sep='\t', index=False, float_format='%.4g')
    cc = pd.concat([pd.concat([S[['inv', 'chrom', 'iso_pos', 'ref_base', 'alt_base']], C[f]], axis=1).assign(run=f)
                    for f in CHENGDU])
    cc.to_csv(OUT + 'snp_counts.tsv.gz', sep='\t', index=False, compression='gzip')
    with open(OUT + 'genotypes.log', 'w') as fh:
        fh.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
