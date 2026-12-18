#!/usr/bin/env python3
"""DsuzINV script 10: per-fly QC of the Lewald et al. 2021 alignments to the two D. suzukii assemblies.

RU_1.0 (GCF_037355615.1): the original 2024 LabRefGenomeFiles BAMs, contigs renamed to NCBI accessions by script 09
    (labref_renamed/). Read statistics come from the 2024 Picard metrics of the same BAMs (CollectAlignmentSummary-
    Metrics, CollectInsertSizeMetrics, MarkDuplicates), contig counts from samtools idxstats of the renamed BAMs.
IsoJpt1.0 (GCF_043229965.1): realigned by script 07 (bwa-mem2 2.2.1)
    from the reads of the LabRef BAMs. Statistics from samtools flagstat and idxstats.

Per fly:
  reads            primary records (= trimmed reads; must be equal in both sets)
  map_*            fraction of primary reads that are mapped
  improper_*       fraction of primary aligned reads without the proper-pair flag 0x2 (Picard PCT_PF_READS_IMPROPER_-
                   PAIRS; for IsoJpt1.0 from flagstat: (primary mapped - properly paired) / primary mapped). Same
                   definition on both sides. [first run used reads with mate mapped as denominator]
  dup_*            duplicate fraction (Picard PERCENT_DUPLICATION; samtools: primary duplicates / primary mapped)
  xa_*             X/autosome ratio of mapped records per bp (idxstats; all records, no MAPQ filter;
                   autosomes = 2L, 2R, 3 or 3L+3R; chromosome 4 excluded). Expected ~1 in females, ~0.5 in males.
  y_frac_iso       records on IsoJpt1.0 Y (NC_092085.1) / all mapped records
  mt_frac_*        records on the mitochondrion / all mapped records (RU_1.0 set: lab contig ptg000138l_path_1)
  bact_frac_ru     records on lab contig ptg000044l_path_1 (3.78 Mb, GC 0.575, not in NCBI RU_1.0) / mapped
  insert_median    median insert size of FR pairs, Picard (RU_1.0 set only)
Outliers: values more than 4 scaled MADs (MAD x 1.4826) from the median are flagged in the log.

Run from Dsuz_inversions/:  ~/anaconda3/envs/jupyter-ml/bin/python scripts/10_realignment_qc.py
Outputs: results/DsuzINV_realignment_qc.tsv, results/DsuzINV_realignment_qc.log
"""
import os
import re

import numpy as np
import pandas as pd

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_TSV = os.path.join(P, "results", "DsuzINV_realignment_qc.tsv")
OUT_LOG = os.path.join(P, "results", "DsuzINV_realignment_qc.log")
LABREF = os.path.join(P, "WGS_Data_Suzukii", "LabRefGenomeFiles", "ProcessedFiles")

ISO_AUTO = {"NC_092080.1", "NC_092081.1", "NC_092082.1"}          # 2L, 2R, 3
ISO_X, ISO_Y, ISO_MT = "NC_092084.1", "NC_092085.1", "NC_060762.1"
RU_AUTO = {"NC_089019.1", "NC_089020.1", "NC_089021.1", "NC_089022.1"}  # 2L, 2R, 3L, 3R
RU_X, RU_MT, RU_BACT = "NC_089024.1", "ptg000138l_path_1", "ptg000044l_path_1"

log_lines = []


def log(s=""):
    print(s)
    log_lines.append(s)


def picard_table(path, cls):
    """Return the metrics rows of one Picard metrics class as a DataFrame."""
    with open(path) as fh:
        lines = fh.read().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("## METRICS CLASS") and cls in l)
    rows = []
    for l in lines[i + 1:]:
        if not l.strip() or l.startswith("#"):
            break
        rows.append(l.split("\t"))
    return pd.DataFrame(rows[1:], columns=rows[0])


def flagstat(path):
    d = {}
    for l in open(path):
        n = int(l.split(" + ")[0])
        key = re.sub(r"\s*\([0-9.]+%.*$|\s*\(N/A.*$", "", l.split(" + 0 ", 1)[1]).strip()
        assert key not in d, f"duplicate flagstat line {key} in {path}"
        d[key] = n
    return d


def idxstats(path):
    t = pd.read_csv(path, sep="\t", header=None, names=["contig", "length", "mapped", "unmapped"])
    t = t[t.contig != "*"]
    return t.set_index("contig")


def xa_ratio(t, auto, x):
    a = t.loc[sorted(auto)]
    return (t.loc[x, "mapped"] / t.loc[x, "length"]) / (a.mapped.sum() / a.length.sum())


pop = pd.read_csv(os.path.join(P, "data", "lewald_fly_population.tsv"), sep="\t")
assert pop.run.is_unique and len(pop) == 216, "population table must list 216 unique flies"

rows = []
for fly, popname in zip(pop.run, pop.population):
    r = {"run": fly, "population": popname}
    # ---- RU_1.0 (2024 LabRef BAMs; Picard metrics) ----
    d = os.path.join(LABREF, fly)
    asm = picard_table(os.path.join(d, f"{fly}.sorted.CollectAlignmentSummaryMetrics.txt"),
                       "AlignmentSummaryMetrics")
    pair = asm[asm.CATEGORY == "PAIR"].iloc[0]
    md = picard_table(os.path.join(d, f"{fly}.MarkDuplicatesMetrics.txt"), "DuplicationMetrics").iloc[0]
    ins = picard_table(os.path.join(d, f"{fly}.sorted.CollectInsertSizeMetrics.txt"), "InsertSizeMetrics")
    ins = ins[ins.PAIR_ORIENTATION == "FR"].iloc[0]
    r["reads_ru"] = int(pair.TOTAL_READS)
    r["map_ru"] = float(pair.PCT_PF_READS_ALIGNED)
    r["improper_ru"] = float(pair.PCT_PF_READS_IMPROPER_PAIRS)
    r["chimera_ru"] = float(pair.PCT_CHIMERAS)
    r["dup_ru"] = float(md.PERCENT_DUPLICATION)
    r["insert_median"] = float(ins.MEDIAN_INSERT_SIZE)
    r["insert_mad"] = float(ins.MEDIAN_ABSOLUTE_DEVIATION)
    t = idxstats(os.path.join(P, "labref_renamed", f"{fly}.idxstats.txt"))
    assert set(RU_AUTO | {RU_X, RU_MT, RU_BACT}) <= set(t.index), f"{fly}: contigs missing in RU_1.0 idxstats"
    r["xa_ru"] = xa_ratio(t, RU_AUTO, RU_X)
    r["mt_frac_ru"] = t.loc[RU_MT, "mapped"] / t.mapped.sum()
    r["bact_frac_ru"] = t.loc[RU_BACT, "mapped"] / t.mapped.sum()
    # ---- IsoJpt1.0 (realigned) ----
    fs = flagstat(os.path.join(P, "realigned", "IsoJpt1.0", f"{fly}.flagstat.txt"))
    r["reads_iso"] = fs["primary"]
    r["map_iso"] = fs["primary mapped"] / fs["primary"]
    # Picard definition: (primary aligned reads without flag 0x2) / primary aligned reads
    r["improper_iso"] = (fs["primary mapped"] - fs["properly paired"]) / fs["primary mapped"]
    r["dup_iso"] = fs["primary duplicates"] / fs["primary mapped"]
    r["supp_per_read_iso"] = fs["supplementary"] / fs["primary"]
    r["mate_other_chr_q5_iso"] = fs["with mate mapped to a different chr (mapQ>=5)"] / fs["primary"]
    t = idxstats(os.path.join(P, "realigned", "IsoJpt1.0", f"{fly}.idxstats.txt"))
    r["xa_iso"] = xa_ratio(t, ISO_AUTO, ISO_X)
    r["y_frac_iso"] = t.loc[ISO_Y, "mapped"] / t.mapped.sum()
    r["mt_frac_iso"] = t.loc[ISO_MT, "mapped"] / t.mapped.sum()
    s = pd.read_csv(os.path.join(P, "realigned", "summary", f"{fly}.tsv"), sep="\t", header=None)
    s = s[s[1] == "IsoJpt1.0"].iloc[0]
    assert int(s[2]) == fs["primary"], f"{fly}: summary and flagstat disagree"
    r["align_seconds_iso"] = int(s[6])
    rows.append(r)

q = pd.DataFrame(rows)
q["map_diff"] = q.map_iso - q.map_ru

log(f"DsuzINV script 10, {pd.Timestamp.now():%Y-%m-%d %H:%M}. Flies: {len(q)}.")
log("RU_1.0 = LabRef BAMs (renamed); IsoJpt1.0 = realigned from the same reads.")
log("")
# ---- read counts must agree ----
neq = (q.reads_ru != q.reads_iso).sum()
log(f"Primary reads equal in both sets: {len(q) - neq} of {len(q)} flies "
    f"(total {q.reads_iso.sum():,} reads = {q.reads_iso.sum() / 2:,.0f} pairs).")
assert neq == 0, "read counts differ between RU_1.0 and IsoJpt1.0 sets"
log("")


def summ(col, fmt="{:.4f}"):
    v = q[col]
    return (f"median {fmt.format(v.median())}, range {fmt.format(v.min())}-{fmt.format(v.max())}, "
            f"5th-95th percentile {fmt.format(v.quantile(.05))}-{fmt.format(v.quantile(.95))}")


log("Per-fly distributions:")
for col, label in [("map_ru", "mapped fraction, RU_1.0"), ("map_iso", "mapped fraction, IsoJpt1.0"),
                   ("map_diff", "mapped fraction IsoJpt1.0 minus RU_1.0"),
                   ("improper_ru", "improper-pair fraction, RU_1.0"),
                   ("improper_iso", "improper-pair fraction, IsoJpt1.0"),
                   ("dup_ru", "duplicate fraction, RU_1.0 (Picard)"),
                   ("dup_iso", "duplicate fraction, IsoJpt1.0 (samtools markdup)"),
                   ("supp_per_read_iso", "supplementary records per read, IsoJpt1.0"),
                   ("mate_other_chr_q5_iso", "reads with mate on another sequence (MAPQ>=5), IsoJpt1.0"),
                   ("mt_frac_ru", "mitochondrial fraction, RU_1.0 set (lab contig)"),
                   ("mt_frac_iso", "mitochondrial fraction, IsoJpt1.0"),
                   ("bact_frac_ru", "fraction on lab contig ptg000044l_path_1, RU_1.0 set")]:
    log(f"  {label}: {summ(col)}")
log(f"  median insert size (FR pairs): {summ('insert_median', '{:.0f}')}")
log("")
r = np.corrcoef(q.map_ru, q.map_iso)[0, 1]
log(f"Pearson r of mapped fraction between references: {r:.3f}. IsoJpt1.0 higher in "
    f"{(q.map_diff > 0).sum()} of {len(q)} flies.")
log("")

# ---- outliers ----
log("Outliers (> 4 scaled MAD from the median):")
for col in ["map_ru", "map_iso", "map_diff", "improper_ru", "improper_iso", "dup_ru", "dup_iso",
            "mt_frac_iso", "bact_frac_ru", "insert_median"]:
    v = q[col]
    med = v.median()
    mad = 1.4826 * (v - med).abs().median()
    out = q[(v - med).abs() > 4 * mad] if mad > 0 else q.iloc[0:0]
    if len(out):
        txt = ", ".join(f"{a} ({b}) {c:.4g}" for a, b, c in zip(out.run, out.population, out[col]))
        log(f"  {col} (median {med:.4g}, scaled MAD {mad:.3g}): {len(out)} flies: {txt}")
    else:
        log(f"  {col}: none")
log("")

# ---- sex from X/autosome ratio ----
log("X/autosome ratio of mapped records per bp (idxstats, no MAPQ filter):")
r = np.corrcoef(q.xa_ru, q.xa_iso)[0, 1]
log(f"  RU_1.0 {summ('xa_ru', '{:.3f}')}")
log(f"  IsoJpt1.0 {summ('xa_iso', '{:.3f}')}; Pearson r between references {r:.3f}")
hist, edges = np.histogram(q.xa_iso, bins=np.arange(0.30, 1.31, 0.05))
log("  histogram, IsoJpt1.0 (bin start: flies): " +
    ", ".join(f"{e:.2f}:{h}" for e, h in zip(edges[:-1], hist) if h))
log(f"  outside 0.30-1.30: {((q.xa_iso < 0.30) | (q.xa_iso >= 1.30)).sum()}")
log(f"  Y fraction, IsoJpt1.0: {summ('y_frac_iso', '{:.4f}')}")
r = np.corrcoef(q.xa_iso, q.y_frac_iso)[0, 1]
log(f"  Pearson r between X/A ratio and Y fraction (IsoJpt1.0): {r:.3f}")
log("")

q["sex_xa"] = np.where(q.xa_iso < 0.70, "male", np.where(q.xa_iso >= 0.90, "female", "unclear"))
log("Provisional sex from IsoJpt1.0 X/A (< 0.70 male, >= 0.90 female, otherwise unclear):")
for sx, g in q.groupby("sex_xa"):
    log(f"  {sx}: {len(g)} flies; X/A {g.xa_iso.min():.3f}-{g.xa_iso.max():.3f}; "
        f"Y fraction median {g.y_frac_iso.median():.4f} (range {g.y_frac_iso.min():.4f}-{g.y_frac_iso.max():.4f})")
for _, x in q[q.sex_xa == "unclear"].iterrows():
    log(f"  unclear: {x.run} ({x.population}) X/A {x.xa_iso:.3f} (RU_1.0 {x.xa_ru:.3f}), Y fraction {x.y_frac_iso:.4f}")
log("  males per population: " + ", ".join(f"{p} {int((g.sex_xa == 'male').sum())}/{len(g)}"
                                          for p, g in q.groupby("population")))
log("")
log("Median insert size per fly (Picard, FR pairs):")
for lo, hi in [(0, 150), (150, 200), (200, 300), (300, 400), (400, 1000)]:
    log(f"  {lo}-{hi} bp: {((q.insert_median >= lo) & (q.insert_median < hi)).sum()} flies")
log("  by population (median of fly medians): " + ", ".join(
    f"{p} {g.insert_median.median():.0f}" for p, g in q.groupby("population")))
log("")

q.to_csv(OUT_TSV, sep="\t", index=False, float_format="%.6g")
log(f"Wrote {OUT_TSV}")
with open(OUT_LOG, "w") as fh:
    fh.write("\n".join(log_lines) + "\n")
