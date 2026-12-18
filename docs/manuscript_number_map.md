# Main-text numbers: script and output file

Output files are in `results/` unless another folder is given; all names start with `DsuzINV_`, omitted here. The files are
written by the scripts and are not part of this folder.

| Main text | Script | Output |
|---|---|---|
| **Four large inversions** | | |
| Intervals and lengths; HiFi reads that span or join junctions (Table 1) | 01, 02 | `hifi_counts_local.tsv`, `hifi_delly_calls.tsv`, `IsoJpt_vs_RU1_segments.tsv` |
| RU_1.0 interval of In(3R)A | 56, 59 | `pcr_insilico_all.tsv` |
| Arrangement of each assembly | 27, 27a, 32 | `assembly_arrangements.tsv`, `hifiasm_arrangements.tsv` |
| 2,849 protein-coding genes, 19.5% of 14,603 | 55 | log of script 55 |
| Breakpoints within 629 bp of a gene start; P = 0.0017 | 38 | `breakpoint_genes.tsv`, `.log` |
| Repeats at the junctions; 9-bp target-site duplications | 29a, 67, 68, 71, 73 | `junction_repeats.tsv`; logs of 71 and 73 |
| PCR primers and predicted products | 29, 56, 58, 60, 64 | `pcr_*.tsv`, `inv3RA_short_*.tsv`, `inv3RB_short_*.tsv`, `inv3RB_confirm*.tsv` |
| **Genetic variation among flies** | | |
| Junction and SNP calls agree in 477 of 479 cases | 22 | `final_genotypes.tsv`, `.log` (144/145, 163/164 and 170/170) |
| PC3–PC6 and the inversions: 33–41%; 439,983 SNPs | 40, 45 | `phase1_C5.tsv` |
| In(3R)A and In(3R)B: 167 flies, r² = 0.76, 97.8% | 35 | `inv3RB.log` |
| 63% reduction per copy (95% interval 58–72%), P < 10⁻⁴ | 70 | `inv3R_pair_within_site.tsv`; log of script 70 |
| **Frequencies** | | |
| 173 unrelated flies; United States 0.45–0.60; South Korea 0.30–0.69 | 24, 35 | `frequencies_unrelated.tsv`, `inv3RB_frequencies.tsv` |
| Hardy–Weinberg tests, P = 0.15–1.00 | 51 | `hwe.tsv` |
| Chengdu flies: ancestral arrangements only; estimator 0.05–0.13 | 37 | `chengdu_genotypes.tsv`, `.log` |
| Pools: Japan 0.68–0.90 and 0.31–0.42; China 0.01–0.11 and 0–0.02 | 33, 36 | `snp_freq_by_distance.tsv`, `inv3RB_pool_freq.tsv` |
| **China–Japan comparison** | | |
| Differences 0.68, 0.81, 0.82, 0.33; largest matched difference 0.37 and 0.30; P values; 18,560–28,829 matched SNPs; alternative pool sets | 42 | `origin_pools_invdiff.tsv`, `origin_pools.log` |
| Mean FST 0.0057; FST 0.53–0.83 at the inversions and 0.003–0.009 elsewhere | 42 | `origin_pools_fst.tsv`, `origin_pools.log` |
| Diversity, ψ, founder-event models | 42, 48 | `origin_pools_pi.tsv`, `origin_pools_psi.tsv`, `demography*.tsv` |
| Pools with reads of another species | 42, 46 | `origin_pools_outgroup_qc.tsv`; outputs of script 46 |
| Invaded range: 12 tests, smallest q = 0.25 | 25 | `frequency_tests.tsv` |
| In(3R)A 0.29 in Virginia, 0.90 in Oregon | 24 | `frequencies_unrelated.tsv` |
| **Ages and diversity** | | |
| 119,000–332,000 years; lowest limit 75,000; difference 146,000 (83,000–229,000) | 47, 52 | `D1_age.tsv`; outputs of script 52 |
| Diversity ratios 39–45%, 68–92% and 5% | 47 | `D1_age.tsv` (`pi_der` / `pi_anc`, parts `breakpoints` and `middle`) |
| **Tests for selection** | | |
| Sweep peaks: 4 of 6 autosomal breakpoints; US flies 6 of 8 and 0 of 8 | 53, 54 | `breakpoint_pool_peaks.tsv`, `.log` |
| McDonald–Kreitman odds ratio 1.14 (0.97–1.34); no excess on any arrangement | 81, 82, 83 | `inversion_mk_enrichment.tsv`, `arrangement_mk_summary.tsv` |
| FST 0.35–0.60 near breakpoints, 0.23–0.56 in the interior; 4 of 492 windows; 0.005–0.015 in unlinked regions | 84 | `arrangement_profile_windows.tsv`, `arrangement_profile.log` |
| Neutral gene-flux simulations | 89, 89b | `geneflux_null.tsv`, `.log` |
| FST 0.11–0.14 at 3.5–4 Mb outside the inversions | 84b | `flank_extent.tsv` |
| China–Japan residuals | 85 | `pool_residual_windows.tsv` |
| **Discussion:** 23 additional invaded-range pools | 101a, 101b, 101d | `invaded_native_contrast.tsv`, `invaded_range.log` |
| **Figures 1–4** | 98 | `figures/DsuzINV_Fig1`–`Fig4` |

Note on the range 0.005–0.015: it refers to regions on other chromosomes, for the groups of the three autosomal inversions. For the In(X)A groups
the comparison region lies on the same chromosome, about 10 Mb from the inversion (FST −0.002).
