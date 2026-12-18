# Chromosomal inversions and local adaptation in *Drosophila suzukii*: analysis code

Code for the manuscript "Chromosomal inversions and local adaptation in the invasive fruit fly *Drosophila suzukii*"
(Svetec, Sato and Zhao). The folder contains the scripts behind the numbers, Table 1 and Figures 1–4 of the main text,
and the small input files that the scripts need. It does not contain sequence data, alignments or result tables.

`docs/manuscript_number_map.md` lists, for each Results section, the script and the output file of each reported number.
`docs/upstream_lewald_reads.md` gives the commands that produced the starting alignments and SNP calls of the 216 flies.

## Contents

| Path | Content |
|---|---|
| `scripts/` | analysis scripts, numbered in the order in which they were written; one folder, because several scripts import others from it |
| `scripts_upstream/` | earlier steps: pool Delly calls and HiFi alignment (127), transposable-element library (80, 81, 83) |
| `data/` | sample tables, run lists, region lists, junction sites, split-time samples, and `invaded_pools/` (target regions and run lists of scripts 101b and 101d) |
| `genotypes/` | lists of flies and BAM files; 20 flies per group for eight arrangement groups and one mixed control (`angsd/c1/groups.tsv`) |
| `WGS_Data_Suzukii/` | SRA metadata of the 216 flies; Trimmomatic adapter file |
| `environment/` | package lists of the conda environments |
| `docs/` | number map and upstream commands |
| `MANIFEST.tsv` | source paths, byte sizes and SHA-256 checksums for the distribution, excluding this manifest; `edited` records changes from the source copy |

## Scripts by section of the main text

| Section | Scripts |
|---|---|
| Discovery, gene order, junctions (Table 1, Fig 1) | upstream 127; 01, 02, 12 (breakpoints, HiFi read support); 26–27b, 32 (public assemblies, hifiasm haplotypes); 29a (junction alignments and repeats); 38 (genes at breakpoints); 55 (genes inside the inversions); upstream 80, 81, 83 and 67, 68, 71, 73 (junction repeats, target-site duplications) |
| Breakpoint PCR | 29, 56, 56b, 58, 59, 60, 63, 64 (primer design and in-silico PCR) |
| Genotypes of the individual flies | 07, 09, 10 (alignment and quality control); 13–17 (junction read pairs); 19–23 (SNP check, final genotypes, duplicate genomes); 24 (unrelated flies); 35 (In(3R)B); 37 (Chengdu flies); 51 (Hardy–Weinberg tests); 70 (In(3R)A–In(3R)B association within sites) |
| Genotype likelihoods and principal component analysis | 40, 45 |
| Arrangement frequencies (Fig 2) | 24, 35, 37 (flies); 26, 26b, 26c, 28, 33, 36 (pools) |
| China–Japan comparison (Fig 3) | 41a, 41b (ancestral bases); 42 (matched SNPs, FST, diversity, ψ); 46 (contaminated pools); 48 (demographic models) |
| Invaded range | 25 (frequency tests); 101a, 101b, 101d (23 additional pools) |
| Ages and diversity within arrangements (Fig 4) | 47, 52 (ages); 53 (diversity, Tajima's D, SweepFinder2) |
| Tests for selection | 54 (sweep peaks at breakpoints); 81, 82, 83 (McDonald–Kreitman tests); 84, 84b (FST between arrangements); 85 (China–Japan residuals); 88, 89, 89b, 89c (neutral gene-flux simulations) |
| Figures | 98 (Figs 1–4; also S1, S3, S4 and S5 Figs), with `50_figures.py` (data loading and checks) and `figmd_style.py` (style) |

Script numbers are identifiers. Some drivers call several numbered scripts.

- Upstream 127 runs the four-pool genotyping workflow. Use 01 only to recover the interrupted run described in its header. Skip 01 if 127 finishes successfully.
- Prepare the original fly alignments as described in `docs/upstream_lewald_reads.md`. Run 09 for the LabRef BAMs and 07 with `REFS=IsoJpt1.0` for the other alignment. Script 17 runs 13–16 and 21 runs 19–20.
- Use 26 for individual public runs. Optionally prefetch with 26b and retry missing downloads with 26c before alignment. Scripts 28, 33 and 36 require these alignments.
- Scripts 45, 53, 82, 84 and 88 need the genotype likelihoods from 40. Run 45 before 51 and 53 before 82, 84 and 88.
- Run 52 and 85 before 89. Finish `89_run_local_us.sh` before starting `89b_run_part.sh` for each tag and mode. Then run `python scripts/89b_geneflux_null.py merge`. Use a separate `GF_OUT` for trial simulations.
- Run 98 after the analyses. To generate just the four main figures, use `python scripts/98_figures_figmd.py fig1 fig4 fig5 fig6`.

For In(3R)A, scripts 20, 22, 28 and 33 use RU_1.0 positions 16,302,150–23,046,243 (script 59).
The wider extraction window in 19 covers this interval. Do not mix intermediate files from earlier
interval definitions. Figure 2 checks selected frequencies against S4 Table, and Figure 3 checks the
matched-SNP distribution against script 42.

## Running the code

- Use Linux and Bash 4.4 or later for the shell scripts. Search for `/ru-auth/`, `/lustre/` and `~/anaconda3/` in scripts, including Slurm headers, and adapt these paths to your installation. The scripts expect this folder to be named `Dsuz_inversions` inside a project folder that also
  contains `envs/` (conda environments) and `results/` (tables of Sato et al., see below). Outputs go to `results/`,
  `logs/`, `genotypes/` and `asm/`; create `results/` and `logs/` first.
- `data/ref/` must contain `IsoJpt1.0.fa` (GCF_043229965.1), `RU_1.0.fa` (GCF_037355615.1), `RU_1.0_plusMT.fa` (RU_1.0 plus
  the mitochondrial sequence NC_060762.1 of the IsoJpt1.0 file) and `LabRef_RU1names.fa` (RU_1.0 plus the two extra contigs
  listed in the header of script 09), then run `data/ref/build_index.sh` (set `ALIGN_BIN` to the directory containing bwa-mem2 if needed).
- The 225 BAM paths are relative to this folder. Script 40 resolves them from here. Keep their order fixed.
  Set `ANGSD_BIN` to the directory containing ANGSD if needed.
- Invaded-range pools: run `mkdir -p results/tmp_101`, copy `data/invaded_pools/targets.bed` to `results/tmp_101/` and compile script 101a with
  `gcc -O2 -o results/tmp_101/kmer_pair_filter scripts/101a_kmer_pair_filter.c`. Each line of `runs_1.txt` and `runs_2.txt` gives the two arguments of 101b.
- The `.sbatch` files are written for Slurm; partition and account names are specific to our cluster.
- Keep the supplied random seeds. Run Python with assertions enabled for the analysis checks.
- Most Python scripts use the environment `jupyter-ml` (Python 3.9.6, numpy 1.21.1, pandas 1.3.1, matplotlib 3.4.2); the PCR
  scripts also need primer3-py 2.4.0. Other environments: `align` (bwa-mem2 2.2.1, samtools), `sv` (Delly 1.7.3, bcftools,
  samtools), `inv_popgen` (ANGSD 0.940, bamUtil, PCAngsd, NgsRelate, msprime), `sra` (sra-tools 3.1.1), `te` (samtools 1.21,
  bedtools, bwa), `popgen` (SweepFinder2). minimap2 2.30, Trimmomatic, BLAST+, EDTA 2.0.1 with RepeatMasker 4.1.1, and hifiasm 0.25.0 were
  installed separately.
- `figmd_style.py` requires the Arial font.
- Check the distributed files before changing local paths with `python3 tests/check_release.py`. This needs only Python 3.9+ and Bash.

## Data that are not in this folder

| Data | Source |
|---|---|
| 216 individual flies (Lewald et al. 2021) | BioProject PRJNA705744 |
| Chengdu flies | BioProject PRJNA1032894 |
| Japanese, Chinese and Spanish pools; invaded-range pools | BioProjects PRJNA576997 and PRJNA973110; Virginia pools PRJNA728471 |
| HiFi reads of the IsoJpt1.0 line | SRR29552229 |
| *D. suzukii* assemblies | GCF_043229965.1 (IsoJpt1.0), GCF_037355615.1 (RU_1.0), GCA_050084665.1 (Yantai), GCA_986694505.1 and GCA_986694565.1 (United Kingdom), GCA_037074645.2 (Romania); additional assemblies for the PCR checks are listed in script 56 |
| Outgroup assemblies | GCF_014743375.2 (*D. subpulchrella*), GCF_025231255.1 (*D. biarmipes*) |
| Split time of *D. suzukii* and *D. subpulchrella* | Suvorov et al. 2022, figshare 13264697; posterior samples in `data/` |

Some inputs come from the analyses of Sato et al. (manuscript submitted) and are part of the code and results of that paper:
duplicate-removed alignments of the Japanese pools; the SweepFinder2 scan of these pools (`F_sweep_peaks.tsv`; scripts 50, 53,
54 and 98); McDonald–Kreitman tables (81, 82); FST windows (81); and `60_polarized_mk.py`, which upstream script 80 imports.

## Not included

- Scripts used only for the supplement: temporal comparison of the Sapporo pools, comparison with polytene chromosomes from
  Barcelona, element activity, and the files of the supplementary tables and of S2 and S6 Figs. Some comments mention these scripts by number (03, 34, 43, 49); the numbers 91, 94, 110
  and 128 refer to scripts of Sato et al.
- Exploratory analyses that the main text does not report (environmental association, trait and invasion loci).
- Earlier figure layouts, file management and text editing. The upstream TE workflow stops after genome masking.
- Comments that mention an analysis plan (for example "plan D6") refer to the written plan in which the tests were specified
  before they were run.
