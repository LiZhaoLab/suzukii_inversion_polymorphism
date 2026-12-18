#!/bin/bash
# DsuzINV script 40: ANGSD genotype likelihoods (GLs) for one region; phase 1 of the analysis plan
# (A2 validation by local PCA, A4 relatedness with NgsRelate, F1 discovery by local PCA).
#
# Flies: 225 = 216 Lewald et al. 2021 (realigned/IsoJpt1.0) + 9 Chengdu (Camus et al. 2025; realigned_public/IsoJpt1.0);
# list genotypes/angsd/bams_225.txt (order fixed; the Chengdu flies are the last 9).
# Reference IsoJpt1.0 (GCF_043229965.1, data/ref/IsoJpt1.0.fa). ANGSD 0.940 (htslib 1.24), env ../envs/inv_popgen.
# Settings: GATK GL model (-GL 2); major/minor from GLs; SNPs with likelihood-ratio P < 1e-6 and MAF >= 0.01;
# triallelic sites skipped; reads MAPQ >= 20, base quality >= 20, proper pairs only, BAQ and -C 50 (BWA mismatch
# downweighting); site kept if >= 113 of 225 flies (50%) have data and total depth <= 4,600 (3 x the median total depth at SNPs in a 100-kb test region of 2L,
# 1,530; collapsed repeats). Outputs: beagle GLs (for PCAngsd and NgsRelate -G), allele frequencies, depth
# histograms (to check the depth filter).
# Usage: scripts/40_angsd_gl_region.sh CHROM:START-END   (1-based, inclusive; one campaign input per region)
set -euo pipefail
REG=$1
P=$(cd "$(dirname "$0")/.." && pwd)
E=${ANGSD_BIN:-$P/../envs/inv_popgen/bin}
# BAM paths in the supplied list are relative to the repository root.
if [[ -n ${OUTD:-} && $OUTD != /* ]]; then OUTD="$PWD/$OUTD"; fi
cd "$P"
OUTD=${OUTD:-$P/genotypes/angsd/gl225}
THREADS=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$OUTD"
TAG=$(echo "$REG" | tr ':-' '__')
unset LD_LIBRARY_PATH
"$E/angsd" -b "$P/genotypes/angsd/bams_225.txt" -ref "$P/data/ref/IsoJpt1.0.fa" -r "$REG" -out "$OUTD/$TAG.tmp" \
    -GL 2 -doGlf 2 -doMajorMinor 1 -doMaf 1 -SNP_pval 1e-6 -minMaf 0.01 -skipTriallelic 1 \
    -minMapQ 20 -minQ 20 -remove_bads 1 -uniqueOnly 1 -only_proper_pairs 1 -C 50 -baq 1 \
    -doCounts 1 -minInd 113 -setMaxDepth 4600 -doDepth 1 -maxDepth 8000 -P "$THREADS"
for f in beagle.gz mafs.gz arg depthSample depthGlobal; do
    mv "$OUTD/$TAG.tmp.$f" "$OUTD/$TAG.$f"
done
echo "done $REG $(zcat "$OUTD/$TAG.mafs.gz" | tail -n +2 | wc -l) SNPs"
