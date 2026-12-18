#!/bin/bash
# DsuzINV script 13: Delly genotyping of the six inversion junction sites (2R 7.41-17.59, 3 70.69-77.06,
# X 17.94-21.88 Mb; 3to3 and 5to5 each) in one Lewald et al. fly aligned to IsoJpt1.0 (script 07 output).
#
# Usage: scripts/13_genotype_junctions_delly.sh SRR13964038
# Sites: data/sites/inv3_junction_sites_IsoJpt1.0.bcf = PASS sites of the joint pool genotyping
#   (sv_dsuz/geno.inv.bcf; IDs INV00062346/62349, INV00201963/201965, INV00277997/277999), genotypes
#   removed. Same Delly options as the pools (-t INV -q 20). Delly renumbers the IDs in its output (INV00000000-05,
#   in the order of the input sites); the table below therefore keys sites by CHROM and POS.
# Output: genotypes/IsoJpt1.0/<fly>.inv3.bcf and <fly>.inv3.tsv
#   (fly, chrom, pos, end, ct, GT, GQ, FT, DR, DV, RR, RV; DR/DV reference/variant pairs, RR/RV junction reads).
# "Variant" = the arrangement not carried by IsoJpt1.0 (for all three inversions this is the ancestral arrangement).
# Software: Delly 1.7.3, bcftools 1.25 (envs/sv). About 13 s and 0.4 GB per fly.

set -euo pipefail
unset LD_LIBRARY_PATH
fly="${1:?run accession}"
[[ "$fly" =~ ^SRR[0-9]+$ ]] || { echo "not a run accession: $fly" >&2; exit 2; }
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
SV=/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin
SITES=$P/data/sites/inv3_junction_sites_IsoJpt1.0.bcf
REF=$P/data/ref/IsoJpt1.0.fa
BAM=$P/realigned/IsoJpt1.0/$fly.bam
OUTD=${OUTD:-$P/genotypes/IsoJpt1.0}
mkdir -p "$OUTD"
[[ -s $BAM && -s $BAM.bai ]] || { echo "missing $BAM or index" >&2; exit 3; }

$SV/delly call -t INV -q 20 -v "$SITES" -g "$REF" -o "$OUTD/$fly.inv3.bcf" "$BAM" > "$OUTD/$fly.inv3.delly.log" 2>&1
tmp=$(mktemp "$OUTD/$fly.inv3.tsv.XXXXXX")
trap 'rm -f "$tmp"' EXIT
n_in=$($SV/bcftools view -H "$SITES" | wc -l)
$SV/bcftools query -f "$fly\t%CHROM\t%POS\t%INFO/END\t%INFO/CT[\t%GT\t%GQ\t%FT\t%DR\t%DV\t%RR\t%RV]\n" \
    "$OUTD/$fly.inv3.bcf" > "$tmp"
n_out=$(wc -l < "$tmp")
[[ $n_in -eq $n_out ]] || { echo "ERROR: $n_in sites in, $n_out genotyped" >&2; exit 4; }
# the output positions must be the input positions
cmp -s <($SV/bcftools query -f '%CHROM\t%POS\t%INFO/END\t%INFO/CT\n' "$SITES") <(cut -f2-5 "$tmp") \
    || { echo "ERROR: output sites differ from input sites" >&2; exit 4; }
mv "$tmp" "$OUTD/$fly.inv3.tsv"
echo "$fly done: $n_out sites"
