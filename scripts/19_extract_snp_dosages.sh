#!/bin/bash
# DsuzINV script 19: extract biallelic SNP genotypes (MAF >= 0.05) of the 216 Lewald et al. flies from the
# kept LabRef SNP file, for the four inversion regions (+- 2 Mb flanks) and two control regions, as compact dosage
# files for script 20.
#
# Usage: scripts/19_extract_snp_dosages.sh NAME   (NAME from the table below), or ALL (runs all regions in parallel)
# Input: WGS_Data_Suzukii/LabRefGenomeFiles/LabRef/FinalVariants_Redo_snps.vcf.gz (bcftools 1.19 call -mv; multi-allelic
#   sites split; sites with >= 10% missing genotypes removed; SNPs only; contig names ptg..., = RU_1.0 after renaming,
#   data/labref_to_RU1.0_names.tsv).
# Output: genotypes/snp/NAME.dos.gz, one line per SNP: POS <tab> string of 216 characters (0, 1, 2 = alt allele count;
#   9 = missing), samples in the order of genotypes/snp/samples.txt.
# Regions (RU_1.0 coordinates; inversion breakpoints from scripts 02 and 16):
#   inv_2R    ptg000010l_path_1 (2R, NC_089020.1)  6,669,704-16,933,057  +- 2 Mb
#   inv_X     ptg000004l_path_1 (X,  NC_089024.1) 17,971,194-21,907,563  +- 2 Mb
#   inv_3R70  ptg000011l_path_1 (3R, NC_089022.1) 14,275,420-24,933,761 extraction window
#             Includes the revised interval 16,302,150-23,046,243 used by scripts 20, 22, 28 and 33.
#   inv_3R83  ptg000011l_path_1 (3R, NC_089022.1)  5,460,974- 9,701,264  +- 2 Mb (IsoJpt1.0 3: 83.51-87.75 Mb)
#   ctl_2L    ptg000006l_path_1 (2L, NC_089019.1)  2,000,001-22,000,000, every 5th SNP (control; relatedness)
#   ctl_3L    ptg000003l_path_1 (3L, NC_089021.1)  2,000,001-22,000,000, every 5th SNP (control; relatedness)
#   ctl_X     ptg000004l_path_1 (X,  NC_089024.1)  2,000,001-15,971,193 and 23,907,564-25,232,943, every 2nd SNP
#             (collinear X outside the X inversion +- 2 Mb; null for the X inversion in script 25)
set -euo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
B=/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin/bcftools
V=$P/WGS_Data_Suzukii/LabRefGenomeFiles/LabRef/FinalVariants_Redo_snps.vcf.gz
OUT=$P/genotypes/snp
mkdir -p "$OUT"
declare -A R=( [inv_2R]="ptg000010l_path_1:4669704-18933057 1" [inv_X]="ptg000004l_path_1:15971194-23907563 1"
               [inv_3R70]="ptg000011l_path_1:14275420-24933761 1" [inv_3R83]="ptg000011l_path_1:3460974-11701264 1"
               [ctl_2L]="ptg000006l_path_1:2000001-22000000 5" [ctl_3L]="ptg000003l_path_1:2000001-22000000 5"
               [ctl_X]="ptg000004l_path_1:2000001-15971193,ptg000004l_path_1:23907564-25232943 2" )
name="${1:?region name or ALL}"
if [[ "$name" == ALL ]]; then
    $B query -l "$V" 2>/dev/null > "$OUT/samples.txt"
    printf '%s\n' "${!R[@]}" | xargs -P "${SLURM_CPUS_PER_TASK:-4}" -I{} "$0" {}
    exit 0
fi
[[ -n "${R[$name]:-}" ]] || { echo "unknown region $name" >&2; exit 2; }
read -r reg thin <<< "${R[$name]}"
t0=$(date +%s)
$B view -r "$reg" -m2 -M2 -v snps -q 0.05:minor "$V" 2>/dev/null \
  | $B query -f '%POS[\t%GT]\n' 2>/dev/null \
  | awk -F'\t' -v thin="$thin" 'thin == 1 || NR % thin == 0 {
        s = ""
        for (i = 2; i <= NF; i++) {
            g = $i
            if (g == "0/0" || g == "0|0") d = 0; else if (g == "1/1" || g == "1|1") d = 2
            else if (g == "0/1" || g == "1/0" || g == "0|1" || g == "1|0") d = 1; else d = 9
            s = s d
        }
        print $1 "\t" s }' \
  | gzip -c > "$OUT/$name.dos.gz.tmp"
mv "$OUT/$name.dos.gz.tmp" "$OUT/$name.dos.gz"
echo "$name $reg thin $thin: $(zcat "$OUT/$name.dos.gz" | wc -l) SNPs; $(( $(date +%s) - t0 )) s"
