#!/bin/bash
# DsuzINV script 29a: base-level structure of the 8 breakpoints.
# IsoJpt1.0 breakpoint +- 25 kb is aligned to six assemblies with minimap2 2.30 (-x asm20 -c --cs,
# up to 20 secondary alignments), and the soft-masked repeat annotation of IsoJpt1.0 (RepeatMasker 4.1.1 with the
# EDTA-based shared library, Data_scratch/zhao/suzukii_QC/te/lib/rm_Dsuz/Dsuz.fa.out) is listed for the parts that are
# multi-copy at the junctions. Used to place the PCR primer windows of script 29. Run time about 1 min with 2 threads.
# Outputs: asm/junction_windows/bp_vs_<assembly>.paf; results/DsuzINV_junction_window_alignments.tsv
# (blocks >= 300 bp; q_rel = window coordinate minus 25,000 = position relative to the IsoJpt1.0 breakpoint);
# results/DsuzINV_junction_repeats.tsv
set -euo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
MM=/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/minimap2
ST=/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/sv/bin/samtools
RM=/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/te/lib/rm_Dsuz/Dsuz.fa.out
A=$P/public_data/A_assemblies
O=$P/asm/junction_windows; mkdir -p "$O"
W=25000
: > "$O/bp_windows.fa"
while read -r name chr b; do
    $ST faidx "$P/data/ref/IsoJpt1.0.fa" "$chr:$((b-W))-$((b+W))" | sed "1s/.*/>$name/" >> "$O/bp_windows.fa"
done <<EOF
2R_b1 NC_092081.1 7409839
2R_b2 NC_092081.1 17592005
3a_b1 NC_092082.1 70692434
3a_b2 NC_092082.1 77059511
X_b1 NC_092084.1 17940962
X_b2 NC_092084.1 21881681
3b_b1 NC_092082.1 83509369
3b_b2 NC_092082.1 87745869
EOF
declare -A F=( [RU_1.0]=$P/data/ref/RU_1.0.fa
               [Yantai]=$A/GCA_050084665.1/ncbi_dataset/data/GCA_050084665.1/GCA_050084665.1_ASM5008466v1_genomic.fna
               [UK_pri]=$A/GCA_986694505.1/ncbi_dataset/data/GCA_986694505.1/GCA_986694505.1_idDroSuzu1.1_genomic.fna
               [UK_alt]=$A/GCA_986694565.1/ncbi_dataset/data/GCA_986694565.1/GCA_986694565.1_idDroSuzu1.1_alternate_haplotype_genomic.fna
               [Romania]=$A/GCA_037074645.2/ncbi_dataset/data/GCA_037074645.2/GCA_037074645.2_Dsuzukii_GB_ls_coga_4_min_genomic.fna )
OUT=$P/results/DsuzINV_junction_window_alignments.tsv
printf 'assembly\twindow\tq_start\tq_end\tq_rel_start\tq_rel_end\tstrand\ttarget\tt_start\tt_end\taln_len\tidentity\tmapq\n' > "$OUT"
for n in RU_1.0 Yantai UK_pri UK_alt Romania; do
    $MM -x asm20 -c --cs -N 20 --secondary=yes -t 2 "${F[$n]}" "$O/bp_windows.fa" > "$O/bp_vs_$n.paf" 2> "$O/bp_vs_$n.log"
    awk -v OFS='\t' -v n="$n" '$11>=300{printf "%s\t%s\t%d\t%d\t%d\t%d\t%s\t%s\t%d\t%d\t%d\t%.3f\t%d\n",
        n,$1,$3,$4,$3-25000,$4-25000,$5,$6,$8,$9,$11,$10/$11,$12}' "$O/bp_vs_$n.paf" | sort -k2,2 -k3,3n >> "$OUT"
done
# repeats (IsoJpt1.0 RepeatMasker) within the multi-copy junction segments of the IsoJpt1.0 arrangement
printf 'chrom\tstart\tend\tstrand\trepeat\tclass\tdivergence_pct\n' > $P/results/DsuzINV_junction_repeats.tsv
awk -v OFS='\t' 'NR>3 && (($5=="NC_092081.1" && (($6<7412650 && $7>7407050) || ($6<17594950 && $7>17588300))) ||
    ($5=="NC_092082.1" && (($6<70695800 && $7>70692400) || ($6<77059600 && $7>77056600))) ||
    ($5=="NC_092084.1" && (($6<17942450 && $7>17939500) || ($6<21883100 && $7>21880400)))) {
    print $5,$6,$7,$9,$10,$11,$2}' "$RM" >> $P/results/DsuzINV_junction_repeats.tsv
echo "done: $(($(wc -l < "$OUT")-1)) alignment blocks; $(($(wc -l < $P/results/DsuzINV_junction_repeats.tsv)-1)) repeat records"
