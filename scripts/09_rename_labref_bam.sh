#!/bin/bash
# DsuzINV script 09: rename the contigs of a LabRefGenomeFiles BAM to NCBI RU_1.0 (GCF_037355615.1)
# accessions, e.g. ptg000004l_path_1 -> NC_089024.1 (X).
#
# Usage: scripts/09_rename_labref_bam.sh INPUT.bam
#   INPUT: a per-fly BAM  WGS_Data_Suzukii/LabRefGenomeFiles/ProcessedFiles/SRR…/SRR….nodup.bam
#          or a merged    WGS_Data_Suzukii/LabRefGenomeFiles/BCFToolsVariants/Sorted_POP.bam
#   Output: labref_renamed/SRR….bam or labref_renamed/merged/Sorted_POP.bam (+ .bai, .idxstats.txt, .rename.log)
#   env CPUS (default SLURM_CPUS_PER_TASK, else 4); env OUTROOT (default Dsuz_inversions/labref_renamed)
#
# Why a full rewrite and not samtools reheader: contig names also appear as text in the SA (split-read) and XA
# (alternative hit) tags, which the junction-read genotyping uses. Renamed: @SQ SN, RNAME, RNEXT, SA:Z, XA:Z.
# The 28 lab contigs are identical in length and sequence (MD5) to the NCBI RU_1.0 sequences.
# The two lab contigs that are not in NCBI RU_1.0 (ptg000044l_path_1, 3.78 Mb, GC 0.575; ptg000138l_path_1, 17.3 kb,
# mitochondrion-like) keep their names, so no read is lost. Matching FASTA: data/ref/LabRef_RU1names.fa.
# Checks: every name is in the table or is one of the two extra contigs; per-contig mapped/unmapped counts
# (idxstats) of the output equal those of the input after renaming; quickcheck.

# The original per-fly and merged BAMs are not stored with the code; docs/upstream_lewald_reads.md gives the commands.
set -euo pipefail
unset LD_LIBRARY_PATH

in="${1:?input BAM}"
[[ -s "$in" ]] || { echo "missing $in" >&2; exit 2; }
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
E=/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/align/bin
MAP=$P/data/labref_to_RU1.0_names.tsv
OUTROOT="${OUTROOT:-$P/labref_renamed}"
T="${CPUS:-${SLURM_CPUS_PER_TASK:-4}}"

base=$(basename "$in" .bam); base=${base%.nodup}
case "$in" in
    */ProcessedFiles/*)   out=$OUTROOT/$base.bam ;;
    */BCFToolsVariants/*) out=$OUTROOT/merged/$base.bam ;;
    *) echo "unexpected input location: $in" >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$out")"
log=${out%.bam}.rename.log
echo "[$(date '+%F %T')] $in -> $out; threads $T; host $(hostname)" | tee "$log"

$E/samtools view -h -@ "$T" "$in" \
| awk -F'\t' -v OFS='\t' -v mapfile="$MAP" '
    BEGIN {
        while ((getline line < mapfile) > 0) { split(line, a, "\t"); if (a[1] != "lab_contig") m[a[1]] = a[3] }
        keep["ptg000044l_path_1"] = 1; keep["ptg000138l_path_1"] = 1
    }
    function rn(n) {
        if (n in m) { nrep++; return m[n] }
        if (n in keep || n == "*" || n == "=") return n
        print "UNKNOWN CONTIG " n > "/dev/stderr"; bad++; exit 9
    }
    function rntag(v, sep_items,    k, items, f, out, nitems) {   # v = "name,pos,...;name,pos,...;"
        nitems = split(v, items, ";"); out = ""
        for (k = 1; k <= nitems; k++) {
            if (items[k] == "") continue
            split(items[k], f, ","); sub(/^[^,]*/, rn(f[1]), items[k]); out = out items[k] ";"
        }
        return out
    }
    /^@SQ/ { for (i = 2; i <= NF; i++) if ($i ~ /^SN:/) $i = "SN:" rn(substr($i, 4)); print; next }
    /^@/   { print; next }
    {
        nrec++
        $3 = rn($3); $7 = rn($7)
        for (i = 12; i <= NF; i++) {
            if ($i ~ /^SA:Z:/)      { $i = "SA:Z:" rntag(substr($i, 6)); nsa++ }
            else if ($i ~ /^XA:Z:/) { $i = "XA:Z:" rntag(substr($i, 6)); nxa++ }
        }
        print
    }
    END {
        if (!bad) printf "records %d; SA tags %d; XA tags %d; names replaced %d\n", nrec, nsa, nxa, nrep > "/dev/stderr"
    }' 2>>"$log" \
| $E/samtools view -b -@ "$T" --write-index -o "$out##idx##$out.bai" -

$E/samtools quickcheck "$out"
# per-contig counts must be unchanged (input names translated through the table)
$E/samtools idxstats "$in" \
  | awk -F'\t' -v OFS='\t' -v mapfile="$MAP" 'BEGIN{while((getline l<mapfile)>0){split(l,a,"\t"); m[a[1]]=a[3]}} {if($1 in m)$1=m[$1]; print}' \
  > "${out%.bam}.idxstats.expected.txt"
$E/samtools idxstats "$out" > "${out%.bam}.idxstats.txt"
if cmp -s "${out%.bam}.idxstats.expected.txt" "${out%.bam}.idxstats.txt"; then
    rm "${out%.bam}.idxstats.expected.txt"
    echo "[$(date '+%F %T')] done; idxstats identical to input after renaming" | tee -a "$log"
else
    echo "ERROR: idxstats differ from input; see ${out%.bam}.idxstats.expected.txt" | tee -a "$log" >&2; exit 5
fi
