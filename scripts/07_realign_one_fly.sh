#!/bin/bash
# DsuzINV script 07: realign one Lewald et al. 2021 fly to RU_1.0 (+ mitochondrion) and IsoJpt1.0.
#
# Usage: scripts/07_realign_one_fly.sh SRR13964148
#   env CPUS      threads (default: SLURM_CPUS_PER_TASK, else 8)
#   env OUTROOT   output folder (default: Dsuz_inversions/realigned)
#   env SUBSAMPLE fraction of read pairs to keep, only for tests (e.g. 0.02); empty = all reads
#   env REFS      references to align to, space-separated (default "RU_1.0 IsoJpt1.0")
#   env INPUT_SET LabRef (default) or Annotated: which original per-fly BAM supplies the reads
#
# Input: an original per-fly BAM (bwa-mem2 2.2.1; reads already trimmed with Trimmomatic and kept only as complete
# pairs). Primary records hold the full read sequence and qualities, so the trimmed read pairs are recovered exactly
# with samtools fastq (reverse-strand reads are reverse-complemented back).
# Default input changed from AnnotatedGenomeFiles to LabRefGenomeFiles: the Annotated BAM of
# SRR13964257 holds only 534,059 of the 6,654,607 read pairs in its LabRef BAM (ENA: 9,048,135); for the other 215
# flies the two sets hold the same reads. After the RU_1.0 rename of the LabRef BAMs (script 09), the campaign
# realigns to IsoJpt1.0 only (REFS=IsoJpt1.0).
#
# Steps
#   1. primary records (-F 0x900) -> collate by name -> R1/R2 FASTQ; assert: no unpaired reads, R1 = R2 = input/2
#   2. per reference: bwa-mem2 mem (default settings, as in the original) with the original read-group ID/SM
#      -> samtools fixmate -m -> sort -> samtools markdup (duplicates marked, not removed) -> BAM + index
#   3. assert: primary records in each output BAM = reads extracted; quickcheck; flagstat
#   4. remove the temporary FASTQ only after both references pass; write OUTROOT/done/<fly>.ok
#
# Outputs: OUTROOT/{RU_1.0,IsoJpt1.0}/<fly>.bam(.bai), .flagstat.txt, .markdup.txt; OUTROOT/summary/<fly>.tsv

# The original per-fly BAMs are not stored with the code. To rerun, take the reads from labref_renamed/ (script 09)
# or repeat the steps of docs/upstream_lewald_reads.md from the SRA runs.
set -euo pipefail
unset LD_LIBRARY_PATH

fly="${1:?give a run accession, e.g. SRR13964148}"
[[ "$fly" =~ ^SRR[0-9]+$ ]] || { echo "not a run accession: $fly" >&2; exit 2; }

P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
E=/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/align/bin
case "${INPUT_SET:-LabRef}" in
    LabRef)    IN=$P/WGS_Data_Suzukii/LabRefGenomeFiles/ProcessedFiles/$fly/$fly.nodup.bam ;;
    Annotated) IN=$P/WGS_Data_Suzukii/AnnotatedGenomeFiles/ProcessedFiles/$fly/$fly.nodup.bam ;;
    *) echo "INPUT_SET must be LabRef or Annotated" >&2; exit 2 ;;
esac
OUTROOT="${OUTROOT:-$P/realigned}"
T="${CPUS:-${SLURM_CPUS_PER_TASK:-8}}"
declare -A REF=( [RU_1.0]=$P/data/ref/RU_1.0_plusMT.fa [IsoJpt1.0]=$P/data/ref/IsoJpt1.0.fa )
read -r -a REFLIST <<< "${REFS:-RU_1.0 IsoJpt1.0}"

[[ -s "$IN" ]] || { echo "missing input $IN" >&2; exit 3; }
for r in "${REFLIST[@]}"; do
    [[ -n "${REF[$r]:-}" ]] || { echo "unknown reference $r" >&2; exit 2; }
    [[ -s "${REF[$r]}.bwt.2bit.64" ]] || { echo "no bwa-mem2 index for ${REF[$r]}" >&2; exit 3; }
done

tmp=$OUTROOT/tmp/$fly
rm -rf "$tmp"; mkdir -p "$tmp" "$OUTROOT/summary" "$OUTROOT/done" "$OUTROOT/RU_1.0" "$OUTROOT/IsoJpt1.0"
echo "[$(date '+%F %T')] $fly start; input $IN; references ${REFLIST[*]}; threads $T; host $(hostname); subsample '${SUBSAMPLE:-none}'"

# ---- 1. extract read pairs -------------------------------------------------------------------------------
sub=(); [[ -n "${SUBSAMPLE:-}" ]] && sub=(--subsample "$SUBSAMPLE" --subsample-seed 20261111)
$E/samtools view -u -F 0x900 "${sub[@]}" "$IN" \
  | $E/samtools collate -u -O -@ "$T" -T "$tmp/collate" - \
  | $E/samtools fastq -@ "$T" -n -c 1 -1 "$tmp/R1.fq.gz" -2 "$tmp/R2.fq.gz" -0 "$tmp/other.fq.gz" -s "$tmp/single.fq.gz" - \
  2> "$tmp/fastq.log"
n1=$(( $(zcat "$tmp/R1.fq.gz" | wc -l) / 4 ))
n2=$(( $(zcat "$tmp/R2.fq.gz" | wc -l) / 4 ))
no=$(( $(zcat "$tmp/other.fq.gz" | wc -l) / 4 ))
ns=$(( $(zcat "$tmp/single.fq.gz" | wc -l) / 4 ))
echo "  extracted pairs: R1 $n1, R2 $n2; unpaired: other $no, singletons $ns"
[[ $n1 -eq $n2 && $no -eq 0 && $ns -eq 0 && $n1 -gt 0 ]] || { echo "ERROR: reads are not complete pairs" >&2; exit 4; }
if [[ -z "${SUBSAMPLE:-}" ]]; then
    nin=$($E/samtools view -c -F 0x900 "$IN")
    [[ $nin -eq $((2*n1)) ]] || { echo "ERROR: input has $nin primary records, extracted $((2*n1)) reads" >&2; exit 4; }
fi

# ---- 2-3. align to each reference --------------------------------------------------------------------------
summary=()
for r in "${REFLIST[@]}"; do
    out=$OUTROOT/$r/$fly.bam
    t0=$(date +%s)
    $E/bwa-mem2 mem -t "$T" -R "@RG\tID:${fly}_ID\tSM:${fly}\tLB:${fly}\tPL:ILLUMINA" "${REF[$r]}" \
            "$tmp/R1.fq.gz" "$tmp/R2.fq.gz" 2> "$tmp/bwa_$r.log" \
      | $E/samtools fixmate -m -u -@ 2 - - \
      | $E/samtools sort -u -@ 4 -m 2G -T "$tmp/sort_$r" - \
      | $E/samtools markdup -@ 4 -T "$tmp/md_$r" -f "$OUTROOT/$r/$fly.markdup.txt" \
            --write-index - "$out##idx##$out.bai"
    t1=$(date +%s)
    $E/samtools quickcheck "$out"
    $E/samtools flagstat -@ "$T" "$out" > "$OUTROOT/$r/$fly.flagstat.txt"
    prim=$(awk '/ primary$/{print $1}' "$OUTROOT/$r/$fly.flagstat.txt")
    mapped=$(awk '/ primary mapped/{print $1}' "$OUTROOT/$r/$fly.flagstat.txt")
    proper=$(awk '/properly paired/{print $1}' "$OUTROOT/$r/$fly.flagstat.txt")
    dup=$(awk '/ primary duplicates$/{print $1}' "$OUTROOT/$r/$fly.flagstat.txt")
    [[ $prim -eq $((2*n1)) ]] || { echo "ERROR: $r output has $prim primary records, expected $((2*n1))" >&2; exit 5; }
    echo "  $r: $prim reads, mapped $mapped, properly paired $proper, duplicates $dup; $((t1-t0)) s"
    summary+=("$fly	$r	$prim	$mapped	$proper	$dup	$((t1-t0))")
done

# ---- 4. record and clean up --------------------------------------------------------------------------------
printf '%s\n' "${summary[@]}" > "$OUTROOT/summary/$fly.tsv"
rm -rf "$tmp"
date '+%F %T' > "$OUTROOT/done/$fly.ok"
echo "[$(date '+%F %T')] $fly done"
