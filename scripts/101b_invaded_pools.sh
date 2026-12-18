#!/bin/bash
# DsuzINV script 101b: reads of the 13 invaded-range pools of Olazcuaga et al. 2020 (PRJNA576997) at the
# target regions: the 126 collinear windows of script 42 (100 kb every 500 kb on 2L, chromosome 3 and X), 200 bp on each
# side of every diagnostic SNP (scripts 28 and 36) and the region of the gene cpo.
# The first NPAIR read pairs of each run are streamed from NCBI SRA (8 million = 2 Gb, about 7x). This samples a prefix of each run.
# Representativeness depends on read order. Pairs from the targets (script 101a) are
# aligned to the whole IsoJpt1.0 genome with bwa-mem2 (as for the pools of script 26) and duplicates are marked.
# ES-Bar, CN-Bei and JP-Sap are processed in the same way and compared with their full-depth estimates (validation).
# Usage: scripts/101b_invaded_pools.sh RUN NAME   (one thread per step). Output: results/tmp_101/NAME.bam, NAME.log
set -euo pipefail
unset LD_LIBRARY_PATH
run=$1; name=$2; NPAIR=${NPAIR:-8000000}
[[ $run =~ ^[SED]RR[0-9]+$ && $name =~ ^[[:alnum:]][[:alnum:]_.-]*$ && $NPAIR =~ ^[1-9][0-9]*$ ]] || exit 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
P=$ROOT/..
W=$ROOT/results/tmp_101; REF=$ROOT/data/ref/IsoJpt1.0.fa
SRA=$P/envs/sra/bin; ALN=$P/envs/align/bin; ST=$P/envs/sv/bin/samtools
mkdir -p "$W"
lock=$W/$name.lock
mkdir "$lock" || { echo "Cannot acquire $lock. Check for another job or a stale lock." >&2; exit 1; }
trap 'rmdir "$lock"' EXIT
if [[ -s $W/$name.bam && -s $W/$name.bam.bai && -s $W/$name.log ]]; then
    "$ST" quickcheck "$W/$name.bam"
    echo "$name done before"
    exit 0
fi
mkdir -p "$W/$name.tmp"; cd "$W/$name.tmp"
"$SRA/fastq-dump" -X "$NPAIR" -Z --split-spot --skip-technical "$run" 2> dump.err \
  | "$W/kmer_pair_filter" "$REF" "$W/targets.bed" > kept.fq 2> filter.err
grep -q "Written $NPAIR spots" dump.err
grep -q "pairs read $NPAIR," filter.err
"$ALN/bwa-mem2" mem -t 1 -p -R "@RG\tID:$run\tSM:$name" "$REF" kept.fq 2> bwa.err \
  | "$ST" fixmate -u -m - - | "$ST" sort -u -m 2G -T srt - | "$ST" markdup -s - "$W/$name.tmp.bam" 2> markdup.err
"$ST" quickcheck "$W/$name.tmp.bam"
"$ST" index "$W/$name.tmp.bam"
{ date '+%F %T'; echo "$run $name"; cat dump.err filter.err; grep -E "^DUPLICATE TOTAL|^READ" markdup.err || true; "$ST" flagstat "$W/$name.tmp.bam"; } > "$W/$name.tmp.log"
rm -f "$W/$name.bam.bai"
mv "$W/$name.tmp.bam" "$W/$name.bam"
mv "$W/$name.tmp.log" "$W/$name.log"
mv "$W/$name.tmp.bam.bai" "$W/$name.bam.bai"
rm -f kept.fq
echo "$(date '+%T') $name finished: $(grep 'pairs read' filter.err)"
