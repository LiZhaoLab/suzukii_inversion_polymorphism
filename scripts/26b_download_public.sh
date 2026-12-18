#!/bin/bash
# DsuzINV script 26b: download the FASTQ files of the public runs from ENA, separately from the
# alignment (script 26), with at most 4 connections at a time.
#
# Reason: ENA delivered about 0.66 MB/s per connection and refused more than 4 connections at a time. This step uses
# 2 CPUs; the alignment (script 26, which skips files marked .verified) runs after it.
#
# Usage: scripts/26b_download_public.sh [INPUTS]   (default data/public_reads_inputs.txt; run accessions)
# For each run and mate: resumable download (curl -C -, refused connections retried, 8 attempts 3 min apart) to
# public_data/<group>/fastq/<run>_<mate>.fastq.gz.part; MD5 against ENA; read count against ENA read_count; then rename
# and write <file>.verified. Exit 1 if any file is not verified at the end.
set -euo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
TAB=$P/data/DsuzINV_download_candidates.tsv
IN=${1:-$P/data/public_reads_inputs.txt}
NCONN=${NCONN:-4}
mkdir -p "$P/public_data"

dl_one() {   # run mate group url md5 nreads
    local run=$1 m=$2 group=$3 url=https://$4 want=$5 nreads=$6
    local f=$P/public_data/$group/fastq/${run}_$m.fastq.gz
    mkdir -p "$(dirname "$f")"
    [[ -s "$f" && -s "$f.verified" ]] && { echo "$(date '+%F %T') $run $m already verified"; return 0; }
    local ok=0
    for attempt in 1 2 3 4 5 6 7 8; do
        if curl -fsSL --retry 10 --retry-delay 60 --retry-connrefused -C - -o "$f.part" "$url"; then ok=1; break; fi
        echo "$(date '+%F %T') $run $m attempt $attempt failed; retry in 180 s" >&2
        sleep 180
    done
    [[ $ok == 1 ]] || { echo "ERROR $run $m: download failed" >&2; return 1; }
    local got n
    got=$(md5sum "$f.part" | cut -d' ' -f1)
    if [[ "$got" != "$want" ]]; then echo "ERROR $run $m: MD5 $got, ENA $want; partial file removed" >&2; rm -f "$f.part"; return 1; fi
    n=$(( $(zcat "$f.part" | wc -l) / 4 ))
    [[ $n -eq $nreads ]] || { echo "ERROR $run $m: $n reads, ENA $nreads" >&2; return 1; }
    mv "$f.part" "$f"; echo "md5 $got reads $n $(date '+%F %T')" > "$f.verified"
    echo "$(date '+%F %T') $run $m verified: MD5 matches ENA, $n reads, $(stat -c %s "$f") bytes"
}
export -f dl_one; export P

# one line per file: run mate group url md5 nreads (largest files first)
awk -F'\t' 'NR==FNR{want[$1]=1; next} FNR==1{for(i=1;i<=NF;i++)c[$i]=i; next}
    ($c["run_accession"] in want){split($c["fastq_ftp"],u,";"); split($c["fastq_md5"],h,";");
     for(m=1;m<=2;m++) print $c["download_bytes"]"\t"$c["run_accession"]"\t"m"\t"$c["group"]"\t"u[m]"\t"h[m]"\t"$c["read_count"]}' \
    "$IN" "$TAB" | sort -k1,1nr | cut -f2- > "$P/public_data/download_list.tsv"
nf=$(wc -l < "$P/public_data/download_list.tsv")
[[ $nf -gt 0 && $nf -eq $((2 * $(awk 'NF {n++} END {print n+0}' "$IN"))) ]] || {
    echo "Expected two files per input run. Check $IN and $TAB." >&2; exit 1
}
echo "$(date '+%F %T') start: $nf files, $NCONN at a time; host $(hostname)"
tr '\t' ' ' < "$P/public_data/download_list.tsv" | xargs -P "$NCONN" -L 1 bash -ec 'set -o pipefail; dl_one "$@"' _
nv=0
while read -r run mate group rest; do
    f="$P/public_data/$group/fastq/${run}_$mate.fastq.gz"
    if [[ -s "$f" && -s "$f.verified" ]]; then nv=$((nv+1)); fi
done < "$P/public_data/download_list.tsv"
echo "$(date '+%F %T') end: $nv of $nf files verified"
[[ $nv -eq $nf ]]
