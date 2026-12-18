#!/bin/bash
# DsuzINV script 26c: obtain the FASTQ files that script 26b could not verify from ENA, from the NCBI SRA
# copy of each run on AWS (Open Data Program bucket sra-pub-run-odp), converted with fasterq-dump (sra-tools 3.1.1,
# env ../envs/sra).
#
# Reason: script 26b verified 17 of 28 files; 11 files failed the ENA MD5 check (9 of the 10 pool files, 2 of the 18
# Chengdu files) and were deleted by 26b. The cause was not found.
#
# Checks (an SRA-derived FASTQ cannot be checked against the ENA MD5, which is the MD5 of ENA's gzip file):
#  1. size of the .sra file = S3 Content-Length;  2. vdb-validate (internal checksums of the SRA archive);
#  3. read count of each mate = ENA read_count, and no unpaired-read file;
#  4. where one mate of a run was already verified from ENA, the uncompressed SRA text (same header format as ENA:
#     '@<run>.<spot> <original name>/<mate>', '+') must be identical to the uncompressed ENA file; the ENA file is kept;
#  5. otherwise the first 100,000 reads (headers, bases, qualities) must be identical to the first 100,000 reads streamed
#     from the ENA file (this also excludes binned 'SRA Lite' qualities). If ENA sends nothing after 3 tries, the file is
#     accepted on checks 1-3 and .verified says 'ENA prefix check not done'.
# Output: public_data/<group>/fastq/<run>_<mate>.fastq.gz and <file>.verified (first word 'source'), which script 26
# accepts as downloaded.
#
# Usage: scripts/26c_download_sra_aws.sh [RUN ...]   (default: each run in public_data/download_list.tsv with an
# unverified mate). Threads: $SLURM_CPUS_PER_TASK, else 4. Exit 1 unless all mates of all requested runs are verified.
set -euo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
E=/lustre/fs8/zhao_lab/scratch/lzhao/zhao/vscode_projects/suzukii/envs/sra/bin
TAB=$P/data/DsuzINV_download_candidates.tsv
LIST=$P/public_data/download_list.tsv
T=${SLURM_CPUS_PER_TASK:-4}
log() { echo "$(date '+%F %T') $*"; }

verified() { [[ -s "$1" && -s "$1.verified" ]]; }
if [[ $# -gt 0 ]]; then
    runs=("$@")
else
    [[ -s "$LIST" ]] || { echo "Run script 26b first to create $LIST" >&2; exit 1; }
    runs=()
    last=
    while read -r run mate group rest; do
        if ! verified "$P/public_data/$group/fastq/${run}_$mate.fastq.gz"; then
            if [[ $run != "${last:-}" ]]; then runs+=("$run"); last=$run; fi
        fi
    done < "$LIST"
    if (( ! ${#runs[@]} )); then log "All listed mates verified"; exit 0; fi
fi
log "start: ${#runs[@]} runs (${runs[*]}); $T threads; host $(hostname); sra-tools $($E/fasterq-dump --version 2>&1 | grep -o '[0-9]\+\.[0-9]\+\.[0-9]\+' | head -1)"

do_run() {
    local run=$1 group nreads enaurls
    [[ $run =~ ^[SED]RR[0-9]+$ ]] || { echo "Invalid accession: $run" >&2; return 1; }
    read -r group nreads enaurls < <(awk -F'\t' -v r="$run" 'NR==1{for(i=1;i<=NF;i++)c[$i]=i; next}
        $c["run_accession"]==r{print $c["group"], $c["read_count"], $c["fastq_ftp"]}' "$TAB")
    [[ -n "$group" && -n "$nreads" ]] || { echo "ERROR $run: not in $TAB" >&2; return 1; }
    local FQ=$P/public_data/$group/fastq tmp=$P/public_data/_sra_tmp/$run
    if verified "$FQ/${run}_1.fastq.gz" && verified "$FQ/${run}_2.fastq.gz"; then log "$run both mates already verified"; return 0; fi
    rm -rf "$tmp"; mkdir -p "$tmp" "$FQ"

    # 1. download the .sra file and check its size
    local url=https://sra-pub-run-odp.s3.amazonaws.com/sra/$run/$run want ok=0 attempt
    want=$(curl -fsSI --retry 5 --retry-delay 30 "$url" | awk 'tolower($1)=="content-length:"{gsub("\r",""); print $2}')
    [[ $want =~ ^[0-9]+$ ]] || { echo "ERROR $run: no Content-Length for $url" >&2; return 1; }
    for attempt in 1 2 3 4 5; do
        if curl -fsSL --retry 10 --retry-delay 30 --retry-connrefused -C - -o "$tmp/$run.sra" "$url"; then ok=1; break; fi
        echo "$(date '+%F %T') $run download attempt $attempt failed; retry in 60 s" >&2; sleep 60
    done
    [[ $ok == 1 ]] || { echo "ERROR $run: download failed" >&2; return 1; }
    [[ $(stat -c %s "$tmp/$run.sra") -eq $want ]] || { echo "ERROR $run: .sra size $(stat -c %s "$tmp/$run.sra"), S3 $want" >&2; return 1; }
    log "$run .sra downloaded: $want bytes"

    # 2. internal checksums
    "$E/vdb-validate" "$tmp/$run.sra" > "$tmp/vdb-validate.log" 2>&1 || { cat "$tmp/vdb-validate.log" >&2; echo "ERROR $run: vdb-validate failed" >&2; return 1; }
    grep -q -i "is consistent" "$tmp/vdb-validate.log" || { cat "$tmp/vdb-validate.log" >&2; echo "ERROR $run: vdb-validate did not report 'consistent'" >&2; return 1; }
    log "$run vdb-validate: $(grep -i 'is consistent' "$tmp/vdb-validate.log" | tail -1 | sed 's/^.*vdb-validate[^:]*: *//')"

    # 3. convert, with ENA's header format
    "$E/fasterq-dump" --split-3 --threads "$T" --temp "$tmp" --outdir "$tmp" \
        --seq-defline '@$ac.$si $sn/$ri' --qual-defline '+' "$tmp/$run.sra" 2> "$tmp/fasterq-dump.log" \
        || { cat "$tmp/fasterq-dump.log" >&2; echo "ERROR $run: fasterq-dump failed" >&2; return 1; }
    [[ ! -s $tmp/$run.fastq ]] || { echo "ERROR $run: fasterq-dump wrote unpaired reads ($tmp/$run.fastq)" >&2; return 1; }
    local m n f nq a b
    for m in 1 2; do
        [[ -s $tmp/${run}_$m.fastq ]] || { echo "ERROR $run: no $tmp/${run}_$m.fastq" >&2; ls -la "$tmp" >&2; return 1; }
        n=$(( $(wc -l < "$tmp/${run}_$m.fastq") / 4 ))
        [[ $n -eq $nreads ]] || { echo "ERROR $run mate $m: $n reads, ENA read_count $nreads" >&2; return 1; }
    done
    [[ $(head -1 "$tmp/${run}_1.fastq") == "@$run.1 "*"/1" ]] || { echo "ERROR $run: header '$(head -1 "$tmp/${run}_1.fastq")'" >&2; return 1; }
    nq=$(head -n 400000 "$tmp/${run}_1.fastq" | awk 'NR%4==0' | fold -w1 | sort -u | tr -d '\n')
    log "$run converted: $nreads read pairs; quality characters in the first 100,000 reads of mate 1: '$nq'"

    # 4. compare with an ENA-verified mate; 5. or compare the first 100,000 reads with ENA, then compress
    local urls k pre
    IFS=';' read -r -a urls <<< "$enaurls"
    for m in 1 2; do
        f=$FQ/${run}_$m.fastq.gz
        if verified "$f"; then
            a=$(zcat "$f" | md5sum | cut -d' ' -f1); b=$(md5sum < "$tmp/${run}_$m.fastq" | cut -d' ' -f1)
            [[ "$a" == "$b" ]] || { echo "ERROR $run mate $m: SRA text MD5 $b differs from the ENA-verified file ($a)" >&2; return 1; }
            log "$run mate $m: uncompressed SRA text identical to the ENA-verified file (MD5 $a); ENA file kept"
        else
            pre="ENA prefix check not done"
            for k in 1 2 3; do
                ( set +o pipefail; curl -fsSL --max-time 900 "https://${urls[$((m - 1))]}" 2>/dev/null | gzip -dc 2>/dev/null \
                    | head -n 400000 > "$tmp/ena_prefix_$m.fq" ) || true
                [[ $(wc -l < "$tmp/ena_prefix_$m.fq") -eq 400000 ]] && break
                echo "$(date '+%F %T') $run mate $m: ENA prefix try $k gave $(wc -l < "$tmp/ena_prefix_$m.fq") lines; retry in 60 s" >&2; sleep 60
            done
            if [[ $(wc -l < "$tmp/ena_prefix_$m.fq") -eq 400000 ]]; then
                cmp -s "$tmp/ena_prefix_$m.fq" <(head -n 400000 "$tmp/${run}_$m.fastq") \
                    || { echo "ERROR $run mate $m: first 100,000 reads differ from ENA" >&2; return 1; }
                pre="first 100,000 reads identical to ENA"
            fi
            log "$run mate $m: $pre"
            b=$(md5sum < "$tmp/${run}_$m.fastq" | cut -d' ' -f1)
            "$E/pigz" -p "$T" -c "$tmp/${run}_$m.fastq" > "$f.part"
            [[ $(zcat "$f.part" | md5sum | cut -d' ' -f1) == "$b" ]] || { echo "ERROR $run mate $m: gzip round trip differs" >&2; return 1; }
            mv "$f.part" "$f"
            echo "source NCBI-SRA-AWS $url sra_bytes $want vdb-validate consistent; fasterq-dump 3.1.1 (ENA header format); reads $nreads; $pre; uncompressed md5 $b; gz md5 $(md5sum < "$f" | cut -d' ' -f1); $(date '+%F %T')" > "$f.verified"
            log "$run mate $m verified from SRA: $nreads reads, $(stat -c %s "$f") bytes"
        fi
    done
    rm -rf "$tmp"
}

nfail=0
for r in "${runs[@]}"; do
    # Run separately so errexit remains active inside do_run.
    set +e
    ( set -e; do_run "$r" )
    rc=$?
    set -e
    if (( rc != 0 )); then nfail=$((nfail + 1)); fi
done
rmdir "$P/public_data/_sra_tmp" 2>/dev/null || true
log "end: ${#runs[@]} runs, $nfail failed"
[[ $nfail -eq 0 ]]
