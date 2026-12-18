#!/bin/bash
# DsuzINV script 26: download one public paired-end run from ENA, check it, trim it, and align it to
# IsoJpt1.0 (public native-range data: Chengdu flies, group B; Chinese pools, group C).
#
# Usage: scripts/26_download_align_public.sh RUN            (RUN = run accession in the candidates table)
#   env CPUS        threads (default: SLURM_CPUS_PER_TASK, else 4)
#   env TEST_PAIRS  test mode: stream only the first N read pairs (no MD5 or read-count check; output in tests/)
#
# Input table: data/DsuzINV_download_candidates.tsv (script 19_public_data_inventory.py; ENA fastq_ftp,
# fastq_md5, read_count = read pairs).
#
# Steps
#   1. download R1 and R2 over https from ENA into public_data/<group>/fastq/ (resumable, 5 retries); check MD5 against
#      ENA; check that each file holds read_count reads. A file that passes is marked <file>.verified and not re-checked.
#   2. Trimmomatic 0.36 PE (only reads still paired are aligned, as in both earlier pipelines):
#        individual flies (group B): ILLUMINACLIP:TruSeq3-PE-2.fa:2:30:10 LEADING:10 TRAILING:10 MINLEN:36
#                                    (= Lewald et al. 2021 PopGen.sh, so the flies match the 216 Lewald flies)
#        pools (group C):            LEADING:2 TRAILING:2 SLIDINGWINDOW:20:25 MINLEN:36
#                                    (= trim_jp_fastq.sh of A. Sato, so the pools match the four Japanese pools)
#   3. bwa-mem2 2.2.1 mem (default settings) to data/ref/IsoJpt1.0.fa (same index as the 216 realigned flies), read group
#      ID = RUN, SM = sample alias -> samtools fixmate -m -> sort -> markdup (duplicates marked, not removed) -> index.
#   4. assert: primary records = 2 x trimmed pairs; quickcheck; flagstat; idxstats.
#   5. remove the trimmed FASTQ (intermediate); keep the downloaded FASTQ; write done/<RUN>.ok and summary/<RUN>.tsv.
#
# Outputs: realigned_public/IsoJpt1.0/<RUN>.bam(.bai), .flagstat.txt, .idxstats.txt, .markdup.txt, .trim.log;
#          realigned_public/summary/<RUN>.tsv
set -euo pipefail
unset LD_LIBRARY_PATH

run="${1:?give a run accession}"
[[ "$run" =~ ^[SED]RR[0-9]+$ ]] || { echo "not a run accession: $run" >&2; exit 2; }
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
E=/ru-auth/local/home/lzhao/vscode_projects/suzukii/envs/align/bin
TRIM=/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/trimmomatic
ADAPT=$P/WGS_Data_Suzukii/TruSeq3-PE-2.fa
REF=$P/data/ref/IsoJpt1.0.fa
TAB=$P/data/DsuzINV_download_candidates.tsv
T="${CPUS:-${SLURM_CPUS_PER_TASK:-4}}"

# ---- look up the run ----
row=$(awk -F'\t' -v r="$run" 'NR==1{for(i=1;i<=NF;i++)c[$i]=i; next} $c["run_accession"]==r{print $c["group"]"\t"$c["sample_type"]"\t"$c["sample_alias"]"\t"$c["fastq_ftp"]"\t"$c["fastq_md5"]"\t"$c["read_count"]"\t"$c["layout"]}' "$TAB")
[[ $(printf '%s\n' "$row" | grep -c .) -eq 1 ]] || { echo "run $run not found once in $TAB" >&2; exit 3; }
IFS=$'\t' read -r group stype alias ftp md5s nreads layout <<< "$row"
[[ "$layout" == PAIRED ]] || { echo "$run is not paired-end" >&2; exit 3; }
IFS=';' read -r url1 url2 <<< "$ftp"; IFS=';' read -r md51 md52 <<< "$md5s"
[[ -n "$url2" && -n "$md52" ]] || { echo "$run: need exactly two fastq files" >&2; exit 3; }
case "$group" in
    B) trimargs=(ILLUMINACLIP:$ADAPT:2:30:10 LEADING:10 TRAILING:10 MINLEN:36) ;;
    C|D) trimargs=(LEADING:2 TRAILING:2 SLIDINGWINDOW:20:25 MINLEN:36) ;;
    *) echo "group $group not defined in this script" >&2; exit 3 ;;
esac

if [[ -n "${TEST_PAIRS:-}" ]]; then OUT=$P/realigned_public/tests; FQ=$OUT/fastq; else OUT=$P/realigned_public; FQ=$P/public_data/$group/fastq; fi
mkdir -p "$FQ" "$OUT/IsoJpt1.0" "$OUT/summary" "$OUT/done" "$OUT/tmp"
tmp=$OUT/tmp/$run; rm -rf "$tmp"; mkdir -p "$tmp"
echo "[$(date '+%F %T')] $run ($alias, group $group, $stype) start; threads $T; host $(hostname); test pairs '${TEST_PAIRS:-none}'"
t0=$(date +%s)

# ---- 1. download and verify ----
for m in 1 2; do
    url=https://$([[ $m == 1 ]] && echo "$url1" || echo "$url2"); want=$([[ $m == 1 ]] && echo "$md51" || echo "$md52")
    f=$FQ/${run}_$m.fastq.gz
    if [[ -n "${TEST_PAIRS:-}" ]]; then
        ( set +o pipefail; curl -fsSL "$url" 2>/dev/null | gzip -dc 2>/dev/null | head -n $((4 * TEST_PAIRS)) | gzip -c > "$f" )
        nt=$(( $(zcat "$f" | wc -l) / 4 ))   # head closes the stream early, so curl and gzip end with SIGPIPE
        [[ $nt -eq $TEST_PAIRS ]] || { echo "ERROR: test download gave $nt reads" >&2; exit 4; }
        echo "  test: $f has $nt reads"
        continue
    fi
    if [[ -s "$f" && -s "$f.verified" ]]; then echo "  $f already verified"; continue; fi
    # ENA can refuse many connections that are opened at the same second: stagger the start and retry.
    [[ $m == 1 ]] && sleep $(( RANDOM % 60 ))
    ok=0
    for attempt in 1 2 3 4 5 6; do
        if curl -fsSL --retry 10 --retry-delay 30 --retry-connrefused -C - -o "$f.part" "$url"; then ok=1; break; fi
        echo "  download attempt $attempt of $url failed; retry in 120 s" >&2
        sleep 120
    done
    [[ $ok == 1 ]] || { echo "ERROR: download of $url failed 6 times" >&2; exit 4; }
    got=$(md5sum "$f.part" | cut -d' ' -f1)
    [[ "$got" == "$want" ]] || { echo "ERROR: MD5 of $f.part is $got, ENA $want" >&2; rm -f "$f.part"; exit 4; }
    n=$(( $(zcat "$f.part" | wc -l) / 4 ))
    [[ $n -eq $nreads ]] || { echo "ERROR: $f.part has $n reads, ENA read_count $nreads" >&2; exit 4; }
    mv "$f.part" "$f"; echo "md5 $got reads $n $(date '+%F %T')" > "$f.verified"
    echo "  $f: MD5 matches ENA; $n reads"
done
t1=$(date +%s)

# ---- 2. trim ----
$TRIM PE -threads "$T" -phred33 "$FQ/${run}_1.fastq.gz" "$FQ/${run}_2.fastq.gz" \
    "$tmp/R1.fq.gz" "$tmp/U1.fq.gz" "$tmp/R2.fq.gz" "$tmp/U2.fq.gz" "${trimargs[@]}" 2> "$tmp/trim.log"
tail -2 "$tmp/trim.log"
np=$(( $(zcat "$tmp/R1.fq.gz" | wc -l) / 4 ))
np2=$(( $(zcat "$tmp/R2.fq.gz" | wc -l) / 4 ))
[[ $np -eq $np2 && $np -gt 0 ]] || { echo "ERROR: trimmed R1 $np vs R2 $np2 reads" >&2; exit 5; }
t2=$(date +%s)

# ---- 3. align ----
out=$OUT/IsoJpt1.0/$run.bam
$E/bwa-mem2 mem -t "$T" -R "@RG\tID:${run}\tSM:${alias}\tLB:${run}\tPL:ILLUMINA" "$REF" "$tmp/R1.fq.gz" "$tmp/R2.fq.gz" 2> "$tmp/bwa.log" \
  | $E/samtools fixmate -m -u -@ 2 - - \
  | $E/samtools sort -u -@ "$T" -m 2G -T "$tmp/sort" - \
  | $E/samtools markdup -@ "$T" -f "$OUT/IsoJpt1.0/$run.markdup.txt" -T "$tmp/markdup" - "$out.tmp.bam"
mv "$out.tmp.bam" "$out"
$E/samtools index -@ "$T" "$out"
t3=$(date +%s)

# ---- 4. checks ----
$E/samtools quickcheck "$out"
prim=$($E/samtools view -c -F 0x900 -@ "$T" "$out")
[[ $prim -eq $((2 * np)) ]] || { echo "ERROR: $out has $prim primary records, expected $((2 * np))" >&2; exit 6; }
$E/samtools flagstat -@ "$T" "$out" > "$OUT/IsoJpt1.0/$run.flagstat.txt"
$E/samtools idxstats "$out" > "$OUT/IsoJpt1.0/$run.idxstats.txt"
cp "$tmp/trim.log" "$OUT/IsoJpt1.0/$run.trim.log"
mapped=$(awk '/primary mapped/{print $1; exit}' "$OUT/IsoJpt1.0/$run.flagstat.txt")

# ---- 5. summary ----
printf 'run\tsample\tgroup\ttype\tread_pairs_ena\tpairs_after_trim\tprimary_records\tprimary_mapped\tdownload_s\ttrim_s\talign_s\n%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$run" "$alias" "$group" "$stype" "$nreads" "$np" "$prim" "$mapped" $((t1 - t0)) $((t2 - t1)) $((t3 - t2)) > "$OUT/summary/$run.tsv"
rm -rf "$tmp"
touch "$OUT/done/$run.ok"
echo "[$(date '+%F %T')] $run done: pairs after trimming $np; primary mapped $mapped of $prim; $(( $(date +%s) - t0 )) s"
