#!/bin/bash
#SBATCH -J dsuzinv_hifiasm
#SBATCH -p zhao_a
#SBATCH -A zhao_condo_bank
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 08:00:00
#SBATCH -o /ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/32_hifiasm.%j.out
#SBATCH -e /ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/32_hifiasm.%j.err
# DsuzINV script 32: whole-genome hifiasm assembly of the HiFi reads of the isofemale
# line used for IsoJpt1.0 (SRA SRR29552229; 743,798 reads, 14,699,101,574 bases, about 54x of 270 Mb), then the
# arrangement of each inversion in each assembly (plan B1, F2, F4).
#
# Why whole genome, not the reads of 2R 2-19 Mb and chromosome 3 69-89 Mb (plan B1): the derived junctions contain
# 2.6-11.9 kb of multi-copy sequence (script 29a). Selecting reads by mapping position would lose or
# misplace the reads that cross these repeats.
#
# Steps:
#  1. reads: the FASTQ was deleted; the primary records of the minimap2 BAM (IsoJap_hifi.bam, made with -Y, keeps the
#     unmapped reads) are all 743,798 SRA reads. samtools fastq -F 0x900 restores the read orientation. Check: read and
#     base counts equal the SRA run (743,798; 14,699,101,574).
#  2. hifiasm 0.25.0-r726 (official release, ychen01/VGL build), default options. Outputs: primary contigs (p_ctg) and
#     the two partly phased haplotypes (hap1, hap2). Without Hi-C or parental reads, phasing holds only within blocks,
#     so an arrangement is read from a contig that crosses a junction.
#  3. minimap2 2.30 -x asm5 --secondary=no, IsoJpt1.0 (query) to each assembly (target), as script 27a.
#  4. script 27 (--paf/--out): arrangement at the four inversions.
# hifiasm has no random seed option; the result depends on the input, the version and the options only.
#
# Test mode: REGION=<chrom:start-end> OUT=<dir> scripts/32_hifiasm_isojap.sbatch  (reads of one region; no count check;
# writes only into OUT).
set -euo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
BAM=/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/sv_dsuz/pb/IsoJap_hifi.bam
HIFIASM=/lustre/fs5/vgl/scratch/ychen01/softwares/hifiasm/hifiasm
SAM=/lustre/fs8/zhao_lab/scratch/lzhao/zhao/vscode_projects/suzukii/envs/align/bin/samtools
PIGZ=/lustre/fs8/zhao_lab/scratch/lzhao/zhao/vscode_projects/suzukii/envs/sra/bin/pigz
MM=/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/minimap2
ISO=/ru-auth/local/home/asato/scratch/genome/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.fna
PY=/ru-auth/local/home/lzhao/anaconda3/envs/jupyter-ml/bin/python
T=${SLURM_CPUS_PER_TASK:-2}
REGION=${REGION:-}
if [[ -n $REGION ]]; then
    OUT=${OUT:?test mode needs OUT}; FQ=$OUT/reads.fastq.gz; PAFDIR=$OUT; RESOUT=$OUT/arrangements
else
    OUT=$P/asm/hifiasm_IsoJap; FQ=/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/sv_dsuz/pb/SRR29552229.from_bam.fastq.gz
    PAFDIR=$P/asm; RESOUT=$P/results/DsuzINV_hifiasm_arrangements
fi
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*"; }
log "start: host $(hostname); $T threads; hifiasm $($HIFIASM --version); $($SAM --version | head -1); minimap2 $($MM --version); region '${REGION:-whole genome}'"

# 1. reads
if [[ ! -s $FQ.done ]]; then
    $SAM view -@ 4 -u -F 0x900 "$BAM" $REGION | $SAM fastq -@ 4 - 2> "$OUT/samtools_fastq.log" | $PIGZ -p 4 > "$FQ.part"
    read -r n b < <($PIGZ -dc "$FQ.part" | awk 'NR%4==2{n++; b+=length($0)} END{printf "%d %d\n", n, b}')
    if [[ -z $REGION ]]; then
        [[ $n -eq 743798 && $b -eq 14699101574 ]] || { echo "ERROR: $n reads, $b bases; SRA run has 743798, 14699101574" >&2; exit 1; }
    fi
    mv "$FQ.part" "$FQ"; echo "$n reads, $b bases; samtools fastq -F 0x900 $BAM $REGION; $(date '+%F %T')" > "$FQ.done"
fi
log "reads: $(cat "$FQ.done")"

# 2. hifiasm
if [[ ! -s $OUT/IsoJap.bp.hap2.p_ctg.gfa ]]; then
    $HIFIASM -o "$OUT/IsoJap" -t "$T" "$FQ" 2> "$OUT/hifiasm.log"
fi
for g in p_ctg hap1.p_ctg hap2.p_ctg; do
    awk '/^S/{print ">"$2; print $3}' "$OUT/IsoJap.bp.$g.gfa" > "$OUT/IsoJap.$g.fa"
    $SAM faidx "$OUT/IsoJap.$g.fa"
    log "$g: $(sort -k2,2nr "$OUT/IsoJap.$g.fa.fai" | awk '{n++; s+=$2; l[n]=$2} END{h=0; for(i=1;i<=n;i++){h+=l[i]; if(h>=s/2){printf "%d contigs, %.1f Mb, N50 %.2f Mb, largest %.2f Mb", n, s/1e6, l[i]/1e6, l[1]/1e6; exit}}}')"
done

# 3. alignments of IsoJpt1.0 to each assembly
for g in p_ctg hap1.p_ctg hap2.p_ctg; do
    paf=$PAFDIR/IsoJpt_vs_hifiasm_${g%.p_ctg}.paf
    [[ -s $paf ]] && { log "$paf exists"; continue; }
    $MM -x asm5 -t "$T" --secondary=no "$OUT/IsoJap.$g.fa" "$ISO" > "$paf.tmp" 2> "${paf%.paf}.log"
    mv "$paf.tmp" "$paf"; log "$paf: $(wc -l < "$paf") alignments"
done

# 4. arrangements
cd "$P"
$PY scripts/27_assembly_arrangements.py --out "$RESOUT" \
    --paf "hifiasm IsoJap p_ctg (primary)=$PAFDIR/IsoJpt_vs_hifiasm_p_ctg.paf" \
    --paf "hifiasm IsoJap hap1=$PAFDIR/IsoJpt_vs_hifiasm_hap1.paf" \
    --paf "hifiasm IsoJap hap2=$PAFDIR/IsoJpt_vs_hifiasm_hap2.paf"
log "end"
