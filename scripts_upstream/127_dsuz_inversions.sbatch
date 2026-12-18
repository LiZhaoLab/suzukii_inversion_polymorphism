#!/bin/bash
# Script 127: breakpoint tests for the nine D. suzukii candidate inversion regions of the
# frequency scan (INV document, approach 3; results/INV_cluster_summary.log). One bundled job.
# 1. Delly 1.7.3 inversion discovery (-t INV, PE mapping quality >= 20) in each of the four D. suzukii pool BAMs
#    (duplicate-removed BAMs of Sato et al., mapped to CBGP_Dsuzu_IsoJpt1.0); sites merged with all delly merge filters
#    off (as in script 109: defaults remove SVs > 1 Mb and ALT fraction < 0.15), then genotyped jointly in the
#    four BAMs, so every site has read counts in every pool.
# 2. PacBio HiFi reads of the assembly line (SRR29552229, BioSample SAMN42048497 "IsoJap isofemale Line",
#    BioProject PRJNA1032894 of the IsoJpt1.0 assembly): .sra from the NCBI S3 mirror (ENA FTP gave ~0.1 MB/s),
#    fasterq-dump, minimap2 -ax map-hifi -Y to IsoJpt1.0, sorted BAM. Delly lr (-y pb) inversion discovery in this
#    BAM, and long-read genotyping of the merged pool sites.
#    Identity check: variant calls in 2 Mb of 2L. If these reads come from the line that was assembled, sites
#    where all reads differ from the assembly (homozygous ALT) should be near zero; a different line gives many.
# 3. Assembly alignments (minimap2 2.30, primary only): IsoJpt1.0 (query) against Dsuz_RU_1.0 (asm5, same
#    species), RU_Dsub_v1.1 (asm20) and RU_DBia_V1.1 (asm20). Collinear segments and breakpoints: script 128.
#SBATCH -J suzQC_dsuzinv
#SBATCH -p zhao_a
#SBATCH -A zhao_condo_bank
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 08:00:00
#SBATCH -o /ru-auth/local/home/lzhao/vscode_projects/suzukii/logs/127_dsuz_inv.%j.out
#SBATCH -e /ru-auth/local/home/lzhao/vscode_projects/suzukii/logs/127_dsuz_inv.%j.err
set -euo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii
SV=$P/envs/sv/bin                       # delly 1.7.3, bcftools
ST=$P/envs/te/bin/samtools              # samtools 1.21
MM=/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/minimap2   # 2.30
SRA=/ru-auth/local/home/lzhao/anaconda3/envs/kmer-jellyfish-env/bin    # sra-tools 3.1.1
G=/ru-auth/local/home/asato/scratch/genome
REF=$G/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.fna  # reference of the pool BAMs
BAMDIR=/ru-auth/local/home/asato/scratch/population_polymorphism/reanalysis_20260821/bam_rmdup
POOLS="JP-Kan JP-Sap JP-Sap2 JP-Tok"
O=/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/sv_dsuz
RUN=SRR29552229
SRA_URL=https://sra-pub-run-odp.s3.amazonaws.com/sra/$RUN/$RUN
SRA_BYTES=11191147116                    # Content-Length of the S3 object 
N_READS=743798                           # ENA read_count
mkdir -p $O/tmp $O/pb $O/asm
cd $O
echo "$(date) start on $(hostname); $($SV/delly --version 2>&1 | head -1); minimap2 $($MM --version)"
for p in $POOLS; do test -s $BAMDIR/$p.rmdup.bam.bai; done
test -s $REF.fai

# --- 1a. Delly discovery in each pool (background, one thread each) ---
pids=()
for p in $POOLS; do
  $SV/delly call -t INV -q 20 -h 1 -g $REF -o $O/$p.inv.bcf $BAMDIR/$p.rmdup.bam > $O/delly_$p.log 2>&1 &
  pids+=($!)
done

# --- 3. Assembly alignments (background, sequential, 6 threads) ---
(
  for t in RU1:$G/Dsuz_RU_1.0/GCF_037355615.1_Dsuz_RU_1.0_genomic.fna:asm5 \
           Dsub:$G/Dsub_v1.1/GCF_014743375.2_RU_Dsub_v1.1_genomic.fna:asm20 \
           Dbia:$G/Dbia/GCF_025231255.1_RU_DBia_V1.1_genomic.fna:asm20; do
    IFS=: read -r name fa preset <<< "$t"
    $MM -x $preset -t 6 --secondary=no $fa $REF > $O/asm/IsoJpt_vs_${name}.paf 2> $O/asm/IsoJpt_vs_${name}.log
    echo "$(date) asm $name: $(wc -l < $O/asm/IsoJpt_vs_${name}.paf) PAF lines"
  done
) &
pid_asm=$!

# --- 2. PacBio HiFi reads of the assembly line ---
curl -sS --retry 5 -o $O/pb/$RUN.sra $SRA_URL
test "$(stat -c %s $O/pb/$RUN.sra)" -eq $SRA_BYTES
echo "$(date) .sra downloaded"
$SRA/fasterq-dump -e 6 -t $O/tmp -o $O/pb/$RUN.fastq $O/pb/$RUN.sra > $O/pb/fasterq.log 2>&1
n=$(( $(wc -l < $O/pb/$RUN.fastq) / 4 ))
echo "$(date) fastq reads: $n"; test $n -eq $N_READS
$MM -ax map-hifi -t 20 -Y -R '@RG\tID:IsoJap\tSM:IsoJap' $REF $O/pb/$RUN.fastq 2> $O/pb/minimap2.log | \
  $ST sort -@ 4 -m 2G -T $O/tmp/pb -o $O/pb/IsoJap_hifi.bam -
$ST index $O/pb/IsoJap_hifi.bam
$ST flagstat $O/pb/IsoJap_hifi.bam > $O/pb/IsoJap_hifi.flagstat
grep -q "^$N_READS + 0 primary$" $O/pb/IsoJap_hifi.flagstat
rm -f $O/pb/$RUN.fastq $O/pb/$RUN.sra      # the BAM keeps every read (unmapped included); .sra re-downloads in minutes
echo "$(date) HiFi BAM done"; cat $O/pb/IsoJap_hifi.flagstat

# identity check of the read source against the assembly (2 Mb of 2L)
$SV/bcftools mpileup -B -q 20 -Q 20 -a AD,DP -r NC_092080.1:5000001-7000000 -f $REF $O/pb/IsoJap_hifi.bam 2> /dev/null | \
  $SV/bcftools call -mv -Oz -o $O/pb/identity_2L_5-7Mb.vcf.gz 2> /dev/null
echo "identity check, 2L 5-7 Mb, genotype counts (QUAL >= 30):"
$SV/bcftools view -i 'QUAL>=30' $O/pb/identity_2L_5-7Mb.vcf.gz | $SV/bcftools query -f '[%GT]\n' | sort | uniq -c

# Delly long-read inversion discovery in the HiFi BAM
$SV/delly lr -y pb -t INV -q 20 -g $REF -o $O/pb/IsoJap_hifi.inv.bcf $O/pb/IsoJap_hifi.bam > $O/pb/delly_lr.log 2>&1
echo "$(date) delly lr discovery done"

# --- 1b. merge pool sites, genotype in the four pools and in the HiFi BAM ---
for i in "${!pids[@]}"; do wait ${pids[$i]}; done
echo "$(date) pool discovery done"
$SV/delly merge -y 0 -a 0 -v 1 -m 0 -n 500000000 -b 1000 -r 0.8 -o $O/sites.inv.bcf \
  $(for p in $POOLS; do echo $O/$p.inv.bcf; done) > $O/delly_merge.log 2>&1
$SV/delly call -t INV -q 20 -h 4 -g $REF -v $O/sites.inv.bcf -o $O/geno.inv.bcf \
  $(for p in $POOLS; do echo $BAMDIR/$p.rmdup.bam; done) > $O/delly_geno.log 2>&1
$SV/bcftools index -f $O/geno.inv.bcf
$SV/bcftools query -H -f '%CHROM\t%POS\t%INFO/END\t%ID\t%FILTER\t%INFO/CT\t%INFO/PE\t%INFO/SR\t%INFO/PRECISE\t%QUAL[\t%DR\t%DV\t%RR\t%RV]\n' \
  $O/geno.inv.bcf > $O/geno.inv.tsv
$SV/delly lr -y pb -t INV -q 20 -g $REF -v $O/sites.inv.bcf -o $O/pb/IsoJap_hifi.geno_poolsites.inv.bcf \
  $O/pb/IsoJap_hifi.bam > $O/pb/delly_lr_geno.log 2>&1
echo "$(date) genotyping done; pool sites: $(($(wc -l < $O/geno.inv.tsv) - 1))"

wait $pid_asm
rmdir "$O/tmp" 2>/dev/null || true
echo "$(date) FINAL: PASS"
