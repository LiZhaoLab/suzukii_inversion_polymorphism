# Alignments and SNP calls of the 216 individually sequenced flies

Scripts 07, 09 and 19 start from alignments and SNP calls made in our laboratory before this project, from the reads of
Lewald et al. 2021 (BioProject PRJNA705744) and the RU_1.0 assembly with laboratory contig names
(`data/labref_to_RU1.0_names.tsv` gives the NCBI names).

The RU_1.0 alignment and variant-calling commands were reconstructed from BAM and VCF headers.
The trimming settings come from the historical `PopGen.sh` for GCF_013340165.1, since BAM headers do
not record trimming. Use the laboratory contig names for RU_1.0. Replace X with the run accession.
Provide the BAMs and Picard metrics under `WGS_Data_Suzukii/LabRefGenomeFiles/ProcessedFiles/X/`
and the indexed SNP file under `WGS_Data_Suzukii/LabRefGenomeFiles/LabRef/`. The adapter file
is in `WGS_Data_Suzukii/`. Run the variant-calling commands once with all 216 BAM paths in Bamlist.txt.

```bash
# per fly (X = run accession)
trimmomatic PE X_1.fastq X_2.fastq -baseout X.fastq ILLUMINACLIP:TruSeq3-PE-2.fa:2:30:10 LEADING:10 TRAILING:10 MINLEN:36
bwa-mem2 mem ../DrosophilaSuzukii.fasta -R "@RG\tID:X_ID\tSM:X" X_1P.fastq X_2P.fastq > X.sam        # bwa-mem2 2.2.1
samtools sort -O bam -o X.sorted.bam X.sam                                                         # samtools 1.19
# QC inputs required by script 10
picard CollectAlignmentSummaryMetrics -R ../DrosophilaSuzukii.fasta -I X.sorted.bam -O X.sorted.CollectAlignmentSummaryMetrics.txt
picard CollectInsertSizeMetrics -I X.sorted.bam -O X.sorted.CollectInsertSizeMetrics.txt -H X.sorted.CollectInsertSizeMetrics.pdf
picard MarkDuplicates -I X.sorted.bam -O X.nodup.bam -M X.MarkDuplicatesMetrics.txt                 # Picard 3.1.1; duplicates marked, not removed

samtools index X.nodup.bam

# all flies (bcftools 1.19)
bcftools mpileup --annotate FORMAT/AD,FORMAT/ADF,FORMAT/ADR,FORMAT/DP,FORMAT/SP,INFO/AD,INFO/ADF,INFO/ADR -Ou \
    -f DrosophilaSuzukii.fasta --bam-list Bamlist.txt | bcftools call -mv --format-fields GQ,GP -Ob -o AllVariants.vcf
bcftools norm -m - -O v -o A2.vcf AllVariants.vcf
bcftools view -i 'F_MISSING <0.1' -O v -o A3.vcf A2.vcf
rtg vcffilter -q 30 -i A3.vcf -o FinalVariants_Redo.vcf
bcftools view --types snps FinalVariants_Redo.vcf > FinalVariants_Redo_snps.vcf
bgzip FinalVariants_Redo_snps.vcf && bcftools index --tbi FinalVariants_Redo_snps.vcf.gz
```
