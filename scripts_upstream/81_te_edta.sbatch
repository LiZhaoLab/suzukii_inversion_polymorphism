#!/bin/bash
# Independent TE library for each reference genome with EDTA 2.0.1 (Ou et al. 2019).
# EDTA finds LTR retrotransposons (LTRharvest, LTR_FINDER, LTR_retriever), TIR elements
# (TIR-Learner) and Helitrons (HelitronScanner) by structure; --sensitive 1 adds RepeatModeler
# families for the remaining repeats (for example LINEs); --cds removes gene-derived sequences;
# --anno 1 annotates the genome with the species' own library.
# Inputs: $TE/ref/{sp}.fa and {sp}.cds.fa (scripts/80_te_prepare_refs.py). Output: $TE/edta/{sp}/
#SBATCH -J suzQC_edta
#SBATCH -p zhao_a
#SBATCH -A zhao_condo_bank
#SBATCH --array=0-1%2
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 4-00:00:00
#SBATCH -o /ru-auth/local/home/lzhao/vscode_projects/suzukii/logs/edta_%A_%a.out
set -euo pipefail
unset LD_LIBRARY_PATH
SPS=(Dsub Dsuz)
sp=${SPS[$SLURM_ARRAY_TASK_ID]}
E=/ru-auth/local/home/lzhao/anaconda3/envs/EDTA
export PATH=$E/bin:/usr/bin:/bin
TE=/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/te
W=$TE/edta/$sp
mkdir -p $W && cd $W
ln -sf $TE/ref/$sp.fa $sp.fa
ln -sf $TE/ref/$sp.cds.fa $sp.cds.fa
echo "$(date) start EDTA $sp on $(hostname)"
perl $E/bin/EDTA.pl --genome $sp.fa --cds $sp.cds.fa --species others --sensitive 1 --anno 1 \
  --threads $SLURM_CPUS_PER_TASK
echo "$(date) done"
ls -la $W
