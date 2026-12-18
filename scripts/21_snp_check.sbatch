#!/bin/bash
#SBATCH --job-name=dsuzinv_snp_check
#SBATCH --partition=zhao_a
#SBATCH --account=zhao_condo_bank
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=3:00:00
#SBATCH --output=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/21_snp_check.%j.out
#SBATCH --error=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/21_snp_check.%j.err
#
# DsuzINV script 21: SNP-based check of the inversion genotypes, diagnostic SNPs, 83.5-Mb region and
# relatedness, as one job: script 19 (bcftools extraction of six regions in parallel, about 10 min) then script 20
# (Python analysis). Outputs: genotypes/snp/*.dos.gz,
# results/DsuzINV_snp_{check.log,windows.tsv,pcs.tsv,scores.tsv}, results/DsuzINV_king_pairs.tsv.
set -uo pipefail
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
cd "$P" || exit 1
echo "[$(date '+%F %T')] start on $(hostname); job ${SLURM_JOB_ID:-none}"
scripts/19_extract_snp_dosages.sh ALL || { echo "ERROR: extraction failed"; exit 1; }
for r in inv_2R inv_X inv_3R70 inv_3R83 ctl_2L ctl_3L; do
    [[ -s genotypes/snp/$r.dos.gz ]] || { echo "ERROR: missing genotypes/snp/$r.dos.gz"; exit 1; }
done
echo "[$(date '+%F %T')] extraction done"
/ru-auth/local/home/lzhao/anaconda3/envs/jupyter-ml/bin/python scripts/20_snp_inversion_check.py || { echo "ERROR: script 20 failed"; exit 1; }
echo "[$(date '+%F %T')] done"
