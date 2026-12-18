#!/bin/bash
#SBATCH --job-name=dsuzinv_geno_analyse
#SBATCH --partition=zhao_a
#SBATCH --account=zhao_condo_bank
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --time=3:00:00
#SBATCH --output=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/17_geno_analyse.%j.out
#SBATCH --error=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/17_geno_analyse.%j.err
#
# DsuzINV script 17: finish the single-fly inversion genotyping and run the analyses that depend on it,
# as one bundled job (all steps together take well under 1 h).
#   A. script 13 (Delly genotyping of the six junction sites, IsoJpt1.0 BAMs) for every fly without a complete output
#      (a .inv3.tsv with 6 lines); 8 flies at a time; one retry for failures.
#   B. check: 216 complete outputs.
#   C. script 14 (genotype calls and arrangement frequencies; pairs, then pairs + split reads as sensitivity analysis)
#   D. script 15 (direct junction-pair counts, Delly comparison, spanning-pair calibration; all 216 flies)
#   E. script 16 (chromosome 3 83.5-Mb inversion in RU_1.0 coordinates; known-inversion comparison with all flies)
# Require all flies before analysis. Report any downstream failures in the exit status.
# Outputs: genotypes/IsoJpt1.0/, results/DsuzINV_{lewald_genotypes,lewald_frequencies,junction_pairs,
# breakpoint_spanning_calibration,inv83_RU1}*; this log.

set -uo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
PY=/ru-auth/local/home/lzhao/anaconda3/envs/jupyter-ml/bin/python
cd "$P" || exit 1
T=${SLURM_CPUS_PER_TASK:-8}
status=0
step() { echo "[$(date '+%F %T')] $*"; }

complete() { [[ -s genotypes/IsoJpt1.0/$1.inv3.tsv && $(wc -l < genotypes/IsoJpt1.0/$1.inv3.tsv) -eq 6 ]]; }
missing() { while read -r f || [[ -n $f ]]; do complete "$f" || echo "$f"; done < genotypes/flies_all.txt; }

[[ -s genotypes/flies_all.txt ]] || { echo "Missing fly list" >&2; exit 1; }
awk '!/^SRR[0-9]+$/ || seen[$0]++ {bad=1} END {exit (bad || NR != 216)}' genotypes/flies_all.txt || {
    echo "Expected 216 distinct flies" >&2; exit 1
}
step "start on $(hostname); job ${SLURM_JOB_ID:-none}; $T CPUs"
for attempt in 1 2; do
    mapfile -t todo < <(missing)
    step "A. genotyping attempt $attempt: ${#todo[@]} flies without complete output"
    [[ ${#todo[@]} -eq 0 ]] && break
    printf '%s\n' "${todo[@]}" | xargs -P "$T" -I{} bash -c \
        'scripts/13_genotype_junctions_delly.sh "$1" || echo "FAILED $1 (attempt $2)"' _ {} "$attempt" \
        >> logs/13_genotype_all.log 2>&1
done
mapfile -t todo < <(missing)
n_done=$(( $(wc -l < genotypes/flies_all.txt) - ${#todo[@]} ))
step "B. complete genotype outputs: $n_done of $(wc -l < genotypes/flies_all.txt)"
if [[ ${#todo[@]} -gt 0 ]]; then
    echo "ERROR: still missing: ${todo[*]}" >&2; exit 1
fi

for s in "scripts/14_call_inversion_genotypes.py" "scripts/14_call_inversion_genotypes.py --reads pairs+split" \
         "scripts/15_count_junction_pairs.py" "scripts/16_inv83_RU1_pairs.py"; do
    step "run $s"
    # shellcheck disable=SC2086
    if ! $PY $s; then echo "ERROR: $s failed"; status=1; fi
done
step "end; exit status $status"
exit $status
