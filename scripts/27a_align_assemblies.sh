#!/bin/bash
# DsuzINV script 27a: align IsoJpt1.0 (query) to each newly downloaded public assembly (target) with
# minimap2 2.30 asm5 --secondary=no, the same command as for RU_1.0 in sv_dsuz/asm (script 02). Output: asm/IsoJpt_vs_<NAME>.paf
set -euo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
MM=/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/minimap2
ISO=/ru-auth/local/home/asato/scratch/genome/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.fna
T=${CPUS:-2}
declare -A A=( [Yantai]=GCA_050084665.1 [UKpri]=GCA_986694505.1 [UKalt]=GCA_986694565.1 [Romania]=GCA_037074645.2 )
for name in Yantai UKpri UKalt Romania; do
    acc=${A[$name]}
    fa=$(ls $P/public_data/A_assemblies/$acc/ncbi_dataset/data/$acc/*.fna)
    out=$P/asm/IsoJpt_vs_$name.paf
    [[ -s $out ]] && { echo "$out exists"; continue; }
    $MM -x asm5 -t "$T" --secondary=no "$fa" "$ISO" > "$out.tmp" 2> "$P/asm/IsoJpt_vs_$name.log"
    mv "$out.tmp" "$out"; echo "$(date '+%F %T') $name ($acc) done: $(wc -l < $out) alignments"
done
