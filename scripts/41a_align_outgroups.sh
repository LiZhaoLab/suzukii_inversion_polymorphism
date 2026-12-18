#!/bin/bash
# DsuzINV script 41a: whole-genome alignment of each outgroup assembly (query) to IsoJpt1.0 (target),
# with base-level alignment and the cs tag, so that the outgroup base at each IsoJpt1.0 position can be read
# (ancestral alleles for plan D6; also usable for D1). minimap2 2.30-r1287 (asato popgen env), -x asm20 -c --cs
# --secondary=no. Outgroups: D. subpulchrella RU_Dsub_v1.1 (GCF_014743375.2), D. biarmipes RU_DBia_V1.1
# (GCF_025231255.1). Output: asm/outgroup/IsoJpt_tgt_<NAME>.paf.gz
set -euo pipefail
unset LD_LIBRARY_PATH
P=/lustre/fs8/home/lzhao/vscode_projects/suzukii/Dsuz_inversions
MM=/ru-auth/local/home/asato/scratch/conda_envs/popgen/bin/minimap2
ISO=$P/data/ref/IsoJpt1.0.fa
T=${CPUS:-2}
declare -A A=( [Dsub]=/ru-auth/local/home/asato/scratch/genome/Dsub_v1.1/GCF_014743375.2_RU_Dsub_v1.1_genomic.fna
               [Dbia]=/ru-auth/local/home/asato/scratch/genome/Dbia/GCF_025231255.1_RU_DBia_V1.1_genomic.fna )
for name in Dsub Dbia; do
    out=$P/asm/outgroup/IsoJpt_tgt_$name.paf.gz
    [[ -s $out ]] && { echo "$out exists"; continue; }
    $MM -x asm20 -c --cs -t "$T" --secondary=no "$ISO" "${A[$name]}" 2> "$P/asm/outgroup/IsoJpt_tgt_$name.log" | gzip > "$out.tmp"
    mv "$out.tmp" "$out"; echo "$(date '+%F %T') $name done: $(zcat $out | wc -l) alignments"
done
