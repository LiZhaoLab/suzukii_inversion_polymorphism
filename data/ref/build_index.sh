#!/bin/bash
# bwa-mem2 2.2.1 indexes for the Lewald et al. realignment (DsuzINV)
set -euo pipefail
cd "$(dirname "$0")"
E=${ALIGN_BIN:-../../../envs/align/bin}
"$E/bwa-mem2" index RU_1.0_plusMT.fa > index_RU_1.0_plusMT.log 2>&1 &
ru_pid=$!
"$E/bwa-mem2" index IsoJpt1.0.fa     > index_IsoJpt1.0.log 2>&1 &
iso_pid=$!
status=0
wait "$ru_pid" || status=1
wait "$iso_pid" || status=1
if (( status )); then echo "Indexing failed; check index_*.log" >&2; exit 1; fi
echo "indexes done $(date)"
