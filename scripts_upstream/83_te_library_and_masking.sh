#!/bin/bash
# Shared TE library and annotation (runs after EDTA, script 81).
# 1. Shared library: the EDTA libraries of both species are pooled and clustered with cd-hit-est
#    (80% identity over 80% of the shorter sequence, the 80-80 rule of Wicker et al. 2007). One
#    library for both species avoids the bias of annotating one species with the other's library.
#    Sequences are renamed TE00001... (TEMP2 writes per-TE files, so names must not contain '/');
#    lib/shared.te.tsv maps each ID to its EDTA name, class and the species in its cluster.
# 2. RepeatMasker 4.1.1 (rmblast) on both genomes for the junction analyses.
set -euo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii
E=/ru-auth/local/home/lzhao/anaconda3/envs/EDTA
export PATH=$E/bin:$P/envs/te/bin:/usr/bin:/bin   # EDTA env first: RepeatMasker, cd-hit-est and their perl
TE=/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/te
L=$TE/lib
mkdir -p "$L"
cd "$L"
for sp in Dsub Dsuz; do
  f=$TE/edta/$sp/$sp.fa.mod.EDTA.TElib.fa
  [ -s $f ] || { echo "missing $f"; exit 1; }
  sed "s/^>/>${sp}__/" $f
done > all.edta.fa
cd-hit-est -i all.edta.fa -o shared.cdhit.fa -c 0.8 -aS 0.8 -G 0 -n 5 -g 1 -d 0 -T 16 -M 32000 > cdhit.log
python3 - <<'EOF'
import re
clu, cur = {}, None
for line in open('shared.cdhit.fa.clstr'):
    if line.startswith('>Cluster'):
        cur = []
        clu[len(clu)] = cur
    else:
        name = re.search(r'>(.+?)\.\.\.', line).group(1)
        cur.append((name, line.rstrip().endswith('*')))
rep2sp = {}
for members in clu.values():
    rep = [n for n, r in members if r][0]
    rep2sp[rep] = ','.join(sorted({n.split('__')[0] for n, _ in members}))
with open('shared.te.fa', 'w') as fa, open('shared.te.tsv', 'w') as tsv:
    tsv.write('id\tedta_name\tclass\tspecies_in_cluster\tlength\n')
    name, seq, n = None, [], 0
    def flush():
        global n
        if name is None:
            return
        n += 1
        i = f'TE{n:05d}'
        cls = name.split('#')[1] if '#' in name else 'unknown'
        s = ''.join(seq)
        fa.write(f'>{i}\n{s}\n')
        tsv.write(f'{i}\t{name}\t{cls}\t{rep2sp[name]}\t{len(s)}\n')
    for line in open('shared.cdhit.fa'):
        if line.startswith('>'):
            flush()
            name, seq = line[1:].split()[0], []
        else:
            seq.append(line.strip())
    flush()
print('shared library sequences', n)
EOF
# 2. genomes, in parallel (RepeatMasker -pa 8 runs 8 rmblast batches of 4 threads each)
pids=()
for sp in Dsub Dsuz; do
  ( mkdir -p rm_$sp
    RepeatMasker -e rmblast -pa 8 -lib shared.te.fa -nolow -no_is -norna -gff \
      -dir rm_$sp $TE/ref/$sp.fa > rm_$sp.log 2>&1
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
