#!/bin/bash
# DsuzINV script 01: finish the steps of scripts_upstream/127_dsuz_inversions.sbatch that
# its 8-h limit stopped. Finished there and reused here: Delly discovery in JP-Sap, JP-Sap2, JP-Tok; HiFi BAM;
# assembly alignments. Not finished: JP-Kan discovery (split-read assembly took 7 h 38 min; killed in annotation).
# Same Delly options as script 127.
#   A. JP-Kan inversion discovery (one thread; no time pressure).
#   B. In parallel, early result: merge the discovery sites of JP-Sap, JP-Sap2 and JP-Tok (all merge filters off),
#      genotype them jointly in all four pool BAMs (JP-Kan included) and in the HiFi BAM.  -> *3pool* files
#   C. After A: merge the sites of all four pools, genotype jointly in the four pools and in the HiFi BAM.
#      -> geno.inv.{bcf,tsv}, sites.inv.bcf, pb/IsoJap_hifi.geno_poolsites.inv.bcf (file names of script 127)
# Earlier JP-Kan log kept as delly_JP-Kan.log; the new one is delly_JP-Kan.rerun.log.
#SBATCH -J DsuzINV_geno
#SBATCH -p zhao_a
#SBATCH -A zhao_condo_bank
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 3-00:00:00
#SBATCH -o /ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/01_finish_geno.%j.out
#SBATCH -e /ru-auth/local/home/lzhao/vscode_projects/suzukii/Dsuz_inversions/logs/01_finish_geno.%j.err
set -euo pipefail
unset LD_LIBRARY_PATH
P=/ru-auth/local/home/lzhao/vscode_projects/suzukii
SV=$P/envs/sv/bin                       # delly 1.7.3, bcftools 1.25
G=/ru-auth/local/home/asato/scratch/genome
REF=$G/Dsuz_IsoJpt1.0/GCF_043229965.1_CBGP_Dsuzu_IsoJpt1.0_genomic.fna
BAMDIR=/ru-auth/local/home/asato/scratch/population_polymorphism/reanalysis_20260821/bam_rmdup
POOLS="JP-Kan JP-Sap JP-Sap2 JP-Tok"     # BAM order of the joint genotyping (as in script 127)
O=/ru-auth/local/home/lzhao/Data_scratch/zhao/suzukii_QC/sv_dsuz
HIFI=$O/pb/IsoJap_hifi.bam
QF='%CHROM\t%POS\t%INFO/END\t%ID\t%FILTER\t%INFO/CT\t%INFO/PE\t%INFO/SR\t%INFO/PRECISE\t%QUAL[\t%DR\t%DV\t%RR\t%RV]\n'
cd $O
echo "$(date) start on $(hostname); $($SV/delly --version 2>&1 | head -1); $($SV/bcftools --version | head -1)"
for p in $POOLS; do test -s $BAMDIR/$p.rmdup.bam.bai; done
for p in JP-Sap JP-Sap2 JP-Tok; do test -s $O/$p.inv.bcf.csi; done
test -s $HIFI.bai
for f in JP-Kan.inv.bcf sites.inv.bcf geno.inv.bcf sites3pool.inv.bcf geno3pool.inv.bcf; do test ! -e $O/$f; done

genotype () {   # $1 = sites BCF, $2 = output prefix, $3 = HiFi output BCF
  $SV/delly call -t INV -q 20 -h 4 -g $REF -v $1 -o $2.inv.bcf \
    $(for p in $POOLS; do echo $BAMDIR/$p.rmdup.bam; done) > $2.log 2>&1
  $SV/bcftools index -f $2.inv.bcf
  $SV/bcftools query -H -f "$QF" $2.inv.bcf > $2.inv.tsv
  echo "$(date) $2: pool genotyping done, $(($(wc -l < $2.inv.tsv) - 1)) sites"
  $SV/delly lr -y pb -t INV -q 20 -g $REF -v $1 -o $3 $HIFI > ${3%.bcf}.log 2>&1
  echo "$(date) $2: HiFi genotyping done"
}

# --- A. JP-Kan discovery (background) ---
$SV/delly call -t INV -q 20 -h 1 -g $REF -o $O/JP-Kan.inv.bcf $BAMDIR/JP-Kan.rmdup.bam > $O/delly_JP-Kan.rerun.log 2>&1 &
pidA=$!

# --- B. three-pool sites, genotyped in all four pools and the HiFi BAM (background) ---
(
  $SV/delly merge -y 0 -a 0 -v 1 -m 0 -n 500000000 -b 1000 -r 0.8 -o $O/sites3pool.inv.bcf \
    $O/JP-Sap.inv.bcf $O/JP-Sap2.inv.bcf $O/JP-Tok.inv.bcf > $O/delly_merge3pool.log 2>&1
  echo "$(date) B: three-pool merge done, $($SV/bcftools view -H $O/sites3pool.inv.bcf | wc -l) sites"
  genotype $O/sites3pool.inv.bcf $O/geno3pool $O/pb/IsoJap_hifi.geno_sites3pool.inv.bcf
) &
pidB=$!

wait $pidA
echo "$(date) A: JP-Kan discovery done, $($SV/bcftools view -H $O/JP-Kan.inv.bcf | wc -l) calls"

# --- C. four-pool sites (script 127 design) ---
$SV/delly merge -y 0 -a 0 -v 1 -m 0 -n 500000000 -b 1000 -r 0.8 -o $O/sites.inv.bcf \
  $(for p in $POOLS; do echo $O/$p.inv.bcf; done) > $O/delly_merge.log 2>&1
echo "$(date) C: four-pool merge done, $($SV/bcftools view -H $O/sites.inv.bcf | wc -l) sites"
wait $pidB     # B uses 4 threads; finish it before C starts its own 4-thread genotyping
genotype $O/sites.inv.bcf $O/geno $O/pb/IsoJap_hifi.geno_poolsites.inv.bcf
rmdir $O/tmp 2> /dev/null || true
echo "$(date) FINAL: PASS"
