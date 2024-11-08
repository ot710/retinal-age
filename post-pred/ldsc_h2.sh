#! /bin/bash
# nice nohup bash ldsc_h2.sh >> ./out/ldsc_h2.out &
cd /SSD/home/olga
source activate ldsc

## Directories
ref_panel="/NVME/scratch/olga/data/reference/eur_w_ld_chr/"
ref_merge="/NVME/scratch/olga/data/reference/w_hm3.snplist"
gwas_dir="/NVME/scratch/olga/data/gwas-stats/age-delta/"
munge_dir="/NVME/scratch/olga/data/gwas-stats/ldsc_sumstats/"
out_dir="/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/ldsc/"

## Parameters
gwas=("age_delta" "F_ageDelta" "M_ageDelta")
gwas_sfx="_delta_cole__sumstats.tsv"
gwas_a1="A1"
gwas_a2="A2"
gwas_n="N"
chunksize=500000


## Make directories
mkdir -p $munge_dir
mkdir -p $out_dir

## Unzip references (keep commented after 1st run)
# tar -jxvf /NVME/scratch/olga/data/reference/eur_w_ld_chr.tar.bz2
# bunzip2 /NVME/scratch/olga/data/reference/w_hm3.snplist.bz2


## Format Data (munge sumstats)
for var in "${gwas[@]}"
do
    /SSD/home/olga/ldsc/munge_sumstats.py --sumstats $gwas_dir$var$gwas_sfx --out $munge_dir$var --merge-alleles $ref_merge --a1 $gwas_a1 --a2 $gwas_a2 --N-col $gwas_n --chunksize $chunksize
done


## Compute heritability and ldsc intercept
for var in "${gwas[@]}"
do
    /SSD/home/olga/ldsc/ldsc.py --h2 $munge_dir$var.sumstats.gz --ref-ld-chr $ref_panel --w-ld-chr $ref_panel --out $out_dir$var
done
