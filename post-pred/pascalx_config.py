## PascalX parameters
window = 50000 # default 50k
maf = 0.01 # default 0.05
gpu = True
n_cpu = 8 # 8 on brynhild, 4 on kriemhild


## Directories
refpanel_dir = '/NVME/decrypted/scratch/uk10k_hg19/uk10k' # UK 10K
genome_dir = '/NVME/scratch/olga/data/reference/pascal/GRCh38_protein_coding_lincRNA.txt'
gwas_dir = '/NVME/scratch/olga/data/gwas-stats/age-delta/'
# pathway_file = '/NVME/scratch/pathways/msigdb.v7.2.symbols.gmt' # too large
# pathway_file = '/NVME/scratch/pathways/c2.cp.reactome.v7.2.symbols.gmt' # smaller set
pathway_file = '/NVME/scratch/pathways/c5.go.mf.v7.2.symbols.gmt' # intermediate sets (bp, cc, mf from GO)
pathway_ncol = 0 # 0 if downloaded from msigdb, 1 from reactome website
out_dir = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/'
plot_dir = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/pascalx/'
keepfile = None # for UK10K


## List of phenotypes
gwas = ['age_delta', 'F_ageDelta', 'M_ageDelta']
gwas_pfx = ''
gwas_sfx = '_delta_cole__sumstats.tsv'

## rscol, pcol and delimiter in GWAS files
rscol = 'SNP'
pcol = 'P'
delim = '\t'


## Optional output suffix (e.g. for ranked p), must start with "__" (double underscore)
out_sfx = ''


