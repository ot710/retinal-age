## PascalX parameters
window = 50000 # default 50k
maf = 0.05 # default 0.05
gpu = True
n_cpu = 8 # 8 on brynhild, 4 on kriemhild


## Directories
refpanel_dir = '/NVME/decrypted/scratch/uk10k_hg19/uk10k' # UK 10K for UKB
# genome_dir = '/NVME/scratch/olga/data/reference/pascal/pascalx_annotation.txt' # UKB
genome_dir = '/NVME/scratch/olga/data/reference/pascal/GRCh37_protein_coding_lincRNA.txt' # Rotterdam replication

# gwas_dir = '/HDD/data/olga/gwas-sumstats/retinal-age-gap/UKB/' # UKB
gwas_dir = '/HDD/data/olga/gwas-sumstats/retinal-age-gap/RS_combined/' # Rotterdam replication

pathway_file = '/NVME/scratch/pathways/msigdb.v7.2.symbols.gmt' # large set
# pathway_file = '/NVME/scratch/pathways/c2.cp.reactome.v7.2.symbols.gmt' # smaller set
# pathway_file = '/NVME/scratch/pathways/c5.go.bp.v7.2.symbols.gmt' # intermediate sets (bp, cc, mf from GO)
pathway_ncol = 0 # 0 if downloaded from msigdb, 1 from reactome website (column with the name of the module)

# out_dir = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/' # UKB
out_dir = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/RS/' # Rotterdam replication

# plot_dir = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/pascalx/'
plot_dir = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/pascalx/RS/' # Rotterdam replication

keepfile = None # for UK10K


## List of phenotypes (UKB)
# gwas = ['age_delta', 'age_deltaF', 'age_deltaM']
# gwas_pfx = ''
# gwas_sfx = '_delta_cole__sumstats.tsv'

# Rotterdam replication
gwas = ['rag']
gwas_pfx = 'meta_'
gwas_sfx = '2_with_rsid_full.txt'

## rscol, pcol and delimiter in GWAS files (UKB)
# rscol = 'SNP'
# pcol = 'P'
# delim = '\t'

# Rotterdam replication
rscol = 'RSID'
pcol = 'P-value'
delim = ' '


## Optional output suffix (e.g. for ranked p), must start with "__" (double underscore)
out_sfx = ''