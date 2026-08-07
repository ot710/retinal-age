'''
PascalX gene (and optionally pathway) result post-processing.

Bash commands (pixi-pascal env has python3.8):
cd /NVME/decrypted/scratch/olga/pixi-pascal
pixi shell
cd /NVME/decrypted/scratch/olga/retinal-age/post-pred
python -u pascalx_results.py
'''

import pandas as pd
import os
import pickle

FILES_TO_RENAME = {
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaF_delta_cole__gene_scores.p': 
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaF__genescorer.p',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaF_delta_cole__gene_scores_X.p':
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaF__genescorer_X.p',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaM_delta_cole__gene_scores.p': 
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaM__genescorer.p',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaM_delta_cole__gene_scores_X.p':
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaM__genescorer_X.p',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_delta_delta_cole__gene_scores.p': 
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_delta__genescorer.p'
}

FILES_TO_COMBINE = [
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaF__genescorer.p',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaF__genescorer_X.p',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaM__genescorer.p',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaM__genescorer_X.p'
]

GENESCORER_FILES = [
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_delta__genescorer.p',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaF__genescorer_results.csv',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_deltaM__genescorer_results.csv',
    '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/RS/rag__genescorer.p'
]

PATHWAY_FILES = []


def pascalx2df(file):
    with open(file, 'rb') as f:
        data = pickle.load(f)[0]
        df = pd.DataFrame(data=data, columns=['gene_name', 'pval', 'nsnps'], )
        return df


def signif_genes(df, gene_name_col='gene_name', pval_col='pval', bonf=True, thresh=None):
    # if no header in file (column names are integers), rename them
    if df.columns[0] == 0:
        df.columns = [gene_name_col, pval_col]
    if bonf:
        thresh = 0.05 / len(df)
    df.sort_values(by=pval_col, inplace=True)
    # remove 'KIAA0754' (duplicate gene name with MACF1)
    df = df[df[gene_name_col] != 'KIAA0754']
    # df.loc[df[pval_col] < thresh, gene_name_col].to_csv('/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/temp.csv', index=False)
    return df.loc[df[pval_col] < thresh, gene_name_col].tolist()


def genes2csv(genes, full_results, filename):
    df = pd.DataFrame(columns=['gene'], data=genes)
    # add pval column
    for gene in df['gene']:
        df.loc[df['gene'] == gene, 'pval'] = full_results.loc[full_results['gene_name'] == gene, 'pval'].values[0]
    df.to_csv(filename, index=False)


def signif_pathways(df, pathway_col='pathway_name', pval_col='pval', bonf=True, thresh=None):
    # if no header in file (column names are integers), rename them
    if df.columns[0] == 0:
        df.columns = [pathway_col, 'genes', 'genes_pvals', pval_col]
    if bonf:
        thresh = 0.05 / len(df)
    df.sort_values(by=pval_col, inplace=True)
    return df.loc[df[pval_col] < thresh, pathway_col].tolist()


def get_signif_pathways(pthw_file, alt_thresh=0.00005):
    if os.path.exists(pthw_file):
        if pthw_file.endswith('.txt'):
            header = None
            sep = ' '
            name_col = '0'
            pval_col = '3'
        elif pthw_file.endswith('.csv'):
            header = 0
            sep = ','
            name_col = 'pathway_name'
            pval_col = 'pval'
        print(f'Pathway file: {pthw_file}')
        df = pd.read_csv(pthw_file, sep=sep, header=header)
        print(f'Number of pathways: {len(df)}')
        print(f'{len(signif_pathways(df, name_col, pval_col))} significant pathways\n{signif_pathways(df, name_col, pval_col)}\n')
        print(f'\tWith threshold = {alt_thresh}')
        print(f'\t{len(signif_pathways(df, name_col, pval_col, bonf=False, thresh=alt_thresh))} significant pathways\n{signif_pathways(df, name_col, pval_col, bonf=False, thresh=alt_thresh)}\n')

def genescorer_results_path(path):
    return path.replace('__' + path.split('__')[-1], '__genescorer_results.csv')


if FILES_TO_RENAME:
    for old_path, new_path in FILES_TO_RENAME.items():
        if os.path.exists(old_path):
            os.rename(old_path, new_path)

if FILES_TO_COMBINE:
    # Concatenate autosomes and X and save to csv
    for x_file in [f for f in FILES_TO_COMBINE if f.endswith('_X.p')]:
        base_file = x_file.replace('_X.p', '.p')
        df = pd.concat([pascalx2df(base_file), pascalx2df(x_file)], ignore_index=True)
        out_csv = genescorer_results_path(base_file)
        df.to_csv(out_csv, index=False)

for i, file in enumerate(GENESCORER_FILES):
    if file.endswith('.p'):
        # first format and save to csv
        df = pascalx2df(file)
        df.to_csv(genescorer_results_path(file), index=False)
    elif file.endswith('.csv'):
        df = pd.read_csv(file)
    genes = signif_genes(df)
    print(f'File: {file}\nSignificant genes ({len(genes)}): {genes}')
    # save significant genes to csv
    out_file = file.replace('__'+file.split('__')[-1], '_sig_genes.csv')
    genes2csv(genes, df, out_file)
    print(f'Saved significant genes to {out_file}\n')

for file in PATHWAY_FILES:
    get_signif_pathways(file, alt_thresh=0.00005)
