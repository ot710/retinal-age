# nice nohup python3.8 -u latent_tif_corr.py >> ./out/latent_tif_corr.out &

import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
sys.path.append('/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound')
import latent_compare as lc
import datetime


# def compute_pearsonr(df1, df2, var1, var2):
#     """
#     Compute Pearson correlation between two variables in two dataframes, excluding NaNs.
#     df1 and df2 can be the same df or different dfs as long as they have the same rows.
#     var1 and var2 can be the same or different.
#     """
#     # drop rows with NaN in vars in either df
#     df1 = df1.dropna(subset=[var1])
#     df2 = df2.dropna(subset=[var2])
#     # get common subjects
#     common = df1.index.intersection(df2.index)
#     df1 = df1.loc[common]
#     df2 = df2.loc[common]
#     # compute Pearson correlation
#     corr, pval = pearsonr(df1[var1], df2[var2])
#     return corr, pval

def merge_test_sets_from_models(latent_files, m_sets):
    """
    Merge test subject latents from different models into one dataframe
    """
    latents = [lc.add_phen_col(lc.pkl2df(fl), phen='age_fold') for fl in latent_files]
    
    for i in range(len(latents)):
        # get key of m_sets[i] where value is 'test'
        test_fold = [k for k, v in m_sets[i].items() if v == 'test'][0]
        # keep only test subjects
        latents[i] = latents[i][latents[i]['fold'] == test_fold]

    # merge latents into one df
    return pd.concat(latents)

def make_tif_df(latent_df, tif_files_cols):
    """
    Create a dataframe with tifs by merging all tif files with relevant columns.
    tif_files_cols format: {'file_path': [[usecols], index_col, 'sep']}
    We consider only images that are present in latent_df.
    """
    tif_df = latent_df.copy()
    tif_df = tif_df.drop(columns=[col for col in tif_df.columns if col not in ['fold']])
    for tif_file, cols in tif_files_cols.items():
        tif = pd.read_csv(tif_file, usecols=cols[0], index_col=cols[1], sep=cols[2])
        tif.index.name = None # VascX TIFs index called "IDs" -> remove to match others
        tif.index = tif.index.map(lambda x: x if x.endswith('.png') else x+'.png') # VascX TIFs index has no extension -> add it
        tif_df = tif_df.merge(tif, left_index=True, right_index=True, how='left')
    return tif_df
    
def latent_tif_clustermap(latent_df, tif_df, fold, n_latents=1024, out_dir=None):
    """
    Plot a clustermap of the correlation matrix between latents and TIFs (+age) for a given fold.
    """
    tif_list = [col for col in tif_df.columns if col!='fold']
    total_df = latent_df.merge(tif_df, left_index=True, right_index=True, how='left')
    total_df = total_df.drop(columns=['fold_x'])
    total_df = total_df.rename(columns={'fold_y': 'fold'})
    total_df.dropna(inplace=True)
    fold_df = total_df[total_df['fold'] == fold]
    lvs = [str(i) for i in range(n_latents)]
    tifs = tif_list + ['age']
    # compute the correlation matrix between latents and tifs (+age)
    print(f'Computing correlation matrix for fold {fold}...')
    corr_matrix = fold_df[lvs + tifs].corr().loc[lvs, tifs]
    # clustermap of correlations
    clustergrid = sns.clustermap(corr_matrix, cmap='seismic', metric='correlation', figsize=(14, 14))
    clustergrid.figure.suptitle(f'Clustermap of LV-TIF correlations: Fold = {fold}, n = {len(fold_df)}', y=1.03, fontsize=16)
    clustergrid.ax_heatmap.set_xticklabels(clustergrid.ax_heatmap.get_xticklabels(), rotation=45, ha='right')
    clustergrid.savefig(f'{out_dir}latent_tif_clustermap_fold{fold}.jpg')
    print(f'Clustermap for fold {fold} saved to {out_dir}latent_tif_clustermap_fold{fold}.jpg')


if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    for sex_group in ['both', 'female', 'male']:
        latent_files = [
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_{sex_group}_model1_latent.pkl',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_{sex_group}_model2_latent.pkl',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_{sex_group}_model3_latent.pkl',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_{sex_group}_model4_latent.pkl',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_{sex_group}_model5_latent.pkl'
        ]
        m_sets = [
            {0: 'train', 1: 'train', 2: 'train', 3: 'val', 4: 'test'}, # model 1
            {0: 'test', 1: 'train', 2: 'train', 3: 'train', 4: 'val'}, # model 2
            {0: 'val', 1: 'test', 2: 'train', 3: 'train', 4: 'train'}, # model 3
            {0: 'train', 1: 'val', 2: 'test', 3: 'train', 4: 'train'}, # model 4
            {0: 'train', 1: 'train', 2: 'val', 3: 'test', 4: 'train'}  # model 5
        ]
        tif_files_cols = { # expected format 'file_path': [[usecols], index_col, 'sep']
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/image_phenotype/current_MULTITRAIT/2022-11-19_baseline.csv': [[0,1,2], 0, ','],
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/image_phenotype/current_MULTITRAIT/2022-11-19_aria_phenotypes.csv': [[0,1,7,15,21,29,35], 0, ','],
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/image_phenotype/current_MULTITRAIT/2022-11-19_bifurcations.csv': [[0,1], 0, ','],
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/image_phenotype/current_MULTITRAIT/2022-11-19_diameter_variability.csv': [[0,5,6,7], 0, ','],
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/image_phenotype/current_MULTITRAIT/2022-11-19_taa.csv': [[0,1], 0, ','],
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/image_phenotype/current_MULTITRAIT/2022-11-19_tva.csv': [[0,1], 0, ','],
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/image_phenotype/current_MULTITRAIT/2022-11-19_ratios_CRAE_CRVE.csv': [[0,2,5,8], 0, ','],
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/image_phenotype/current_MULTITRAIT/2022-11-22_ratios_VD.csv': [[0,1,2,3], 0, ','],
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/image_phenotype/current_MULTITRAIT/2022-11-19_ratios_aria_phenotypes.csv': [[0,1,2], 0, ','],
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/optic_disc/od_all.csv': [[0,3], 0, ','],
            '/HDD/data/vascx/models_versions/v2/extracted_features/2024-09-18_all_vascx_features.csv': [[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14], 0, '\t']
        }
        latent_df = merge_test_sets_from_models(latent_files, m_sets)
        tif_df = make_tif_df(latent_df, tif_files_cols)
        for fold in range(len(latent_files)):
            latent_tif_clustermap(latent_df, tif_df, fold, out_dir=f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/{sex_group}/')
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')