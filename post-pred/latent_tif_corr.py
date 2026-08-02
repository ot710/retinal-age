'''
Compute pairwise correlations between latents and tangible image features (TIFs) for each fold and plot a clustermap.
To the right of the clustermap, show max and mean absolute correlation of each TIF with all latents 
and correlation of each TIF with chronological age and RAG.

Bash command:
nice nohup python3.8 -u latent_tif_corr.py >> ./out/latent_tif_corr.out &
'''

import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from matplotlib import colors
import seaborn as sns
from scipy.stats import pearsonr
sys.path.append('/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound')
import latent_compare as lc
import datetime

# publication fonts: prefer Arial, fall back to metric-compatible Liberation Sans;
# keep text editable (not outlined) in vector (PDF/PS) output
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42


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

def format_rag_df(true_pred_files):
    # concatenate all true_pred files (raw model outputs)
    rag_df = pd.concat([pd.read_csv(f, index_col=0) for f in true_pred_files])
    # compute age gap
    rag_df['rag'] = rag_df['pred'] - rag_df['true']
    return rag_df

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
        tif.index.name = None #  when index col has a name, remove it
        if '/' in tif.index[0]: # if index is a path, remove the path
            tif.index = [os.path.basename(x) for x in tif.index]
        tif.index = tif.index.map(lambda x: x if x.endswith('.png') else x+'.png') # VascX TIFs index has no extension -> add it
        tif_df = tif_df.merge(tif, left_index=True, right_index=True, how='left')
    return tif_df

def pearson_result_to_string(result, show_p=False, signif_star=True):
    """
    Convert Pearson correlation result to a string.
    If show_p is True, also include p-value.
    If signif_bold is True, make the correlation value bold if p < 0.05.
    """
    if result[1] < 0.05 and signif_star:
        return f'r = {result[0]:.2f}*, p = {result[1]:.1e}' if show_p else f'r = {result[0]:.2f}*'
    else:
        return f'r = {result[0]:.2f}, p = {result[1]:.1e}' if show_p else f'r = {result[0]:.2f}'

def age_rag_tif_corr(rag_df, age_col, rag_col, tif_df):
    """
    Compute pairwise correlations: retinal age gap-TIFs and true age-TIFs.
    rag_df contains the raw model output (before averaging eyes and correcting for bias, because we need image-level values).
    """
    tif_list = [col for col in tif_df.columns if col not in ['fold', 'age']]
    total_df = rag_df.merge(tif_df, left_index=True, right_index=True, how='inner')
    total_df.dropna(inplace=True)
    age_rag_tif_r_df = pd.DataFrame(index=tif_list, columns=['age_r', 'rag_r', 'age_r_annot', 'rag_r_annot'])
    for tif in tif_list:
        r_age, p_age = pearsonr(total_df[tif], total_df[age_col])
        r_rag, p_rag = pearsonr(total_df[tif], total_df[rag_col])
        age_rag_tif_r_df.loc[tif, 'age_r'] = r_age
        age_rag_tif_r_df.loc[tif, 'rag_r'] = r_rag
        age_rag_tif_r_df.loc[tif, 'age_r_annot'] = f'{r_age:.2f}' if p_age >= 0.05 else f'{r_age:.2f}*'
        age_rag_tif_r_df.loc[tif, 'rag_r_annot'] = f'{r_rag:.2f}' if p_rag >= 0.05 else f'{r_rag:.2f}*'
    return age_rag_tif_r_df

def latent_tif_clustermap(latent_df, tif_df, age_rag_tif_r_df, fold, tif_software='VascX', n_latents=1024, out_dir=None):
    """
    Plot a clustermap of the correlation matrix between latents and TIFs for a given fold.
    """
    tif_list = [col for col in tif_df.columns if col not in ['fold', 'age']]
    total_df = latent_df.merge(tif_df, left_index=True, right_index=True, how='left')
    total_df = total_df.drop(columns=['fold_x'])
    total_df = total_df.rename(columns={'fold_y': 'fold'})
    total_df.dropna(inplace=True)
    fold_df = total_df[total_df['fold'] == fold]
    print(f'Fold {fold} has {len(fold_df)} images with latents and TIFs.')
    lvs = [str(i) for i in range(n_latents)]
    tifs = tif_list
    # compute the correlation matrix between latents and tifs
    print(f'Computing correlation matrix for fold {fold}...')
    corr_matrix = fold_df[tifs + lvs].corr().loc[tifs, lvs]
    print('Done')
    # compute the mean absolute correlation for each tif
    mean_abs_corr = pd.DataFrame(corr_matrix.abs().mean(axis=1), columns=['mean_r'], index=tifs)
    # max absolute correlation for each tif
    max_abs_corr = pd.DataFrame(corr_matrix.abs().max(axis=1), columns=['max_r'], index=tifs)
    # make annotation columns
    mean_abs_corr['mean_r_annot'] = mean_abs_corr['mean_r'].apply(lambda x: f'{x:.2f}' if x > 0.01 else '0.00')
    max_abs_corr['max_r_annot'] = max_abs_corr['max_r'].apply(lambda x: f'{x:.2f}' if x > 0.01 else '0.00')
    # merge min_, max_, mean_abs_corr and age_rag_tif_r_df
    abs_corr = max_abs_corr.merge(mean_abs_corr, left_index=True, right_index=True, how='left')
    heatmap_df = abs_corr.merge(age_rag_tif_r_df, left_index=True, right_index=True, how='left')
    # y labels for clustermap
    ylabels_dict = {
        'intensity_std': 'Intensity SD',
        'intensity_mean': 'Mean intensity',
        'area': 'Optic disc area',
        'cre_arteries': 'CRAE',
        'cre_veins': 'CRVE',
        'diam_arteries_median': 'Median diameter artery',
        'diam_arteries_std': 'Diameter SD artery',
        'diam_veins_median':  'Median diameter vein',
        'diam_veins_std': 'Diameter SD vein',
        'tort_arteries': 'Tortuosity artery',
        'tort_veins': 'Tortuosity vein',
        'bif_arteries': 'Bifurcations artery',
        'bif_veins': 'Bifurcations vein',
        'ta_arteries': 'Temporal angle artery',
        'ta_veins': 'Temporal angle vein',
        'vd_arteries': 'Vascular density artery',
        'vd_veins': 'Vascular density vein',
        'pigmentation': 'Pigmentation score',
        'red_mean': 'Red channel mean',
        'red_std': 'Red channel SD',
        'green_mean': 'Green channel mean',
        'green_std': 'Green channel SD',
        'blue_mean': 'Blue channel mean',
        'blue_std': 'Blue channel SD'
        }
    # Shared normalization
    norm = colors.Normalize(vmin=-0.5, vmax=0.5)
    cmap = 'seismic'

    # publication styling (matches figures 2 and 3)
    mm = 1 / 25.4
    text_fs = 7       # all text: axes, ticks, colorbar, annotations
    spine_lw = 0.5    # axes / contour line width

    # Subplot 1: clustermap
    kws = dict(cbar=False)
    g = sns.clustermap(
        corr_matrix,
        cmap=cmap,
        norm=norm,
        metric='correlation',
        figsize=(180 * mm, 210 * mm),
        xticklabels=False,
        dendrogram_ratio=0.1,
        **kws
    )

    # Customize yticklabels
    yticklabels = g.ax_heatmap.get_yticklabels()
    # Sort heatmap_df to match the order of clustermap y labels before relabeling
    heatmap_df = heatmap_df.reindex(index=[y.get_text() for y in yticklabels])
    # Relabel yticklabels
    for i, y in enumerate(yticklabels):
        yticklabels[i] = f'{ylabels_dict[y.get_text()]}'
    g.ax_heatmap.set_yticklabels(yticklabels, rotation=0, fontsize=text_fs)
    g.ax_heatmap.set_xlabel('Latent variables', fontsize=text_fs)
    g.ax_heatmap.tick_params(width=spine_lw)

    # Adjust spacing: ~2/3 width for clustermap
    g.fig.subplots_adjust(right=0.66)

    # Add second heatmap axes with shared y-axis
    ax = g.fig.add_axes([0.84, 0.018, 0.17, 0.867]) # [left, bottom, width, height]
    sns.heatmap(
        heatmap_df[['max_r', 'mean_r', 'age_r', 'rag_r']],
        cmap=cmap,
        norm=norm,
        annot=heatmap_df[['max_r_annot', 'mean_r_annot', 'age_r_annot', 'rag_r_annot']],
        fmt='',
        ax=ax,
        cbar=False,
        annot_kws={'fontsize': text_fs}
    )

    # Remove the leftover colorbar axes
    if hasattr(g, 'ax_cbar'):
        g.ax_cbar.remove()

    # Labels for second heatmap
    ax.set_ylabel('')  # hide redundant ylabel
    ax.set_xticklabels(['Max |r|', 'Mean |r|', 'Age r', 'RAG r'], rotation=45, ha='right', fontsize=text_fs)
    ax.set_yticklabels([])
    ax.tick_params(width=spine_lw)
    # thinner contours to match figures 2 and 3
    for _ax in [g.ax_heatmap, ax]:
        for spine in _ax.spines.values():
            spine.set_linewidth(spine_lw)

    # Add colorbar above second heatmap
    cax = g.fig.add_axes([0.68, 0.92, 0.32, 0.02])  # [left, bottom, width, height]
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])  # needed for colorbar
    cbar = g.fig.colorbar(sm, cax=cax, orientation='horizontal')
    cbar.set_label('Pearson r', fontsize=text_fs, labelpad=10, x=0.5)  # move label on top
    cbar.ax.xaxis.set_label_position('top')  # explicitly set position
    cbar.ax.tick_params(labelsize=text_fs, width=spine_lw)
    cbar.outline.set_linewidth(spine_lw)

    # Save (two identical exports: editable vector PDF + raster JPG)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ['pdf', 'jpg']:
        g.fig.savefig(f'{out_dir}latent_tif_clustermap_fold{fold}.{ext}', dpi=300, bbox_inches='tight')
        print(f'Clustermap for fold {fold} saved to {out_dir}latent_tif_clustermap_fold{fold}.{ext}')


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
            '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/optic_disc/od_all.csv': [[0,3], 0, ','], # optic disc area
            '/HDD/data/vascx/models_versions/v2/extracted_features/2024-09-18_all_vascx_features.csv': [[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14], 0, '\t'], # VascX features
            '/SSD/home/cbg/fundus/retinal_pigmentation_score.csv':[[0,4], 0, ','], # retinal pigmentation score
            '/SSD/home/cbg/fundus/rgb_stats.csv':[[0,1,2,3,4,5,6,7,8], 0, ','] # RGB stats + intensity
        }
        true_pred_files = [
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold1/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold2/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold3/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold4/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold5/test_true_pred.csv'
        ]
        latent_df = merge_test_sets_from_models(latent_files, m_sets)
        tif_df = make_tif_df(latent_df, tif_files_cols)
        rag_df = format_rag_df(true_pred_files)
        age_rag_tif_r_df = age_rag_tif_corr(rag_df, 'true', 'rag', tif_df)
        age_rag_tif_r_df['age_r'] = age_rag_tif_r_df['age_r'].astype(float)
        age_rag_tif_r_df['rag_r'] = age_rag_tif_r_df['rag_r'].astype(float)
        for fold in range(len(latent_files)):
            latent_tif_clustermap(latent_df, tif_df, age_rag_tif_r_df, fold, out_dir=f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/{sex_group}/latent_vascx_tifs_clustermaps/')

    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')