'''
For each sex group, including predictions based on other-sex models:
- Compute age delta for each fold
- Compute r, MAE, R2, mean and std of age delta for each fold
    - Compare folds
- Concatenate folds
    - Compute r, MAE, R2, mean and std of age delta
- Merge rows from same subject and instance by averaging predictions
    - Compute r, MAE, R2, mean and std of age delta
    - Save merged data
- Plot MAE, mean and std of age delta pre- and post-merge for sex groups
    - Save stats used for plot

Bash command:
nice nohup python3.7 -u merge_pred.py >> ./out/merge_pred.out &
'''

import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import datetime


def compute_delta(df, true_col='true', pred_col='pred', delta_col='delta'):
    # Compute pred minus true delta for each row
    df[delta_col] = df[pred_col] - df[true_col]
    return df

def delta_stats(df, true_col='true', pred_col='pred', delta_col='delta'):
    # Compute r, MAE, R2, mean and std of delta
    r, _ = pearsonr(df[true_col], df[pred_col])
    mae = np.abs(df[delta_col]).mean()
    r2 = 1 - (np.sum((df[true_col] - df[pred_col])**2) / np.sum((df[true_col] - df[true_col].mean())**2))
    mean = df[delta_col].mean()
    std = df[delta_col].std()
    print(f'r = {r}, MAE = {mae}, R2 = {r2}, delta mean = {mean}, delta std = {std}')
    return r, mae, r2, mean, std

def compare_folds(fold_dirs, sex_group, out_name='fold_comparison'):
    # Input a list of file directories
    # Plot MAE with std as error bars for each fold
    # Save folds MAE, mean and std to csv
    stats = []
    for i, fold_dir in enumerate(fold_dirs):
        df = pd.read_csv(fold_dir)
        df = compute_delta(df)
        print(f'Fold {i+1}')
        r, mae, r2, mean, std = delta_stats(df)
        stats.append((i+1, df.shape[0], r, mae, r2, mean, std))
    # Plot MAE with std as error bars
    fig, ax = plt.subplots()
    stats = np.array(stats)
    ax.errorbar(stats[:, 0], stats[:, 3], yerr=stats[:, 6], fmt='o')
    ax.set_title('MAE with std for each fold')
    ax.set_xlabel('Fold')
    ax.set_ylabel('MAE')
    os.makedirs(f'plots/{sex_group}/', exist_ok=True)
    plt.savefig(f'plots/{sex_group}/{out_name}.png')
    plt.close()
    print(f'Fold MAE with std plot saved to plots/{sex_group}/{out_name}.png')
    # Save stats to csv
    stats_df = pd.DataFrame(stats, columns=['fold', 'n', 'r', 'mae', 'r2', 'mean', 'std'])
    stats_df['n'] = stats_df['n'].astype(int)
    os.makedirs(f'results/{sex_group}/', exist_ok=True)
    stats_df.to_csv(f'results/{sex_group}/{out_name}.csv', index=False)
    print(f'Fold stats saved to results/{sex_group}/{out_name}.csv')

def concat_folds(fold_dirs):
    # Input a list of file directories, return a concatenated df with delta column
    dfs = []
    for fold_dir in fold_dirs:
        df = pd.read_csv(fold_dir)
        df = compute_delta(df)
        dfs.append(df)
    return pd.concat(dfs)

def merge_imgs(df, img_col='file', true_col='true', pred_col='pred', delta_col='delta', out_dir='results/', out_nm='true_pred_merged.csv'):
    print('Merging rows from same subject and instance by averaging predictions')
    # Take only img, true and pred columns
    df = df[[img_col, true_col, pred_col]]
    print(f'Original data length: {df.shape[0]}')
    # Merge rows from same subject and instance by averaging predictions
    df['eid'] = df[img_col].str.split('_').str[0]
    df['inst'] = df[img_col].str.split('_').str[2]
    # Make sure all 'true' values are identical if same eid and instance
    assert df.groupby(['eid', 'inst'])[true_col].nunique().eq(1).all()
    # Average predictions
    df_merged = df.groupby(['eid', 'inst'])[true_col, pred_col].mean().reset_index()
    # Compute delta
    df_merged = compute_delta(df_merged)
    # Save merged data
    os.makedirs(out_dir, exist_ok=True)
    df_merged.to_csv(f'{out_dir}{out_nm}', index=False)
    print(f'Merged data length: {df_merged.shape[0]}')
    return df_merged

def plot_stats(df, out_dir='plots/', out_nm='pred_stats_barplot.png'):
    # Plot MAE, mean and std of delta pre- and post-merge by sex groups
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    sns.barplot(x='sex', y='mae', hue='predictions', data=df, ax=ax[0])
    ax[0].set_title('MAE')
    ax[0].set_ylabel('Mean |pred-true|')
    ax[0].get_legend().remove()
    ax[0].grid(axis='y', linestyle='--', alpha=0.3)
    sns.barplot(x='sex', y='mean_delta', hue='predictions', data=df, ax=ax[1])
    ax[1].set_ylim(-np.abs(df['mean_delta']).max(), np.abs(df['mean_delta']).max())
    ax[1].set_title('Mean age delta')
    ax[1].set_ylabel('Mean pred-true')
    ax[1].grid(axis='y', linestyle='--', alpha=0.3)
    sns.barplot(x='sex', y='std_delta', hue='predictions', data=df, ax=ax[2])
    ax[2].set_title('Standard deviation of age delta')
    ax[2].set_ylabel('Std of pred-true')
    ax[2].get_legend().remove()
    ax[2].grid(axis='y', linestyle='--', alpha=0.3)
    os.makedirs(out_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(f'{out_dir}{out_nm}')
    plt.close()
    print(f'Plot with delta stats saved to {out_dir}{out_nm}')


# Run
if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    # Initialize dataframe for stats plot
    stats = pd.DataFrame(columns=['sex', 'predictions', 'r', 'mae', 'r2', 'mean_delta', 'std_delta'])
    for sex_group in ['both', 'male', 'female']:
        print(f'\nSex group: {sex_group}')
        fold_dirs = [
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold1/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold2/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold3/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold4/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold5/test_true_pred.csv'
        ]
        # Compare folds
        compare_folds(fold_dirs, sex_group)
        # Concatenate folds
        df = concat_folds(fold_dirs)
        # Save concatenated data
        os.makedirs(f'results/{sex_group}/', exist_ok=True)
        df.to_csv(f'results/{sex_group}/true_pred_all_folds.csv', index=False)
        # Compute stats and append to stats dataframe
        r, mae, r2, mean, std = delta_stats(df)
        stats = stats.append({'sex': sex_group, 'predictions': 'original', 'r': r, 'mae': mae, 'r2': r2, 'mean_delta': mean, 'std_delta': std}, ignore_index=True)
        # Merge images from same subject and instance
        df_merged = merge_imgs(df, img_col='file', true_col='true', pred_col='pred', delta_col='delta', out_dir=f'results/{sex_group}/', out_nm='true_pred_merged.csv')
        # Compute stats and append to stats dataframe
        r, mae, r2, mean, std = delta_stats(df_merged)
        stats = stats.append({'sex': sex_group, 'predictions': 'merged', 'r': r, 'mae': mae, 'r2': r2, 'mean_delta': mean, 'std_delta': std}, ignore_index=True)
        # Same for other-sex models
        if sex_group != 'both':
            print('Predictions from other-sex-trained models')
            osm_fold_dirs = [
                f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold1/test_osm_true_pred.csv',
                f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold2/test_osm_true_pred.csv',
                f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold3/test_osm_true_pred.csv',
                f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold4/test_osm_true_pred.csv',
                f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold5/test_osm_true_pred.csv'
            ]
            compare_folds(osm_fold_dirs, sex_group, out_name='osm_fold_comparison')
            df = concat_folds(osm_fold_dirs)
            r, mae, r2, mean, std = delta_stats(df)
            stats = stats.append({'sex': sex_group+'_osm', 'predictions': 'original', 'r': r, 'mae': mae, 'r2': r2, 'mean_delta': mean, 'std_delta': std}, ignore_index=True)
            df_merged = merge_imgs(df, img_col='file', true_col='true', pred_col='pred', delta_col='delta', out_dir=f'results/{sex_group}/', out_nm='osm_true_pred_merged.csv')
            r, mae, r2, mean, std = delta_stats(df_merged)
            stats = stats.append({'sex': sex_group+'_osm', 'predictions': 'merged', 'r': r, 'mae': mae, 'r2': r2, 'mean_delta': mean, 'std_delta': std}, ignore_index=True)
    # Save stats
    stats.to_csv('results/pred_stats.csv', index=False)
    # Plot stats
    plot_stats(stats)
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')