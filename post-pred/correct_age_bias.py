'''
Correct for regression-to-the-mean bias in predicted age.
- Plot predicted age against true age before correction
- Correct for regression-to-the-mean bias using 2 (or 3) methods: Cole, Beheshti, (de Lange)
- Plot corrected predicted age against true age
- Plot delta stats after correction (and save updated stats)

Bash command:
nice nohup python3.7 -u correct_age_bias.py >> ./out/correct_age_bias.out &
'''

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr
import merge_pred as mp
import datetime


def plot_true_vs_pred(df, out_dir='plots/', out_name='true_pred_regplot.png', title='True vs predicted ages before correction', true_col='true', pred_col='pred', delta_col='delta'):
    # Plot and save predicted age against true age (red diagonal and black regression lines + density)
    sns.regplot(x=df[true_col], y=df[pred_col], 
                scatter_kws={'alpha':0.5, 's':5},
                line_kws={'color':'black'})
    sns.kdeplot(x=df[true_col], y=df[pred_col], color='black', alpha=0.6)
    plt.plot([df[[true_col, pred_col]].min().min(), df[[true_col, pred_col]].max().max()],
             [df[[true_col, pred_col]].min().min(), df[[true_col, pred_col]].max().max()], color='red')
    plt.xlabel('True age (years)')
    plt.ylabel('Predicted age (years)')
    plt.title(title)
    r, mae, r2, _, _ = mp.delta_stats(df, true_col, pred_col, delta_col)
    plt.annotate(f'r: {r:.2f}', (0.05, 0.95), xycoords='axes fraction')
    plt.annotate(f'MAE: {mae:.2f}', (0.05, 0.9), xycoords='axes fraction')
    plt.annotate(f'R2: {r2:.2f}', (0.05, 0.85), xycoords='axes fraction')
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(f'{out_dir}{out_name}')
    plt.close()

def get_corr_params(df, X_col, y_col):
    # Get intercept and slope from linear regression for bias correction
    X = df[X_col].values.reshape(-1, 1)
    y = df[y_col].values.reshape(-1, 1)
    reg = LinearRegression().fit(X, y)
    intercept = reg.intercept_[0]
    slope = reg.coef_[0][0]
    return intercept, slope

def reg2mean_bias_corr(df, reg_df, method, zhang_corr=False, out_dir='results/', out_name='true_pred_corrected.csv', true_col='true', pred_col='pred', delta_col='delta', corr_pred_col='pred_corr', corr_delta_col='delta_corr'):
    print(f'Correction with {method} method ...')
    # Correct for regression-to-the-mean bias, save corrected predicted age and delta
    # df is the one we want to correct
    # reg_df is the one the model was trained on
    # (df and reg_df are different only for other-sex-trained models)
    if method == 'cole':
        intercept, slope = get_corr_params(reg_df, true_col, pred_col)
        df[corr_pred_col] = (df[pred_col] - intercept) / slope
        df[corr_delta_col] = df[corr_pred_col] - df[true_col]
    elif method == 'beheshti':
        intercept, slope = get_corr_params(reg_df, true_col, delta_col)
        df[corr_delta_col] = df[pred_col] - ((slope + 1) * df[true_col] + intercept)
        df[corr_pred_col] = df[true_col] + df[corr_delta_col]
    elif method == 'delange': # this gives identical values to Beheshti's method
        intercept, slope = get_corr_params(reg_df, true_col, pred_col)
        df[corr_delta_col] = df[pred_col] - (slope * df[true_col] + intercept)
        df[corr_pred_col] = df[true_col] + df[corr_delta_col]
    if zhang_corr:
        # Zhang et al. additional correction (this is novel - https://doi.org/10.1016/j.nicl.2023.103319)
        pass
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(f'{out_dir}{out_name}', index=False)
    col_list = [true_col, pred_col, delta_col, corr_pred_col, corr_delta_col]
    return df[col_list]


# Run
if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    stats = pd.read_csv('/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pred_stats.csv')
    for sex_group in ['both', 'male', 'female']:
        print(f'\nSex group: {sex_group}')
        df = pd.read_csv(f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/{sex_group}/true_pred_merged.csv')
        # Plot before correction
        plot_true_vs_pred(df, out_dir=f'plots/{sex_group}/')
        print(f'Before correction: plot saved to plots/{sex_group}/')
        for method in ['cole']:#, 'beheshti', 'delange']:
            # Correction
            df_corr = reg2mean_bias_corr(df, df, method=method, zhang_corr=False, out_dir=f'results/{sex_group}/', out_name=f'true_pred_{method}.csv', true_col='true', pred_col='pred', delta_col='delta', corr_pred_col=f'pred_{method}', corr_delta_col=f'delta_{method}')
            plot_true_vs_pred(df_corr, out_dir=f'plots/{sex_group}/', out_name=f'true_pred_{method}_regplot.png', title=f'True vs predicted ages after correction ({method} method)', true_col='true', pred_col=f'pred_{method}', delta_col=f'delta_{method}')
            # Compute stats and append to stats dataframe
            r, mae, r2, mean, std = mp.delta_stats(df_corr, pred_col=f'pred_{method}', delta_col=f'delta_{method}')
            stats = stats.append({'sex': sex_group, 'predictions': f'corr_{method}', 'r': r, 'mae': mae, 'r2': r2, 'mean_delta': mean, 'std_delta': std}, ignore_index=True)
            print(f'Data and plot saved to results/{sex_group}/ and plots/{sex_group}/')
        # Same for other-sex models
        if sex_group != 'both':
            print('Other-sex-trained models')
            osm_df = pd.read_csv(f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/{sex_group}/osm_true_pred_merged.csv')
            if sex_group == 'female': other_sex = 'male'
            elif sex_group == 'male': other_sex = 'female'
            reg_df = pd.read_csv(f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/{other_sex}/true_pred_merged.csv')
            for method in ['cole']:#, 'beheshti', 'delange']:
                osm_df_corr = reg2mean_bias_corr(osm_df, reg_df, method=method, zhang_corr=False, out_dir=f'results/{sex_group}/', out_name=f'osm_true_pred_{method}.csv', true_col='true', pred_col='pred', delta_col='delta', corr_pred_col=f'pred_{method}', corr_delta_col=f'delta_{method}')
                plot_true_vs_pred(osm_df_corr, out_dir=f'plots/{sex_group}/', out_name=f'osm_true_pred_{method}_regplot.png', title=f'True vs predicted ages after correction ({method} method)', true_col='true', pred_col=f'pred_{method}', delta_col=f'delta_{method}')
                r, mae, r2, mean, std = mp.delta_stats(osm_df_corr, pred_col=f'pred_{method}', delta_col=f'delta_{method}')
                stats = stats.append({'sex': sex_group+'_osm', 'predictions': f'corr_{method}', 'r': r, 'mae': mae, 'r2': r2, 'mean_delta': mean, 'std_delta': std}, ignore_index=True)
                print(f'Data and plot saved to results/{sex_group}/ and plots/{sex_group}/')
    # Save stats
    stats.to_csv('results/pred_stats.csv', index=False)
    # Plot stats
    mp.plot_stats(stats)
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')