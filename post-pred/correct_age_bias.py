# nice nohup python3.7 -u correct_age_bias.py >> ./out/correct_age_bias.out &

'''
This script is used to correct for regression-to-the-mean bias in predicted age.
- Compute MAE, mean and std of age delta for each fold, compare folds
- Concatenate folds, compute MAE, mean and std of age delta
- Plot predicted age against true age
- Correct for regression-to-the-mean bias
- Plot corrected predicted age against true age
'''

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

def compute_delta(df, true_col='true', pred_col='pred', delta_col='delta'):
    # Compute pred-true delta for each row
    df[delta_col] = df[pred_col] - df[true_col]
    return df

def delta_stats(df, delta_col='delta'):
    # Compute MAE, mean and std of delta
    mae = np.abs(df[delta_col]).mean()
    mean = df[delta_col].mean()
    std = df[delta_col].std()
    print(f'MAE = {mae}, delta mean = {mean}, delta std = {std}')
    return mae, mean, std

def compare_folds(fold_dirs, out_dir='results/', out_name='fold_stats.csv'):
    # Input a list of file directories, save folds MAE, mean and std to csv
    stats = []
    for i, fold_dir in enumerate(fold_dirs):
        df = pd.read_csv(fold_dir)
        df = compute_delta(df)
        print(f'Fold {i+1}')
        mae, mean, std = delta_stats(df)
        stats.append((i+1, mae, mean, std))
    # save stats to csv
    stats_df = pd.DataFrame(stats, columns=['fold', 'mae', 'mean', 'std'])
    os.makedirs(out_dir, exist_ok=True)
    stats_df.to_csv(f'{out_dir}{out_name}', index=False)


def concat_folds(fold_dirs):
    # Input a list of file directories, return a concatenated df
    dfs = []
    for fold_dir in fold_dirs:
        df = pd.read_csv(fold_dir)
        df = compute_delta(df)
        dfs.append(df)
    return pd.concat(dfs)

def plot_true_vs_pred(df, out_dir='plots/', out_name='true_pred_regplot.png', title='True vs predicted ages', true_col='true', pred_col='pred'):
    # Plot and save predicted age against true age (red diagonal and blue regression lines)
    sns.regplot(x=df[true_col], y=df[pred_col], 
                scatter_kws={'alpha':0.5, 's':5},
                line_kws={'color':'black'})
    plt.plot([df[[true_col, pred_col]].min().min(), df[[true_col, pred_col]].max().max()],
             [df[[true_col, pred_col]].min().min(), df[[true_col, pred_col]].max().max()], color='red')
    plt.xlabel('True age')
    plt.ylabel('Predicted age')
    plt.title(title)
    mae = np.abs(df[true_col] - df[pred_col]).mean()
    r2 = np.corrcoef(df[true_col], df[pred_col])[0, 1]**2
    plt.annotate(f'MAE: {mae:.2f}', (0.05, 0.9), xycoords='axes fraction')
    plt.annotate(f'R2: {r2:.2f}', (0.05, 0.85), xycoords='axes fraction')
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(f'{out_dir}{out_name}')
    plt.close()

def get_corr_params(X_col, y_col):
    # Get intercept and slope from linear regression for bias correction
    X = df[X_col].values.reshape(-1, 1)
    y = df[y_col].values.reshape(-1, 1)
    reg = LinearRegression().fit(X, y)
    intercept = reg.intercept_[0]
    slope = reg.coef_[0][0]
    return intercept, slope

def reg2mean_bias_corr(df, method, zhang_corr=False, out_dir='results/', out_name='true_pred_corrected.csv', true_col='true', pred_col='pred', delta_col='delta', corr_pred_col='pred_corr', corr_delta_col='delta_corr'):
    # Correct for regression-to-the-mean bias, save corrected predicted age and delta
    if method == 'Cole':
        intercept, slope = get_corr_params(true_col, pred_col)
        df[corr_pred_col] = (df[pred_col] - intercept) / slope
        df[corr_delta_col] = df[corr_pred_col] - df[true_col]
    elif method == 'Beheshti':
        intercept, slope = get_corr_params(true_col, delta_col)
        df[corr_delta_col] = df[pred_col] - ((slope + 1) * df[true_col] + intercept)
        df[corr_pred_col] = df[true_col] + df[corr_delta_col]
    elif method == 'deLange':
        intercept, slope = get_corr_params(true_col, pred_col)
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
    for sex_group in ['both', 'male', 'female']:
        print(f'\nSex group: {sex_group}')
        fold_dirs = [
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold1/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold2/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold3/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold4/test_true_pred.csv',
            f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}/fold5/test_true_pred.csv'
            ]
        compare_folds(fold_dirs, out_dir=f'results/{sex_group}/')
        print(f'Fold stats saved to results/{sex_group}/')
        df = concat_folds(fold_dirs)
        # Plot before correction
        plot_true_vs_pred(df, out_dir=f'plots/{sex_group}/')
        print(f'Before correction: plot saved to plots/{sex_group}/')
        # Cole's method correction
        df_cole = reg2mean_bias_corr(df, method='Cole', zhang_corr=False, out_dir=f'results/{sex_group}/', out_name='true_pred_cole.csv', true_col='true', pred_col='pred', delta_col='delta', corr_pred_col='pred_cole', corr_delta_col='delta_cole')
        plot_true_vs_pred(df_cole, out_dir=f'plots/{sex_group}/', out_name='true_pred_cole_regplot.png', title="True vs predicted ages after correction (Cole's method)", true_col='true', pred_col='pred_cole')
        print(f'Cole correction: data and plot saved to results/{sex_group}/ and plots/{sex_group}/')
        # Beheshti's method correction
        df_behe = reg2mean_bias_corr(df, method='Beheshti', zhang_corr=False, out_dir=f'results/{sex_group}/', out_name='true_pred_beheshti.csv', true_col='true', pred_col='pred', delta_col='delta', corr_pred_col='pred_behe', corr_delta_col='delta_behe')
        plot_true_vs_pred(df_behe, out_dir=f'plots/{sex_group}/', out_name='true_pred_beheshti_regplot.png', title="True vs predicted ages after correction (Beheshti's method)", true_col='true', pred_col='pred_behe')
        print(f'Beheshti correction: data and plot saved to results/{sex_group}/ and plots/{sex_group}/')
        # de Lange's method correction
        df_dela = reg2mean_bias_corr(df, method='deLange', zhang_corr=False, out_dir=f'results/{sex_group}/', out_name='true_pred_delange.csv', true_col='true', pred_col='pred', delta_col='delta', corr_pred_col='pred_dela', corr_delta_col='delta_dela')
        plot_true_vs_pred(df_dela, out_dir=f'plots/{sex_group}/', out_name='true_pred_delange_regplot.png', title="True vs predicted ages after correction (de Lange's method)", true_col='true', pred_col='pred_dela')
        print(f'de Lange correction: data and plot saved to results/{sex_group}/ and plots/{sex_group}/')