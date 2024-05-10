# nice nohup python3.7 -u plot_true_pred.py >> ./out/plot_true_pred.out &

'''
Plot true vs predicted values (scatterplot with density)
Save as .png
'''

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime

import warnings
warnings.filterwarnings('ignore')

print('\nStart:', datetime.datetime.now())

# Directory with true_pred files
true_pred_path = '/NVME/decrypted/scratch/olga/retinal-age/from-idps/results/'
fig_path = '/NVME/decrypted/scratch/olga/retinal-age/from-idps/figures/'
tp_sfx = '_true_pred.csv'
mae_sfx = '_metrics.csv'

# Plot all files in /results if doesn't exist in /figures
for file in os.listdir(true_pred_path):
    if file.endswith(tp_sfx):
        plot_file = f'{fig_path}{file[:-4]}.png'
        if not os.path.exists(plot_file):
            print(f'Plotting {file}')
            # Extract target
            target = file.split('_')[file.split('_').index('tgt')+1]
            print(f'Target: {target}')
            # Load data
            data = pd.read_csv(f'{true_pred_path}{file}')
            x = data.iloc[:,0].values
            y = data.iloc[:,1].values
            # Plot
            plt.figure(figsize=(4,4))
            sns.scatterplot(x=x, y=y, alpha=0.8)
            sns.kdeplot(x=x, y=y, color='black', alpha=0.6)
            plt.plot([x.min(), x.max()], [x.min(), x.max()], color='red')
            title_replace = {"ret_": "RETFound ",
                             "pre_": "pretrained ",
                             "lvs_": "LVs ",
                             "age_cls_": "age cls fine-tuned ",
                             "exp_17_": "17 explicit IDPs ",
                             "exp_123_": "123 explicit IDPs ",
                             "pcs_": " PCs ",
                             "tgt_": "",
                             "_encv_": " ElasticNet",
                             "_lrcv_": " LogisticReg",
                             "_xgb_": " XGB",
                             "true_pred.csv": ""}
            # annotate continuous with MAE and R2
            if target in ['sex']:
                print('Pass: do confusion matrix for binary target.')
                continue
            else:
                mae_r2 = pd.read_csv(f'{true_pred_path}{file.replace(tp_sfx, mae_sfx)}')
                mae = mae_r2['MAE'].values[0]
                r2 = mae_r2['R2'].values[0]
                plt.text(0.1, 0.9, f'MAE: {mae:.4f}\nR2: {r2:.2f}', fontsize=8, transform=plt.gca().transAxes)
            # proper title
            title = file
            for k, v in title_replace.items():
                title = title.replace(k, v)
            plt.title(title, fontsize=10)
            plt.xlabel(f'True {target}')
            plt.ylabel(f'Predicted {target}')
            plt.tight_layout()
            plt.savefig(plot_file)
            plt.close()
            print(f'Saved {plot_file}')

print('End:', datetime.datetime.now())
