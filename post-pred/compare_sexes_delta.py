'''
Compare female to male age deltas before and after age bias correction.
Repeat the same after regressing out height from age deltas.

Bash command:
$ nice nohup python3.8 compare_sexes_delta.py >> ./out/compare_sexes_delta.out &
'''

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind
import statsmodels.api as sm
import gwas_phenofiles as gpf
import datetime

def cohend(x1, x2):
    numer = np.mean(x1)-np.mean(x2)
    denom = np.sqrt((np.std(x1)**2 + np.std(x2)**2)/2) # independent of n
    return numer/denom


print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

# model trained on both: compare females to males
bc = pd.read_csv('/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/both/true_pred_beheshti.csv')
bc['eid_inst'] = bc['eid'].astype(str) + '_' + bc['inst'].astype(str)
mch = pd.read_csv('/NVME/decrypted/scratch/olga/data/retinal-age/age_matched_sexes.csv')
bc.loc[bc['eid_inst'].isin(mch['female']), 'sex'] = 'Female'
bc.loc[bc['eid_inst'].isin(mch['male']), 'sex'] = 'Male'
bc.dropna(subset=['sex'], inplace=True)
# reshape to have 'uncorrected', 'cole', or 'beheshti' as 'correction' and delta value as 'age_delta'
bc = bc[['sex', 'delta', 'delta_cole', 'delta_beheshti']]
bc = bc.melt(id_vars='sex', var_name='correction', value_name='age_delta')

# boxplot deltas by sex
fig, ax = plt.subplots(figsize=(8,6))
sns.boxplot(x='correction', y='age_delta', hue='sex', data=bc, ax=ax)
# annotate with mean values
for m, method in enumerate(['delta', 'delta_cole', 'delta_beheshti']):
    for s, sex in enumerate(['Male', 'Female']):
        mean = bc.loc[(bc['sex']==sex) & (bc['correction']==method), 'age_delta'].mean()
        ax.annotate(f'{mean:.2f}', xy=(m+s*0.2-0.1, mean+1), ha='center', va='center', color='black', weight='bold')
# annotate with horizontal line from one box to the other and * if ttest p<0.05 and ** if p<0.001
for m, method in enumerate(['delta', 'delta_cole', 'delta_beheshti']):
    t, p = ttest_ind(bc.loc[(bc['sex']=='Female') & (bc['correction']==method), 'age_delta'], 
                     bc.loc[(bc['sex']=='Male') & (bc['correction']==method), 'age_delta'])
    d = cohend(bc.loc[(bc['sex']=='Female') & (bc['correction']==method), 'age_delta'], 
               bc.loc[(bc['sex']=='Male') & (bc['correction']==method), 'age_delta'])
    print(f'{method} F vs M t={t:.2f}, p={p:.2e}\n\tCohen\'s d={d:.3f}')
    if p < 0.001:
        ax.annotate('**', xy=(m, 27.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot([m-0.2, m+0.2], [27, 27], color='black', lw=1)
    elif p < 0.05:
        ax.annotate('*', xy=(m, 27.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot([m-0.2, m+0.2], [27, 27], color='black', lw=1)
plt.ylim(-30, 30)
plt.title('Model trained on both sexes', fontsize=14)
plt.xlabel('Correction for age bias', fontsize=12)
plt.xticks([0, 1, 2], ['None', 'Cole', 'Beheshti'], fontsize=12)
plt.ylabel('Age delta (years)', fontsize=12)
plt.legend(loc='lower right', fontsize=12)
plt.tight_layout()
fig.savefig('/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_vs_male_deltas.jpg', dpi=300)
plt.close()

# same after regressing out height from age deltas
# load df with height
ukb = pd.read_csv('/NVME/decrypted/UKbiobank_90947/dataset_670188/ukb670188.csv', usecols=['eid', '50-0.0', '50-1.0'])
# model trained on both: compare females to males
bc = pd.read_csv('/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/both/true_pred_beheshti.csv')
bc['eid_inst'] = bc['eid'].astype(str) + '_' + bc['inst'].astype(str)
bc = gpf.replace_oldeid_neweid(bc)
# add height
bc = bc.merge(ukb, left_on='eid', right_on='eid', how='left')
bc.loc[bc['inst']==0, 'height'] = bc['50-0.0']
bc.loc[bc['inst']==1, 'height'] = bc['50-1.0']
mch = pd.read_csv('/NVME/decrypted/scratch/olga/data/retinal-age/age_matched_sexes.csv')
bc.loc[bc['eid_inst'].isin(mch['female']), 'sex'] = 'Female'
bc.loc[bc['eid_inst'].isin(mch['male']), 'sex'] = 'Male'
bc.dropna(subset=['sex'], inplace=True)
# regress out height from delta_cole and delta_beheshti
m0 = sm.OLS(bc['delta'], sm.add_constant(bc['height']), missing='drop').fit()
m1 = sm.OLS(bc['delta_cole'], sm.add_constant(bc['height']), missing='drop').fit()
m2 = sm.OLS(bc['delta_beheshti'], sm.add_constant(bc['height']), missing='drop').fit()
# residuals from models
bc['delta_res'] = m0.resid
bc['delta_cole_res'] = m1.resid
bc['delta_beheshti_res'] = m2.resid
# reshape to have 'uncorrected', 'cole', or 'beheshti' as 'correction' and delta value as 'age_delta'
bc = bc[['sex', 'delta_res', 'delta_cole_res', 'delta_beheshti_res']]
bc = bc.melt(id_vars='sex', var_name='correction', value_name='age_delta')
bc.dropna(subset=['age_delta'], inplace=True)
# boxplot deltas by sex
fig, ax = plt.subplots(figsize=(8,6))
sns.boxplot(x='correction', y='age_delta', hue='sex', data=bc, ax=ax)
# annotate with mean values
for m, method in enumerate(['delta_res', 'delta_cole_res', 'delta_beheshti_res']):
    for s, sex in enumerate(['Male', 'Female']):
        mean = bc.loc[(bc['sex']==sex) & (bc['correction']==method), 'age_delta'].mean()
        ax.annotate(f'{mean:.2f}', xy=(m+s*0.2-0.1, mean+1), ha='center', va='center', color='black', weight='bold')
# annotate with horizontal line from one box to the other and * if ttest p<0.05 and ** if p<0.001
for m, method in enumerate(['delta_res', 'delta_cole_res', 'delta_beheshti_res']):
    t, p = ttest_ind(bc.loc[(bc['sex']=='Female') & (bc['correction']==method), 'age_delta'], 
                     bc.loc[(bc['sex']=='Male') & (bc['correction']==method), 'age_delta'])
    d = cohend(bc.loc[(bc['sex']=='Female') & (bc['correction']==method), 'age_delta'], 
               bc.loc[(bc['sex']=='Male') & (bc['correction']==method), 'age_delta'])
    print(f'{method} F vs M t={t:.2f}, p={p:.2e}\n\tCohen\'s d={d:.3f}')
    if p < 0.001:
        ax.annotate('**', xy=(m, 27.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot([m-0.2, m+0.2], [27, 27], color='black', lw=1)
    elif p < 0.05:
        ax.annotate('*', xy=(m, 27.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot([m-0.2, m+0.2], [27, 27], color='black', lw=1)
plt.ylim(-30, 30)
plt.title('Model trained on both sexes, after regressing out height', fontsize=14)
plt.xlabel('Correction for age bias', fontsize=12)
plt.xticks([0, 1, 2], ['None', 'Cole', 'Beheshti'], fontsize=12)
plt.ylabel('Age delta ~ height residuals', fontsize=12)
plt.legend(loc='lower right', fontsize=12)
plt.tight_layout()
fig.savefig('/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_vs_male_deltas_reg_out_height.jpg', dpi=300)
plt.close()

print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))