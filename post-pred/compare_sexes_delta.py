'''
Compare female to male age deltas before and after age bias correction.
Repeat the same after regressing out height from age deltas.
Compare age deltas among females stratified by age and menopause status, after age bias correction.

Bash command:
nice nohup python3.8 -u compare_sexes_delta.py >> ./out/compare_sexes_delta.out &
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
bc = pd.read_csv('/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/both/true_pred_cole.csv')
bc['eid_inst'] = bc['eid'].astype(str) + '_' + bc['inst'].astype(str)
mch = pd.read_csv('/NVME/decrypted/scratch/olga/data/retinal-age/age_matched_sexes.csv')
bc.loc[bc['eid_inst'].isin(mch['female']), 'sex'] = 'Female'
bc.loc[bc['eid_inst'].isin(mch['male']), 'sex'] = 'Male'
bc.dropna(subset=['sex'], inplace=True)

# reshape to have 'uncorrected' or 'cole' as 'correction' and delta value as 'age_delta'
rbc = bc[['sex', 'delta', 'delta_cole']]
rbc = rbc.melt(id_vars='sex', var_name='correction', value_name='age_delta')

# boxplot deltas by sex
fig, ax = plt.subplots(figsize=(6,6))
sns.boxplot(x='correction', y='age_delta', hue='sex', data=rbc, ax=ax)
# annotate with mean values
for m, method in enumerate(['delta', 'delta_cole']):
    for s, sex in enumerate(['Male', 'Female']):
        mean = rbc.loc[(rbc['sex']==sex) & (rbc['correction']==method), 'age_delta'].mean()
        median = rbc.loc[(rbc['sex']==sex) & (rbc['correction']==method), 'age_delta'].median()
        ax.annotate(f'{mean:.2f}', xy=(m+s*0.2-0.1, median+1), ha='center', va='center', color='black', weight='bold')
# annotate with horizontal line from one box to the other and * if ttest p<0.05 and ** if p<0.001
for m, method in enumerate(['delta', 'delta_cole']):
    t, p = ttest_ind(rbc.loc[(rbc['sex']=='Female') & (rbc['correction']==method), 'age_delta'], 
                     rbc.loc[(rbc['sex']=='Male') & (rbc['correction']==method), 'age_delta'])
    d = cohend(rbc.loc[(rbc['sex']=='Female') & (rbc['correction']==method), 'age_delta'], 
               rbc.loc[(rbc['sex']=='Male') & (rbc['correction']==method), 'age_delta'])
    print(f'{method} F vs M t={t:.2f}, p={p:.2e}\n\tCohen\'s d={d:.3f}')
    if p < 0.001:
        ax.annotate('**', xy=(m, 27.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot([m-0.2, m+0.2], [27, 27], color='black', lw=1)
    elif p < 0.05:
        ax.annotate('*', xy=(m, 27.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot([m-0.2, m+0.2], [27, 27], color='black', lw=1)
plt.ylim(-30, 30)
plt.title('Combined model', fontsize=14)
plt.xlabel('Bias correction', fontsize=12)
plt.xticks([0, 1], ['Uncorrected', 'Corrected'], fontsize=12)
plt.ylabel('Retinal age gap (years)', fontsize=12)
plt.legend(loc='lower right', fontsize=12)
plt.tight_layout()
fig.savefig('/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_vs_male_deltas.jpg', dpi=300)
print('Plot saved to /NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_vs_male_deltas.jpg')
plt.close()

# boxplot deltas younger vs older females (and males for reference)
bc.loc[(bc['sex']=='Female') & (bc['true']<55), 'age_group'] = 'Female <55 years'
bc.loc[(bc['sex']=='Female') & (bc['true']>=55), 'age_group'] = 'Female \u226555 years'
bc.loc[bc['sex']=='Male', 'age_group'] = 'Male'
# plot
fig, ax = plt.subplots(figsize=(6,6))
sns.boxplot(y='delta_cole', hue='age_group', hue_order=['Female <55 years', 'Female \u226555 years', 'Male'], 
            palette=['tab:orange', 'crimson', 'tab:blue'], data=bc, ax=ax)
# annotate with mean values
for g, group in enumerate(['Female <55 years', 'Female \u226555 years', 'Male']):
    mean = bc.loc[bc['age_group']==group, 'delta_cole'].mean()
    median = bc.loc[bc['age_group']==group, 'delta_cole'].median()
    ax.annotate(f'{mean:.2f}', xy=((g-1)/3.8, median+1), ha='center', va='center', color='black', weight='bold')
# annotate with horizontal line from one box to the other and * if ttest p<0.05 and ** if p<0.001
line_xcoords = [[-0.25, -0.02], [-0.25, 0.25], [0.02, 0.25]]
line_ycoords = [[26, 26], [28, 28], [26, 26]]
for pr, pair in enumerate([['Female <55 years', 'Female \u226555 years'], 
                           ['Female <55 years', 'Male'], 
                           ['Female \u226555 years', 'Male']]):
    t, p = ttest_ind(bc.loc[bc['age_group']==pair[0], 'delta_cole'], bc.loc[bc['age_group']==pair[1], 'delta_cole'])
    d = cohend(bc.loc[bc['age_group']==pair[0], 'delta_cole'], bc.loc[bc['age_group']==pair[1], 'delta_cole'])
    print(f'delta_cole {pair[0]} vs {pair[1]} t={t:.2f}, p={p:.2e}\n\tCohen\'s d={d:.3f}')
    if p < 0.001:
        ax.annotate('**', xy=((pr-1)/7.6, line_ycoords[pr][0]+0.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot(line_xcoords[pr], line_ycoords[pr], color='black', lw=1)
    elif p < 0.05:
        ax.annotate('*', xy=((pr-1)/7.6, line_ycoords[pr][0]+0.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot(line_xcoords[pr], line_ycoords[pr], color='black', lw=1)
plt.ylim(-30, 30)
plt.title('Combined model, corrected for age bias', fontsize=14)
plt.ylabel('Retinal age gap (years)', fontsize=12)
plt.legend(loc='lower right', fontsize=12)
plt.tight_layout()
fig.savefig('/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_younger_vs_older_deltas.jpg', dpi=300)
print('Plot saved to /NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_younger_vs_older_deltas.jpg')
plt.close()

# same stratified by menopause status
# load df with menopause status
ukb = pd.read_csv('/NVME/decrypted/UKbiobank_90947/2025_data_pull_exemption/olga/raw_analysis_covar_df.csv', 
                  usecols=['eid', 'had_menopause_0', 'had_menopause_1'])
bc = gpf.replace_oldeid_neweid(bc)
bc = bc.merge(ukb, on='eid', how='left')
meno_status_dict = {'No':0, 'Yes':1, 'Not sure - had a hysterectomy':np.nan,
                    'Not sure - other reason':np.nan, 'Prefer not to answer':np.nan}
bc[['had_menopause_0', 'had_menopause_1']] = bc[['had_menopause_0', 'had_menopause_1']].replace(meno_status_dict)
bc.loc[bc['inst']==0, 'had_menopause'] = bc['had_menopause_0']
bc.loc[bc['inst']==1, 'had_menopause'] = bc['had_menopause_1']
print(bc['had_menopause'].value_counts(dropna=False))
bc.loc[(bc['sex']=='Female') & (bc['had_menopause']==0), 'meno_group'] = 'Female premen.'
bc.loc[(bc['sex']=='Female') & (bc['had_menopause']==1), 'meno_group'] = 'Female postmen.'
bc.loc[bc['sex']=='Male', 'meno_group'] = 'Male'
# plot
fig, ax = plt.subplots(figsize=(6,6))
sns.boxplot(y='delta_cole', hue='meno_group', hue_order=['Female premen.', 'Female postmen.', 'Male'], 
            palette=['tab:orange', 'crimson', 'tab:blue'], data=bc, ax=ax)
# annotate with mean values
for g, group in enumerate(['Female premen.', 'Female postmen.', 'Male']):
    mean = bc.loc[bc['meno_group']==group, 'delta_cole'].mean()
    median = bc.loc[bc['meno_group']==group, 'delta_cole'].median()
    ax.annotate(f'{mean:.2f}', xy=((g-1)/3.8, median+1), ha='center', va='center', color='black', weight='bold')
# annotate with horizontal line from one box to the other and * if ttest p<0.05 and ** if p<0.001
line_xcoords = [[-0.25, -0.02], [-0.25, 0.25], [0.02, 0.25]]
line_ycoords = [[26, 26], [28, 28], [26, 26]]
for pr, pair in enumerate([['Female premen.', 'Female postmen.'], 
                           ['Female premen.', 'Male'], 
                           ['Female postmen.', 'Male']]):
    t, p = ttest_ind(bc.loc[bc['meno_group']==pair[0], 'delta_cole'], bc.loc[bc['meno_group']==pair[1], 'delta_cole'])
    d = cohend(bc.loc[bc['meno_group']==pair[0], 'delta_cole'], bc.loc[bc['meno_group']==pair[1], 'delta_cole'])
    print(f'delta_cole {pair[0]} vs {pair[1]} t={t:.2f}, p={p:.2e}\n\tCohen\'s d={d:.3f}')
    if p < 0.001:
        ax.annotate('**', xy=((pr-1)/7.6, line_ycoords[pr][0]+0.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot(line_xcoords[pr], line_ycoords[pr], color='black', lw=1)
    elif p < 0.05:
        ax.annotate('*', xy=((pr-1)/7.6, line_ycoords[pr][0]+0.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot(line_xcoords[pr], line_ycoords[pr], color='black', lw=1)
plt.ylim(-30, 30)
plt.title('Combined model, corrected for age bias', fontsize=14)
plt.ylabel('Retinal age gap (years)', fontsize=12)
plt.legend(loc='lower right', fontsize=12)
plt.tight_layout()
fig.savefig('/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_pre_post_meno_deltas.jpg', dpi=300)
print('Plot saved to /NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_pre_post_meno_deltas.jpg')
plt.close()

# # sanity check (REMOVE ONCE FINAL)
# print('Mean RAG for males <55 years:', bc.loc[(bc['sex']=='Male') & (bc['true']<55), 'delta_cole'].mean())
# print('Mean RAG for males >=55 years:', bc.loc[(bc['sex']=='Male') & (bc['true']>=55), 'delta_cole'].mean())
# print('Mean RAG for all males:', bc.loc[bc['sex']=='Male', 'delta_cole'].mean())
# print('Mean RAG for females <55 years:', bc.loc[(bc['sex']=='Female') & (bc['true']<55), 'delta_cole'].mean())
# print('Mean RAG for females >=55 years:', bc.loc[(bc['sex']=='Female') & (bc['true']>=55), 'delta_cole'].mean())
# print('Mean RAG for all females:', bc.loc[bc['sex']=='Female', 'delta_cole'].mean())
# print('Correlation between age and delta_cole in males:', bc.loc[bc['sex']=='Male', ['true', 'delta_cole']].corr().iloc[0,1])
# print('Correlation between age and delta_cole in females:', bc.loc[bc['sex']=='Female', ['true', 'delta_cole']].corr().iloc[0,1])
# print('Global correlation between age and delta_cole:', bc[['true', 'delta_cole']].corr().iloc[0,1])

# same comparisons after regressing out height from age deltas
# load df with height
ukb = pd.read_csv('/NVME/decrypted/UKbiobank_90947/dataset_670188/ukb670188.csv', usecols=['eid', '50-0.0', '50-1.0'])
# add height
bc = bc.merge(ukb, on='eid', how='left')
bc.loc[bc['inst']==0, 'height'] = bc['50-0.0']
bc.loc[bc['inst']==1, 'height'] = bc['50-1.0']
# regress out height from delta_cole
m0 = sm.OLS(bc['delta'], sm.add_constant(bc['height']), missing='drop').fit()
m1 = sm.OLS(bc['delta_cole'], sm.add_constant(bc['height']), missing='drop').fit()
# residuals from models
bc['delta_res'] = m0.resid
bc['delta_cole_res'] = m1.resid
# reshape to have 'uncorrected' or 'cole' as 'correction' and delta value as 'age_delta'
rbc = bc[['sex', 'delta_res', 'delta_cole_res']]
rbc = rbc.melt(id_vars='sex', var_name='correction', value_name='age_delta')
rbc.dropna(subset=['age_delta'], inplace=True)
# boxplot deltas by sex
fig, ax = plt.subplots(figsize=(6,6))
sns.boxplot(x='correction', y='age_delta', hue='sex', data=rbc, ax=ax)
# annotate with mean values
for m, method in enumerate(['delta_res', 'delta_cole_res']):
    for s, sex in enumerate(['Male', 'Female']):
        mean = rbc.loc[(rbc['sex']==sex) & (rbc['correction']==method), 'age_delta'].mean()
        median = rbc.loc[(rbc['sex']==sex) & (rbc['correction']==method), 'age_delta'].median()
        ax.annotate(f'{mean:.2f}', xy=(m+s*0.2-0.1, median+1), ha='center', va='center', color='black', weight='bold')
# annotate with horizontal line from one box to the other and * if ttest p<0.05 and ** if p<0.001
for m, method in enumerate(['delta_res', 'delta_cole_res']):
    t, p = ttest_ind(rbc.loc[(rbc['sex']=='Female') & (rbc['correction']==method), 'age_delta'], 
                     rbc.loc[(rbc['sex']=='Male') & (rbc['correction']==method), 'age_delta'])
    d = cohend(rbc.loc[(rbc['sex']=='Female') & (rbc['correction']==method), 'age_delta'], 
               rbc.loc[(rbc['sex']=='Male') & (rbc['correction']==method), 'age_delta'])
    print(f'{method} F vs M t={t:.2f}, p={p:.2e}\n\tCohen\'s d={d:.3f}')
    if p < 0.001:
        ax.annotate('**', xy=(m, 27.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot([m-0.2, m+0.2], [27, 27], color='black', lw=1)
    elif p < 0.05:
        ax.annotate('*', xy=(m, 27.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot([m-0.2, m+0.2], [27, 27], color='black', lw=1)
plt.ylim(-30, 30)
plt.title('Combined model, after regressing out height', fontsize=14)
plt.xlabel('Bias correction', fontsize=12)
plt.xticks([0, 1], ['Uncorrected', 'Corrected'], fontsize=12)
plt.ylabel('Retinal age gap ~ height residuals', fontsize=12)
plt.legend(loc='lower right', fontsize=12)
plt.tight_layout()
fig.savefig('/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_vs_male_deltas_reg_out_height.jpg', dpi=300)
print('Plot saved to /NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_vs_male_deltas_reg_out_height.jpg')
plt.close()

# boxplot deltas younger vs older females (and males for reference)
fig, ax = plt.subplots(figsize=(6,6))
sns.boxplot(y='delta_cole_res', hue='age_group', hue_order=['Female <55 years', 'Female \u226555 years', 'Male'], 
            palette=['tab:orange', 'crimson', 'tab:blue'], data=bc, ax=ax)
# annotate with mean values
for g, group in enumerate(['Female <55 years', 'Female \u226555 years', 'Male']):
    mean = bc.loc[bc['age_group']==group, 'delta_cole_res'].mean()
    median = bc.loc[bc['age_group']==group, 'delta_cole_res'].median()
    ax.annotate(f'{mean:.2f}', xy=((g-1)/3.8, median+1), ha='center', va='center', color='black', weight='bold')
# annotate with horizontal line from one box to the other and * if ttest p<0.05 and ** if p<0.001
line_xcoords = [[-0.25, -0.02], [-0.25, 0.25], [0.02, 0.25]]
line_ycoords = [[26, 26], [28, 28], [26, 26]]
for pr, pair in enumerate([['Female <55 years', 'Female \u226555 years'], 
                           ['Female <55 years', 'Male'], 
                           ['Female \u226555 years', 'Male']]):
    t, p = ttest_ind(bc.loc[bc['age_group']==pair[0], 'delta_cole_res'], bc.loc[bc['age_group']==pair[1], 'delta_cole_res'])
    d = cohend(bc.loc[bc['age_group']==pair[0], 'delta_cole_res'], bc.loc[bc['age_group']==pair[1], 'delta_cole_res'])
    print(f'delta_cole_res {pair[0]} vs {pair[1]} t={t:.2f}, p={p:.2e}\n\tCohen\'s d={d:.3f}')
    if p < 0.001:
        ax.annotate('**', xy=((pr-1)/7.6, line_ycoords[pr][0]+0.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot(line_xcoords[pr], line_ycoords[pr], color='black', lw=1)
    elif p < 0.05:
        ax.annotate('*', xy=((pr-1)/7.6, line_ycoords[pr][0]+0.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot(line_xcoords[pr], line_ycoords[pr], color='black', lw=1)
plt.ylim(-30, 30)
plt.title('Combined model, corrected, regressing out height', fontsize=14)
plt.ylabel('Retinal age gap ~ height residuals', fontsize=12)
plt.legend(loc='lower right', fontsize=12)
plt.tight_layout()
fig.savefig('/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_younger_vs_older_deltas_reg_out_height.jpg', dpi=300)
print('Plot saved to /NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_younger_vs_older_deltas_reg_out_height.jpg')
plt.close()

# stratified by menopause status
fig, ax = plt.subplots(figsize=(6,6))
sns.boxplot(y='delta_cole_res', hue='meno_group', hue_order=['Female premen.', 'Female postmen.', 'Male'], 
            palette=['tab:orange', 'crimson', 'tab:blue'], data=bc, ax=ax)
# annotate with mean values
for g, group in enumerate(['Female premen.', 'Female postmen.', 'Male']):
    mean = bc.loc[bc['meno_group']==group, 'delta_cole_res'].mean()
    median = bc.loc[bc['meno_group']==group, 'delta_cole_res'].median()
    ax.annotate(f'{mean:.2f}', xy=((g-1)/3.8, median+1), ha='center', va='center', color='black', weight='bold')
# annotate with horizontal line from one box to the other and * if ttest p<0.05 and ** if p<0.001
line_xcoords = [[-0.25, -0.02], [-0.25, 0.25], [0.02, 0.25]]
line_ycoords = [[26, 26], [28, 28], [26, 26]]
for pr, pair in enumerate([['Female premen.', 'Female postmen.'], 
                           ['Female premen.', 'Male'], 
                           ['Female postmen.', 'Male']]):
    t, p = ttest_ind(bc.loc[bc['meno_group']==pair[0], 'delta_cole_res'], bc.loc[bc['meno_group']==pair[1], 'delta_cole_res'])
    d = cohend(bc.loc[bc['meno_group']==pair[0], 'delta_cole_res'], bc.loc[bc['meno_group']==pair[1], 'delta_cole_res'])
    print(f'delta_cole_res {pair[0]} vs {pair[1]} t={t:.2f}, p={p:.2e}\n\tCohen\'s d={d:.3f}')
    if p < 0.001:
        ax.annotate('**', xy=((pr-1)/7.6, line_ycoords[pr][0]+0.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot(line_xcoords[pr], line_ycoords[pr], color='black', lw=1)
    elif p < 0.05:
        ax.annotate('*', xy=((pr-1)/7.6, line_ycoords[pr][0]+0.5), ha='center', va='center', color='black', fontsize=12, weight='bold')
        ax.plot(line_xcoords[pr], line_ycoords[pr], color='black', lw=1)
plt.ylim(-30, 30)
plt.title('Combined model, corrected for age bias', fontsize=14)
plt.ylabel('Retinal age gap (years)', fontsize=12)
plt.legend(loc='lower right', fontsize=12)
plt.tight_layout()
fig.savefig('/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_pre_post_meno_deltas_reg_out_height.jpg', dpi=300)
print('Plot saved to /NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/female_pre_post_meno_deltas_reg_out_height.jpg')
plt.close()

print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))