# nice nohup python3.7 -u latent_compare.py >> ./out/latent_compare.out &

import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind, pearsonr
import datetime

def cohend(x1, x2):
    numer = np.mean(x1)-np.mean(x2)
    denom = np.sqrt((np.std(x1)**2 + np.std(x2)**2)/2) # independent of n
    return numer/denom

def pkl2df(pkl_dir):
    print(f'Pickle to pandas df: {pkl_dir}')
    # transform pickle dict to pandas df
    with open(pkl_dir, 'rb') as fp:
        d = pickle.load(fp)
        num_cols = len(d[next(iter(d))][0]) # should be 1024 for retfound latents
        df = pd.DataFrame.from_dict({k: v[0] for k, v in d.items()}, orient='index', columns=[f'{i}' for i in range(num_cols)])
    return df

def add_phen_col(df, phen):
    print(f'Adding {phen} column')
    if phen=='eye':
        df[phen] = df.index.map(lambda x: x.split('_')[1])
    elif phen=='cataract':
        # map old eid to new eid
        map_df = pd.read_csv('/NVME/decrypted/ukbb/eid_map_tortuosity_to_vascx.csv', header=None)
        map_df = map_df.rename(columns={0: 'oldeid', 1:'neweid'})
        map_df[['oldeid', 'neweid']] = map_df[['oldeid', 'neweid']].astype(str)

        # df index to columns
        df['eid'] = df.index.str.split('_').str[0]
        df['eye'] = df.index.str.split('_').str[1]
        df['inst'] = df.index.str.split('_').str[2]
        # df['iter'] = df.index.str.split('_').str[3].str.split('.').str[0] # not needed

        # cataract data
        cata_cols = ['eid', '5441-0.0', '5441-1.0', '5441-2.0', '5441-3.0', '5324-0.0', '5324-1.0', '5324-2.0', '5324-3.0']
        cata = pd.read_csv('/NVME/decrypted/UKbiobank_90947/dataset_670066/refresh_2023_10_24/ukb675386.csv', usecols=cata_cols)
        cata['eid'] = cata['eid'].astype(str)

        # merge files
        temp = df.merge(map_df, left_on='eid', right_on='oldeid', how='inner').drop(columns=['eid'])
        df = temp.merge(cata, left_on='neweid', right_on='eid', how='inner').drop(columns=['eid', 'oldeid', 'neweid'])
        df[['eye', 'inst']] = df[['eye', 'inst']].astype(int) # add 'iter' if needed

        # add cataract column
        df['cata'] = 0
        # cataract in both eyes
        df.loc[(df['5441-2.0']==3) & (df['inst']==0), 'cata'] = 1 # instance 0
        df.loc[(df['5441-3.0']==3) & (df['inst']==1), 'cata'] = 1 # instance 1
        # cataract in left eye
        df.loc[(df['5441-2.0']==2) & (df['inst']==0) & (df['eye']==21015), 'cata'] = 1 # instance 0
        df.loc[(df['5441-3.0']==2) & (df['inst']==1) & (df['eye']==21015), 'cata'] = 1 # instance 1
        # cataract in right eye
        df.loc[(df['5441-2.0']==1) & (df['inst']==0) & (df['eye']==21016), 'cata'] = 1 # instance 0
        df.loc[(df['5441-3.0']==1) & (df['inst']==1) & (df['eye']==21016), 'cata'] = 1 # instance 1

        # add surgery column
        df['surg'] = 0
        # cataract surgery in both eyes
        df.loc[(df['5324-0.0']==4) | (df['5324-1.0']==4) | (df['5324-2.0']==4), 'surg'] = 1
        df.loc[(df['5324-3.0']==4) & (df['inst']==1), 'surg'] = 1 # specific to instance 1
        # cataract surgery in left eye
        df.loc[(df['eye']==21015) & ((df['5324-0.0']==3)|(df['5324-1.0']==3)|(df['5324-2.0']==3)), 'surg'] = 1
        df.loc[(df['eye']==21015) & (df['5324-3.0']==3) & (df['inst']==1), 'surg'] = 1 # specific to instance 1
        # cataract surgery in right eye
        df.loc[(df['eye']==21016) & ((df['5324-0.0']==2)|(df['5324-1.0']==2)|(df['5324-2.0']==2)), 'surg'] = 1
        df.loc[(df['eye']==21016) & (df['5324-3.0']==2) & (df['inst']==1), 'surg'] = 1 # specific to instance 1

        # 3 groups
        df.loc[(df['cata']==0) & (df['surg']==0), phen] = 0 # no cataract
        df.loc[(df['cata']==0) & (df['surg']==1), phen] = 1 # successful surgery
        df.loc[(df['cata']==1) & (df['surg']==1), phen] = 2 # secondary cataract
        df.loc[(df['cata']==1) & (df['surg']==0), phen] = 2 # untreated cataract
        print(df[phen].value_counts())

    return df

def get_lv_list(df, drop_var):
    return df.columns.drop(drop_var)

def lv_compare(df1, df2, lvs, test):
    print(test, 'comparison')
    if test=='ttest_ind':
        # independent samples t-test if samples don't perfectly overlap
        tvals = [ttest_ind(df1[lv].values, df2[lv].values, nan_policy='omit')[0] for lv in lvs]
        pvals = [ttest_ind(df1[lv].values, df2[lv].values, nan_policy='omit')[1] for lv in lvs]
        return tvals, pvals
    elif test=='cohend':
        ds = [cohend(df1[lv].values, df2[lv].values) for lv in lvs]
        return ds, None
    elif test=='pearsonr':
        # df1 and df2 must be matched samples
        corr = [pearsonr(df1[lv].values, df2[lv].values)[0] for lv in lvs]
        pvals = [pearsonr(df1[lv].values, df2[lv].values)[1] for lv in lvs]
        return corr, pvals

def plot_stat_hist_3_groups(test, g1, g2, g3, stat_ls, p_ls, out_dir, out_nm):
    print(f'Plotting {test} histograms')
    pvals = False if test=='cohend' else True
    n_sig0 = len([p for p in p_ls[0] if p<0.05/len(p_ls[0])]) if pvals else None
    label0=f'{g1} vs {g2}, {n_sig0}/1024 signif' if pvals else f'{g1} vs {g2}'
    sns.histplot(stat_ls[0], label=label0, color='tab:blue', alpha=0.6)
    n_sig1 = len([pval for pval in p_ls[1] if pval<0.05/len(p_ls[1])]) if pvals else None
    label1=f'{g1} vs {g3}, {n_sig1}/1024 signif' if pvals else f'{g1} vs {g3}'
    sns.histplot(stat_ls[1], label=label1, color='tab:orange', alpha=0.6)
    n_sig2 = len([pval for pval in p_ls[2] if pval<0.05/len(p_ls[2])]) if pvals else None
    label2=f'{g2} vs {g3}, {n_sig2}/1024 signif' if pvals else f'{g2} vs {g3}'
    sns.histplot(stat_ls[2], label=label2, color='tab:green', alpha=0.6)
    stat_nm = {'ttest_ind': 't-value', 
               'cohend': 'Cohen\'s d', 
               'pearsonr': 'Pearson\'s r'}
    plt.xlabel(stat_nm[test])
    plt.title('RETFound LVs comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{out_dir}{out_nm}_{stat_nm}_hist.pdf')
    plt.close()
    print(f'Saved {out_dir}{out_nm}_{stat_nm}_hist.pdf')

def run_comparison(test, lv_fl, phen, g1, g1_nm, g2, g2_nm, g3, g3_nm, out_dir, out_nm):
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    df = add_phen_col(pkl2df(lv_fl), phen)
    lvs = get_lv_list(df, phen)
    stat0, pvals0 = lv_compare(df[df[phen]==g1], df[df[phen]==g2], lvs, test)
    stat1, pvals1 = lv_compare(df[df[phen]==g1], df[df[phen]==g3], lvs, test)
    stat2, pvals2 = lv_compare(df[df[phen]==g2], df[df[phen]==g3], lvs, test)
    plot_stat_hist_3_groups(test, g1_nm, g2_nm, g3_nm,
                            [stat0,stat1,stat2], [pvals0,pvals1,pvals2], out_dir, out_nm)
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')


if __name__ == '__main__':
    run_comparison(
        test='ttest_ind',
        lv_fl = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_cls_50ep_latent.pkl', 
        phen = 'cataract',
        g1 = 0,
        g1_nm = 'no cataract',
        g2 = 1,
        g2_nm = 'successful surgery',
        g3 = 2,
        g3_nm = 'cataract',
        out_dir = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/plots/',
        out_nm = 'cataract_age_cls_LVs'
        )

