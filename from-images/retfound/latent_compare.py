# nice nohup python3.7 -u latent_compare.py >> ./out/latent_compare.out &

import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind, pearsonr
import sys
import os
sys.path.append('/NVME/decrypted/scratch/olga/retinal-age/from-idps/')
import data_preprocessing as dp
import datetime

# correspondence between test name and stat name
stat_nm = {'ttest_ind': 't-value', 
           'cohend': 'Cohen\'s d', 
           'pearsonr': 'Pearson\'s r'}

def camelCase(st):
    cap = ''.join([st[i].upper() if st[i-1]==' ' else st[i] for i in range(len(st))])
    return cap.replace(' ', '')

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

def exp_df(idp):
    # Format explicit idps data
    print(f'Formatting {idp} data')
    covar = dp.format_covar(only_eid_inst=True)
    target = dp.format_target()
    idps = dp.format_idps(idp)
    df = dp.merge_data(target, idps, covar, save_distr=False, idp_name='exp_123')
    df = df.drop(columns=['age_00', 'age_01'])
    df.dropna(subset=['instance'], inplace=True)
    df['eye'] = '999' # unknown eye
    df['eid'] = df['eid'].astype(str)
    df['instance'] = df['instance'].astype(str)
    df['instance'] = df['instance'].str.split('.').str[0]
    df['eye'] = df['eye'].astype(str)
    df.index = df['eid']+'_'+df['eye']+'_'+df['instance']
    df = df.drop(columns=['eid', 'eye', 'instance'])
    print('\tdf shape:', df.shape)
    return df

def add_phen_col(df, phen):
    print(f'Adding {phen} column(s)')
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
        df.loc[(df['cata']==0) & (df['surg']==1), phen] = 1 # successful surgery (even this is unsure...)
        df.loc[(df['cata']==1) & (df['surg']==1), phen] = 0 # secondary cataract? 2 if sure, 0 if unsure
        df.loc[(df['cata']==1) & (df['surg']==0), phen] = 2 # untreated cataract
        print(df[phen].value_counts())

        # drop columns
        df = df.drop(columns=['cata', 'surg', 'eye', 'inst', '5441-0.0', '5441-1.0', '5441-2.0', '5441-3.0', '5324-0.0', '5324-1.0', '5324-2.0', '5324-3.0'])

    elif phen=='age_fold':
        annot_fl = '/NVME/decrypted/scratch/olga/data/retinal-age/old_eid_age_qc.csv'
        annot = pd.read_csv(annot_fl, header=None, names=['file', 'age', 'fold'])
        df = df.merge(annot, left_index=True, right_on='file', how='inner').set_index('file')
        df.index.name = None
    
    print('df shape:', df.shape)

    return df

def get_lv_list(df, drop_var):
    return df.columns.drop(drop_var)

def lv_compare(df1, df2, lvs, test):
    print(test, 'comparison')
    if test=='ttest_ind':
        # independent samples t-test if samples don't perfectly overlap
        tvals = [ttest_ind(df1[lv].values, df2[lv].values, nan_policy='omit')[0] for lv in lvs]
        pvals = [ttest_ind(df1[lv].values, df2[lv].values, nan_policy='omit')[1] for lv in lvs]
        df = pd.DataFrame({'t': tvals, 'p': pvals}, index=lvs)
        return tvals, pvals, df
    elif test=='cohend':
        ds = [cohend(df1[lv].values, df2[lv].values) for lv in lvs]
        return ds, None, None
    elif test=='pearsonr':
        # df1 and df2 must be matched samples
        corr = [pearsonr(df1[lv].values, df2[lv].values)[0] for lv in lvs]
        pvals = [pearsonr(df1[lv].values, df2[lv].values)[1] for lv in lvs]
        df = pd.DataFrame({'r': corr, 'p': pvals}, index=lvs)
        return corr, pvals, df

def plot_top_lvs(top_n, test, stat_df, df, phen, g1_nm, g2_nm, out_dir, out_nm):
    if test=='ttest_ind':
        print(f'Plotting 5 variables that best separate {g1_nm} from {g2_nm}')
        top_lvs = stat_df.index[np.argsort(np.abs(stat_df.iloc[:,0].values))].values[-top_n:]
        for i, lv in enumerate(top_lvs):
            sns.histplot(data=df, x=str(lv), hue=phen, stat='density', common_norm=False, kde=True, alpha=0.6)
            title = f'{str(lv)}' if 'exp_' in out_nm else f'{out_nm.replace("_", " ")} retfound LV n. {str(lv)}'
            plt.title(title)
            plt.tight_layout()
            os.makedirs(out_dir, exist_ok=True)
            plt.savefig(f'{out_dir}{out_nm}_top{(i-5)*(-1)}_{camelCase(g1_nm)}_{camelCase(g2_nm)}_{str(lv)}_kde.pdf')
            plt.close()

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
    plt.xlabel(stat_nm[test])
    plt.ylim(0, plt.ylim()[1]+25)
    title = 'Vascular IDP comparison' if 'exp_' in out_nm else 'RETFound LVs comparison'
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(f'{out_dir}{out_nm}_{stat_nm[test]}_hist.pdf')
    plt.close()
    print(f'Saved {out_dir}{out_nm}_{stat_nm[test]}_hist.pdf')

def plot_fold_age_corr(models, fold, out_dir):
    m_sets = [{0: 'train', 1: 'train', 2: 'train', 3: 'val', 4: 'test'}, # model 1
              {0: 'test', 1: 'train', 2: 'train', 3: 'train', 4: 'val'}, # model 2
              {0: 'val', 1: 'test', 2: 'train', 3: 'train', 4: 'train'}, # model 3
              {0: 'train', 1: 'val', 2: 'test', 3: 'train', 4: 'train'}, # model 4
              {0: 'train', 1: 'train', 2: 'val', 3: 'test', 4: 'train'}] # model 5
    corr_df = pd.DataFrame(columns=['model', 'latent', '|r|'])
    # Histogram of |r| between age and latents in the 5 models
    fig = plt.figure(figsize=(8, 6))
    for m, model in enumerate(models):
        fold_df = model[model['fold'] == fold]
        corrs = []
        for i in range(1024):
            corr, _ = pearsonr(fold_df[f'{i}'], fold_df['age'])
            corrs.append(np.abs(corr))
            corr_df = corr_df.append({'model': f'm{m+1} ({m_sets[m][fold]})', 'latent': i, '|r|': np.abs(corr)}, ignore_index=True)
        plt.hist(corrs, bins=100, alpha=0.5, label=f'm{m+1} ({m_sets[m][fold]}), mean={np.mean(corrs):.2f}, median={np.median(corrs):.2f}')
    plt.legend()
    plt.title(f'Fold {fold+1}')
    plt.xlabel('|Correlation| with age')
    plt.ylabel('Latent count')
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f'{out_dir}fold{fold+1}_age_corr_hist.pdf')
    plt.close()
    # Boxplot of |r| by model
    fig2 = plt.figure(figsize=(8, 6))
    sns.boxplot(x='model', y='|r|', data=corr_df)
    plt.title(f'Fold {fold+1}')
    plt.tight_layout()
    fig2.savefig(f'{out_dir}fold{fold+1}_age_corr_boxplot.pdf')
    plt.close()
    

def run_comparison(test, lv_fl, phen, g1, g1_nm, g2, g2_nm, g3, g3_nm, plot_top_n, out_dir, out_nm):
    if type(lv_fl)==list: # compare multiple latent spaces
        models = [add_phen_col(pkl2df(fl), phen) for fl in lv_fl]
        # For each fold plot correlation with age (histogram and boxplot)
        for f in range(len(lv_fl)):
            plot_fold_age_corr(models, f, out_dir)

    else: # compare groups within one latent space
        if 'age_cls' in out_nm: # retfound latents
            df = add_phen_col(pkl2df(lv_fl), phen)
        elif 'exp_123' in out_nm: # 123 explicit idps
            df = add_phen_col(exp_df('exp_123'), phen)
        elif 'exp_17' in out_nm: # 17 main explicit idps
            df = add_phen_col(exp_df('exp_17'), phen)
        os.makedirs(f'{out_dir}data/', exist_ok=True)
        df.to_csv(f'{out_dir}data/{out_nm}.csv', index=False)
        print(f'Data saved to {out_dir}data/{out_nm}.csv')
        lvs = get_lv_list(df, phen)
        stat0, pvals0, df0 = lv_compare(df[df[phen]==g1], df[df[phen]==g2], lvs, test)
        df0.to_csv(f'{out_dir}data/{out_nm}_{stat_nm[test]}_{camelCase(g1_nm)}_{camelCase(g2_nm)}.csv')
        print(f'{g1_nm} vs {g2_nm} |{stat_nm[test]}|')
        print(f'\tmean +- std: {np.mean(np.abs(stat0)):.2f} +- {np.std(np.abs(stat0)):.2f}')
        print(f'\tmin: {np.min(stat0):.2f}, max: {np.max(stat0):.2f}')
        sort0 = df0.index[np.argsort(np.abs(df0.iloc[:,0].values))].values
        print(f'\ttop 10 LVs: {sort0[-10:]}')
        stat1, pvals1, df1 = lv_compare(df[df[phen]==g1], df[df[phen]==g3], lvs, test)
        df1.to_csv(f'{out_dir}data/{out_nm}_{stat_nm[test]}_{camelCase(g1_nm)}_{camelCase(g3_nm)}.csv')
        print(f'{g1_nm} vs {g3_nm} |{stat_nm[test]}|')
        print(f'\tmean +- std: {np.mean(np.abs(stat1)):.2f} +- {np.std(np.abs(stat1)):.2f}')
        print(f'\tmin: {np.min(stat1):.2f}, max: {np.max(stat1):.2f}')
        sort1 = df1.index[np.argsort(np.abs(df1.iloc[:,0].values))].values
        print(f'\ttop 10 LVs: {sort1[-10:]}')
        stat2, pvals2, df2 = lv_compare(df[df[phen]==g2], df[df[phen]==g3], lvs, test)
        df2.to_csv(f'{out_dir}data/{out_nm}_{stat_nm[test]}_{camelCase(g2_nm)}_{camelCase(g3_nm)}.csv')
        print(f'{g2_nm} vs {g3_nm} |{stat_nm[test]}|')
        print(f'\tmean +- std: {np.mean(np.abs(stat2)):.2f} +- {np.std(np.abs(stat2)):.2f}')
        print(f'\tmin: {np.min(stat2):.2f}, max: {np.max(stat2):.2f}')
        sort2 = df2.index[np.argsort(np.abs(df2.iloc[:,0].values))].values
        print(f'\ttop 10 LVs: {sort2[-10:]}')
        df[phen] = df[phen].map({0: g1_nm, 1: g2_nm, 2: g3_nm})
        plot_top_lvs(plot_top_n, test, df0, df, phen, g1_nm, g2_nm, out_dir, out_nm)
        plot_top_lvs(plot_top_n, test, df1, df, phen, g1_nm, g3_nm, out_dir, out_nm)
        plot_top_lvs(plot_top_n, test, df2, df, phen, g2_nm, g3_nm, out_dir, out_nm)
        plot_stat_hist_3_groups(test, g1_nm, g2_nm, g3_nm,
                                [stat0,stat1,stat2], [pvals0,pvals1,pvals2], out_dir, out_nm)


if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    # ## 1024 LVs from RETFound model fine-tuned for age class
    # run_comparison(
    #     test = 'ttest_ind',
    #     lv_fl = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_cls_50ep_latent.pkl', 
    #     phen = 'cataract',
    #     g1 = 0, g1_nm = 'no cataract',
    #     g2 = 1, g2_nm = 'surgery',
    #     g3 = 2, g3_nm = 'cataract',
    #     plot_top_n = 5,
    #     out_dir = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/plots/cataract/',
    #     out_nm = 'cataract_age_cls'
    #     )
    # ## 123 explicit IDPs
    # run_comparison(
    #     test = 'ttest_ind',
    #     lv_fl = None, 
    #     phen = 'cataract',
    #     g1 = 0, g1_nm = 'no cataract',
    #     g2 = 1, g2_nm = 'surgery',
    #     g3 = 2, g3_nm = 'cataract',
    #     plot_top_n = 5,
    #     out_dir = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/plots/cataract/',
    #     out_nm = 'cataract_exp_123'
    #     )
    ## 1024 LVs from 5 RETFound models fine-tuned for age (5-fold cross-validation)
    run_comparison(
        test = None,
        lv_fl = [
            '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_both_model1_latent.pkl',
            '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_both_model2_latent.pkl',
            '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_both_model3_latent.pkl',
            '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_both_model4_latent.pkl',
            '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/age_50ep_both_model5_latent.pkl'
            ],
        phen = 'age_fold',
        g1 = None, g1_nm = None,
        g2 = None, g2_nm = None,
        g3 = None, g3_nm = None,
        plot_top_n = None,
        out_dir = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/plots/age_5_fold_LV_comparison/',
        out_nm = None
    )
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')