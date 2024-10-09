# nice nohup python3.7 -u data_preprocessing.py --target --no_covar >> ./out/data_preprocessing.out &
# --target: age, sex, VD_orig_artery, tau1_artery, etc.
# --no_covar: only include target and IDPs, no covariates

'''
Data preprocessing for retinal age prediction
- Load and format covariates, target, and IDPs
- Merge covariates, target, and IDPs
- Preprocess data (train-test split, rank INT, z-score) REMOVED RANKINT!
- Save preprocessed data (xtrain, xtest, ytrain, ytest)
'''

import config as cfg
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import scipy.stats as ss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import datetime

import warnings
warnings.filterwarnings('ignore')


def rank_INT(series, c=3.0/8, stochastic=False):
    """ 
    Perform rank-based inverse normal transformation on pandas series.
    If stochastic is True ties are given rank randomly, otherwise ties will
    share the same value. NaN values are ignored.
    Args:
        param1 (pandas.Series):   Series of values to transform
        param2 (Optional[float]): Constand parameter (Bloms constant)
        param3 (Optional[bool]):  Whether to randomise rank of ties
    
    Returns:
        pandas.Series
    """

    # Check input
    assert(isinstance(series, pd.Series))
    assert(isinstance(c, float))
    assert(isinstance(stochastic, bool))

    # Set seed
    np.random.seed(123)

    # Take original series indexes
    orig_idx = series.index

    # Drop NaNs
    series = series.loc[~pd.isnull(series)]

    # Get ranks
    if stochastic == True:
        # Shuffle by index
        series = series.loc[np.random.permutation(series.index)]
        # Get rank, ties are determined by their position in the series (hence
        # why we randomised the series)
        rank = ss.rankdata(series, method="ordinal")
    else:
        # Get rank, ties are averaged
        rank = ss.rankdata(series, method="average")

    # Convert numpy array back to series
    rank = pd.Series(rank, index=series.index)

    # Convert rank to normal distribution
    transformed = rank.apply(rank_to_normal, c=c, n=len(rank))

    return transformed.reindex(orig_idx, fill_value=np.NaN)

def rank_to_normal(rank, c, n):
    # Standard quantile function
    x = (rank - c) / (n - 2*c + 1)
    return ss.norm.ppf(x)

def dict2df(d):
    num_cols = len(d[next(iter(d))][0]) # should be 1024 for retfound latents
    df = pd.DataFrame.from_dict({k: v[0] for k, v in d.items()}, orient='index', columns=[f'{i}' for i in range(num_cols)])
    return df

def run_pca(df, n_pcs):
    print('PCA: ', n_pcs, 'PCs')
    pca = PCA(n_components=n_pcs)
    pcs = pca.fit_transform(df)
    pcdf = pd.DataFrame(data=pcs, columns=[f'pc_{i+1}' for i in range(n_pcs)], index=df.index)
    print('Explained variance ratio:', pca.explained_variance_ratio_)
    return pcdf


def format_covar(only_eid_inst=False):
    # Load covar file
    covar = pd.read_csv(cfg.cov_path+cfg.cov_file, index_col='eid', parse_dates=['date_AD'])
    
    # Continuous
    con_cov = ['PC'+str(i) for i in range(1,cfg.n_pcs+1)] # PCs
    if cfg.inc_eye_cov: con_cov += cfg.eye_cov
    if args.target != 'age': con_cov += ['age_center_both', 'age_center_both_2']
    # Categorical
    cat_cov = cfg.cat_cov
    if args.target != 'sex': cat_cov += ['sex']
    # Merge
    covar = covar[con_cov+cat_cov]
    
    # Binarize genotype measurement batch
    covar.loc[covar['genotype_measurement_batch']<0, 'genotype_measurement_batch'] = 0
    covar.loc[covar['genotype_measurement_batch']>0, 'genotype_measurement_batch'] = 1
    
    # One-hot encode assessment centre
    onehot_encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)
    assessment_centre_encoded = onehot_encoder.fit_transform(covar[['assessment_centre_both']])
    feature_names = onehot_encoder.get_feature_names(input_features=['assessment_centre_both'])
    assessment_centre_encoded = pd.DataFrame(assessment_centre_encoded, columns=feature_names)
    covar = pd.concat([covar, assessment_centre_encoded.set_index(covar.index)], axis=1).drop(columns=['assessment_centre_both'])

    covar = covar.reset_index()
    print('Covariate data shape:', covar.shape)

    return covar[['eid', 'instance']] if only_eid_inst else covar

def calc_age(yob, mob, ad):
    if pd.isna(yob) or pd.isna(mob) or pd.isna(ad):
        return None
    dob = pd.Timestamp(year=yob, month=mob, day=1)
    return (ad - dob) / pd.Timedelta(days=365.25)

def format_target():
    if args.target == 'age':
        # 34-0.0: year of birth
        # 52-0.0: month of birth
        # 53-0.0, 53-1.0: date of assessment
        cols = ['eid', '34-0.0', '52-0.0', '53-0.0', '53-1.0']
        df = pd.read_csv(cfg.old_ukb_path+cfg.old_ukb_file, usecols=cols)

        # Convert to datetime format
        df['53-0.0'] = pd.to_datetime(df['53-0.0'])
        df['53-1.0'] = pd.to_datetime(df['53-1.0'])

        # Calculate age row-wise
        df['age_00'] = df.apply(lambda row: calc_age(row['34-0.0'], row['52-0.0'], row['53-0.0']), axis=1)
        df['age_01'] = df.apply(lambda row: calc_age(row['34-0.0'], row['52-0.0'], row['53-1.0']), axis=1)

        print('Target data shape:', df.shape)
    
        return df[['eid', 'age_00', 'age_01']]
    
    elif args.target == 'sex':
        cols = ['eid', '31-0.0']
        df = pd.read_csv(cfg.old_ukb_path+cfg.old_ukb_file, usecols=cols)

        print('Target data shape:', df.shape)

        return df.rename(columns={'31-0.0': 'sex'})
    
    else: # explicit IDPs
        idp = pd.read_csv(cfg.exp_idp_path+cfg.exp_idp_file, usecols=['eid', args.target])

        print('Target data shape:', idp.shape)

        return idp


def format_idps(idp, pc=None):
    if idp=='ret_pre_lvs': # LVs from retfound pretrained model
        with open(cfg.ret_path+cfg.ret_pre_lvs, 'rb') as fp:
            idps = dict2df(pickle.load(fp))
        idps['eid'] = idps.index.map(lambda x: int(x.split('_')[0]))
        idps['eye'] = idps.index.map(lambda x: int(x.split('_')[1]))
        idps['instance'] = idps.index.map(lambda x: int(x.split('_')[2]))
        idps = idps[idps['eye']==21015].drop(columns=['eye'])
        # drop duplicates (same eid and instance) for now, later take mean
        idps = idps.drop_duplicates(subset=['eid','instance'], keep='first')
        # PCA
        if pc is not None:
            pcs = run_pca(idps.drop(columns=['eid', 'instance']), n_pcs=pc)
            idps = pd.concat([idps[['eid', 'instance']], pcs], axis=1)
    
    elif idp=='ret_age_cls_lvs': # LVs from retfound model fine-tuned for 5 age classes
        with open(cfg.ret_path+cfg.ret_age_cls_lvs, 'rb') as fp:
            idps = dict2df(pickle.load(fp))
        idps['eid'] = idps.index.map(lambda x: int(x.split('_')[0]))
        idps['eye'] = idps.index.map(lambda x: int(x.split('_')[1]))
        idps['instance'] = idps.index.map(lambda x: int(x.split('_')[2]))
        idps = idps[idps['eye']==21015].drop(columns=['eye'])
        # drop duplicates (same eid and instance) for now, later take mean
        idps = idps.drop_duplicates(subset=['eid','instance'], keep='first')
        # PCA
        if pc is not None:
            pcs = run_pca(idps.drop(columns=['eid', 'instance']), n_pcs=pc)
            idps = pd.concat([idps[['eid', 'instance']], pcs], axis=1)

    elif idp=='exp_123': # all 123 explicit vascular IDPs
        idps = pd.read_csv(cfg.exp_idp_path+cfg.exp_idp_file, index_col=0)
        idps = idps.reset_index().rename(columns={'index':'eid'})

    elif idp=='exp_17': # main 17 explicit vascular IDPs
        idps = pd.read_csv(cfg.exp_idp_path+cfg.exp_idp_file, index_col=0)
        idps = idps[cfg.exp_17_idps]
        idps = idps.reset_index().rename(columns={'index':'eid'})

    print('IDP data shape:', idps.shape)

    return idps

def merge_data(target, idps, covar, save_distr, idp_name):
    if 'exp' in idp_name: merge_on = 'eid'
    else: merge_on = ['eid', 'instance']
    if covar is None:
        df = idps.merge(target, how='left', on='eid')
    else:
        df_temp = covar.merge(idps, how='inner', on=merge_on)
        df = df_temp.merge(target, how='left', on='eid')

    if save_distr:
        os.makedirs('figures', exist_ok=True)
        df.hist(figsize=(40,40), bins=100)
        plt.tight_layout()
        plt.savefig(f'figures/{idp_name}_tgt_{args.target}_raw_distr.pdf')
        plt.close()
        print(f'Raw data distribution saved to figures/{idp_name}_tgt_{args.target}_raw_distr.pdf')
    
    print('Merged data shape:', df.shape)

    return df

def preproc(df, save_distr, idp_name):
    # Format target if age
    if args.target == 'age':
        df.loc[df['instance']==0, args.target] = df.loc[df['instance']==0, args.target+'_00']
        df.loc[df['instance']==1, args.target] = df.loc[df['instance']==1, args.target+'_01']
        df = df.drop(columns=['eid', 'instance', args.target+'_00', args.target+'_01'])
    else:
        df = df.drop(columns=['eid', 'instance'])

    # Drop subjects with missing target
    df = df.dropna(subset=[args.target])
    print('Data shape after dropping missing target and useless columns:', df.shape)

    # Train-test split
    x, y = df.drop(args.target, axis=1), df[[args.target]]
    xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=cfg.test_size, random_state=5)

    # (Rank INT and) z-score xtrain and xtest (y stays in its unit)
    scaler = StandardScaler()
    dataframes = [xtrain, xtest]
    for dataframe in dataframes:
        cat_cols = ['sex', 'instance', 'genotype_measurement_batch', 
                    'assessment_centre_both_11014.0', 'assessment_centre_both_11016.0', 
                    'assessment_centre_both_11018.0', 'assessment_centre_both_11020.0', 
                    'assessment_centre_both_11021.0', 'assessment_centre_both_11022.0', 
                    'assessment_centre_both_11024.0', 'assessment_centre_both_nan']
        cols=[col for col in dataframe.columns if col not in cat_cols]
        # # INT columns except categorical
        # print(dataframe.info())
        # print('Rank INT continuous variables...')
        # dataframe[cols] = dataframe[cols].apply(rank_INT, axis=0)
        # Z-score columns except categorical
        print('Z-scoring continuous variables...')
        dataframe[cols] = scaler.fit_transform(dataframe[cols])
        print('Done')

    if save_distr:
        dataframes = dataframes+[ytrain, ytest]
        d_names = ['xtrain', 'xtest', 'ytrain', 'ytest']
        for d in range(len(dataframes)):
            dataframes[d].hist(figsize=(40,40), bins=100)
            plt.tight_layout()
            plt.savefig(f'figures/{idp_name}_tgt_{args.target}_{d_names[d]}_distr.pdf')
            plt.close()
            print(f'Preproc data distribution in figures/{idp_name}_tgt_{args.target}_{d_names[d]}_distr.pdf')

    return (xtrain, xtest, ytrain, ytest)

def export_data(data, data_names, idp_name):
    for d, d_name in enumerate(data_names):
        data[d].reset_index(drop=True, inplace=True)
        print(d_name, 'shape:', data[d].shape)
        if args.no_covar:
            file_name = f'{cfg.data_path}{idp_name}_tgt_{args.target}_{d_name}_no_covar.csv'
        else:
            file_name = f'{cfg.data_path}{idp_name}_tgt_{args.target}_{d_name}.csv'
        data[d].to_csv(file_name)
        print('Data saved to', file_name)

def run_preproc(idp, pc=None, save_raw_distr=False, save_prep_distr=False, idp_name=None):
    print('\nStart time:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    print(args)
    print('IDP:', idp, 'PC:', pc)
    print('Save raw data distribution:', save_raw_distr)
    print('Save preprocessed data distribution:', save_prep_distr)
    if args.no_covar:
        covar = None
    else:
        covar = format_covar()
    target = format_target()
    idps = format_idps(idp, pc)
    df = merge_data(target, idps, covar, save_raw_distr, idp_name)
    xtrain, xtest, ytrain, ytest = preproc(df, save_prep_distr, idp_name)
    export_data([xtrain,xtest,ytrain,ytest], ['xtrain','xtest','ytrain','ytest'], idp_name)
    print('End time:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

if __name__ == '__main__':
    # Parse arguments
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=str, default='age', help='Target variable: age, sex, VD_orig_artery, tau1_artery, etc.')
    parser.add_argument('--no_covar', action='store_true', help='Include only target and IDPs')
    args = parser.parse_args()

    run_preproc(idp='ret_pre_lvs', save_raw_distr=False, idp_name='ret_pre_lvs')
    run_preproc(idp='ret_pre_lvs', pc=123, idp_name='ret_pre_123pcs')
    run_preproc(idp='ret_pre_lvs', pc=30, idp_name='ret_pre_30pcs')
    run_preproc(idp='ret_pre_lvs', pc=17, idp_name='ret_pre_17pcs')
    run_preproc(idp='ret_age_cls_lvs', idp_name='ret_age_cls_lvs')
    run_preproc(idp='ret_age_cls_lvs', pc_123=True, idp_name='ret_age_cls_123pcs')
    run_preproc(idp='ret_age_cls_lvs', pc_17=True, idp_name='ret_age_cls_17pcs')
    run_preproc(idp='exp_123', idp_name='exp_123')
    run_preproc(idp='exp_17', idp_name='exp_17')