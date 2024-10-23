'''
Make phenofiles (phenofile and covariate file) for GWAS analysis with Regenie.
If 2 instances available, use instance 0.
Output phenofiles have the new eids.

Bash command:
$ nice nohup python3.8 -u gwas_phenofiles.py >> ./out/gwas_phenofiles.out &
'''

import pandas as pd
import datetime

def replace_oldeid_neweid(df, map_df):
    # replace old eid with new eid
    print('Replacing old eids with new eids')
    map_df = pd.read_csv(map_df, header=None)
    map_df = map_df.rename(columns={0: 'oldeid', 1:'neweid'})
    df = df.merge(map_df, left_on='eid', right_on='oldeid', how='left')
    missing_eids = df['oldeid'].isnull().sum()
    if missing_eids > 0:
        print(f'\tMissing eids in map file: {missing_eids}')
        print(f'\tFirst 10 missing eids: \n{df.loc[df["oldeid"].isnull(), "eid"].head(10)}')
    df = df.drop(columns=['oldeid', 'eid'])
    df = df.rename(columns={'neweid': 'eid'})
    df = df.dropna(subset=['eid']) # INSTEAD OF THIS FIX THE MAP FILE!!!
    df['eid'] = df['eid'].astype(int)
    return df

def select_instance(df):
    # if 2 instances available, use instance 0
    df = df.sort_values(by='inst')
    df = df.drop_duplicates(subset='eid', keep='first')
    return df

def make_phenofile(pheno_path, pheno_nm, map_df, out_dir):
    df = pd.read_csv(pheno_path)
    print(f'Shape of original phenofile: {df.shape}')
    df = select_instance(df)
    print(f'Shape after instance selection: {df.shape}')
    df = replace_oldeid_neweid(df, map_df)
    print(f'Shape after replacing old eid with new eid: {df.shape}')
    eid_inst_age = df[['eid', 'inst', 'true']].rename(columns={'true': 'age'})
    df = df[['eid', pheno_nm]]
    print(f'Shape of final phenofile: {df.shape}')
    df.to_csv(f'{out_dir}{pheno_nm}_phenofile.csv', index=False)
    print(f'Phenofile saved to {out_dir}{pheno_nm}_phenofile.csv')
    return eid_inst_age # eids, instances and age for the covariate file

def make_covarfile(eid_inst_age, cov_list, map_df, out_dir):
    print(f'\nMaking covariate file with {len(cov_list)} covariates')
    df = eid_inst_age
    # remove from cov_list the covariates that are already in df
    cov_list = [cov for cov in cov_list if cov not in df.columns]
    # remaining covariates
    for cov in cov_list:
        if cov == 'sex':
            dfc_path = '/NVME/decrypted/UKbiobank_90947/dataset_670188/ukb670188.csv'
            print(f'Adding "{cov}" from {dfc_path}')
            dfc = pd.read_csv(dfc_path, usecols=['eid', '31-0.0'])
            dfc = dfc.rename(columns={'31-0.0': 'sex'})
            df = df.merge(dfc, on='eid', how='left')
        elif cov == 'age2':
            print(f'Computing "{cov}"')
            df['age2'] = df['age']**2
        elif cov == 'age_sex':
            print(f'Computing "{cov}"')
            df['age_sex'] = df['age']*df['sex']
        elif cov == 'age2_sex':
            print(f'Computing "{cov}"')
            df['age2_sex'] = df['age2']*df['sex']
        elif cov == 'assessment_centre':
            dfc_path = '/NVME/decrypted/UKbiobank_90947/dataset_674618/ukb674618.csv'
            print(f'Adding "{cov}" from {dfc_path}')
            dfc = pd.read_csv(dfc_path, usecols=['eid', '54-0.0', '54-1.0'])
            df = df.merge(dfc, on='eid', how='left')
            df.loc[df['inst']==0, 'assessment_centre'] = df['54-0.0']
            df.loc[df['inst']==1, 'assessment_centre'] = df['54-1.0']
            df = df.drop(columns=['54-0.0', '54-1.0'])
        elif cov == 'genotype_measurement_batch':
            dfc_path = '/NVME/decrypted/UKbiobank_90947/dataset_670188/ukb670188.csv'
            print(f'Adding "{cov}" from {dfc_path}')
            dfc = pd.read_csv(dfc_path, usecols=['eid', '22000-0.0'])
            dfc = dfc.rename(columns={'22000-0.0': 'genotype_measurement_batch'})
            df = df.merge(dfc, on='eid', how='left')
        elif cov.startswith('PC'):
            dfc_path = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/diseases_cov/2022_11_23_covar_fix_diseases_cov.csv'
            print(f'Adding "{cov}" from {dfc_path}')
            dfc = pd.read_csv(dfc_path, usecols=['eid', cov])
            dfc = replace_oldeid_neweid(dfc, map_df)
            df = df.merge(dfc, on='eid', how='left')

    print(f'Shape of covariate file: {df.shape}')
    df.to_csv(f'{out_dir}{pheno_nm}_covarfile.csv', index=False)
    print(f'Covariate file saved to {out_dir}{pheno_nm}_covarfile.csv')


if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    map_df = '/NVME/decrypted/ukbb/eid_map_tortuosity_to_vascx.csv'
    pheno_path = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/both/true_pred_cole.csv'
    pheno_nm = 'delta_cole'
    cov_list = [
        'inst',
        'age',
        'sex',
        'age2',
        'age_sex',
        'age2_sex',
        'assessment_centre',
        'genotype_measurement_batch',
        'PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8', 'PC9', 'PC10',
        'PC11', 'PC12', 'PC13', 'PC14', 'PC15', 'PC16', 'PC17', 'PC18', 'PC19', 'PC20'
    ]
    out_dir = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/both/'
    eid_inst_age = make_phenofile(pheno_path, pheno_nm, map_df, out_dir)
    make_covarfile(eid_inst_age, cov_list, map_df, out_dir)
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
