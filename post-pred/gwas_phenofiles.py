'''
Make phenofiles (phenofile, covariate file, iids file) for GWAS analysis with Regenie.
If 2 instances available, use instance 0.
Output files have the new eids under columns 'FID' and 'IID' (no header for iids). 
The 3 files have matched cohorts, without any missing data.

Bash command:
nice nohup python3.8 -u gwas_phenofiles.py >> ./out/gwas_phenofiles.out &
'''

import pandas as pd
import numpy as np
import datetime

def replace_oldeid_neweid(df, map_df='/NVME/decrypted/ukbb/eid_map_tortuosity_to_vascx.csv'):
    # replace old eid with new eid
    print('Replacing old eids with new eids')
    map_df = pd.read_csv(map_df, header=None)
    map_df = map_df.rename(columns={0: 'oldeid', 1:'neweid'})
    df = df.merge(map_df, left_on='eid', right_on='oldeid', how='left')
    missing_eids = df['oldeid'].isnull().sum()
    if missing_eids > 0:
        print(f'\tMissing eids in mapping file: {missing_eids}') # because they don't have genetic data
        print(f'\tFirst 10 missing eids: \n{df.loc[df["oldeid"].isnull(), "eid"].head(10)}')
    df = df.drop(columns=['oldeid', 'eid'])
    df = df.rename(columns={'neweid': 'eid'})
    # drop rows whose eid is not in mapping file
    df = df.dropna(subset=['eid'])
    df['eid'] = df['eid'].astype(int)
    return df

def select_instance(df):
    # if 2 instances available, use instance 0
    df = df.sort_values(by='inst')
    df = df.drop_duplicates(subset='eid', keep='first')
    return df

def make_phenofile(pheno_path, pheno_nm, map_df):
    print(f'\nMaking phenofile for "{pheno_nm}"')
    df = pd.read_csv(pheno_path)
    print(f'Shape of original phenofile: {df.shape}')
    df = select_instance(df)
    print(f'Shape after instance selection: {df.shape}')
    df = replace_oldeid_neweid(df, map_df)
    print(f'Shape after replacing old eid with new eid: {df.shape}')
    eid_inst_age = df[['eid', 'inst', 'true']].rename(columns={'true': 'age'})
    df = df[['eid', pheno_nm]]
    print(f'Shape after pruning unused columns: {df.shape}')
    return df, eid_inst_age # eids, instances and age for the covariate file

def make_covarfile(eid_inst_age, cov_list, map_df):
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
        elif cov == 'height':
            dfc_path = '/NVME/decrypted/UKbiobank_90947/dataset_670188/ukb670188.csv'
            print(f'Adding "{cov}" from {dfc_path}')
            dfc = pd.read_csv(dfc_path, usecols=['eid', '50-0.0', '50-1.0'])
            df = df.merge(dfc, on='eid', how='left')
            df.loc[df['inst']==0, 'height'] = df['50-0.0']
            df.loc[df['inst']==1, 'height'] = df['50-1.0']
            df = df.drop(columns=['50-0.0', '50-1.0'])
        elif cov == 'height2':
            print(f'Computing "{cov}"')
            df['height2'] = df['height']**2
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
            # binarize
            dfc['genotype_measurement_batch'] = dfc['genotype_measurement_batch'].apply(lambda x: 1 if x>0 else 0)
            print(f'\tUnique values in genotype_measurement_batch: {dfc["genotype_measurement_batch"].unique()}')
            df = df.merge(dfc, on='eid', how='left')
        elif cov.startswith('PC'):
            dfc_path = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/diseases_cov/2022_11_23_covar_fix_diseases_cov.csv'
            print(f'Adding "{cov}" from {dfc_path}')
            dfc = pd.read_csv(dfc_path, usecols=['eid', cov])
            dfc = replace_oldeid_neweid(dfc, map_df)
            df = df.merge(dfc, on='eid', how='left')
        elif cov in ['spherical_power', 'cylindrical_power']:
            dfc_path = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/diseases_cov/2022_11_23_covar_fix_diseases_cov.csv'
            print(f'Adding "{cov}" from {dfc_path}')
            dfc = pd.read_csv(dfc_path, usecols=['eid', cov+'_00', cov+'_10'])
            dfc = replace_oldeid_neweid(dfc, map_df)
            df = df.merge(dfc, on='eid', how='left')
            df.loc[df['inst']==0, cov] = df[cov+'_00']
            df.loc[df['inst']==1, cov] = df[cov+'_10']
            df = df.drop(columns=[cov+'_00', cov+'_10'])
        elif cov in ['spherical_power2', 'cylindrical_power2']:
            dfc_path = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/diseases_cov/2022_11_23_covar_fix_diseases_cov.csv'
            print(f'Computing "{cov}"')
            df[cov] = df[cov[:-1]]**2
            
    print(f'Shape of covariate file: {df.shape}')
    return df

def match_pheno_covar(pheno_df, covar_df):
    print('\nMatching phenofile and covariate file (drop nans)')
    pheno_df.dropna(inplace=True)
    covar_df.dropna(inplace=True)
    pheno_df = pheno_df.loc[pheno_df['eid'].isin(covar_df['eid'])]
    covar_df = covar_df.loc[covar_df['eid'].isin(pheno_df['eid'])]
    print(f'Shape of phenofile after matching: {pheno_df.shape}')
    print(f'Shape of covariate file after matching: {covar_df.shape}')
    return pheno_df, covar_df

def rename_eid_col(df):
    df = df.rename(columns={'eid': 'FID'})
    df['IID'] = df['FID']
    # have FID and IID as first columns
    df = df[['FID', 'IID'] + [col for col in df.columns if col not in ['FID', 'IID']]]
    return df

def save_file(df, out_dir, pheno_nm, file_nm):
    df = rename_eid_col(df)
    print(f'Shape of final {file_nm}: {df.shape}')
    df.to_csv(f'{out_dir}{pheno_nm}_{file_nm}.csv', index=False, sep='\t')
    print(f'\t{file_nm} saved to {out_dir}{pheno_nm}_{file_nm}.csv')
    return df

def make_save_iids(pheno_df, out_dir):
    iids = pheno_df[['FID', 'IID']]
    print(f'\nShape of iids file: {iids.shape}')
    iids.to_csv(f'{out_dir}iids.txt', index=False, header=False, sep='\t')
    print(f'\tiids file saved to {out_dir}iids.txt')


if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    for sex_group in ['both', 'female', 'male']:
        print(f'\nMaking phenofiles for {sex_group} group')
        # Params
        map_df = '/NVME/decrypted/ukbb/eid_map_tortuosity_to_vascx.csv'
        pheno_path = f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/{sex_group}/true_pred_cole.csv'
        pheno_nm = 'delta_cole'
        if sex_group == 'both': # include sex as covariate
            cov_list = [
                'inst',
                'age',
                'sex',
                'age2',
                'age_sex',
                'age2_sex',
                'height',
                'height2',
                'assessment_centre',
                'genotype_measurement_batch',
                'spherical_power', 'cylindrical_power',
                'spherical_power2', 'cylindrical_power2',
                'PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8', 'PC9', 'PC10',
                'PC11', 'PC12', 'PC13', 'PC14', 'PC15', 'PC16', 'PC17', 'PC18', 'PC19', 'PC20'
            ]
        else: # exclude sex from covariates
            cov_list = [
                'inst',
                'age',
                'age2',
                'height',
                'height2',
                'assessment_centre',
                'genotype_measurement_batch',
                'spherical_power', 'cylindrical_power',
                'spherical_power2', 'cylindrical_power2',
                'PC1', 'PC2', 'PC3', 'PC4', 'PC5', 'PC6', 'PC7', 'PC8', 'PC9', 'PC10',
                'PC11', 'PC12', 'PC13', 'PC14', 'PC15', 'PC16', 'PC17', 'PC18', 'PC19', 'PC20'
            ]
        out_dir = f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/{sex_group}/'
        # Make files
        pheno_df, eid_inst_age = make_phenofile(pheno_path, pheno_nm, map_df)
        covar_df = make_covarfile(eid_inst_age, cov_list, map_df)
        # Match files (drop all nans)
        pheno_df, covar_df = match_pheno_covar(pheno_df, covar_df)
        # Save phenofile
        final_pheno = save_file(pheno_df, out_dir, pheno_nm, 'phenofile')
        # Save covariate file
        save_file(covar_df, out_dir, pheno_nm, 'covarfile')
        # Make and save iids file
        make_save_iids(final_pheno, out_dir)
    print('\nEnd:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')
