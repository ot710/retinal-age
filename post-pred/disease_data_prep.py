'''
This script prepares the data for disease associations and survival analysis.
It's an expansion of Dennis Bontempi's survival analysis data prep script.

Bash command:
$ nice nohup python3.8 -u disease_data_prep.py >> ./out/disease_data_prep.out &
'''


import os
import datetime
import pandas as pd
import numpy as np
from scipy.stats import chi2
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer
from pathlib import Path
import gwas_phenofiles as gpf
import warnings
warnings.filterwarnings('ignore')


def little_mcar_test(df):
    """
    Test if data is missing completely at random (MCAR) using Little's MCAR test.
    Returns chi2, p, and dof values for missing vs non-missing data.
    """
    n_missing = df.isnull().values.sum()
    n_complete = df.shape[0] - n_missing
    n_cols = df.shape[1]
    # covariance matrix
    cov = df.cov()
    # determinant of the covariance matrix
    det_cov = np.linalg.det(cov)
    # statistics
    chi2_stat = -2 * n_complete * np.log(det_cov)
    dof = n_cols * (n_cols + 1) / 2
    p_val = 1 - chi2.cdf(chi2_stat, dof)
    return chi2_stat, p_val, dof
    

def load_ukb_dataset(
        dataset_base_path : Path,
        dataset_id : int,
        var_list : dict,
        var_name_mapping : dict = None,
        nrows : int = None
        ) -> pd.DataFrame:
    """
    Function to load a (subset of a) UKB dataset.

    Parameters:
        - dataset_base_path (Path): the path to the base UKB folder; this should contain the project ID.
        - dataset_id (str): the dataset/pull ID (e.g. 670188)
        - var_list (list): subset of the variables (columns of the DataFrame) to load
        - var_name_mapping (dict): dictionary storing the name mapping of the variables
        - nrows (int): number of rows to load
    """

    dataset_path = os.path.join(dataset_base_path, "dataset_%d"%dataset_id, "ukb%d.csv"%dataset_id)

    # load the UKB dataset
    print("Loading dataset %d from %s"%(dataset_id, dataset_path))
    ukb_dataset = pd.read_csv(dataset_path, usecols=["eid"] + var_list, nrows=nrows)
    
    if var_name_mapping is not None:
        # rename the columns following the mapping defined in the dictionary
        ukb_dataset.rename(columns=var_name_mapping, inplace=True)

    return ukb_dataset


def prep_ukb_dataset(
        ukb_data_dir = '/NVME/decrypted/UKbiobank_90947',
        var_selection_path = None
        ):
    # load the variable selection file
    var_selection = pd.read_csv(var_selection_path)
    # create a mapping between the UKB data-field names and the variable names in the var_selection file
    # this will be used to rename the columns in the UKB dataset
    var_selection_dict = dict(zip(var_selection["data_field"], var_selection["combined_description"]))
    df_list = []
    ukb_dataset_list = list(set(var_selection["ukb_dataset"]))
    for id in ukb_dataset_list:
        # populate a list with all the variables to extract from the UKB dataset
        var_set = var_selection[var_selection["ukb_dataset"] == id]
        var_all = var_set["data_field"].tolist()
        # load the UKB dataset, keeping only the selected variables (plus the eid)
        data = load_ukb_dataset(
            dataset_base_path = ukb_data_dir,
            dataset_id = id,
            var_list = var_all,
            var_name_mapping = var_selection_dict
            )
        df_list.append(data)
    # merge the datasets
    for i in range(len(df_list)-1):
        if i == 0:
            print("Merging datasets %d and %d"%(ukb_dataset_list[i], ukb_dataset_list[i+1]))
            ukb_all = pd.merge(df_list[i], df_list[i+1], on="eid", how="inner")
        else:
            print("Merging dataset %d"%(ukb_dataset_list[i+1]))
            ukb_all = pd.merge(ukb_all, df_list[i+1], on="eid", how="inner")
    return ukb_all


def clean_cov_data(df):
    # set sex=0 --> "F" and sex=1 --> "M"
    df['sex'] = df['sex'].replace({0: 'F', 1: 'M'})

    # SBP and DBP defined as the average between the two readings if the subjects have two measurements
    # otherwise, a single measurement is used
    df['sbp'] = df[['sbp_0_0', 'sbp_0_1']].mean(axis=1, skipna=True)
    df['dbp'] = df[['dbp_0_0', 'dbp_0_1']].mean(axis=1, skipna=True)

    # define hypertension as subjects with SBP > 140 or DBP > 90
    df['hypertension'] = ((df['sbp'] > 140) | (df['dbp'] > 90)).astype(int)

    # define diabetes as subjects with a non-na age_diabetes_0_0
    df['diabetes'] = df['age_diabetes_0_0'].notna().astype(int)

    # define ethnicity as factor based on the first digit (white vs non-white)
    df['ethnicity'] = 'non_white'
    df.loc[df['ethnicity_0_0'].str.startswith('1'), 'ethnicity'] = 'white'

    # for smoking, alcohol, sleep, income, and education, replace -1, -3 and -7 with NA
    vars_w_neg = ["smoking_0_0", "alcohol_0_0", "sleep_duration_0_0", "income_0_0", "ea_0_0", "ea_0_1", "ea_0_2", "ea_0_3", "ea_0_4", "ea_0_5"]
    df[vars_w_neg] = df[vars_w_neg].replace([-1, -3, -7], np.nan)

    # define education as the minimum value of non-NA education columns
    df['education'] = df[['ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5']].min(axis=1, skipna=True)
    
    # drop ununsed columns
    df.drop(columns=[
        'sbp_0_0', 'sbp_0_1', 'dbp_0_0', 'dbp_0_1', 'age_diabetes_0_0', 'ethnicity_0_0', 
        'ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5'
        ], inplace=True)
    
    return df


def clean_outcome_data(df):
    return df


def simple_impute(df):
    # replace NaNs with the mean of the column if numerical, or the mode if categorical
    imp_df = df.copy()
    imp_mean = SimpleImputer(strategy='mean')
    imp_mode = SimpleImputer(strategy='most_frequent')
    for col in imp_df.columns:
        if col != 'eid':
            # # exception for testosterone --> impute only for males # commented since females have it too
            # if col == 'testosterone_0_0':
            #     imp_df.loc[imp_df['sex']=='M', col] = imp_mean.fit_transform(imp_df.loc[imp_df['sex']=='M', [col]])
            if imp_df[col].dtype in ['float64', 'int64']:
                imp_df[col] = imp_mean.fit_transform(imp_df[[col]])
            else:
                imp_df[col] = imp_mode.fit_transform(imp_df[[col]])
    return imp_df


def multivar_impute(df):
    # impute missing values using the IterativeImputer
    imp_df = df.copy()
    imp_mv = IterativeImputer(max_iter=10, random_state=33)
    imp_df.iloc[:, 1:] = imp_mv.fit_transform(imp_df.iloc[:, 1:])
    return imp_df



def prep_cov_file(
        ukb_data_dir = '/NVME/decrypted/UKbiobank_90947',
        covar_selection_path = '/NVME/decrypted/scratch/olga/data/retinal-age/disease_cov_fields.csv',
        out_dir = '/NVME/decrypted/scratch/olga/data/retinal-age/',
        out_name = 'disease_cov',
        simple_impute = True,
        multivar_impute = True
        ):
    """
    Prepare and save the covariate file.
    """
    print("Preparing covariate file...")
    
    # prepare the UKB data
    ukb_all = prep_ukb_dataset(ukb_data_dir, covar_selection_path)

    # clean the data
    clean_df = clean_cov_data(ukb_all)

    # save clean (unimputed) dataset
    clean_df.to_csv(f'{out_dir}{out_name}.csv', index=False)
    print(f"Saved preprocessed dataset to {out_dir}{out_name}.csv")

    # check for missing data in each column
    print("Checking for missing data...")
    for col in clean_df.columns:
        n_mis = clean_df[col].isnull().sum()
        print(f"\t{col} has {n_mis} ({n_mis/len(clean_df[col])}%) missing values")

    # perform Little's MCAR test
    chi2_stat, p_val, dof = little_mcar_test(clean_df)
    print(f"Little's MCAR test: chi2 = {chi2_stat}, p = {p_val}, dof = {dof}")

    if simple_impute:
        print("Performing simple imputation (replace with mean or mode)...")
        sim_imp_df = simple_impute(clean_df)
        # save imputed dataset
        sim_imp_df.to_csv(f'{out_dir}{out_name}_imputed_simple.csv', index=False)
        print(f"Saved imputed dataset to {out_dir}{out_name}_imputed_simple.csv")
        
    if multivar_impute:
        print("Performing multivariate imputation (predict value from other columns)...")
        mv_imp_df = multivar_impute(clean_df)
        # save imputed dataset
        mv_imp_df.to_csv(f'{out_dir}{out_name}_imputed_multivar.csv', index=False)
        print(f"Saved imputed dataset to {out_dir}{out_name}_imputed_multivar.csv")


def prep_outcome_file(
        ukb_data_dir = '/NVME/decrypted/UKbiobank_90947',
        var_selection_path = '/NVME/decrypted/scratch/olga/data/retinal-age/disease_outcome_fields.csv',
        out_dir = '/NVME/decrypted/scratch/olga/data/retinal-age/',
        out_name = 'disease_outcomes'
        ):
    """
    Prepare and save the outcome file.
    """
    print("Preparing outcome file...")

    # prepare the UKB data
    ukb_all = prep_ukb_dataset(ukb_data_dir, var_selection_path)

    # clean the data
    clean_df = clean_outcome_data(ukb_all)

    # save clean outcome dataset
    clean_df.to_csv(f'{out_dir}{out_name}.csv', index=False)
    print(f"Saved disease outcome dataset to {out_dir}{out_name}.csv")


def prep_pheno_file(
        pheno_df = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/both/true_pred_cole.csv',
        pheno_list = ['delta_cole'],
        inst2keep = 'zero', # default 'zero' (inst 0 only), alt. 'first' (first available inst)
        out_path = '/NVME/decrypted/scratch/olga/data/retinal-age/surv_analysis_phenotypes.csv'
        ):
    """
    Prepare and save the phenotype file.
    """
    df = pd.read_csv(pheno_df, usecols=['eid', 'inst'] + pheno_list)
    if inst2keep == 'zero':
        df = df[df['inst'] == 0]
    elif inst2keep == 'first':
        df = df.sort_values(by='inst')
        df = df.drop_duplicates(subset='eid', keep='first')
    df = df.drop(columns=['inst'])
    df = gpf.replace_oldeid_neweid(df)
    df.to_csv(out_path, index=False)
    print("Saved phenotype file to %s"%out_path)


if __name__ == "__main__":
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    prep_cov_file()
    prep_outcome_file()
    prep_pheno_file()
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))