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
from pyampute.exploration.mcar_statistical_tests import MCARTest
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from pathlib import Path
import gwas_phenofiles as gpf
import warnings
warnings.filterwarnings('ignore')
    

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


def format_cov_data(df):
    # SBP and DBP defined as the average between the two readings if the subjects have two measurements
    # otherwise, a single measurement is used
    df['sbp'] = df[['sbp_0_0', 'sbp_0_1']].mean(axis=1, skipna=True)
    df['dbp'] = df[['dbp_0_0', 'dbp_0_1']].mean(axis=1, skipna=True)

    # define medication by type for both sexes
    df['med_chol'] = ((df['m_med_0_0']==1) | (df['m_med_0_1']==1) | (df['m_med_0_2']==1) | (df['f_med_0_0']==1) | (df['f_med_0_1']==1) | (df['f_med_0_2']==1) | (df['f_med_0_3']==1)).astype(int)
    df['med_bp'] = ((df['m_med_0_0']==2) | (df['m_med_0_1']==2) | (df['m_med_0_2']==2) | (df['f_med_0_0']==2) | (df['f_med_0_1']==2) | (df['f_med_0_2']==2) | (df['f_med_0_3']==2)).astype(int)
    df['med_diab'] = ((df['m_med_0_0']==3) | (df['m_med_0_1']==3) | (df['m_med_0_2']==3) | (df['f_med_0_0']==3) | (df['f_med_0_1']==3) | (df['f_med_0_2']==3) | (df['f_med_0_3']==3)).astype(int)
    df['med_hrt'] = ((df['f_med_0_0']==4) | (df['f_med_0_1']==4) | (df['f_med_0_2']==4) | (df['f_med_0_3']==4)).astype(int)
    df['med_contr'] = ((df['f_med_0_0']==5) | (df['f_med_0_1']==5) | (df['f_med_0_2']==5) | (df['f_med_0_3']==5)).astype(int)

    # define dyslipidemia as subjects with cholesterol >= 5 or HDL <= 1 or LDL >=4.1 or triglycerides >= 2.2 or cholesterol medication
    df['dyslipidemia'] = ((df['cholesterol_0_0']>=5) | (df['hdl_0_0']<=1) | (df['ldl_0_0']>=4.1) | (df['triglycerides_0_0']>=2.2) | (df['med_chol'])).astype(int)

    # define hypertension as subjects with SBP > 140 or DBP > 90 or BP medication
    df['hypertension'] = ((df['sbp']>140) | (df['dbp']>90) | (df['med_bp'])).astype(int)

    # define diabetes as subjects with a non-na age_diabetes_0_0 or glucose > 7 or diabetes medication
    # see https://doi.org/10.1038/s41467-023-36013-1
    df['diabetes'] = ((df['age_diabetes_0_0'].notna()) | (df['glucose_0_0']>=11.1) | (df['hba1c_0_0']>=48) | (df['med_diab'])).astype(int)

    # define ethnicity as factor based on the first digit (white vs non-white)
    df['ethnicity_w'] = df['ethnicity_0_0'].astype(str).str.startswith('1').astype(int)

    # define education as low (1), medium (2), high (3) following ISCED classification
    # hi2lo_order = [1, 5, 6, 2, 3, 4, -7] # highest to lowest in UKB data
    # ukb2cat = {1:3, 5:3, 6:2, 2:2, 3:1, 4:1, -7:1, -3:np.nan} # corresponding category (1=low, 3=high)
    # alternatively, keep all categories but order from lowest to highest
    ukb2cat = {-7:0, 4:1, 3:2, 2:3, 6:4, 5:5, 1:6, -3:np.nan} # reordered (1=low, 7=high)
    # map all ea variables using the ukb2cat dictionary
    df[['ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5']] = df[['ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5']].replace(ukb2cat)
    # take the highest value across all non-nan variables
    df['education'] = df[['ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5']].max(axis=1, skipna=True)

    # for smoking, alcohol, sleep, and income, replace -1, -3 and -7 with NA
    vars_w_neg = ["smoking_0_0", "alcohol_0_0", "sleep_duration_0_0", "income_0_0"]
    df[vars_w_neg] = df[vars_w_neg].replace([-1, -3, -7], np.nan)

    # standardize continuous variables
    con_var = ['age_0_0', 'cholesterol_0_0', 'hdl_0_0', 'ldl_0_0', 'testosterone_0_0', 'glucose_0_0',
               'hba1c_0_0', 'triglycerides_0_0', 'townsend_0_0', 'sleep_duration_0_0', 'bmi_0_0', 
               'sbp', 'dbp']
    for var in con_var:
        df[f'{var}_z'] = (df[var] - df[var].mean()) / df[var].std()

    # drop ununsed columns
    df.drop(columns=[
        'sbp_0_0', 'sbp_0_1', 'dbp_0_0', 'dbp_0_1', 'age_diabetes_0_0', 'ethnicity_0_0', 
        'ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5', 
        'm_med_0_0', 'm_med_0_1', 'm_med_0_2', 'f_med_0_0', 'f_med_0_1', 'f_med_0_2', 'f_med_0_3'
        ] + con_var, inplace=True)
    
    return df


def format_outcome_data(df):
    return df


def simple_impute(df, cat_var):
    # replace NaNs with the mean (for continuous) or the mode (for categorical) of the column
    imp_df = df.copy()
    imp_mean = SimpleImputer(strategy='mean')
    imp_mode = SimpleImputer(strategy='most_frequent')
    for col in imp_df.columns:
        if col != 'eid':
            # # exception for testosterone --> impute only for males # commented since females have it too
            # if col == 'testosterone_0_0':
            #     imp_df.loc[imp_df['sex_m']==1, col] = imp_mean.fit_transform(imp_df.loc[imp_df['sex_m']==1, [col]])
            if col in cat_var:
                print(f'Imputing {col} with mode')
                imp_df[col] = imp_mode.fit_transform(imp_df[[col]])
            else:
                print(f'Imputing {col} with mean')
                imp_df[col] = imp_mean.fit_transform(imp_df[[col]])
    return imp_df

def knn_impute(df, k, cat_var): # k should be odd to avoid 0.5 values in binary variables
    # replace NaNs with the mean of k-nearest neighbors
    imp_df = df.copy()
    imp_knn = KNNImputer(n_neighbors=k)
    imp_df.iloc[:, 1:] = imp_knn.fit_transform(imp_df.iloc[:, 1:])
    # round categorical variables
    for var in cat_var:
        print(f'Rounding {var} imputed values to closest integer')
        imp_df[var] = imp_df[var].round().astype(int)
    # clip income to 1-5 range
    imp_df['income_0_0'].clip(1, 5, inplace=True)
    return imp_df

def iter_impute(df, cat_var):
    # impute missing values using the IterativeImputer
    imp_df = df.copy()
    imp_iter = IterativeImputer(max_iter=10, random_state=33)
    imp_df.iloc[:, 1:] = imp_iter.fit_transform(imp_df.iloc[:, 1:])
    # round categorical variables values
    for var in cat_var:
        print(f'Rounding {var} imputed values to closest integer')
        imp_df[var] = imp_df[var].round().astype(int)
    # clip income to 1-5 range
    imp_df['income_0_0'].clip(1, 5, inplace=True)
    return imp_df


def prep_cov_file(
        ukb_data_dir = '/NVME/decrypted/UKbiobank_90947',
        covar_selection_path = '/NVME/decrypted/scratch/olga/data/retinal-age/disease_cov_fields.csv',
        out_dir = '/NVME/decrypted/scratch/olga/data/retinal-age/',
        out_name = 'disease_cov',
        do_simple_impute = True,
        do_knn_impute = False,
        do_iter_impute = True,
        cat_var = ['ethnicity_w', 'alcohol_0_0', 'smoking_0_0', 'education', 'income_0_0']
        ):
    """
    Prepare and save the covariate file.
    """
    print("Preparing covariate file...")
    
    # prepare the UKB data
    ukb_all = prep_ukb_dataset(ukb_data_dir, covar_selection_path)

    # clean the data
    clean_df = format_cov_data(ukb_all)

    # save clean (unimputed) dataset
    clean_df.to_csv(f'{out_dir}{out_name}.csv', index=False)
    print(f"Saved preprocessed dataset to {out_dir}{out_name}.csv")

    # check for missing data in each column
    print("Checking for missing data...")
    for col in clean_df.columns:
        n_mis = clean_df[col].isnull().sum()
        print(f"\t{col} has {n_mis} ({np.round(n_mis/len(clean_df[col])*100, 2)}%) missing values")

    # perform Little's MCAR test
    mt = MCARTest(method="little")
    pval = mt.little_mcar_test(clean_df)
    print(f"Little's MCAR test: p = {pval} (p < 0.05 indicates data is not MCAR)")

    if do_simple_impute:
        print("Performing simple imputation (replace with mean or mode)...")
        sim_imp_df = simple_impute(clean_df, cat_var=cat_var)
        sim_imp_df.to_csv(f'{out_dir}{out_name}_imputed_simple.csv', index=False)
        print(f"Saved imputed dataset to {out_dir}{out_name}_imputed_simple.csv")

    if do_knn_impute:
        print("Performing KNN imputation (replace with mean of k-nearest neighbors)...")
        knn_imp_df = knn_impute(clean_df, k=5, cat_var=cat_var) # k should be odd
        knn_imp_df.to_csv(f'{out_dir}{out_name}_imputed_knn.csv', index=False)
        print(f"Saved imputed dataset to {out_dir}{out_name}_imputed_knn.csv")
        
    if do_iter_impute:
        print("Performing iterative imputation (predict value from other columns)...")
        iter_imp_df = iter_impute(clean_df, cat_var=cat_var)
        iter_imp_df.to_csv(f'{out_dir}{out_name}_imputed_iter.csv', index=False)
        print(f"Saved imputed dataset to {out_dir}{out_name}_imputed_iter.csv")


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
    clean_df = format_outcome_data(ukb_all)

    # save clean outcome dataset
    clean_df.to_csv(f'{out_dir}{out_name}.csv', index=False)
    print(f"Saved disease outcome dataset to {out_dir}{out_name}.csv")


def prep_pheno_file(
        pheno_df = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/both/true_pred_cole.csv',
        pheno_list = ['delta_cole'],
        inst2keep = 'zero', # default 'zero' (inst 0 only), alt. 'first' (first available inst)
        out_dir = '/NVME/decrypted/scratch/olga/data/retinal-age/',
        out_name = 'disease_pheno'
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
    df.to_csv(f'{out_dir}{out_name}.csv', index=False)
    print(f"Saved phenotype file to {out_dir}{out_name}.csv")


if __name__ == "__main__":
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    prep_cov_file()
    prep_outcome_file()
    prep_pheno_file()
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))