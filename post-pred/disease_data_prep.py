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


def format_data(df):
    # SBP and DBP defined as the average between the two readings if the subjects have two measurements
    # otherwise, a single measurement is used
    df['sbp_0'] = df[['sbp_0_0', 'sbp_0_1']].mean(axis=1, skipna=True)
    df['dbp_0'] = df[['dbp_0_0', 'dbp_0_1']].mean(axis=1, skipna=True)
    df['sbp_1'] = df[['sbp_1_0', 'sbp_1_1']].mean(axis=1, skipna=True)
    df['dbp_1'] = df[['dbp_1_0', 'dbp_1_1']].mean(axis=1, skipna=True)

    # waist/hip ratio
    df['whr_0'] = df['waist_0'] / df['hip_0']
    df['whr_1'] = df['waist_1'] / df['hip_1']

    # neutrophil/lymphocyte ratio when non-zero values
    df['nlr_0'] = np.nan
    df['nlr_1'] = np.nan
    df.loc[(df['neutrophil_0'] > 0) & (df['lymphocyte_0'] > 0), 'nlr_0'] = df['neutrophil_0'] / df['lymphocyte_0']
    df.loc[(df['neutrophil_1'] > 0) & (df['lymphocyte_1'] > 0), 'nlr_1'] = df['neutrophil_1'] / df['lymphocyte_1']

    # define medication by type for both sexes
    df['med_chol_0'] = ((df['m_med_0_0']==1) | (df['m_med_0_1']==1) | (df['m_med_0_2']==1) | (df['f_med_0_0']==1) | (df['f_med_0_1']==1) | (df['f_med_0_2']==1) | (df['f_med_0_3']==1)).astype(int)
    df['med_chol_1'] = ((df['m_med_1_0']==1) | (df['m_med_1_1']==1) | (df['m_med_1_2']==1) | (df['f_med_1_0']==1) | (df['f_med_1_1']==1) | (df['f_med_1_2']==1) | (df['f_med_1_3']==1)).astype(int)
    df['med_bp_0'] = ((df['m_med_0_0']==2) | (df['m_med_0_1']==2) | (df['m_med_0_2']==2) | (df['f_med_0_0']==2) | (df['f_med_0_1']==2) | (df['f_med_0_2']==2) | (df['f_med_0_3']==2)).astype(int)
    df['med_bp_1'] = ((df['m_med_1_0']==2) | (df['m_med_1_1']==2) | (df['m_med_1_2']==2) | (df['f_med_1_0']==2) | (df['f_med_1_1']==2) | (df['f_med_1_2']==2) | (df['f_med_1_3']==2)).astype(int)
    df['med_diab_0'] = ((df['m_med_0_0']==3) | (df['m_med_0_1']==3) | (df['m_med_0_2']==3) | (df['f_med_0_0']==3) | (df['f_med_0_1']==3) | (df['f_med_0_2']==3) | (df['f_med_0_3']==3)).astype(int)
    df['med_diab_1'] = ((df['m_med_1_0']==3) | (df['m_med_1_1']==3) | (df['m_med_1_2']==3) | (df['f_med_1_0']==3) | (df['f_med_1_1']==3) | (df['f_med_1_2']==3) | (df['f_med_1_3']==3)).astype(int)
    df['med_hrt_0'] = ((df['f_med_0_0']==4) | (df['f_med_0_1']==4) | (df['f_med_0_2']==4) | (df['f_med_0_3']==4)).astype(int)
    df['med_hrt_1'] = ((df['f_med_1_0']==4) | (df['f_med_1_1']==4) | (df['f_med_1_2']==4) | (df['f_med_1_3']==4)).astype(int)
    df['med_contr_0'] = ((df['f_med_0_0']==5) | (df['f_med_0_1']==5) | (df['f_med_0_2']==5) | (df['f_med_0_3']==5)).astype(int)
    df['med_contr_1'] = ((df['f_med_1_0']==5) | (df['f_med_1_1']==5) | (df['f_med_1_2']==5) | (df['f_med_1_3']==5)).astype(int)

    # define dyslipidemia as subjects with cholesterol >= 5 or HDL <= 1 or LDL >=4.1 or triglycerides >= 2.2 or cholesterol medication
    df['dyslipidemia_0'] = ((df['cholesterol_0']>=5) | (df['hdl_0']<=1) | (df['ldl_0']>=4.1) | (df['triglycerides_0']>=2.2) | (df['med_chol_0'])).astype(int)
    df['dyslipidemia_1'] = ((df['cholesterol_1']>=5) | (df['hdl_1']<=1) | (df['ldl_1']>=4.1) | (df['triglycerides_1']>=2.2) | (df['med_chol_1'])).astype(int)

    # define hypertension as subjects with SBP > 140 or DBP > 90 or BP medication
    df['hypertension_0'] = ((df['sbp_0']>140) | (df['dbp_0']>90) | (df['med_bp_0'])).astype(int)
    df['hypertension_1'] = ((df['sbp_1']>140) | (df['dbp_1']>90) | (df['med_bp_1'])).astype(int)

    # define diabetes as subjects with a diabetes diagnosis, non-na age_diabetes_0, glucose>=11.1, HbA1c>=48, or diabetes medication
    # see https://doi.org/10.1038/s41467-023-36013-1
    df['diabetes_0'] = ((df['diabetes_diagnosis_0']==1) | (df['age_diabetes_0'].notna()) | (df['glucose_0']>=11.1) | (df['hba1c_0']>=48) | (df['med_diab_0'])).astype(int)
    df['diabetes_1'] = ((df['diabetes_diagnosis_1']==1) | (df['age_diabetes_1'].notna()) | (df['glucose_1']>=11.1) | (df['hba1c_1']>=48) | (df['med_diab_1'])).astype(int)

    # binarize eye diseases (1 if not na, 0 if na)
    for var in ['cataract_0', 'cataract_1', 'md_0', 'md_1', 'glaucoma_0', 'glaucoma_1']:
        df[var] = df[var].notna().astype(int)
    
    # cataract surgery: replace nan by 0 (no eye surgery); 2, 3, 4 by 1; 5 by nan (unsure)
    cat_surg_dict = {np.nan:0, 2:1, 3:1, 4:1, 5:np.nan}
    df[['cataract_surgery_0', 'cataract_surgery_1']] = df[['cataract_surgery_0', 'cataract_surgery_1']].replace(cat_surg_dict)
        
    # define ethnicity as factor based on the first digit (white vs non-white)
    df['ethnicity_w'] = df['ethnicity_0'].astype(str).str.startswith('1').astype(int)

    # define education as low (1), medium (2), high (3) following https://doi.org/10.1016/j.eclinm.2020.100658
    # hi2lo_order = [1, 5, 6, 2, 3, 4, -7] # longest to shortest edu in yrs according to ISCED
    edu2cat = {1:3, 2:2, 3:2, 4:1, 5:1, 6:1, -7:1, -3:np.nan} # corresponding category (1=low, 3=high)
    # alternatively, keep all categories but order from longest to shortest edu (ISCED)
    # edu2cat = {-7:0, 4:1, 3:2, 2:3, 6:4, 5:5, 1:6, -3:np.nan} # reordered (1=low, 7=high)
    # map all ea variables using the ukb2cat dictionary
    df[['ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5', 'ea_1_0', 'ea_1_1', 'ea_1_2', 'ea_1_3', 'ea_1_4', 'ea_1_5']] = df[['ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5', 'ea_1_0', 'ea_1_1', 'ea_1_2', 'ea_1_3', 'ea_1_4', 'ea_1_5']].replace(edu2cat)
    # take the highest value across all non-nan variables
    df['edu_cat_0'] = df[['ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5']].max(axis=1, skipna=True)
    df['edu_cat_1'] = df[['ea_1_0', 'ea_1_1', 'ea_1_2', 'ea_1_3', 'ea_1_4', 'ea_1_5']].max(axis=1, skipna=True)

    # income as low (1), medium (2), high(3) --> find reference paper
    inc2cat = {1:1, 2:2, 3:2, 4:3, 5:3, -1:np.nan, -3:np.nan}
    df['income_cat_0'] = df['income_0'].replace(inc2cat)
    df['income_cat_1'] = df['income_1'].replace(inc2cat)

    # replace any negative value by nan except in Townsend
    except_cols = ['townsend']
    for col in df.columns:
        if col not in except_cols:
            df.loc[df[col] < 0, col] = np.nan
    
    # smoking current vs never and former vs never
    df['smoking_cur_vs_nev_0'] = np.nan
    df.loc[df['smoking_0'] == 2, 'smoking_cur_vs_nev_0'] = 1 # current
    df.loc[df['smoking_0'] == 0, 'smoking_cur_vs_nev_0'] = 0 # never
    df['smoking_for_vs_nev_0'] = np.nan
    df.loc[df['smoking_0'] == 1, 'smoking_for_vs_nev_0'] = 1 # former
    df.loc[df['smoking_0'] == 0, 'smoking_for_vs_nev_0'] = 0 # never
    df['smoking_cur_vs_nev_1'] = np.nan
    df.loc[df['smoking_1'] == 2, 'smoking_cur_vs_nev_1'] = 1 # current
    df.loc[df['smoking_1'] == 0, 'smoking_cur_vs_nev_1'] = 0 # never
    df['smoking_for_vs_nev_1'] = np.nan
    df.loc[df['smoking_1'] == 1, 'smoking_for_vs_nev_1'] = 1 # former
    df.loc[df['smoking_1'] == 0, 'smoking_for_vs_nev_1'] = 0 # never

    # alcohol regular (1,2,3) vs never (6) and occasional (4,5) vs never (6)
    df['alcohol_reg_vs_nev_0'] = np.nan
    df.loc[df['alcohol_0'] <= 3, 'alcohol_reg_vs_nev_0'] = 1 # regular
    df.loc[df['alcohol_0'] == 6, 'alcohol_reg_vs_nev_0'] = 0 # never
    df['alcohol_occ_vs_nev_0'] = np.nan
    df.loc[(df['alcohol_0']==4) | (df['alcohol_0']==5), 'alcohol_occ_vs_nev_0'] = 1 # occasional
    df.loc[df['alcohol_0'] == 6, 'alcohol_occ_vs_nev_0'] = 0 # never
    df['alcohol_reg_vs_nev_1'] = np.nan
    df.loc[df['alcohol_1'] <= 3, 'alcohol_reg_vs_nev_1'] = 1 # regular
    df.loc[df['alcohol_1'] == 6, 'alcohol_reg_vs_nev_1'] = 0 # never
    df['alcohol_occ_vs_nev_1'] = np.nan
    df.loc[(df['alcohol_1']==4) | (df['alcohol_1']==5), 'alcohol_occ_vs_nev_1'] = 1 # occasional
    df.loc[df['alcohol_1'] == 6, 'alcohol_occ_vs_nev_1'] = 0 # never
    
    # log-transformed pack-years
    df['log_pack_years_0'] = (df['pack_years_0']+1).transform(np.log)
    df['log_pack_years_1'] = (df['pack_years_1']+1).transform(np.log)

    # standardize continuous variables and remove outliers (|z|>4)
    con_var = ['cholesterol_0', 'cholesterol_1', 'hdl_0', 'hdl_1', 'ldl_0', 'ldl_1',
               'testosterone_0', 'testosterone_1', 'glucose_0', 'glucose_1', 
               'hba1c_0', 'hba1c_1', 'triglycerides_0', 'triglycerides_1', 
               'log_pack_years_0', 'log_pack_years_1', 'bmi_0', 'bmi_1', 'townsend',
               'sbp_0', 'sbp_1', 'dbp_0', 'dbp_1', 'whr_0', 'whr_1',
               'sleep_duration_0', 'sleep_duration_1', 'crp_0', 'crp_1', 'nlr_0', 'nlr_1', 
               'leukocyte_0', 'leukocyte_1', 'igf1_0', 'igf1_1']
    for var in con_var:
        df[f'{var}_z'] = (df[var] - df[var].mean()) / df[var].std()
        df.loc[df[f'{var}_z'].abs() > 4, f'{var}_z'] = np.nan

    # drop ununsed columns
    df.drop(columns=[
        'sbp_0_0', 'sbp_0_1', 'dbp_0_0', 'dbp_0_1', 
        'sbp_1_0', 'sbp_1_1', 'dbp_1_0', 'dbp_1_1',
        'waist_0', 'hip_0', 'waist_1', 'hip_1', 'ethnicity_0',
        'age_diabetes_0', 'age_diabetes_1', 'diabetes_diagnosis_0', 'diabetes_diagnosis_1',  
        'pack_years_0', 'pack_years_1', 'neutrophil_0', 'neutrophil_1', 
        'lymphocyte_0', 'lymphocyte_1',
        'ea_0_0', 'ea_0_1', 'ea_0_2', 'ea_0_3', 'ea_0_4', 'ea_0_5',
        'ea_1_0', 'ea_1_1', 'ea_1_2', 'ea_1_3', 'ea_1_4', 'ea_1_5',
        'm_med_0_0', 'm_med_0_1', 'm_med_0_2', 'm_med_1_0', 'm_med_1_1', 'm_med_1_2',
        'f_med_0_0', 'f_med_0_1', 'f_med_0_2', 'f_med_0_3', 'f_med_1_0', 'f_med_1_1', 
        'f_med_1_2', 'f_med_1_3'
        ] + con_var, inplace=True)
    
    return df


def prep_pheno_file(
        pheno_dir = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/',
        sex = 'both',
        pheno_file = 'true_pred_cole.csv',
        pheno_list = ['delta_cole'],
        inst2keep = 'first' # default 'zero' (inst 0 only), alt. 'first' (first available inst)
        ):
    """
    Prepare the phenotype files for specified sex group and instance to keep.
    """
    df = pd.read_csv(f'{pheno_dir}{sex}/{pheno_file}', usecols=['eid', 'inst', 'true'] + pheno_list)
    if inst2keep == 'zero':
        df = df[df['inst'] == 0]
        df = df.drop(columns=['inst'])
    elif inst2keep == 'first':
        df = df.sort_values(by='inst')
        df = df.drop_duplicates(subset='eid', keep='first')
    df = gpf.replace_oldeid_neweid(df)
    df.rename(columns={'true': 'age'}, inplace=True)
    df['age2'] = df['age']**2
    # z-score age, age2 and delta_cole
    for var in ['age', 'age2'] + pheno_list:
        df[f'{var}_z'] = (df[var] - df[var].mean()) / df[var].std()
    df.drop(columns=['age', 'age2'] + pheno_list, inplace=True)
    return df


def simple_impute(df, var_list_type_dict):
    # replace NaNs with the mean (for continuous) or the mode (for categorical) of the column
    imp_df = df.copy()
    imp_mean = SimpleImputer(strategy='mean')
    imp_mode = SimpleImputer(strategy='most_frequent')
    for var, typ in var_list_type_dict.items():
        if typ == 'cat':
            print(f'Imputing {var} with mode')
            imp_df[var] = imp_mode.fit_transform(imp_df[[var]])
        else:
            print(f'Imputing {var} with mean')
            imp_df[var] = imp_mean.fit_transform(imp_df[[var]])
    return imp_df

def multivariate_impute(df, var_list_type_dict, method, k=5):
    imp_df = df.copy()
    # replace np.nans with value 9999 in columns we want to impute
    for var, _ in var_list_type_dict.items():
        imp_df[var].replace(np.nan, 9999, inplace=True)
    if method == 'knn':
        # note: k should be odd to avoid 0.5 values in binary variables
        imp_knn = KNNImputer(n_neighbors=k, missing_values=9999)
        imp_df = imp_knn.fit_transform(imp_df)
    elif method == 'iter':
        imp_iter = IterativeImputer(max_iter=10, missing_values=9999, random_state=33)
        imp_df = imp_iter.fit_transform(imp_df)
    # round categorical variables
    for var, typ in var_list_type_dict.items():
        if typ == 'cat':
            print(f'Rounding {var} imputed values to closest integer')
            imp_df[var] = imp_df[var].round().astype(int)
    # clip income to 1-5 range
    imp_df[['income']].clip(1, 5, inplace=True)
    return imp_df


def prep_data_file(
        ukb_data_dir = '/NVME/decrypted/UKbiobank_90947',
        covar_selection_path = '/NVME/decrypted/scratch/olga/data/retinal-age/disease_assoc_fields.csv',
        out_dir = '/NVME/decrypted/scratch/olga/data/retinal-age/',
        out_cov_name = 'disease_cov',
        do_simple_impute = False,
        do_knn_impute = False,
        do_iter_impute = False,
        var_list_type_dict = {'income': 'cat'}
        ):
    """
    Prepare and save the main data file.
    """
    print("Preparing main data file...")
    
    # prepare the UKB data
    ukb_all = prep_ukb_dataset(ukb_data_dir, covar_selection_path)

    # clean the data
    clean_df = format_data(ukb_all)

    # save clean (unimputed) dataset
    clean_df.to_csv(f'{out_dir}{out_cov_name}.csv', index=False)
    print(f"Saved preprocessed dataset to {out_dir}{out_cov_name}.csv")

    # check for missing data in each column
    print("Checking for missing data...")
    for col in clean_df.columns:
        n_mis = clean_df[col].isnull().sum()
        print(f"\t{col} has {n_mis} ({np.round(n_mis/len(clean_df[col])*100, 2)}%) missing values")

    # # perform Little's MCAR test
    # mt = MCARTest(method="little")
    # pval = mt.little_mcar_test(clean_df)
    # print(f"Little's MCAR test: p = {pval} (p < 0.05 indicates data is not MCAR)")

    if do_simple_impute:
        print("Performing simple imputation (replace with mean or mode)...")
        sim_imp_df = simple_impute(clean_df, var_list_type_dict)
        sim_imp_df.to_csv(f'{out_dir}{out_cov_name}_imputed_simple.csv', index=False)
        print(f"Saved imputed dataset to {out_dir}{out_cov_name}_imputed_simple.csv")

    if do_knn_impute:
        print("Performing KNN imputation (replace with mean of k-nearest neighbors)...")
        knn_imp_df = multivariate_impute(clean_df, var_list_type_dict, method='knn')
        knn_imp_df.to_csv(f'{out_dir}{out_cov_name}_imputed_knn.csv', index=False)
        print(f"Saved imputed dataset to {out_dir}{out_cov_name}_imputed_knn.csv")
        
    if do_iter_impute:
        print("Performing iterative imputation (predict value from other columns)...")
        iter_imp_df = multivariate_impute(clean_df, var_list_type_dict, method='iter')
        iter_imp_df.to_csv(f'{out_dir}{out_cov_name}_imputed_iter.csv', index=False)
        print(f"Saved imputed dataset to {out_dir}{out_cov_name}_imputed_iter.csv")

    # merge with pheno data for each sex group
    for sex in ['both', 'female', 'male']:
        print(f'Merging with {sex} pheno data...')
        # make pheno df
        pheno_df = prep_pheno_file(sex=sex, inst2keep='first')
        # merge with clean_df
        df = pd.merge(clean_df, pheno_df, on='eid', how='right')
        for col in df.columns:
            if col.endswith('_0'):
                col_name = col[:-2]
                df.loc[df['inst']==0, col_name] = df[col]
                df.loc[df['inst']==1, col_name] = df[col_name+'_1']
                df = df.drop(columns=[col, col_name+'_1'])
            elif col.endswith('_0_z'):
                col_name = col[:-4]
                df.loc[df['inst']==0, col_name+'_z'] = df[col]
                df.loc[df['inst']==1, col_name+'_z'] = df[col_name+'_1_z']
                df = df.drop(columns=[col, col_name+'_1_z'])
        df.to_csv(f'{out_dir}disease_assoc_data_{sex}.csv', index=False)
        print(f'Saved merged dataset to {out_dir}disease_assoc_data_{sex}.csv')

    return clean_df


def prep_surv_data_file(
        disease_df,
        ukb_data_dir = '/NVME/decrypted/UKbiobank_90947',
        outcome_selection_path = '/NVME/decrypted/scratch/olga/data/retinal-age/surv_outcome_fields.csv',
        out_dir = '/NVME/decrypted/scratch/olga/data/retinal-age/'
        ):
    """
    Prepare and save the survival analysis outcome file.
    """
    print("Preparing outcome file...")

    # prepare the UKB data
    outcomes = prep_ukb_dataset(ukb_data_dir, outcome_selection_path)

    # merge with disease and pheno data
    for sex in ['both', 'female', 'male']:
        print(f'Merging with {sex} pheno data...')
        # make pheno df
        pheno_df = prep_pheno_file(sex=sex, inst2keep='first')
        # merge it with disease_df
        df = pd.merge(disease_df, pheno_df, on='eid', how='right')
        for col in df.columns:
            if col.endswith('_0'):
                col_name = col[:-2]
                df.loc[df['inst']==0, col_name] = df[col]
                df.loc[df['inst']==1, col_name] = df[col_name+'_1']
                df = df.drop(columns=[col, col_name+'_1'])
            elif col.endswith('_0_z'):
                col_name = col[:-4]
                df.loc[df['inst']==0, col_name+'_z'] = df[col]
                df.loc[df['inst']==1, col_name+'_z'] = df[col_name+'_1_z']
                df = df.drop(columns=[col, col_name+'_1_z'])
        # merge it with outcomes
        surv_df = pd.merge(df, outcomes, on='eid', how='left')
        for col in surv_df.columns:
            if col.endswith('_0'):
                col_name = col[:-2]
                surv_df.loc[surv_df['inst']==0, col_name] = surv_df[col]
                surv_df.loc[surv_df['inst']==1, col_name] = surv_df[col_name+'_1']
                surv_df = surv_df.drop(columns=[col, col_name+'_1'])
        # save survival analysis data
        surv_df.to_csv(f'{out_dir}surv_data_{sex}.csv', index=False)
        print(f'Saved survival analysis data to {out_dir}surv_data_{sex}.csv')


if __name__ == "__main__":
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    disease_df = prep_data_file()
    prep_surv_data_file(disease_df)
    # prep_pheno_file() # not used (integrated to prep_data_file)
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))