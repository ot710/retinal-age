'''
Adapted from a script by Dennis Bontempi, this script prepares the data for survival analysis.

Bash command:
$ nice nohup python3.8 -u surv_analysis_data_prep.py >> ./out/surv_analysis_data_prep.out &
'''


import os
import datetime
import pandas as pd
from pathlib import Path
import gwas_phenofiles as gpf


def load_ukb_dataset(
        dataset_base_path : Path,
        dataset_id : int,
        covar_list : dict,
        covar_name_mapping : dict = None,
        nrows : int = None
        ) -> pd.DataFrame:
    """
    Function to load a (subset of a) UKB dataset.

    Parameters:
        - dataset_base_path (Path): the path to the base UKB folder; this should contain the project ID.
        - dataset_id (str): the dataset/pull ID (e.g. 670188)
        - covar_list (list): subset of the covariates (columns of the DataFrame) to load
        - covar_name_mapping (dict): dictionary storing the name mapping of the covariates
        - nrows (int): number of rows to load
    """

    dataset_path = os.path.join(dataset_base_path, "dataset_%d"%dataset_id, "ukb%d.csv"%dataset_id)

    # load the UKB dataset
    print("Loading dataset %d from %s"%(dataset_id, dataset_path))
    ukb_dataset = pd.read_csv(dataset_path, usecols=["eid"] + covar_list, nrows=nrows)
    
    if covar_name_mapping is not None:
        # rename the columns following the mapping defined in the dictionary
        ukb_dataset.rename(columns=covar_name_mapping, inplace=True)

    return ukb_dataset

def prep_cov_file(
        ukb_data_dir = '/NVME/decrypted/UKbiobank_90947',
        ukb_dataset_list = [670066, 670188, 674797], # REPLACE this by unique(covar_selection["ukb_dataset"])
        covar_selection_path = '/NVME/decrypted/scratch/olga/data/retinal-age/surv_analysis_fields.csv',
        out_path = '/NVME/decrypted/scratch/olga/data/retinal-age/surv_analysis_covariates.csv'
        ):
    """
    Prepare and save the covariate file.
    """
    print("Preparing covariate file...")
    # load the covariate selection file
    covar_selection = pd.read_csv(covar_selection_path)
    # create a mapping between the UKB data-field names and the covariate names in the covar_selection file
    # this will be used to rename the columns in the UKB dataset
    covar_selection_dict = dict(zip(covar_selection["data_field"], covar_selection["combined_description"]))
    df_list = []
    for id in ukb_dataset_list:
        # populate a list with all the covariates to extract from the UKB dataset
        covar_set = covar_selection[covar_selection["ukb_dataset"] == id]
        covar_all = covar_set["data_field"].tolist()
        # load the UKB dataset, keeping only the selected covariates (plus the eid)
        data = load_ukb_dataset(
            dataset_base_path = ukb_data_dir,
            dataset_id = id,
            covar_list = covar_all,
            covar_name_mapping = covar_selection_dict,
            nrows = 10000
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

    # save merged dataset
    ukb_all.to_csv(out_path, index=False)
    print("Saved merged dataset to %s"%out_path)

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
    # prep_cov_file()
    prep_pheno_file()
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))