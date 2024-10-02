'''
THIS WAS INTEGRATED TO THE MAIN SCRIPT (FINETUNE_AGE_CONTINUOUS.PY) -> DELETE IT
Create age-matched male and female cohorts by recursive search within caliper
Matched ids are saved in the format 'eid_instance' in a .csv file
Run this script before fine-tuning sex-specific models
Note: This script takes a long time to run (~24h), should be optimized if needs to be re-run

Bash command:
$ nice nohup python3.7 -u age_match_sexes.py >> ./out/age_match_sexes.out &
'''

import pandas as pd
import numpy as np
import datetime

def get_inconsistent_sex_ids(cov_file):
    # Output a list of inconsistent sex ids in string format
    cov_df = pd.read_csv(cov_file, usecols=['eid', 'sex', 'Aneuploidy', 'Genetic_Sex'])
    inc_sex_list = cov_df.loc[
        (cov_df['Aneuploidy']==1) | (cov_df['Genetic_Sex']!=cov_df['sex']), 'eid'].tolist()
    print(f'{len(inc_sex_list)} inconsistent sex individuals found')
    return inc_sex_list

def age_match(df1, df2, id_col='eid', inst_col='inst', age_col='true', caliper=0.1):
    '''
    Input two dataframes, return two lists of ids with matched ages
    '''
     # Inconsistent sex ids (remove from df1 and df2)
    inc_sex_ids = get_inconsistent_sex_ids(cfg.sex_cov_data_path)
    df1 = df1[~df1[id_col].isin(inc_sex_ids)]
    df2 = df2[~df2[id_col].isin(inc_sex_ids)]

    # Concatenate id and instance columns
    df1[id_col] = df1[id_col].astype(str) + '_' + df1[inst_col].astype(str)
    df2[id_col] = df2[id_col].astype(str) + '_' + df2[inst_col].astype(str)

    # Match ids
    ids1 = df1[id_col].unique()
    print(f'df1 has {len(ids1)} unique ids')
    ids2 = df2[id_col].unique()
    print(f'df2 has {len(ids2)} unique ids')
    matched_ids1 = []
    matched_ids2 = []
    print(f'Matching ids on column "{age_col}" with caliper of {caliper} year ...')
    for i, id1 in enumerate(ids1):
        if i % 1000 == 0:
            now = datetime.datetime.now()
            print(now.strftime("%Y-%m-%d %H:%M:%S"))
            print(f'{i} ids processed')
            print(f'\t{len(matched_ids1)} ids matched')
        age1 = df1[df1[id_col] == id1][age_col].values[0]
        for id2 in ids2:
            age2 = df2[df2[id_col] == id2][age_col].values[0]
            if abs(age1 - age2) <= caliper:
                matched_ids1.append(id1)
                matched_ids2.append(id2)
                # Remove id2 from ids2 to avoid matching it again
                ids2 = ids2[ids2 != id2]
                break
    print(f'Done matching: {len(matched_ids1)} ids matched')
    return matched_ids1, matched_ids2


def save_matched_ids(matched_ids1, matched_ids2, out_path):
    # Save matched ids in a .csv file
    matched_ids = pd.DataFrame({'male': matched_ids1, 'female': matched_ids2})
    matched_ids.to_csv(out_path, index=False)


if __name__ == '__main__':
    # Inputs
    df1_path = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/male/true_pred_merged.csv'
    df2_path = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/female/true_pred_merged.csv'
    out_path = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/age_matched_sexes.csv'
    print(f'df1: {df1_path}')
    print(f'df2: {df2_path}')

    # Run
    df1 = pd.read_csv(df1_path)
    df2 = pd.read_csv(df2_path)
    matched_ids1, matched_ids2 = age_match(df1, df2)
    save_matched_ids(matched_ids1, matched_ids2, out_path)
    print(f'Matched ids saved to {out_path}')
