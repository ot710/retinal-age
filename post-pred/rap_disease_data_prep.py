'''
This script prepares the data for disease associations and survival analysis.
It was modified from disease_data_prep.py to be run on the UKB RAP.
'''


import os
import datetime
import pandas as pd
import numpy as np
# from pyampute.exploration.mcar_statistical_tests import MCARTest
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
    

def replace_oldeid_neweid(df, map_df):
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

def aggregate_mult_instance_event_dates(
        data,
        event_columns,
        date_image_column,
        output_column_future,
        output_column_past_binary
        ):
    # Ensure dates are datetime
    data[event_columns] = data[event_columns].apply(pd.to_datetime, errors='coerce')
    data[date_image_column] = pd.to_datetime(data[date_image_column], errors='coerce')
    
    def process_row(row):
        ref_date = row[date_image_column]
        valid_events = [d for d in row[event_columns] if pd.notnull(d)]
        # Future event date
        future_events = [d for d in valid_events if d > ref_date]
        first_future_event = min(future_events) if future_events else pd.NaT
        # Binary for any past event
        past_events = [d for d in valid_events if d < ref_date]
        had_past_event = 1 if past_events else 0
        return pd.Series([first_future_event, had_past_event])
    
    data[[output_column_future, output_column_past_binary]] = data.apply(process_row, axis=1)
    return data


def merge_ukb_datasets(ukb_data_dir, ukb_data_pfx = 'raw_'):
    # put all ukb datasets starting with ukb_data_pfx in a list
    df_list = []
    for file in os.listdir(ukb_data_dir):
        if file.startswith(ukb_data_pfx):
            df_list.append(pd.read_csv(os.path.join(ukb_data_dir, file)))
    # merge them
    for i in range(len(df_list)-1):
        if i == 0:
            ukb_all = pd.merge(df_list[i], df_list[i+1], on="eid", how="inner")
        else:
            ukb_all = pd.merge(ukb_all, df_list[i+1], on="eid", how="inner")
    return ukb_all


def format_data(df):
     # sex as int
    df['sex_m'] = (df['sex'] == 'Male').astype(int)
    df.loc[df['sex'].isna(), 'sex_m'] = np.nan

    # SBP and DBP defined as the average between the two readings if the subjects have two measurements
    # otherwise, a single measurement is used
    df['sbp_0'] = df[['sbp_auto_0_0', 'sbp_auto_0_1']].mean(axis=1, skipna=True)
    df['dbp_0'] = df[['dbp_auto_0_0', 'dbp_auto_0_1']].mean(axis=1, skipna=True)
    df['sbp_1'] = df[['sbp_auto_1_0', 'sbp_auto_1_1']].mean(axis=1, skipna=True)
    df['dbp_1'] = df[['dbp_auto_1_0', 'dbp_auto_1_1']].mean(axis=1, skipna=True)

    # waist/hip ratio
    df['whr_0'] = df['waist_0'] / df['hip_0']
    df['whr_1'] = df['waist_1'] / df['hip_1']

    # height and height-squared
    df.rename(columns={'standing_height_0': 'height_0', 'standing_height_1': 'height_1'}, inplace=True)
    df['height2_0'] = df['height_0']**2
    df['height2_1'] = df['height_1']**2

    # neutrophil/lymphocyte ratio when non-zero values
    df['nlr_0'] = np.nan
    df['nlr_1'] = np.nan
    df.loc[(df['neutrophil_0'] > 0) & (df['lymphocyte_0'] > 0), 'nlr_0'] = df['neutrophil_0'] / df['lymphocyte_0']
    df.loc[(df['neutrophil_1'] > 0) & (df['lymphocyte_1'] > 0), 'nlr_1'] = df['neutrophil_1'] / df['lymphocyte_1']

    # medication by type for both sexes
    df['med_chol_0'] = ((df['meds_m_0'].str.contains('Cholesterol lowering medication', na=False)) | (df['meds_f_0'].str.contains('Cholesterol lowering medication', na=False))).astype(int)
    df['med_chol_1'] = ((df['meds_m_1'].str.contains('Cholesterol lowering medication', na=False)) | (df['meds_f_1'].str.contains('Cholesterol lowering medication', na=False))).astype(int)
    df['med_bp_0'] = ((df['meds_m_0'].str.contains('Blood pressure medication', na=False)) | (df['meds_f_0'].str.contains('Blood pressure medication', na=False))).astype(int)
    df['med_bp_1'] = ((df['meds_m_1'].str.contains('Blood pressure medication', na=False)) | (df['meds_f_1'].str.contains('Blood pressure medication', na=False))).astype(int)
    df['med_diab_0'] = ((df['meds_m_0'].str.contains('Insulin', na=False)) | (df['meds_f_0'].str.contains('Insulin', na=False))).astype(int)
    df['med_diab_1'] = ((df['meds_m_1'].str.contains('Insulin', na=False)) | (df['meds_f_1'].str.contains('Insulin', na=False))).astype(int)
    df['med_hrt_0'] = (df['meds_f_0'].str.contains('Hormone replacement therapy', na=False)).astype(int)
    df['med_hrt_1'] = (df['meds_f_1'].str.contains('Hormone replacement therapy', na=False)).astype(int)
    df['med_contr_0'] = (df['meds_f_0'].str.contains('Oral contraceptive pill or minipill', na=False)).astype(int)
    df['med_contr_1'] = (df['meds_f_1'].str.contains('Oral contraceptive pill or minipill', na=False)).astype(int)

     # SBP and DBP adjusted for antihypertensive medication (as recommended by Zoltan)
    df['sbp_adj_0'] = df['sbp_0'] + 10*df['med_bp_0']
    df['sbp_adj_1'] = df['sbp_1'] + 10*df['med_bp_1']
    df['dbp_adj_0'] = df['dbp_0'] + 5*df['med_bp_0']
    df['dbp_adj_1'] = df['dbp_1'] + 5*df['med_bp_1']

    # cholesterol adjusted for cholesterol medication (as recommended by Zoltan)
    df['cholesterol_adj_0'] = df['cholesterol_0'] + 1.6*df['med_chol_0']
    df['cholesterol_adj_1'] = df['cholesterol_1'] + 1.6*df['med_chol_1']
    df['hdl_adj_0'] = df['hdl_0'] - 0.1*df['med_chol_0']
    df['hdl_adj_1'] = df['hdl_1'] - 0.1*df['med_chol_1']
    df['ldl_adj_0'] = df['ldl_0'] + 1.4*df['med_chol_0']
    df['ldl_adj_1'] = df['ldl_1'] + 1.4*df['med_chol_1']
    df['triglycerides_adj_0'] = df['triglycerides_0'] + 0.4*df['med_chol_0']
    df['triglycerides_adj_1'] = df['triglycerides_1'] + 0.4*df['med_chol_1']
    
    # dyslipidemia defined as subjects with cholesterol >= 5 or HDL <= 1 or LDL >=4.1 or triglycerides >= 2.2 or cholesterol medication
    df['dyslipidemia_0'] = ((df['cholesterol_0']>=5) | (df['hdl_0']<=1) | (df['ldl_0']>=4.1) | (df['triglycerides_0']>=2.2) | (df['med_chol_0'])).astype(int)
    df['dyslipidemia_1'] = ((df['cholesterol_1']>=5) | (df['hdl_1']<=1) | (df['ldl_1']>=4.1) | (df['triglycerides_1']>=2.2) | (df['med_chol_1'])).astype(int)

    # hypertension defined as subjects with SBP > 140 or DBP > 90 or BP medication
    df['hypertension_0'] = ((df['sbp_0']>140) | (df['dbp_0']>90) | (df['med_bp_0'])).astype(int)
    df['hypertension_1'] = ((df['sbp_1']>140) | (df['dbp_1']>90) | (df['med_bp_1'])).astype(int)

    # diabetes defined as subjects with a diabetes diagnosis, non-na age_diabetes_0, glucose>=11.1, HbA1c>=48, or diabetes medication
    # see https://doi.org/10.1038/s41467-023-36013-1
    df['diabetes_0'] = ((df['diabetes_doc_0']==1) | (df['age_diabetes_0'].notna()) | (df['glucose_0']>=11.1) | (df['hba1c_0']>=48) | (df['med_diab_0'])).astype(int)
    df['diabetes_1'] = ((df['diabetes_doc_1']==1) | (df['age_diabetes_1'].notna()) | (df['glucose_1']>=11.1) | (df['hba1c_1']>=48) | (df['med_diab_1'])).astype(int)

    # eye diseases
    df['cataract_0'] = (df['eye_problems_0'].str.contains('Cataract', na=False)).astype(int)
    df['cataract_1'] = (df['eye_problems_1'].str.contains('Cataract', na=False)).astype(int)
    df['md_0'] = (df['eye_problems_0'].str.contains('Macular degeneration', na=False)).astype(int)
    df['md_1'] = (df['eye_problems_1'].str.contains('Macular degeneration', na=False)).astype(int)
    df['glaucoma_0'] = (df['eye_problems_0'].str.contains('Glaucoma', na=False)).astype(int)
    df['glaucoma_1'] = (df['eye_problems_1'].str.contains('Glaucoma', na=False)).astype(int)
        
    # ethnicity as factor based on the first digit (White or British vs others)
    df['ethnicity_w'] = 0
    df.loc[(df['ethnicity_0']=='White')|(df['ethnicity_0']=='British')|(df['ethnicity_1']=='White')|(df['ethnicity_1']=='British'), 'ethnicity_w'] = 1

    # education as low (1), medium (2), high (3) following https://doi.org/10.1016/j.eclinm.2020.100658
    # taking the highest education level if multiple (also the highest among instances)
    df.loc[(df['education_0'].str.contains('Prefer not to answer')) | (df['education_1'].str.contains('Prefer not to answer')) | (df['education_2'].str.contains('Prefer not to answer')) | (df['education_2'].str.contains('Prefer not to answer')), 'edu_cat'] = np.nan
    df.loc[(df['education_0'].str.contains('CSEs or equivalent')) | (df['education_1'].str.contains('CSEs or equivalent')) | (df['education_2'].str.contains('CSEs or equivalent')) | (df['education_2'].str.contains('CSEs or equivalent')), 'edu_cat'] = 1
    df.loc[(df['education_0'].str.contains('NVQ or HND or HNC or equivalent')) | (df['education_1'].str.contains('NVQ or HND or HNC or equivalent')) | (df['education_2'].str.contains('NVQ or HND or HNC or equivalent')) | (df['education_2'].str.contains('NVQ or HND or HNC or equivalent')), 'edu_cat'] = 1
    df.loc[(df['education_0'].str.contains('Other professional qualifications eg: nursing, teaching')) | (df['education_1'].str.contains('Other professional qualifications eg: nursing, teaching')) | (df['education_2'].str.contains('Other professional qualifications eg: nursing, teaching')) | (df['education_2'].str.contains('Other professional qualifications eg: nursing, teaching')), 'edu_cat'] = 1
    df.loc[(df['education_0'].str.contains('None of the above')) | (df['education_1'].str.contains('None of the above')) | (df['education_2'].str.contains('None of the above')) | (df['education_2'].str.contains('None of the above')), 'edu_cat'] = 1
    df.loc[(df['education_0'].str.contains('A levels/AS levels or equivalent')) | (df['education_1'].str.contains('A levels/AS levels or equivalent')) | (df['education_2'].str.contains('A levels/AS levels or equivalent')) | (df['education_2'].str.contains('A levels/AS levels or equivalent')), 'edu_cat'] = 2
    df.loc[(df['education_0'].str.contains('O levels/GCSEs or equivalent')) | (df['education_1'].str.contains('O levels/GCSEs or equivalent')) | (df['education_2'].str.contains('O levels/GCSEs or equivalent')) | (df['education_2'].str.contains('O levels/GCSEs or equivalent')), 'edu_cat'] = 2
    df.loc[(df['education_0'].str.contains('College or University degree')) | (df['education_1'].str.contains('College or University degree')) | (df['education_2'].str.contains('College or University degree')) | (df['education_2'].str.contains('College or University degree')), 'edu_cat'] = 3

    # replace 'Do not know' and 'Prefer not to answer' by nan
    for col in df.columns: df.loc[(df[col]=='Do not know')|(df[col]=='Prefer not to answer'), col] = np.nan

    # income as low (1), medium (2), high(3) --> find reference paper
    inc2cat = {'Less than 18,000':1, 
               '18,000 to 30,999':2, 
               '31,000 to 51,999':2, 
               '52,000 to 100,000':3, 
               'Greater than 100,000':3}
    df[['income_cat_0', 'income_cat_1']] = df[['income_0', 'income_1']].replace(inc2cat)

    # cataract surgery: replace nan or not know by 0 (no eye surgery)
    cat_surg_dict = {np.nan:0,
                     'No':0,
                     'Right eye only':1, 
                     'Left eye only':1, 
                     'Both eyes':1,
                     'Do not know':0}
    df[['cataract_surgery_0', 'cataract_surgery_1']] = df[['cataract_surgery_0', 'cataract_surgery_1']].replace(cat_surg_dict)
    # exclude those who never had cataract nor cataract surgery from this variable
    # (only intrested in comparing those who had cataract surgery vs those who had cataract but no surgery)
    df.loc[(df['cataract_0']==0) & (df['cataract_surgery_0']==0), 'cataract_surgery_0'] = np.nan
    df.loc[(df['cataract_0']==0) & (df['cataract_1']==0) & (df['cataract_surgery_1']==0), 'cataract_surgery_1'] = np.nan

    # menopause status
    meno_status_dict = {'No':0, 
                        'Yes':1, 
                        'Not sure - had a hysterectomy':np.nan,
                        'Not sure - other reason':np.nan}
    df[['had_menopause_0', 'had_menopause_1']] = df[['had_menopause_0', 'had_menopause_1']].replace(meno_status_dict)

    # smoking current vs never and previous vs never
    df['smoking_cur_vs_nev_0'] = np.nan
    df.loc[df['smoking_status_0'] == 'Current', 'smoking_cur_vs_nev_0'] = 1
    df.loc[df['smoking_status_0'] == 'Never', 'smoking_cur_vs_nev_0'] = 0
    df['smoking_pre_vs_nev_0'] = np.nan
    df.loc[df['smoking_status_0'] == 'Previous', 'smoking_pre_vs_nev_0'] = 1
    df.loc[df['smoking_status_0'] == 'Never', 'smoking_pre_vs_nev_0'] = 0
    df['smoking_cur_vs_nev_1'] = np.nan
    df.loc[df['smoking_status_1'] == 'Current', 'smoking_cur_vs_nev_1'] = 1
    df.loc[df['smoking_status_1'] == 'Never', 'smoking_cur_vs_nev_1'] = 0
    df['smoking_pre_vs_nev_1'] = np.nan
    df.loc[df['smoking_status_1'] == 'Previous', 'smoking_pre_vs_nev_1'] = 1
    df.loc[df['smoking_status_1'] == 'Never', 'smoking_pre_vs_nev_1'] = 0

    # smoking current (for Framingham Risk Score)
    df['smoking_current_0'] = np.nan
    df.loc[df['smoking_status_0'] == 'Current', 'smoking_current_0'] = 1
    df.loc[df['smoking_status_0'].isin(['Never', 'Previous']), 'smoking_current_0'] = 0
    df['smoking_current_1'] = np.nan
    df.loc[df['smoking_status_1'] == 'Current', 'smoking_current_1'] = 1
    df.loc[df['smoking_status_1'].isin(['Never', 'Previous']), 'smoking_current_1'] = 0

    # alcohol regular (1,2,3) vs never (6) and occasional (4,5) vs never (6)
    alc2num = {'Daily or almost daily':1,
               'Three or four times a week':2,
               'Once or twice a week':3,
               'One to three times a month':4,
               'Special occasions only':5,
               'Never':6}
    df['alcohol_0'] = df['alcohol_frequency_0'].replace(alc2num)
    df['alcohol_1'] = df['alcohol_frequency_1'].replace(alc2num)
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
    df['log_pack_years_0'] = (df['smoking_packyears_0']+1).transform(np.log)
    df['log_pack_years_1'] = (df['smoking_packyears_1']+1).transform(np.log)

    # cognitive variables (higher is better)
    # pairs matching: sum the 3 measurements for each instance
    df['pairs_matching_0'] = df[['pairs_matching_0_1', 'pairs_matching_0_2', 'pairs_matching_0_3']].sum(axis=1)
    df['pairs_matching_1'] = df[['pairs_matching_1_1', 'pairs_matching_1_2', 'pairs_matching_1_3']].sum(axis=1)
    # binarize (> median vs <= median) and rename
    df['visual_mem_0'] = (df['pairs_matching_0'] <= df['pairs_matching_0'].median()).astype(int)
    df['visual_mem_1'] = (df['pairs_matching_1'] <= df['pairs_matching_1'].median()).astype(int)
    # prospective memory: 1 if correct from first try
    df['prospective_mem_0'] = (df['prospective_memory_0'] == 'Correct recall on first attempt').astype(int)
    df['prospective_mem_1'] = (df['prospective_memory_1'] == 'Correct recall on first attempt').astype(int)
    # reasoning
    df['reasoning_0'] = df['fluid_intelligence_0']
    df['reasoning_1'] = df['fluid_intelligence_1']

    # age at menopause: convert to float and average non-nan values (consider including all 4 instances)
    df['age_menopause_0'] = df['age_menopause_0'].astype(float)
    df['age_menopause_1'] = df['age_menopause_1'].astype(float)
    df['age_menopause'] = df[['age_menopause_0', 'age_menopause_1']].mean(axis=1, skipna=True)

    # number of children
    df.loc[df['sex_m']==0, 'n_children_0'] = df['n_children_f_0'].astype(float)
    df.loc[df['sex_m']==0, 'n_children_1'] = df['n_children_f_1'].astype(float)
    df.loc[df['sex_m']==1, 'n_children_0'] = df['n_children_m_0'].astype(float)
    df.loc[df['sex_m']==1, 'n_children_1'] = df['n_children_m_1'].astype(float)
    # binarize
    df['had_children_0'] = (df['n_children_0'] > 0).astype(int)
    df['had_children_1'] = (df['n_children_1'] > 0).astype(int)

    # cancer and menoopause: text to integer
    df['cancer_doc_0'] = df['cancer_doc_0'].str.contains('Yes', na=False).astype(int)
    df['cancer_doc_1'] = df['cancer_doc_1'].str.contains('Yes', na=False).astype(int)

    # metabolic syndrome: 3 or more of the following: large waist, high triglycerides, low HDL, high BP, high glucose (see https://idf.org/media/uploads/2023/05/attachments-30.pdf)
    df['large_waist_0'] = ((df['sex_m']==0) & (df['waist_0']>=80)) | ((df['sex_m']==1) & (df['waist_0']>=94)).astype(int)
    df['large_waist_1'] = ((df['sex_m']==0) & (df['waist_1']>=80)) | ((df['sex_m']==1) & (df['waist_1']>=94)).astype(int)
    df['hi_trig_0'] = ((df['triglycerides_0']>1.7) | (df['med_chol_0'])).astype(int)
    df['hi_trig_1'] = ((df['triglycerides_1']>1.7) | (df['med_chol_1'])).astype(int)
    df['lo_hdl_0'] = (((df['sex_m']==0) & (df['hdl_0']<1.29)) | ((df['sex_m']==1) & (df['hdl_0']<1.03)) | (df['med_chol_0'])).astype(int)
    df['lo_hdl_1'] = (((df['sex_m']==0) & (df['hdl_1']<1.29)) | ((df['sex_m']==1) & (df['hdl_1']<1.03)) | (df['med_chol_1'])).astype(int)
    df['hi_bp_0'] = ((df['sbp_0']>=130) | (df['dbp_0']>=85) | (df['med_bp_0'])).astype(int)
    df['hi_bp_1'] = ((df['sbp_1']>=130) | (df['dbp_1']>=85) | (df['med_bp_1'])).astype(int)
    # since we don't have fasting glucose, we use the above defined diabetes variable
    df['metabolic_syndrome_0'] = (df['large_waist_0'] + df['hi_trig_0'] + df['lo_hdl_0'] + df['hi_bp_0'] + df['diabetes_0'] >= 3).astype(int)
    df['metabolic_syndrome_1'] = (df['large_waist_1'] + df['hi_trig_1'] + df['lo_hdl_1'] + df['hi_bp_1'] + df['diabetes_1'] >= 3).astype(int)

    # standardize continuous variables and remove outliers (|z|>4)
    con_var = ['cholesterol_0', 'cholesterol_1', 'hdl_0', 'hdl_1', 'ldl_0', 'ldl_1',
               'testosterone_0', 'testosterone_1', 'glucose_0', 'glucose_1', 
               'hba1c_0', 'hba1c_1', 'triglycerides_0', 'triglycerides_1', 
               'log_pack_years_0', 'log_pack_years_1', 'bmi_0', 'bmi_1', 'townsend',
               'sbp_0', 'sbp_1', 'dbp_0', 'dbp_1', 'whr_0', 'whr_1',
               'sleep_duration_0', 'sleep_duration_1', 'crp_0', 'crp_1', 'nlr_0', 'nlr_1', 
               'leukocyte_0', 'leukocyte_1', 'igf1_0', 'igf1_1', 
               'reasoning_0', 'reasoning_1', 'reaction_time_0', 'reaction_time_1',
               'height_0', 'height_1', 'height2_0', 'height2_1', 'age_menopause',
               'sbp_adj_0', 'sbp_adj_1', 'dbp_adj_0', 'dbp_adj_1', 'cholesterol_adj_0', 
               'cholesterol_adj_1', 'hdl_adj_0', 'hdl_adj_1', 'ldl_adj_0', 'ldl_adj_1',
               'triglycerides_adj_0', 'triglycerides_adj_1', 'vo2max_0', 'vo2max_1']
    # convert continuous variables to float
    df[con_var] = df[con_var].astype(float)
    for var in con_var:
        df[f'{var}_z'] = (df[var] - df[var].mean()) / df[var].std()
        df.loc[df[f'{var}_z'].abs() > 4, f'{var}_z'] = np.nan

    # telomere already a z score -> rename
    df.rename(columns={'telomere_0': 'telomere_0_z', 'telomere_1': 'telomere_1_z'}, inplace=True)
    df.loc[df['telomere_0_z'].abs() > 4, 'telomere_0_z'] = np.nan
    df.loc[df['telomere_1_z'].abs() > 4, 'telomere_1_z'] = np.nan

    # drop age column (this one is not as precise as the true age column in the pheno file)
    df.drop(columns=['age'], inplace=True)
    
    return df


def prep_pheno_file(pheno_dir, 
                    sex, 
                    pheno_file = 'true_pred_cole',
                    pheno_list = ['delta_cole', 'pred_cole'],
                    inst2keep = 'first' # default 'zero' (inst 0 only), alt. 'first' (first available inst)
                    ):
    """
    Prepare the phenotype files for specified sex group and instance.
    """
    df = pd.read_csv(f'{pheno_dir}/{pheno_file}_{sex}.csv', usecols=['eid', 'inst', 'true'] + pheno_list)
    if inst2keep == 'zero':
        df = df[df['inst'] == 0]
        df = df.drop(columns=['inst'])
    elif inst2keep == 'first':
        df = df.sort_values(by='inst')
        df = df.drop_duplicates(subset='eid', keep='first')
    df = replace_oldeid_neweid(df, DATA_DIR+'/eid_map_tortuosity_to_vascx.csv')
    df.rename(columns={'true': 'age'}, inplace=True)
    df['age2'] = df['age']**2
    # z-score age, age2, delta_cole, and pred_cole
    for var in ['age', 'age2'] + pheno_list:
        df[f'{var}_z'] = (df[var] - df[var].mean()) / df[var].std()
    return df


def simple_impute(df, var_list_type_dict):
    # replace NaNs with the mean (for continuous) or the mode (for categorical) of the column
    imp_df = df.copy()
    imp_mean = SimpleImputer(strategy='mean')
    imp_mode = SimpleImputer(strategy='most_frequent')
    for var, typ in var_list_type_dict.items():
        if typ == 'cat':
            print(f'Imputing {var} with mode')
            imp_df[var] = imp_mode.fit_transform(imp_df[[var]]).ravel()
        else:
            print(f'Imputing {var} with mean')
            imp_df[var] = imp_mean.fit_transform(imp_df[[var]]).ravel()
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


def prep_data_file(ukb_data_dir, out_dir, do_simple_impute, do_knn_impute, do_iter_impute, var_list_type_dict):
    """
    Prepare and save the main data file.
    """
    print("Preparing main data file...")
    
    # prepare the UKB data
    ukb_all = merge_ukb_datasets(ukb_data_dir)

    # clean the data
    clean_df = format_data(ukb_all)

    # # check for missing data in each column
    # print("Checking for missing data...")
    # for col in clean_df.columns:
    #     n_mis = clean_df[col].isnull().sum()
    #     print(f"\t{col} has {n_mis} ({np.round(n_mis/len(clean_df[col])*100, 2)}%) missing values")

    # # perform Little's MCAR test
    # mt = MCARTest(method="little")
    # pval = mt.little_mcar_test(clean_df)
    # print(f"Little's MCAR test: p = {pval} (p < 0.05 indicates data is not MCAR)")

    # merge with pheno data for each sex group
    for sex in ['both', 'female', 'male']:
        print(f'Merging with {sex} pheno data...')
        # make pheno df
        pheno_df = prep_pheno_file(ukb_data_dir, sex=sex, inst2keep='first')
        # merge with clean_df
        df = pd.merge(clean_df, pheno_df, on='eid', how='right')
        for col in df.columns:
            if (col.endswith('_0')) and (col not in ['date_cancer_0', 'date_cancer_1', 'date_death_0', 'date_death_1']):
                col_name = col[:-2]
                df[col_name] = df[col_name + '_0'].where(df['inst'] == 0, df[col_name + '_1'])
                df = df.drop(columns=[col, col_name+'_1'])
            elif col.endswith('_0_z'):
                col_name = col[:-4]
                df[col_name+'_z'] = df[col_name + '_0_z'].where(df['inst'] == 0, df[col_name + '_1_z'])
                df = df.drop(columns=[col, col_name+'_1_z'])
        df.drop(columns=['Unnamed: 0', 'Unnamed: 0_x', 'Unnamed: 0_y'], inplace=True)
        df.to_csv(f'{out_dir}disease_assoc_data_{sex}.csv', index=False)
        print(f'Saved merged dataset to {out_dir}disease_assoc_data_{sex}.csv')

        if do_simple_impute:
            print("Performing simple imputation (replace with mean or mode)...")
            sim_imp_df = simple_impute(df, var_list_type_dict)
            sim_imp_df.to_csv(f'{out_dir}disease_assoc_imputed_simple_{sex}.csv', index=False)
            print(f"Saved imputed dataset to {out_dir}disease_assoc_imputed_simple_{sex}.csv")

        if do_knn_impute:
            print("Performing KNN imputation (replace with mean of k-nearest neighbors)...")
            knn_imp_df = multivariate_impute(clean_df, var_list_type_dict, method='knn')
            knn_imp_df.to_csv(f'{out_dir}disease_assoc_imputed_knn_{sex}.csv', index=False)
            print(f"Saved imputed dataset to {out_dir}disease_assoc_imputed_knn_{sex}.csv")
            
        if do_iter_impute:
            print("Performing iterative imputation (predict value from other columns)...")
            iter_imp_df = multivariate_impute(clean_df, var_list_type_dict, method='iter')
            iter_imp_df.to_csv(f'{out_dir}disease_assoc_imputed_iter_{sex}.csv', index=False)
            print(f"Saved imputed dataset to {out_dir}disease_assoc_imputed_iter_{sex}.csv")


def prep_surv_data_file(disease_data_dir, disease_data_fn, surv_data_cat, surv_cols, out_dir):
    """
    Prepare and save the survival analysis outcome file for each sex group.
    disease_data_fn without the sex group and extension (e.g. 'disease_assoc_imputed_simple')
    """
    for sex in ['both', 'female', 'male']:
        print(f'Preparing survival analysis data file for {sex}...')
        # load disease data
        df = pd.read_csv(f'{disease_data_dir}{disease_data_fn}_{sex}.csv')
        # calculate Framingham Risk Score (FRS) for 10-year CVD risk prediction
        frs_varnames = {'age': 'frs', 'pred_cole': 'rfrs'} # regular FRS and "retinal" FRS
        for age in ['age', 'pred_cole']:
            frs_vars = [age, 'cholesterol', 'hdl', 'sbp', 'med_bp', 'smoking_current', 'diabetes']
            varname = frs_varnames[age]
            # female formula
            df.loc[(df['sex_m']==0) & (df[frs_vars].notna().all(axis=1)), varname] = 1 - 0.95012 ** np.exp((
                2.32888 * np.log(df[age]) +
                1.20904 * np.log(df['cholesterol']) -
                0.70833 * np.log(df['hdl']) +
                2.76157 * np.log(df['sbp']) * (1 - df['med_bp']) + # not treated
                2.82263 * np.log(df['sbp']) * df['med_bp'] + # treated
                0.52873 * df['smoking_current'] +
                0.69154 * df['diabetes']) - 26.1931)
            # male formula
            df.loc[(df['sex_m']==1) & (df[frs_vars].notna().all(axis=1)), varname] = 1 - 0.88936 ** np.exp((
                3.06117 * np.log(df[age]) + 
                1.12370 * np.log(df['cholesterol']) -
                0.93263 * np.log(df['hdl']) +
                1.93303 * np.log(df['sbp']) * (1 - df['med_bp']) + # not treated
                1.99881 * np.log(df['sbp']) * df['med_bp'] + # treated
                0.65451 * df['smoking_current'] +
                0.57367 * df['diabetes']) - 23.9802)
        # aggregate survival outcomes by category
        for cat, fields in surv_data_cat.items():
            aggregate_mult_instance_event_dates(df, fields, 'attendance_date', 
                                                f'date_{cat}_event', f'had_previous_{cat}_event')
        # correct coding of previous cvd events
        cvd_list = ['ihd', 'mi', 'nic', 'stroke', 'thrombotic']
        df['had_previous_cvd_event'] = 0
        for cat in cvd_list:
            df.loc[df[f'had_previous_{cat}_event'] == 1, 'had_previous_cvd_event'] = 1
        # keep only needed variables
        if sex == 'female':
            df = df[surv_cols+['age', 'had_menopause']]
        else:
            df = df[surv_cols]
        # save survival analysis data
        df.to_csv(f'{out_dir}surv_data_{sex}.csv', index=False)
        print(f'Saved survival analysis data to {out_dir}surv_data_{sex}.csv')


if __name__ == "__main__":
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    DATA_DIR = './'
    SURV_DATA_CAT = {
    # IHD - Ischaemic Heart Disease
    'ihd': ['date_angina', 'date_other_acute_ihd', 'date_other_ihd'],
    # MI - Myocardial Infarction
    'mi': ['date_acute_mi', 'date_subsequent_mi', 'date_complication_after_mi', 'date_mi'],
    # NIC - Non-Ischaemic Cardiomyopathy
    'nic': ['date_cardiomyopathy', 'date_cardiomyopathy_other', 'date_hhd', 'date_hhrd'],
    # Stroke
    'stroke': ['date_stroke', 'date_cerebral_infarction', 'date_intracerebral_haemorrhage', 'date_other_stroke'],
    # Thrombotic
    'thrombotic': ['date_pe', 'date_art_emb', 'date_other_emb'],
    # Cardiovascular Disease
    'cvd': ['date_ihd_event', 'date_mi_event', 'date_nic_event', 'date_stroke_event', 'date_thrombotic_event'],
    # Cancer
    'cancer': ['date_cancer_0', 'date_cancer_1', 'date_cancer_2', 'date_cancer_3', 'date_cancer_4', 
               'date_cancer_5', 'date_cancer_6', 'date_cancer_7', 'date_cancer_8', 'date_cancer_9',
               'date_cancer_10', 'date_cancer_11', 'date_cancer_12', 'date_cancer_13', 
               'date_cancer_14', 'date_cancer_15', 'date_cancer_16', 'date_cancer_17',
               'date_cancer_18', 'date_cancer_19', 'date_cancer_20', 'date_cancer_21'],
    # Chronic Obstructive Pulmonary Disease
    'copd': ['date_copd', 'date_emphysema', 'date_simple_muco_bronchitis', 'date_unspecified_bronchitis', 'date_other_copd'],
    # Dementia
    'dementia': ['date_dementia', 'date_ad', 'date_vd', 'date_other_dementia', 'date_unspecified_dementia'],
    # Death
    'death': ['date_death_0', 'date_death_1']
    }
    # columns to keep in the survival analysis data
    SURV_COLS = ['delta_cole_z', 'pred_cole_z', 'sex_m', 'age_z', 'age2_z', 'height_z', 'height2_z', 'ethnicity_w',
                 'genetic_pca_p22009_1', 'genetic_pca_p22009_2', 'genetic_pca_p22009_3', 'genetic_pca_p22009_4', 'genetic_pca_p22009_5', 'genetic_pca_p22009_6', 'genetic_pca_p22009_7', 'genetic_pca_p22009_8', 'genetic_pca_p22009_9', 'genetic_pca_p22009_10', 
                 'townsend_z', 'income_cat', 'edu_cat', 
                 'sbp_z', 'hdl_z', 'diabetes', 'bmi_z', 'smoking_status', 'cholesterol_z', 'med_bp', 'frs', 'rfrs',
                 'attendance_date', 'date_death_event', 
                 'date_dementia_event', 'had_previous_dementia_event',
                 'date_copd_event', 'had_previous_copd_event',
                 'date_cancer_event', 'had_previous_cancer_event',
                 'date_ihd_event', 'had_previous_ihd_event',
                 'date_mi_event', 'had_previous_mi_event',
                 'date_nic_event', 'had_previous_nic_event',
                 'date_stroke_event', 'had_previous_stroke_event',
                 'date_thrombotic_event', 'had_previous_thrombotic_event',
                 'date_cvd_event', 'had_previous_cvd_event'
                 ]
    # run
    os.makedirs(DATA_DIR, exist_ok=True)
    print('Data directory:', DATA_DIR)
    print('Files in data directory:')
    for file in os.listdir(DATA_DIR):
        print(file)
    # disease association data
    prep_data_file(
        ukb_data_dir = DATA_DIR,
        out_dir = DATA_DIR,
        do_simple_impute = True,
        do_knn_impute = False,
        do_iter_impute = False,
        var_list_type_dict = {'height_z': 'con', 
                              'height2_z': 'con', 
                              'ethnicity_w': 'cat', 
                              'genetic_pca_p22009_1': 'con', 
                              'genetic_pca_p22009_2': 'con', 
                              'genetic_pca_p22009_3': 'con', 
                              'genetic_pca_p22009_4': 'con', 
                              'genetic_pca_p22009_5': 'con',
                              'genetic_pca_p22009_6': 'con',
                              'genetic_pca_p22009_7': 'con',
                              'genetic_pca_p22009_8': 'con',
                              'genetic_pca_p22009_9': 'con',
                              'genetic_pca_p22009_10': 'con',
                              'edu_cat': 'cat', 
                              'income_cat': 'cat',
                              'townsend_z': 'con'}
    )
    # survival analysis data
    prep_surv_data_file(DATA_DIR, 'disease_assoc_data', SURV_DATA_CAT, SURV_COLS, DATA_DIR)
    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))