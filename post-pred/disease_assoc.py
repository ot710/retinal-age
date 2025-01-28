'''
Disease and risk factors associations with age delta (Cole-corrected) in the UK Biobank
- Linear models for continuously distributed risk factors (OLS)
- Logistic regression models for binary diseases and risk factors
- Models adjusted for demographic covariates, SES covariates, and all other risk factors
- Plots of effect sizes with error bars

Bash command:
$ nice nohup python3.8 -u disease_assoc.py >> ./out/disease_assoc.out &
'''


import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm

def sm_model(m_type, df, outcome, predictor, covariates):
    '''
    Run OLS or logistic regression model with statsmodels
    '''
    if m_type == 'ols':
        model = sm.OLS(df[outcome], sm.add_constant(df[covariates + [predictor]]), missing='drop')
    elif m_type == 'logit':
        model = sm.Logit(df[outcome], sm.add_constant(df[covariates + [predictor]]), missing='drop')
    results = model.fit()
    return results

def sm_model_loop(m_type, df, outcomes, predictor, covariates, all_cov=False):
    '''
    Loop through a list of outcomes and run models, saving results to a DataFrame
    If all_cov=True, covariates include all risk factors except the one being predicted
    '''
    results = pd.DataFrame(index=outcomes, columns=['b', 'p', 'ci_lo', 'ci_hi'])
    for outcome in outcomes:
        print(f'Outcome: {outcome}')
        if all_cov:
            res = sm_model(m_type, df, outcome, predictor, covariates + [rf for rf in outcomes if rf != outcome])
        else:
            res = sm_model(m_type, df, outcome, predictor, covariates)
        print(res.summary())
        print('\n')
        if m_type == 'ols':
            results.loc[outcome, 'b'] = res.params[predictor]
            results.loc[outcome, 'p'] = res.pvalues[predictor]
            results.loc[outcome, 'ci_lo'] = res.conf_int().loc[predictor].values[0]
            results.loc[outcome, 'ci_hi'] = res.conf_int().loc[predictor].values[1]
        elif m_type == 'logit':
            results.loc[outcome, 'b'] = np.exp(res.params[predictor])
            results.loc[outcome, 'p'] = res.pvalues[predictor]
            results.loc[outcome, 'ci_lo'] = np.exp(res.conf_int().loc[predictor].values[0])
            results.loc[outcome, 'ci_hi'] = np.exp(res.conf_int().loc[predictor].values[1])
    return results

def run_ols_models(df, m1_cov, m2_cov, con_var):
    '''
    Linear models linking continuously distributed risk factors to age delta (Cole)
    - model 0: univariate (risk_factor ~ delta_cole)
    - model 1: adjusted for demographic covariates (m1_cov)
    - model 2: + SES covariates (m2_cov)
    - model 3: + all other risk factors (con_var - outcome risk factor)
    '''
    # model 0
    m0_res = sm_model_loop('ols', df, con_var, 'delta_cole_z', [])
    # model 1
    m1_res = sm_model_loop('ols', df, con_var, 'delta_cole_z', m1_cov)
    # model 2
    m2_res = sm_model_loop('ols', df, con_var, 'delta_cole_z', m2_cov)
    # model 3
    m3_res = sm_model_loop('ols', df, con_var, 'delta_cole_z', m2_cov, all_cov=True)
    return m0_res, m1_res, m2_res, m3_res

def run_logit_models(df, m1_cov, m2_cov, bin_var):
    '''
    Logistic models linking binary risk factors or diseases to age delta (Cole)
    - model 0: univariate (disease ~ delta_cole)
    - model 1: adjusted for demographic covariates (m1_cov)
    - model 2: + SES covariates (m2_cov)
    '''
    # model 0
    m0_res = sm_model_loop('logit', df, bin_var, 'delta_cole_z', [])
    # model 1
    m1_res = sm_model_loop('logit', df, bin_var, 'delta_cole_z', m1_cov)
    # model 2
    m2_res = sm_model_loop('logit', df, bin_var, 'delta_cole_z', m2_cov)
    return m0_res, m1_res, m2_res

def plot_hbar_effects(m_res, m_type, model, sex, signif='bonferroni'):
    '''
    Plot sorted effects with horizontal error bars
    '''
    # labels for plotting
    ylabel_dict = {'cholesterol_z': 'Cholesterol', 
                   'hdl_z': 'HDL', 
                   'ldl_z': 'LDL', 
                   'testosterone_z': 'Testosterone', 
                   'glucose_z': 'Glucose', 
                   'hba1c_z': 'HbA1c', 
                   'triglycerides_z': 'Triglycerides', 
                   'log_pack_years_z': 'Pack-years', 
                   'sleep_duration_z': 'Sleep duration', 
                   'bmi_z': 'BMI', 
                   'sbp_z': 'SBP', 
                   'dbp_z': 'DBP', 
                   'whr_z': 'WHR',
                   'crp_z': 'CRP',
                   'nlr_z': 'NLR',
                   'leukocyte_z': 'Leukocytes',
                   'igf1_z': 'IGF-1',
                   'med_chol': 'Cholesterol med.', 
                   'med_bp': 'BP med.', 
                   'med_diab': 'Diabetes med.',
                   'med_hrt': 'HRT med.',
                   'med_contr': 'Contraceptive pill',
                   'dyslipidemia': 'Dyslipidemia',
                   'hypertension': 'Hypertension',
                   'diabetes': 'Diabetes',
                   'smoking_cur_vs_nev': 'Smoking: current',
                   'smoking_for_vs_nev': 'Smoking: former',
                   'alcohol_reg_vs_nev': 'Alcohol: regular',
                   'alcohol_occ_vs_nev': 'Alcohol: occasional',
                   }
    
    # sort by effect size
    m_res = m_res.sort_values(by='b', ascending=True)

    # plot
    n_rf = len(m_res)
    if signif == 'bonferroni':
        signif_thresh = 0.05 / n_rf
    fig, ax = plt.subplots(figsize=(8, n_rf * 0.3))
    for i, pheno in enumerate(m_res.index):
            b = m_res.loc[pheno, 'b']
            p = m_res.loc[pheno, 'p']
            ci_lo = m_res.loc[pheno, 'ci_lo']
            ci_hi = m_res.loc[pheno, 'ci_hi']
            if p < signif_thresh:
                ax.scatter(b, i, marker='*', color='red', s=70)
            elif p < 0.05:
                ax.scatter(b, i, marker='o', color='black')
            else:
                ax.scatter(b, i, marker='o', color='white', edgecolor='black')
            ax.plot([ci_lo, ci_hi], [i, i], color='black', lw=1)
    ax.set_yticks(range(n_rf))
    ax.set_yticklabels([ylabel_dict[pheno] for pheno in m_res.index])
    if m_type == 'ols':
        ax.set_xlabel('Standardized \u03B2')
        ax.axvline(0, color='black', lw=1, alpha=0.6)
    elif m_type == 'logit':
        ax.set_xlabel('Odds ratio')
        ax.axvline(1, color='black', lw=1, alpha=0.6)
    if model=='m0':
        ax.set_title(f'Univariate models ({sex})')
    elif model=='m1':
        ax.set_title(f'Models adjusted for demographic covariates')
    elif model=='m2':
        ax.set_title(f'Models adjusted for demographics and SES')
    elif model=='m3':
        ax.set_title(f'Models adjusted for demographics, SES and all other risk factors')
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    fig.savefig(f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/{sex}/disease_{m_type}_{model}.jpg')
    plt.close()
    print(f'Plot saved to /NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/{sex}/disease_{m_type}_{model}.jpg')


if __name__ == "__main__":
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    for sex in ['both', 'female', 'male']:
        df = pd.read_csv(f'/NVME/decrypted/scratch/olga/data/retinal-age/disease_assoc_data_{sex}.csv')
        
        # define covariates, continuous and binary outcomes for each group
        if sex == 'both':
            m1_cov = ['age_z', 'age2_z', 'sex_m', 'ethnicity_w']
            m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
            con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z', 'testosterone_z']]
            bin_var = [col for col in df.columns if not col.endswith('_z') and col not in m2_cov+['eid', 'inst', 'income', 'alcohol', 'smoking', 'med_hrt', 'med_contr']]
        elif sex == 'female':
            m1_cov = ['age_z', 'age2_z', 'ethnicity_w']
            m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
            con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z', 'testosterone_z']]
            bin_var = [col for col in df.columns if not col.endswith('_z') and col not in m2_cov+['eid', 'inst', 'income', 'alcohol', 'smoking', 'sex_m']]
        elif sex == 'male':
            m1_cov = ['age_z', 'age2_z', 'ethnicity_w']
            m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
            con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z']]
            bin_var = [col for col in df.columns if not col.endswith('_z') and col not in m2_cov+['eid', 'inst', 'income', 'alcohol', 'smoking', 'sex_m', 'med_hrt', 'med_contr']]
        
        # continuous outcomes --> OLS
        m0_res, m1_res, m2_res, m3_res = run_ols_models(df, m1_cov, m2_cov, con_var)
        plot_hbar_effects(m0_res, 'ols', 'm0', sex)
        plot_hbar_effects(m1_res, 'ols', 'm1', sex)
        plot_hbar_effects(m2_res, 'ols', 'm2', sex)
        plot_hbar_effects(m3_res, 'ols', 'm3', sex)

        # binary outcomes --> logistic regression
        m0_res, m1_res, m2_res = run_logit_models(df, m1_cov, m2_cov, bin_var)
        plot_hbar_effects(m0_res, 'logit', 'm0', sex)
        plot_hbar_effects(m1_res, 'logit', 'm1', sex)
        plot_hbar_effects(m2_res, 'logit', 'm2', sex)

    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))