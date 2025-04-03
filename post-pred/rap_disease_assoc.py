'''
Disease and risk factors associations with age delta (Cole-corrected) in the UK Biobank
- Linear models for continuously distributed risk factors (OLS)
- Logistic regression models for binary diseases and risk factors
- Models adjusted for demographic and SES covariates
- Plots of effect sizes with error bars
'''


import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import statsmodels.api as sm
from statsmodels.stats.multitest import fdrcorrection

# labels for plotting
LABEL_DICT = {'cholesterol_z': 'Cholesterol',
              'hdl_z': 'HDL', 
              'ldl_z': 'LDL', 
              'cholesterol_adj_z': 'Cholesterol (adjusted)',
              'hdl_adj_z': 'HDL (adjusted)',
              'ldl_adj_z': 'LDL (adjusted)',
              'testosterone_z': 'Testosterone', 
              'age_menopause_z': 'Age at menopause',
              'glucose_z': 'Glucose', 
              'hba1c_z': 'HbA1c', 
              'triglycerides_z': 'Triglycerides', 
              'triglycerides_adj_z': 'Triglycerides (adjusted)',
              'log_pack_years_z': 'Pack-years', 
              'sleep_duration_z': 'Sleep duration', 
              'bmi_z': 'BMI', 
              'sbp_z': 'SBP', 
              'dbp_z': 'DBP', 
              'sbp_adj_z': 'SBP (adjusted)',
              'dbp_adj_z': 'DBP (adjusted)',
              'whr_z': 'Waist/hip',
              'crp_z': 'CRP',
              'nlr_z': 'Neutrophil/lymphocyte',
              'leukocyte_z': 'Leukocytes',
              'igf1_z': 'IGF-1',
              'reasoning_z': 'Reasoning',
              'med_chol': 'Cholesterol med.', 
              'med_bp': 'BP med.', 
              'med_diab': 'Diabetes med.',
              'med_hrt': 'HRT med.',
              'med_contr': 'Contraceptive med.',
              'dyslipidemia': 'Dyslipidemia',
              'hypertension': 'Hypertension',
              'diabetes': 'Diabetes',
              'cancer': 'Cancer',
              'cataract_surgery': 'Cataract surgery',
              'cataract': 'Cataract',
              'glaucoma': 'Glaucoma',
              'md': 'Macular degeneration',
              'smoking_cur_vs_nev': 'Smoking: current',
              'smoking_for_vs_nev': 'Smoking: former',
              'alcohol_reg_vs_nev': 'Alcohol: regular',
              'alcohol_occ_vs_nev': 'Alcohol: occasional',
              'metabolic_syndrome': 'Metabolic syndrome',
              'visual_mem': 'Visual memory',
              'prospective_mem': 'Prospective memory',
              'had_menopause': 'Had menopause',
              'date_death': 'Death',
              'date_dementia': 'Dementia',
              'date_stroke': 'Stroke',
              'date_mi': 'Myocardial infarction',
              'date_cancer': 'Cancer',
              'date_copd': 'COPD'
              }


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
    '''
    # model 0
    m0_res = sm_model_loop('ols', df, con_var, 'delta_cole_z', [])
    # model 1
    m1_res = sm_model_loop('ols', df, con_var, 'delta_cole_z', m1_cov)
    # model 2
    m2_res = sm_model_loop('ols', df, con_var, 'delta_cole_z', m2_cov)
    return m0_res, m1_res, m2_res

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

def plot_hbar_effects(m_res, m_type, model, sex, outdir, signif='bonferroni'):
    '''
    Plot sorted effects with horizontal error bars
    '''
    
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
    ax.set_yticklabels([LABEL_DICT[pheno] for pheno in m_res.index])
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
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    fig.savefig(f'{outdir}/disease_{m_type}_{model}_{sex}.jpg', dpi=300)
    plt.close()
    print(f'Plot saved to {outdir}/disease_{m_type}_{model}_{sex}.jpg')

def combined_plot_hbar_effects(ols_res_path, logit_res_path, surv_res_path, sex, outdir, signif='fdr'):
    '''
    Horizontal bars effect plots from OLS, logit and Cox models on a single figure.
    P-values are corrected for all tests.
    '''
    # read results
    ols_res = pd.read_csv(ols_res_path, index_col=0)
    logit_res = pd.read_csv(logit_res_path, index_col=0)
    surv_res = pd.read_csv(surv_res_path, index_col=0)

    # sort by effect size
    ols_res = ols_res.sort_values(by='b', ascending=True)
    logit_res = logit_res.sort_values(by='b', ascending=True)
    surv_res = surv_res.sort_values(by='hr', ascending=True)

    # p-values correction for multiple testing
    n_rf = len(ols_res) + len(logit_res) + len(surv_res)
    if signif == 'bonferroni':
        ols_res['p_corr'] = ols_res['p'] * n_rf
        logit_res['p_corr'] = logit_res['p'] * n_rf
        surv_res['p_corr'] = surv_res['p'] * n_rf
    elif signif == 'fdr':
        all_p = pd.concat([ols_res['p'], logit_res['p'], surv_res['p']])
        _, p_fdr = fdrcorrection(all_p)
        ols_res['p_corr'] = p_fdr[:len(ols_res)]
        logit_res['p_corr'] = p_fdr[len(ols_res):len(ols_res)+len(logit_res)]
        surv_res['p_corr'] = p_fdr[len(ols_res)+len(logit_res):]
    
    # plot
    fig, ax = plt.subplots(3, 1, figsize=(8, n_rf * 0.3), 
                           height_ratios=[len(ols_res), len(logit_res), len(surv_res)])
    # OLS subplot
    for i, pheno in enumerate(ols_res.index):
        b = ols_res.loc[pheno, 'b']
        p = ols_res.loc[pheno, 'p']
        p_corr = ols_res.loc[pheno, 'p_corr']
        ci_lo = ols_res.loc[pheno, 'ci_lo']
        ci_hi = ols_res.loc[pheno, 'ci_hi']
        if p_corr < 0.05:
            ax[0].scatter(b, i, marker='*', color='red', s=70)
        elif p < 0.05:
            ax[0].scatter(b, i, marker='o', color='black')
        else:
            ax[0].scatter(b, i, marker='o', color='white', edgecolor='black')
        ax[0].plot([ci_lo, ci_hi], [i, i], color='black', lw=1)
    ax[0].set_yticks(range(len(ols_res)))
    ax[0].set_yticklabels([LABEL_DICT[pheno] for pheno in ols_res.index])
    ax[0].set_ylim(-0.7, len(ols_res)-0.3)
    ax[0].set_xlabel('Standardized \u03B2')
    ax[0].axvline(0, color='black', lw=1, alpha=0.6)
    ax[0].grid(True, linestyle='--', alpha=0.6)
    # Logit subplot
    for i, pheno in enumerate(logit_res.index):
        b = logit_res.loc[pheno, 'b']
        p = logit_res.loc[pheno, 'p']
        p_corr = logit_res.loc[pheno, 'p_corr']
        ci_lo = logit_res.loc[pheno, 'ci_lo']
        ci_hi = logit_res.loc[pheno, 'ci_hi']
        if p_corr < 0.05:
            ax[1].scatter(b, i, marker='*', color='red', s=70)
        elif p < 0.05:
            ax[1].scatter(b, i, marker='o', color='black')
        else:
            ax[1].scatter(b, i, marker='o', color='white', edgecolor='black')
        ax[1].plot([ci_lo, ci_hi], [i, i], color='black', lw=1)
    ax[1].set_yticks(range(len(logit_res)))
    ax[1].set_yticklabels([LABEL_DICT[pheno] for pheno in logit_res.index])
    ax[1].set_ylim(-0.7, len(logit_res)-0.3)
    ax[1].set_xlabel('Odds ratio')
    ax[1].axvline(1, color='black', lw=1, alpha=0.6)
    ax[1].grid(True, linestyle='--', alpha=0.6)
    # Cox subplot
    for i, pheno in enumerate(surv_res.index):
        hr = surv_res.loc[pheno, 'hr']
        p = surv_res.loc[pheno, 'p']
        p_corr = surv_res.loc[pheno, 'p_corr']
        ci_lo = surv_res.loc[pheno, 'ci_lo']
        ci_hi = surv_res.loc[pheno, 'ci_hi']
        if p_corr < 0.05:
            ax[2].scatter(hr, i, marker='*', color='red', s=70)
        elif p < 0.05:
            ax[2].scatter(hr, i, marker='o', color='black')
        else:
            ax[2].scatter(hr, i, marker='o', color='white', edgecolor='black')
        ax[2].plot([ci_lo, ci_hi], [i, i], color='black', lw=1)
    ax[2].set_yticks(range(len(surv_res)))
    ax[2].set_yticklabels([LABEL_DICT[pheno] for pheno in surv_res.index])
    ax[2].set_ylim(-0.7, len(surv_res)-0.3)
    ax[2].set_xlabel('Hazard ratio')
    ax[2].axvline(1, color='black', lw=1, alpha=0.6)
    ax[2].grid(True, linestyle='--', alpha=0.6)
    fig.suptitle(f'Sex group: {sex}')
    # legend for significance markers
    red_star = mlines.Line2D([], [], color='red', marker='*', linestyle='None', markersize=10, label=f'FDR p<0.05')
    black_circle = mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=6, label='p<0.05')
    hollow_circle = mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=6, markerfacecolor='none', label='p≥0.05') 
    fig.legend(handles=[red_star, black_circle, hollow_circle], loc='lower left', bbox_to_anchor=(0, 0), frameon=False, fontsize=8)
    plt.tight_layout()
    fig.savefig(f'{outdir}/ols_logit_cox_effects_hbar_{sex}.jpg', dpi=300)
    plt.close()
    print(f'Plot saved to {outdir}/ols_logit_cox_effects_hbar_{sex}.jpg')



if __name__ == "__main__":
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    OUTDIR = './'
    DATADIR = './'
    for sex in ['both', 'female', 'male']:
        df = pd.read_csv(f'{DATADIR}disease_assoc_data_{sex}.csv')
        bin_var_all = ['med_chol', 'med_bp', 'med_diab', 'med_hrt', 'med_contr', 
                       'dyslipidemia', 'hypertension', 'diabetes', 'cancer', 
                       'cataract_surgery', 'cataract', 'glaucoma', 'md', 
                       'smoking_cur_vs_nev', 'smoking_for_vs_nev', 
                       'alcohol_reg_vs_nev', 'alcohol_occ_vs_nev',
                       'metabolic_syndrome', 'visual_mem', 'prospective_mem',
                       'had_menopause']
        # define covariates, continuous and binary outcomes for each group
        if sex == 'both':
            m1_cov = ['age_z', 'age2_z', 'sex_m', 'height_z', 'height2_z', 'ethnicity_w', 'genetic_pca_p22009_1', 'genetic_pca_p22009_2', 'genetic_pca_p22009_3', 'genetic_pca_p22009_4', 'genetic_pca_p22009_5', 'genetic_pca_p22009_6', 'genetic_pca_p22009_7', 'genetic_pca_p22009_8', 'genetic_pca_p22009_9', 'genetic_pca_p22009_10']
            m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
            con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z', 'testosterone_z', 'age_menopause_z']]
            bin_var = bin_var_all
        elif sex == 'female':
            m1_cov = ['age_z', 'age2_z', 'height_z', 'height2_z', 'ethnicity_w', 'genetic_pca_p22009_1', 'genetic_pca_p22009_2', 'genetic_pca_p22009_3', 'genetic_pca_p22009_4', 'genetic_pca_p22009_5', 'genetic_pca_p22009_6', 'genetic_pca_p22009_7', 'genetic_pca_p22009_8', 'genetic_pca_p22009_9', 'genetic_pca_p22009_10']
            m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
            con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z', 'testosterone_z']]
            bin_var = bin_var_all
        elif sex == 'male':
            m1_cov = ['age_z', 'age2_z', 'height_z', 'height2_z', 'ethnicity_w', 'genetic_pca_p22009_1', 'genetic_pca_p22009_2', 'genetic_pca_p22009_3', 'genetic_pca_p22009_4', 'genetic_pca_p22009_5', 'genetic_pca_p22009_6', 'genetic_pca_p22009_7', 'genetic_pca_p22009_8', 'genetic_pca_p22009_9', 'genetic_pca_p22009_10']
            m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
            con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z', 'age_menopause_z']]
            bin_var = [rf for rf in bin_var_all if rf not in ['med_hrt', 'med_contr', 'had_menopause']]
        
        # continuous outcomes --> OLS
        m0_res, m1_res, m2_res = run_ols_models(df, m1_cov, m2_cov, con_var)
        # m0_res.to_csv(f'{OUTDIR}disease_ols_m0_{sex}.csv', index=True)
        # m1_res.to_csv(f'{OUTDIR}disease_ols_m1_{sex}.csv', index=True)
        m2_res.to_csv(f'{OUTDIR}disease_ols_m2_{sex}.csv', index=True)
        plot_hbar_effects(m0_res, 'ols', 'm0', sex)
        plot_hbar_effects(m1_res, 'ols', 'm1', sex)
        plot_hbar_effects(m2_res, 'ols', 'm2', sex)

        # binary outcomes --> logistic regression
        m0_res, m1_res, m2_res = run_logit_models(df, m1_cov, m2_cov, bin_var)
        # m0_res.to_csv(f'{OUTDIR}disease_logit_m0_{sex}.csv', index=True)
        # m1_res.to_csv(f'{OUTDIR}disease_logit_m1_{sex}.csv', index=True)
        m2_res.to_csv(f'{OUTDIR}disease_logit_m2_{sex}.csv', index=True)
        plot_hbar_effects(m0_res, 'logit', 'm0', sex)
        plot_hbar_effects(m1_res, 'logit', 'm1', sex)
        plot_hbar_effects(m2_res, 'logit', 'm2', sex)

        # # combined effects plot
        # combined_plot_hbar_effects(
        #     ols_res_path=f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/{sex}/disease_ols_m2.csv',
        #     logit_res_path=f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/{sex}/disease_logit_m2.csv',
        #     surv_res_path=f'/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/{sex}/surv_outcomes_mva.csv',
        #     sex = sex,
        #     signif='fdr'
        # )

    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))