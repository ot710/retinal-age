'''
Disease and risk factors associations with age delta (Cole-corrected) in the UK Biobank
- Linear models for continuously distributed risk factors (OLS)
- Logistic regression models for binary diseases and risk factors
- Models adjusted for demographic and SES covariates
- Likelihood Ratio Test comparing full and reduced (without age delta) models
- Plots of effect sizes with error bars
- Tables with model results
'''

import os
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import statsmodels.api as sm
from statsmodels.stats.multitest import fdrcorrection
from scipy.stats import norm, chi2

# labels for plotting
LABEL_DICT = {
    'cholesterol_adj_z': 'Cholesterol',
    'hdl_adj_z': 'HDL',
    'ldl_adj_z': 'LDL',
    'testosterone_z': 'Testosterone', 
    'age_menopause_z': 'Age menopause',
    'glucose_z': 'Glucose', 
    'hba1c_z': 'HbA1c',
    'triglycerides_adj_z': 'Triglycerides',
    'log_pack_years_z': 'Pack-years', 
    'sleep_duration_z': 'Sleep duration', 
    'bmi_z': 'BMI',
    'sbp_adj_z': 'SBP',
    'dbp_adj_z': 'DBP',
    'whr_z': 'WHR',
    'crp_z': 'CRP',
    'nlr_z': 'NLR',
    'leukocyte_z': 'Leukocytes',
    'igf1_z': 'IGF-1',
    'telomere_z': 'Telomere length',
    'reasoning_z': 'Reasoning',
    'reaction_time_z': 'Reaction time',
    'vo2max_z': 'VO2max',
    'med_chol': 'Cholesterol med.', 
    'med_bp': 'BP med.', 
    'med_diab': 'Diabetes med.',
    'med_hrt': 'HRT med.',
    'med_contr': 'Contraceptive med.',
    'dyslipidemia': 'Dyslipidemia',
    'hypertension': 'Hypertension',
    'diabetes': 'Diabetes',
    'cancer_doc': 'Cancer',
    'cataract_surgery': 'Cataract surg.',
    'cataract': 'Cataract',
    'glaucoma': 'Glaucoma',
    'md': 'Macular deg.',
    'smoking_cur_vs_nev': 'Smoking: current',
    'smoking_pre_vs_nev': 'Smoking: previous',
    'alcohol_reg_vs_nev': 'Alcohol: regular',
    'alcohol_occ_vs_nev': 'Alcohol: occasional',
    'metabolic_syndrome': 'Metabolic syndrome',
    'visual_mem': 'Visual memory',
    'prospective_mem': 'Prospective memory',
    'had_menopause': 'Postmenopausal',
    'had_children': 'Had children'
    }

# labels for supplementary figures
SUPP_FIG_LABEL_DICT = {
    'cholesterol_z': 'Cholesterol (raw)',
    'hdl_z': 'HDL (raw)', 
    'ldl_z': 'LDL (raw)', 
    'cholesterol_adj_z': 'Cholesterol (med. adj.)',
    'hdl_adj_z': 'HDL (med. adj.)',
    'ldl_adj_z': 'LDL (med. adj.)',
    'testosterone_z': 'Testosterone', 
    'age_menopause_z': 'Age menopause',
    'glucose_z': 'Glucose', 
    'hba1c_z': 'HbA1c', 
    'triglycerides_z': 'Triglycerides (raw)', 
    'triglycerides_adj_z': 'Triglycerides (med. adj.)',
    'log_pack_years_z': 'Pack-years', 
    'sleep_duration_z': 'Sleep duration', 
    'bmi_z': 'BMI', 
    'sbp_z': 'SBP (raw)', 
    'dbp_z': 'DBP (raw)', 
    'sbp_adj_z': 'SBP (med. adj.)',
    'dbp_adj_z': 'DBP (med. adj.)',
    'whr_z': 'WHR',
    'crp_z': 'CRP',
    'nlr_z': 'NLR',
    'leukocyte_z': 'Leukocytes',
    'igf1_z': 'IGF-1',
    'telomere_z': 'Telomere length',
    'reasoning_z': 'Reasoning',
    'reaction_time_z': 'Reaction time',
    'vo2max_z': 'VO2max',
    'med_chol': 'Cholesterol med.', 
    'med_bp': 'BP med.', 
    'med_diab': 'Diabetes med.',
    'med_hrt': 'HRT med.',
    'med_contr': 'Contraceptive med.',
    'dyslipidemia': 'Dyslipidemia',
    'hypertension': 'Hypertension',
    'diabetes': 'Diabetes',
    'cancer_doc': 'Cancer',
    'cataract_surgery': 'Cataract surgery',
    'cataract': 'Cataract',
    'glaucoma': 'Glaucoma',
    'md': 'Macular deg.',
    'smoking_cur_vs_nev': 'Smoking: current',
    'smoking_pre_vs_nev': 'Smoking: previous',
    'alcohol_reg_vs_nev': 'Alcohol: regular',
    'alcohol_occ_vs_nev': 'Alcohol: occasional',
    'metabolic_syndrome': 'Metabolic syndrome',
    'visual_mem': 'Visual memory',
    'prospective_mem': 'Prospective memory',
    'had_menopause': 'Postmenopausal',
    'had_children': 'Had children'
    }

def z_test(b1, b2, se1, se2):
    # z test for difference in means
    z = (b1 - b2) / np.sqrt(se1**2 + se2**2)
    # two-tailed p-value
    p = norm.sf(abs(z))*2
    return z, p

def lrt(sm_full, sm_reduced):
    # likelihood ratio test (LRT) for nested models
    llf_full = sm_full.llf
    llf_reduced = sm_reduced.llf
    lrt_stat = 2 * (llf_full - llf_reduced)
    df_diff = sm_full.df_model - sm_reduced.df_model
    p_value = chi2.sf(lrt_stat, df_diff)
    return lrt_stat, p_value

def sm_model(m_type, df, outcome, predictor, covariates):
    '''
    Run OLS or logistic regression model with statsmodels
    '''
    if m_type == 'ols':
        if predictor is None:
            model = sm.OLS(df[outcome], sm.add_constant(df[covariates]), missing='drop')
        else:
            model = sm.OLS(df[outcome], sm.add_constant(df[covariates + [predictor]]), missing='drop')
    elif m_type == 'logit':
        if predictor is None:
            model = sm.Logit(df[outcome], sm.add_constant(df[covariates]), missing='drop')
        else:
            model = sm.Logit(df[outcome], sm.add_constant(df[covariates + [predictor]]), missing='drop')
    results = model.fit(disp=0) # disp=0 to suppress output message
    return results

def sm_model_loop(m_type, df, outcomes, predictor, covariates, all_cov=False, do_lrt=False):
    '''
    Loop through a list of outcomes and run models, saving results to a DataFrame
    If all_cov=True, covariates include all risk factors except the one being predicted
    If do_lrt=True, models are compared to a reduced (nested) model without the predictor using Likelihood Ratio Test (LRT)
    '''
    results = pd.DataFrame(index=outcomes, columns=['n', 'n_cases', 'b', 'se', 'p', 'ci_lo', 'ci_hi', 'lrt_stat', 'lrt_p'])
    for outcome in outcomes:
        # print(f'Outcome: {outcome}')
        if all_cov:
            res = sm_model(m_type, df, outcome, predictor, covariates + [rf for rf in outcomes if rf != outcome])
        else:
            res = sm_model(m_type, df, outcome, predictor, covariates)
        # print(res.summary())
        # print('\n')
        if do_lrt:
            # Reduced model without main predictor
            res_reduced = sm_model(m_type, df, outcome, None, covariates)
            # Likelihood Ratio Test
            lrt_stat, p_value = lrt(res, res_reduced)
            results.loc[outcome, 'lrt_stat'] = lrt_stat
            results.loc[outcome, 'lrt_p'] = p_value
        if m_type == 'ols':
            results.loc[outcome, 'n'] = res.nobs
            results.loc[outcome, 'n_cases'] = res.nobs  # for OLS, n_cases is the same as nobs
            results.loc[outcome, 'b'] = res.params[predictor]
            results.loc[outcome, 'se'] = res.bse[predictor]
            results.loc[outcome, 'p'] = res.pvalues[predictor]
            results.loc[outcome, 'ci_lo'] = res.conf_int().loc[predictor].values[0]
            results.loc[outcome, 'ci_hi'] = res.conf_int().loc[predictor].values[1]
        elif m_type == 'logit':
            results.loc[outcome, 'n'] = res.nobs
            results.loc[outcome, 'n_cases'] = res.model.endog.sum()
            results.loc[outcome, 'b'] = np.exp(res.params[predictor])
            results.loc[outcome, 'se'] = res.bse[predictor]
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
    m2_res = sm_model_loop('ols', df, con_var, 'delta_cole_z', m2_cov, do_lrt=True)
    return m0_res, m1_res, m2_res

def run_logit_models(df, m1_cov, m2_cov, bin_var):
    '''
    Logistic models linking binary risk factors or diseases to age delta (Cole)
    - model 0: univariate (disease ~ delta_cole)
    - model 1: adjusted for demographic covariates (m1_cov)
    - model 2: + SES covariates (m2_cov)
    '''
    # convert binary variables to integers
    for var in bin_var:
        if df[var].dtype != 'int':
            print(f'Converting {var} to integer')
            df[var] = df[var].astype('Int64')
    # model 0
    m0_res = sm_model_loop('logit', df, bin_var, 'delta_cole_z', [])
    # model 1
    m1_res = sm_model_loop('logit', df, bin_var, 'delta_cole_z', m1_cov)
    # model 2
    m2_res = sm_model_loop('logit', df, bin_var, 'delta_cole_z', m2_cov, do_lrt=True)
    return m0_res, m1_res, m2_res

def plot_hbar_effects(m_res, m_type, model, sex, outdir, supp_fig=False, signif='bonferroni'):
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
            ax.scatter(b, i, marker='o', color='black')
        # elif p < 0.05:
        #     ax.scatter(b, i, marker='o', color='black')
        else:
            ax.scatter(b, i, marker='o', color='white', edgecolor='black')
        ax.plot([ci_lo, ci_hi], [i, i], color='black', lw=1)
    ax.set_yticks(range(n_rf))
    if supp_fig: label_dict = SUPP_FIG_LABEL_DICT
    else: label_dict = LABEL_DICT
    ax.set_yticklabels([label_dict[pheno] for pheno in m_res.index])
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
    if supp_fig:
        fig.savefig(f'{outdir}supp_disease_{m_type}_{model}_{sex}.jpg', dpi=300)
        print(f'Plot saved to {outdir}supp_disease_{m_type}_{model}_{sex}.jpg')
    else:
        fig.savefig(f'{outdir}disease_{m_type}_{model}_{sex}.jpg', dpi=300)
        print(f'Plot saved to {outdir}disease_{m_type}_{model}_{sex}.jpg')
    plt.close()
    

# plot both, females, and males on the same figure
def combined_sexes_hbar_effects(b_res_path, f_res_path, m_res_path, m_type, signif, outdir, supp_fig=False, v_offset=0.22):
    '''
    Plot sorted effects with horizontal error bars, showing all sex groups on the same figure.
    'm_type' -- 'ols' or 'logit'
    'signif' -- 'bonferroni', 'fdr' or None (uncorrected)
    '''
    # read results
    b_res = pd.read_csv(b_res_path, index_col=0)
    f_res = pd.read_csv(f_res_path, index_col=0)
    m_res = pd.read_csv(m_res_path, index_col=0)

    # concatenate and sort by effect size
    all_res = pd.concat([b_res, f_res, m_res], axis=0)
    phenos = all_res.index.unique()
    highest_b = pd.DataFrame(index=phenos, columns=['b'])
    for pheno in phenos:
        p_res = all_res.loc[all_res.index == pheno]
        if len(p_res) > 1:
            p_res = p_res.loc[p_res['b'].abs() == p_res['b'].abs().max()]
        highest_b.loc[pheno] = p_res.iloc[0][['b']]
    highest_b = highest_b.sort_values(by='b', ascending=True)
    i_list = highest_b.index.tolist()

    # correction for multiple testing (n risk factors by sex groups)
    n_rf = len(b_res) + len(f_res) + len(m_res)
    if signif == 'bonferroni':
        b_res['p_corr'] = b_res['p'] * n_rf
        f_res['p_corr'] = f_res['p'] * n_rf
        m_res['p_corr'] = m_res['p'] * n_rf
    elif signif == 'fdr':
        all_p = pd.concat([b_res['p'], f_res['p'], m_res['p']])
        _, p_fdr = fdrcorrection(all_p)
        b_res['p_corr'] = p_fdr[:len(b_res)]
        f_res['p_corr'] = p_fdr[len(b_res):len(b_res)+len(f_res)]
        m_res['p_corr'] = p_fdr[len(b_res)+len(f_res):]

    # plot
    fig, ax = plt.subplots(figsize=(6, len(i_list) * 0.5))
    for i, pheno in enumerate(i_list):
        # both sexes effect size
        if pheno in b_res.index:
            b = b_res.loc[pheno, 'b']
            p = b_res.loc[pheno, 'p_corr']
            ci_lo = b_res.loc[pheno, 'ci_lo']
            ci_hi = b_res.loc[pheno, 'ci_hi']
            if p < 0.05:
                ax.scatter(b, i, marker='o', color='black', s=30)
                ax.plot([ci_lo, ci_hi], [i, i], color='black', lw=1)
            else:
                ax.scatter(b, i, marker='o', color='white', edgecolor='black', s=30)
                ax.plot([ci_lo, ci_hi], [i, i], color='black', lw=1, linestyle='--')
        # female effect size
        if pheno in f_res.index:
            b = f_res.loc[pheno, 'b']
            p = f_res.loc[pheno, 'p_corr']
            ci_lo = f_res.loc[pheno, 'ci_lo']
            ci_hi = f_res.loc[pheno, 'ci_hi']
            if p < 0.05:
                ax.scatter(b, i-v_offset, marker='^', color='tab:orange', s=30)
                ax.plot([ci_lo, ci_hi], [i-v_offset, i-v_offset], color='tab:orange', lw=1)
            else:
                ax.scatter(b, i-v_offset, marker='^', color='white', edgecolor='tab:orange', s=30)
                ax.plot([ci_lo, ci_hi], [i-v_offset, i-v_offset], color='tab:orange', lw=1, linestyle='--')
        # male effect size
        if pheno in m_res.index:
            b = m_res.loc[pheno, 'b']
            p = m_res.loc[pheno, 'p_corr']
            ci_lo = m_res.loc[pheno, 'ci_lo']
            ci_hi = m_res.loc[pheno, 'ci_hi']
            if p < 0.05:
                ax.scatter(b, i+v_offset, marker='s', color='tab:blue', s=26)
                ax.plot([ci_lo, ci_hi], [i+v_offset, i+v_offset], color='tab:blue', lw=1)
            else:
                ax.scatter(b, i+v_offset, marker='s', color='white', edgecolor='tab:blue', s=26)
                ax.plot([ci_lo, ci_hi], [i+v_offset, i+v_offset], color='tab:blue', lw=1, linestyle='--')
    ax.set_yticks(range(len(i_list)))
    if supp_fig: label_dict = SUPP_FIG_LABEL_DICT
    else: label_dict = LABEL_DICT
    ax.set_yticklabels([label_dict[pheno] for pheno in i_list], fontsize=12)
    if m_type == 'ols':
        ax.set_xlabel('Standardized \u03B2', fontsize=14)
        ax.axvline(0, color='black', lw=1, alpha=0.6)
        ax.set_xticks(np.arange(-0.05, 0.1, 0.05))
        ax.set_xticklabels(np.round(np.arange(-0.05, 0.1, 0.05), 2), fontsize=12)
    elif m_type == 'logit':
        ax.set_xlabel('Odds ratio', fontsize=14)
        ax.axvline(1, color='black', lw=1, alpha=0.6)
        ax.set_xlim(0.8, 2.2)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_ylim(-0.5, len(i_list) - 0.5)
    # legend
    male_handle = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='None',
                                markersize=10, label='male')
    female_handle = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='None',
                                markersize=10, label='female')
    both_handle = mlines.Line2D([], [], color='black', marker='o', linestyle='None',
                                markersize=10, label='both')
    ax.legend(handles=[male_handle, female_handle, both_handle], loc='lower right', fontsize=12)

    plt.tight_layout()
    if supp_fig:
        fig.savefig(f'{outdir}supp_disease_{m_type}_all_sexes.jpg', dpi=300)
        print(f'Plot saved to {outdir}supp_disease_{m_type}_all_sexes.jpg')
    else:
        fig.savefig(f'{outdir}disease_{m_type}_all_sexes.jpg', dpi=300)
        print(f'Plot saved to {outdir}disease_{m_type}_all_sexes.jpg')
    plt.close()


# plot showing OLS and logit effects for all sexes on same figure
def all_combined_hbar_effects(
        b_ols_res_path,
        f_ols_res_path,
        m_ols_res_path,
        b_logit_res_path,
        f_logit_res_path,
        m_logit_res_path,
        outdir,
        fontsize=13,
        v_offset=0.22, 
        signif='fdr'
        ):
    '''
    Horizontal bars effect plots from OLS and logit for all sexes on a single figure.
    Z-test is used to compare OLS and logit effects between sexes.
    P-values are corrected for all tests (OLS + logit).
    'signif' -- 'bonferroni', 'fdr' or None (uncorrected)
    '''
    # create output directory if it doesn't exist
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    # read results
    b_ols_res = pd.read_csv(b_ols_res_path, index_col=0)
    f_ols_res = pd.read_csv(f_ols_res_path, index_col=0)
    m_ols_res = pd.read_csv(m_ols_res_path, index_col=0)
    b_logit_res = pd.read_csv(b_logit_res_path, index_col=0)
    f_logit_res = pd.read_csv(f_logit_res_path, index_col=0)
    m_logit_res = pd.read_csv(m_logit_res_path, index_col=0)

    # z-test for OLS and logit effects
    z_res = pd.DataFrame(columns=['z', 'p', 'p_corr'])
    for pheno in b_ols_res.index:
        z, zp = z_test(f_ols_res.loc[pheno, 'b'],
                       m_ols_res.loc[pheno, 'b'],
                       f_ols_res.loc[pheno, 'se'],
                       m_ols_res.loc[pheno, 'se'])
        z_res.loc[pheno, 'z'] = z
        z_res.loc[pheno, 'p'] = zp
    for pheno in b_logit_res.index:
        z, zp = z_test(f_logit_res.loc[pheno, 'b'],
                       m_logit_res.loc[pheno, 'b'],
                       f_logit_res.loc[pheno, 'se'],
                       m_logit_res.loc[pheno, 'se'])
        z_res.loc[pheno, 'z'] = z
        z_res.loc[pheno, 'p'] = zp
    # correction for multiple testing
    if signif == 'bonferroni':
        z_res['p_corr'] = z_res['p'] * (len(b_ols_res) + len(b_logit_res))
    elif signif == 'fdr':
        _, p_fdr = fdrcorrection(z_res['p'])
        z_res['p_corr'] = p_fdr
    # save z-test results
    z_res.to_csv(outdir + 'disease_fm_z_results.csv')

    # order diseases/risk factors by effect size (ols and logit separately)
    def sort_phenos_by_effect(res_df):
        phenos = res_df.index.unique()
        highest_b = pd.DataFrame(index=phenos, columns=['b'])
        for pheno in phenos:
            p_res = res_df.loc[res_df.index == pheno]
            if len(p_res) > 1:
                p_res = p_res.loc[p_res['b'].abs() == p_res['b'].abs().max()]
            # highest abs(b) for this phenotype
            highest_b.loc[pheno] = p_res.iloc[0][['b']]
        highest_b = highest_b.sort_values(by='b', ascending=True)
        i_list = highest_b.index.tolist()
        return i_list
    ols_res = pd.concat([b_ols_res, f_ols_res, m_ols_res], axis=0)
    logit_res = pd.concat([b_logit_res, f_logit_res, m_logit_res], axis=0)
    ols_i_list = sort_phenos_by_effect(ols_res)
    logit_i_list = sort_phenos_by_effect(logit_res)
    
    # p-values correction for multiple testing
    n_rf = len(ols_res) + len(logit_res)
    res_list = [b_ols_res, f_ols_res, m_ols_res, b_logit_res, f_logit_res, m_logit_res]
    if signif == 'bonferroni':
        for res in res_list:
            res['p_corr'] = res['p'] * n_rf
    elif signif == 'fdr':
        all_p = pd.concat([b_ols_res['p'], f_ols_res['p'], m_ols_res['p'], b_logit_res['p'], f_logit_res['p'], m_logit_res['p']])
        _, p_fdr = fdrcorrection(all_p)
        b_ols_res['p_corr'] = p_fdr[:len(b_ols_res)]
        f_ols_res['p_corr'] = p_fdr[len(b_ols_res):len(b_ols_res)+len(f_ols_res)]
        m_ols_res['p_corr'] = p_fdr[len(b_ols_res)+len(f_ols_res):len(b_ols_res)+len(f_ols_res)+len(m_ols_res)]
        b_logit_res['p_corr'] = p_fdr[len(b_ols_res)+len(f_ols_res)+len(m_ols_res):len(b_ols_res)+len(f_ols_res)+len(m_ols_res)+len(b_logit_res)]
        f_logit_res['p_corr'] = p_fdr[len(b_ols_res)+len(f_ols_res)+len(m_ols_res)+len(b_logit_res):len(b_ols_res)+len(f_ols_res)+len(m_ols_res)+len(b_logit_res)+len(f_logit_res)]
        m_logit_res['p_corr'] = p_fdr[len(b_ols_res)+len(f_ols_res)+len(m_ols_res)+len(b_logit_res)+len(f_logit_res):]
    
    # plot
    fig, ax = plt.subplots(1, 2, figsize=(10, max(len(ols_i_list), len(logit_i_list)) * 0.5))

    # OLS subplot
    for i, pheno in enumerate(ols_i_list):
        # initialize info about sex specificity
        sex_specific_pheno = False
        # both sexes effect size
        if pheno in b_ols_res.index:
            b = b_ols_res.loc[pheno, 'b']
            p = b_ols_res.loc[pheno, 'p_corr']
            ci_lo = b_ols_res.loc[pheno, 'ci_lo']
            ci_hi = b_ols_res.loc[pheno, 'ci_hi']
            if p < 0.05:
                ax[0].scatter(b, i, marker='o', color='black', s=30)
                ax[0].plot([ci_lo, ci_hi], [i, i], color='black', lw=1)
            else:
                ax[0].scatter(b, i, marker='o', color='white', edgecolor='black', s=30)
                ax[0].plot([ci_lo, ci_hi], [i, i], color='black', lw=1, linestyle='--')
            # asterisk and vertical dashed line if z-test significant
            if pheno in z_res.index and z_res.loc[pheno, 'p'] < 0.05:
                h_offset = 0.06 if b < -0.02 else 0.04
                ax[0].text(b+h_offset, i-0.1, '*', fontsize=fontsize, color='black', ha='left', va='center')#, fontweight='bold')
                ax[0].plot([b+h_offset-0.004, b+h_offset-0.004], [i-0.3, i+0.3], color='black', lw=1, linestyle='--', alpha=0.5)
        else:
            sex_specific_pheno = True
        # female effect size
        if pheno in f_ols_res.index:
            b = f_ols_res.loc[pheno, 'b']
            p = f_ols_res.loc[pheno, 'p_corr']
            ci_lo = f_ols_res.loc[pheno, 'ci_lo']
            ci_hi = f_ols_res.loc[pheno, 'ci_hi']
            if sex_specific_pheno: offset = 0 # no vertical offset for sex-specific phenotypes
            else: offset = v_offset
            if p < 0.05:
                ax[0].scatter(b, i-offset, marker='^', color='tab:orange', s=32)
                ax[0].plot([ci_lo, ci_hi], [i-offset, i-offset], color='tab:orange', lw=1)
            else:
                ax[0].scatter(b, i-offset, marker='^', color='white', edgecolor='tab:orange', s=32)
                ax[0].plot([ci_lo, ci_hi], [i-offset, i-offset], color='tab:orange', lw=1, linestyle='--')
        # male effect size
        if pheno in m_ols_res.index:
            b = m_ols_res.loc[pheno, 'b']
            p = m_ols_res.loc[pheno, 'p_corr']
            ci_lo = m_ols_res.loc[pheno, 'ci_lo']
            ci_hi = m_ols_res.loc[pheno, 'ci_hi']
            if sex_specific_pheno: offset = 0 # no vertical offset for sex-specific phenotypes
            else: offset = v_offset
            if p < 0.05:
                ax[0].scatter(b, i+offset, marker='s', color='tab:blue', s=26)
                ax[0].plot([ci_lo, ci_hi], [i+offset, i+offset], color='tab:blue', lw=1)
            else:
                ax[0].scatter(b, i+offset, marker='s', color='white', edgecolor='tab:blue', s=26)
                ax[0].plot([ci_lo, ci_hi], [i+offset, i+offset], color='tab:blue', lw=1, linestyle='--')
    ax[0].set_xlabel('Standardized \u03B2', fontsize=fontsize)    
    ax[0].set_xticks(np.arange(-0.05, 0.1, 0.05))
    ax[0].set_xticklabels(np.round(np.arange(-0.05, 0.1, 0.05), 2), fontsize=fontsize)
    ax[0].set_yticks(range(len(ols_i_list)))
    ax[0].set_yticklabels([LABEL_DICT[pheno] for pheno in ols_i_list], fontsize=fontsize)
    ax[0].axvline(0, color='black', lw=1, alpha=0.6)
    ax[0].set_ylim(-0.5, len(ols_i_list) - 0.5)
    ax[0].grid(True, linestyle='--', alpha=0.6)

    # logit subplot
    for i, pheno in enumerate(logit_i_list):
        # initialize info about sex specificity
        sex_specific_pheno = False
        # both sexes effect size
        if pheno in b_logit_res.index:
            b = b_logit_res.loc[pheno, 'b']
            p = b_logit_res.loc[pheno, 'p_corr']
            ci_lo = b_logit_res.loc[pheno, 'ci_lo']
            ci_hi = b_logit_res.loc[pheno, 'ci_hi']
            if p < 0.05:
                ax[1].scatter(b, i, marker='o', color='black', s=30)
                ax[1].plot([ci_lo, ci_hi], [i, i], color='black', lw=1)
            else:
                ax[1].scatter(b, i, marker='o', color='white', edgecolor='black', s=30)
                ax[1].plot([ci_lo, ci_hi], [i, i], color='black', lw=1, linestyle='--')
            # asterisk and vertical dashed line if z-test significant
            if pheno in z_res.index and z_res.loc[pheno, 'p'] < 0.05:
                h_offset = 0.2
                ax[1].text(b+h_offset, i-0.1, '*', fontsize=fontsize, color='black', ha='left', va='center')#, fontweight='bold')
                ax[1].plot([b+h_offset-0.03, b+h_offset-0.03], [i-0.3, i+0.3], color='black', lw=1, linestyle='--', alpha=0.5)
        else:
            sex_specific_pheno = True
        # female effect size
        if pheno in f_logit_res.index:
            b = f_logit_res.loc[pheno, 'b']
            p = f_logit_res.loc[pheno, 'p_corr']
            ci_lo = f_logit_res.loc[pheno, 'ci_lo']
            ci_hi = f_logit_res.loc[pheno, 'ci_hi']
            if sex_specific_pheno: offset = 0 # no vertical offset for sex-specific phenotypes
            else: offset = v_offset
            if p < 0.05:
                ax[1].scatter(b, i-offset, marker='^', color='tab:orange', s=32)
                ax[1].plot([ci_lo, ci_hi], [i-offset, i-offset], color='tab:orange', lw=1)
            else:
                ax[1].scatter(b, i-offset, marker='^', color='white', edgecolor='tab:orange', s=32)
                ax[1].plot([ci_lo, ci_hi], [i-offset, i-offset], color='tab:orange', lw=1, linestyle='--')
        # male effect size
        if pheno in m_logit_res.index:
            b = m_logit_res.loc[pheno, 'b']
            p = m_logit_res.loc[pheno, 'p_corr']
            ci_lo = m_logit_res.loc[pheno, 'ci_lo']
            ci_hi = m_logit_res.loc[pheno, 'ci_hi']
            if sex_specific_pheno: offset = 0 # no vertical offset for sex-specific phenotypes
            else: offset = v_offset
            if p < 0.05:
                ax[1].scatter(b, i+offset, marker='s', color='tab:blue', s=26)
                ax[1].plot([ci_lo, ci_hi], [i+offset, i+offset], color='tab:blue', lw=1)
            else:
                ax[1].scatter(b, i+offset, marker='s', color='white', edgecolor='tab:blue', s=26)
                ax[1].plot([ci_lo, ci_hi], [i+offset, i+offset], color='tab:blue', lw=1, linestyle='--')
    ax[1].set_xlabel('Odds ratio', fontsize=fontsize)
    ax[1].set_xticks(np.arange(1, 2.5, 0.5))
    ax[1].set_xticklabels(np.round(np.arange(1, 2.5, 0.5), 1), fontsize=fontsize) 
    ax[1].set_yticks(range(len(logit_i_list)))
    ax[1].set_yticklabels([LABEL_DICT[pheno] for pheno in logit_i_list], fontsize=fontsize)
    ax[1].axvline(1, color='black', lw=1, alpha=0.6)
    ax[1].set_xlim(0.8, 2.2)
    ax[1].set_ylim(-0.5, len(logit_i_list) - 0.5)
    ax[1].grid(True, linestyle='--', alpha=0.6)
    # legend for colors and significance markers
    male_sig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='-', markersize=7, label=r'Male $p_{FDR}$<0.05')
    female_sig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='-', markersize=8, label=r'Female $p_{FDR}$<0.05')
    both_sig = mlines.Line2D([], [], color='black', marker='o', linestyle='-', markersize=8, label=r'Combined $p_{FDR}$<0.05')
    male_nonsig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='--', markerfacecolor='none', markersize=7, label=r'Male $p_{FDR}$≥0.05')
    female_nonsig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='--', markerfacecolor='none', markersize=8, label=r'Female $p_{FDR}$≥0.05')
    both_nonsig = mlines.Line2D([], [], color='black', marker='o', linestyle='--', markerfacecolor='none', markersize=8, label=r'Combined $p_{FDR}$≥0.05')
    asterisk = mpatches.Patch(color='none', label=r'* Z-test $p$<0.05')
    fig.legend(handles=[male_sig, female_sig, both_sig, male_nonsig, female_nonsig, both_nonsig, asterisk], loc='lower right', bbox_to_anchor=(0.99, 0.055), frameon=True, fontsize=11)
    plt.tight_layout()
    fig.savefig(f'{outdir}ols_logit_effects_hbar.jpg', dpi=300)
    print(f'Plot saved to {outdir}ols_logit_effects_hbar.jpg')
    # save corrected p-values from the 3 sex groups
    fdr_df = pd.DataFrame()
    for pheno in b_ols_res.index:
        fdr_df.loc[pheno, 'p_fdr_both'] = b_ols_res.loc[pheno, 'p_corr']
    for pheno in b_logit_res.index:
        fdr_df.loc[pheno, 'p_fdr_both'] = b_logit_res.loc[pheno, 'p_corr']
    for pheno in f_ols_res.index:
        fdr_df.loc[pheno, 'p_fdr_female'] = f_ols_res.loc[pheno, 'p_corr']
    for pheno in f_logit_res.index:
        fdr_df.loc[pheno, 'p_fdr_female'] = f_logit_res.loc[pheno, 'p_corr']
    for pheno in m_ols_res.index:
        fdr_df.loc[pheno, 'p_fdr_male'] = m_ols_res.loc[pheno, 'p_corr']
    for pheno in m_logit_res.index:
        fdr_df.loc[pheno, 'p_fdr_male'] = m_logit_res.loc[pheno, 'p_corr']
    fdr_df.to_csv(outdir + f'disease_m2_fdr_pvals.csv')
    plt.close()


def female_strat_hbar_effects(
        g1_ols_res_path, # group 1
        g2_ols_res_path, # group 2
        m_ols_res_path, # male results
        g1_logit_res_path,
        g2_logit_res_path,
        m_logit_res_path,
        fdr_p_path,
        outdir,
        outname,
        group_labels,
        fontsize=13,
        v_offset=0.22, 
        signif='fdr'
        ):
    '''
    Horizontal bars effect plots from OLS and logit for female stratified analysis, including males for reference.
    Z-test is used to compare OLS and logit effects between groups.
    P-values are corrected for all tests (OLS + logit).
    'signif' -- 'bonferroni', 'fdr' or None (uncorrected)
    '''
    # create output directory if it doesn't exist
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    # read results
    g1_ols_res = pd.read_csv(g1_ols_res_path, index_col=0)
    g2_ols_res = pd.read_csv(g2_ols_res_path, index_col=0)
    m_ols_res = pd.read_csv(m_ols_res_path, index_col=0)
    g1_logit_res = pd.read_csv(g1_logit_res_path, index_col=0)
    g2_logit_res = pd.read_csv(g2_logit_res_path, index_col=0)
    m_logit_res = pd.read_csv(m_logit_res_path, index_col=0)
    fdr_p_res = pd.read_csv(fdr_p_path, index_col=0)

    # z-test for OLS and logit effects (between the 2 female groups)
    z_res = pd.DataFrame(columns=['z', 'p', 'p_corr'])
    for pheno in g1_ols_res.index:
        z, zp = z_test(g1_ols_res.loc[pheno, 'b'],
                       g2_ols_res.loc[pheno, 'b'],
                       g1_ols_res.loc[pheno, 'se'],
                       g2_ols_res.loc[pheno, 'se'])
        z_res.loc[pheno, 'z'] = z
        z_res.loc[pheno, 'p'] = zp
    for pheno in g1_logit_res.index:
        z, zp = z_test(g1_logit_res.loc[pheno, 'b'],
                       g2_logit_res.loc[pheno, 'b'],
                       g1_logit_res.loc[pheno, 'se'],
                       g2_logit_res.loc[pheno, 'se'])
        z_res.loc[pheno, 'z'] = z
        z_res.loc[pheno, 'p'] = zp
    # correction for multiple testing
    if signif == 'bonferroni':
        z_res['p_corr'] = z_res['p'] * (len(g1_ols_res) + len(g1_logit_res))
    elif signif == 'fdr':
        _, p_fdr = fdrcorrection(z_res['p'])
        z_res['p_corr'] = p_fdr
    # save z-test results
    z_res.to_csv(outdir + f'disease_{outname}_z_results.csv')

    # order diseases/risk factors by effect size (ols and logit separately)
    def sort_phenos_by_effect(res_df):
        phenos = res_df.index.unique()
        highest_b = pd.DataFrame(index=phenos, columns=['b'])
        for pheno in phenos:
            p_res = res_df.loc[res_df.index == pheno]
            if len(p_res) > 1:
                p_res = p_res.loc[p_res['b'].abs() == p_res['b'].abs().max()]
            # highest abs(b) for this phenotype
            highest_b.loc[pheno] = p_res.iloc[0][['b']]
        highest_b = highest_b.sort_values(by='b', ascending=True)
        i_list = highest_b.index.tolist()
        return i_list
    ols_res = pd.concat([g1_ols_res, g2_ols_res], axis=0)
    logit_res = pd.concat([g1_logit_res, g2_logit_res], axis=0)
    ols_i_list = sort_phenos_by_effect(ols_res)
    logit_i_list = sort_phenos_by_effect(logit_res)
    
    # p-values correction for multiple testing
    n_rf = len(ols_res) + len(logit_res)
    res_list = [g1_ols_res, g2_ols_res, g1_logit_res, g2_logit_res]
    if signif == 'bonferroni':
        for res in res_list:
            res['p_corr'] = res['p'] * n_rf
    elif signif == 'fdr':
        all_p = pd.concat([g1_ols_res['p'], g2_ols_res['p'], g1_logit_res['p'], g2_logit_res['p']])
        _, p_fdr = fdrcorrection(all_p)
        g1_ols_res['p_corr'] = p_fdr[:len(g1_ols_res)]
        g2_ols_res['p_corr'] = p_fdr[len(g1_ols_res):len(g1_ols_res)+len(g2_ols_res)]
        g1_logit_res['p_corr'] = p_fdr[len(g1_ols_res)+len(g2_ols_res):len(g1_ols_res)+len(g2_ols_res)+len(g1_logit_res)]
        g2_logit_res['p_corr'] = p_fdr[len(g1_ols_res)+len(g2_ols_res)+len(g1_logit_res):]
    
    # plot
    fig, ax = plt.subplots(1, 2, figsize=(12, max(len(ols_i_list), len(logit_i_list)) * 0.5))

    # OLS subplot
    for i, pheno in enumerate(ols_i_list):
        # group 1 effect size
        b1 = g1_ols_res.loc[pheno, 'b']
        p1 = g1_ols_res.loc[pheno, 'p_corr']
        ci_lo1 = g1_ols_res.loc[pheno, 'ci_lo']
        ci_hi1 = g1_ols_res.loc[pheno, 'ci_hi']
        if p1 < 0.05:
            ax[0].scatter(b1, i+v_offset, marker='^', color='tab:orange', s=26)
            ax[0].plot([ci_lo1, ci_hi1], [i+v_offset, i+v_offset], color='tab:orange', lw=1)
        else:
            ax[0].scatter(b1, i+v_offset, marker='^', color='white', edgecolor='tab:orange', s=26)
            ax[0].plot([ci_lo1, ci_hi1], [i+v_offset, i+v_offset], color='tab:orange', lw=1, linestyle='--')
        # group 2 effect size
        b2 = g2_ols_res.loc[pheno, 'b']
        p2 = g2_ols_res.loc[pheno, 'p_corr']
        ci_lo2 = g2_ols_res.loc[pheno, 'ci_lo']
        ci_hi2 = g2_ols_res.loc[pheno, 'ci_hi']
        if p2 < 0.05:
            ax[0].scatter(b2, i, marker='o', color='crimson', s=32)
            ax[0].plot([ci_lo2, ci_hi2], [i, i], color='crimson', lw=1)
        else:
            ax[0].scatter(b2, i, marker='o', color='white', edgecolor='crimson', s=32)
            ax[0].plot([ci_lo2, ci_hi2], [i, i], color='crimson', lw=1, linestyle='--')
        # asterisk and vertical dashed line if z-test significant
        if pheno in z_res.index and z_res.loc[pheno, 'p'] < 0.05:
            h_offset = 0.006
            ax[0].text(max(ci_hi1,ci_hi2)+h_offset, i+0.08, '*', fontsize=fontsize, color='black', ha='left', va='center')#, fontweight='bold')
            ax[0].plot([max(ci_hi1,ci_hi2)+h_offset-0.003, max(ci_hi1,ci_hi2)+h_offset-0.003], [i-0.05, i+0.35], color='black', lw=1, linestyle='--', alpha=0.5)
        # male effect size
        if pheno in m_ols_res.index:
            bm = m_ols_res.loc[pheno, 'b']
            pm = fdr_p_res.loc[pheno, 'p_fdr_male']
            ci_lom = m_ols_res.loc[pheno, 'ci_lo']
            ci_him = m_ols_res.loc[pheno, 'ci_hi']
            if pm < 0.05:
                ax[0].scatter(bm, i-v_offset, marker='s', color='tab:blue', s=20) # original size was 26
                ax[0].plot([ci_lom, ci_him], [i-v_offset, i-v_offset], color='tab:blue', lw=1)
            else:
                ax[0].scatter(bm, i-v_offset, marker='s', color='white', edgecolor='tab:blue', s=20)
                ax[0].plot([ci_lom, ci_him], [i-v_offset, i-v_offset], color='tab:blue', lw=1, linestyle='--')
    
    ax[0].set_xlabel('Standardized \u03B2', fontsize=fontsize)    
    ax[0].set_xticks(np.arange(-0.05, 0.1, 0.05))
    ax[0].set_xticklabels(np.round(np.arange(-0.05, 0.1, 0.05), 2), fontsize=fontsize)
    ax[0].set_yticks(range(len(ols_i_list)))
    ax[0].set_yticklabels([LABEL_DICT[pheno] for pheno in ols_i_list], fontsize=fontsize)
    ax[0].axvline(0, color='black', lw=1, alpha=0.6)
    ax[0].set_ylim(-0.5, len(ols_i_list) - 0.5)
    ax[0].grid(True, linestyle='--', alpha=0.6)

    # logit subplot
    for i, pheno in enumerate(logit_i_list):
        # group 1 effect size
        b1 = g1_logit_res.loc[pheno, 'b']
        p1 = g1_logit_res.loc[pheno, 'p_corr']
        ci_lo1 = g1_logit_res.loc[pheno, 'ci_lo']
        ci_hi1 = g1_logit_res.loc[pheno, 'ci_hi']
        if p1 < 0.05:
            ax[1].scatter(b1, i+v_offset, marker='^', color='tab:orange', s=26)
            ax[1].plot([ci_lo1, ci_hi1], [i+v_offset, i+v_offset], color='tab:orange', lw=1)
        else:
            ax[1].scatter(b1, i+v_offset, marker='^', color='white', edgecolor='tab:orange', s=26)
            ax[1].plot([ci_lo1, ci_hi1], [i+v_offset, i+v_offset], color='tab:orange', lw=1, linestyle='--')
        # group 2 effect size
        b2 = g2_logit_res.loc[pheno, 'b']
        p2 = g2_logit_res.loc[pheno, 'p_corr']
        ci_lo2 = g2_logit_res.loc[pheno, 'ci_lo']
        ci_hi2 = g2_logit_res.loc[pheno, 'ci_hi']
        if p2 < 0.05:
            ax[1].scatter(b2, i, marker='o', color='crimson', s=32)
            ax[1].plot([ci_lo2, ci_hi2], [i, i], color='crimson', lw=1)
        else:
            ax[1].scatter(b2, i, marker='o', color='white', edgecolor='crimson', s=32)
            ax[1].plot([ci_lo2, ci_hi2], [i, i], color='crimson', lw=1, linestyle='--')
        # asterisk and vertical dashed line if z-test significant
        if pheno in z_res.index and z_res.loc[pheno, 'p'] < 0.05:
            h_offset = 0.1
            ax[1].text(max(ci_hi1,ci_hi2)+h_offset, i+0.08, '*', fontsize=fontsize, color='black', ha='left', va='center')#, fontweight='bold')
            ax[1].plot([max(ci_hi1,ci_hi2)+h_offset-0.03, max(ci_hi1,ci_hi2)+h_offset-0.03], [i-0.05, i+0.35], color='black', lw=1, linestyle='--', alpha=0.5)
        # male effect size
        if pheno in m_logit_res.index:
            bm = m_logit_res.loc[pheno, 'b']
            pm = fdr_p_res.loc[pheno, 'p_fdr_male']
            ci_lom = m_logit_res.loc[pheno, 'ci_lo']
            ci_him = m_logit_res.loc[pheno, 'ci_hi']
            if pm < 0.05:
                ax[1].scatter(bm, i-v_offset, marker='s', color='tab:blue', s=20)
                ax[1].plot([ci_lom, ci_him], [i-v_offset, i-v_offset], color='tab:blue', lw=1)
            else:
                ax[1].scatter(bm, i-v_offset, marker='s', color='white', edgecolor='tab:blue', s=20)
                ax[1].plot([ci_lom, ci_him], [i-v_offset, i-v_offset], color='tab:blue', lw=1, linestyle='--')

    ax[1].set_xlabel('Odds ratio', fontsize=fontsize)
    ax[1].set_xticks(np.arange(0.5, 3.5, 0.5))
    ax[1].set_xticklabels(np.round(np.arange(0.5, 3.5, 0.5), 1), fontsize=fontsize) 
    ax[1].set_yticks(range(len(logit_i_list)))
    ax[1].set_yticklabels([LABEL_DICT[pheno] for pheno in logit_i_list], fontsize=fontsize)
    ax[1].axvline(1, color='black', lw=1, alpha=0.6)
    ax[1].set_xlim(0.5, 3.5)
    ax[1].set_ylim(-0.5, len(logit_i_list) - 0.5)
    ax[1].grid(True, linestyle='--', alpha=0.6)
    # legend for colors and significance markers
    g1_sig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='-', markersize=8, label='Female '+group_labels[0]+r' $p_{FDR}$<0.05')
    g2_sig = mlines.Line2D([], [], color='crimson', marker='o', linestyle='-', markersize=8, label='Female '+group_labels[1]+r' $p_{FDR}$<0.05')
    g1_nonsig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='--', markerfacecolor='none', markersize=8, label='Female '+group_labels[0]+r' $p_{FDR}$≥0.05')
    g2_nonsig = mlines.Line2D([], [], color='crimson', marker='o', linestyle='--', markerfacecolor='none', markersize=8, label='Female '+group_labels[1]+r' $p_{FDR}$≥0.05')
    m_sig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='-', markersize=8, label=r'Male $p_{FDR}$<0.05')
    m_nonsig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='--', markerfacecolor='none', markersize=8, label=r'Male $p_{FDR}$≥0.05')
    asterisk = mpatches.Patch(color='none', label=r'* Z-test $p$<0.05')
    fig.legend(handles=[g1_sig, g2_sig, m_sig, g1_nonsig, g2_nonsig, m_nonsig, asterisk], loc='lower right', bbox_to_anchor=(0.99, 0.065), frameon=True, fontsize=11)
    plt.tight_layout()
    fig.savefig(f'{outdir}f_strat_{outname}_ols_logit_effects_hbar.jpg', dpi=300)
    print(f'Plot saved to {outdir}f_strat_{outname}_ols_logit_effects_hbar.jpg')
    plt.close()

if __name__ == "__main__":
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    OUTDIR = './'
    DATADIR = './'
    BIN_VAR_ALL =  ['med_chol', 'med_bp', 'med_diab', 'med_hrt', 'med_contr',
                    'dyslipidemia', 'hypertension', 'diabetes', 'cancer_doc', 
                    'cataract_surgery', 'cataract', 'glaucoma', 'md', 
                    'smoking_cur_vs_nev', 'smoking_pre_vs_nev', 
                    'alcohol_reg_vs_nev', 'alcohol_occ_vs_nev',
                    'metabolic_syndrome', 'visual_mem', 'prospective_mem',
                    'had_menopause', 'had_children']
    for sex in ['both', 'female', 'male']:
        df = pd.read_csv(f'{DATADIR}disease_assoc_imputed_simple_{sex}.csv')
        # define covariates, continuous and binary outcomes for each group
        if sex == 'both':
            m1_cov = ['age_z', 'age2_z', 'sex_m', 'height_z', 'height2_z', 'ethnicity_w', 'genetic_pca_p22009_1', 'genetic_pca_p22009_2', 'genetic_pca_p22009_3', 'genetic_pca_p22009_4', 'genetic_pca_p22009_5', 'genetic_pca_p22009_6', 'genetic_pca_p22009_7', 'genetic_pca_p22009_8', 'genetic_pca_p22009_9', 'genetic_pca_p22009_10']
            m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
            con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z', 'testosterone_z', 'age_menopause_z']]
            bin_var = [rf for rf in BIN_VAR_ALL if rf not in ['med_hrt', 'med_contr', 'had_menopause']]
        elif sex == 'female':
            m1_cov = ['age_z', 'age2_z', 'height_z', 'height2_z', 'ethnicity_w', 'genetic_pca_p22009_1', 'genetic_pca_p22009_2', 'genetic_pca_p22009_3', 'genetic_pca_p22009_4', 'genetic_pca_p22009_5', 'genetic_pca_p22009_6', 'genetic_pca_p22009_7', 'genetic_pca_p22009_8', 'genetic_pca_p22009_9', 'genetic_pca_p22009_10']
            m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
            con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z', 'testosterone_z']]
            bin_var = BIN_VAR_ALL
        elif sex == 'male':
            m1_cov = ['age_z', 'age2_z', 'height_z', 'height2_z', 'ethnicity_w', 'genetic_pca_p22009_1', 'genetic_pca_p22009_2', 'genetic_pca_p22009_3', 'genetic_pca_p22009_4', 'genetic_pca_p22009_5', 'genetic_pca_p22009_6', 'genetic_pca_p22009_7', 'genetic_pca_p22009_8', 'genetic_pca_p22009_9', 'genetic_pca_p22009_10']
            m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
            con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z', 'age_menopause_z']]
            bin_var = [rf for rf in BIN_VAR_ALL if rf not in ['med_hrt', 'med_contr', 'had_menopause']]
        # reduced continuous variables list (keep adjusted chol and bp, drop raw)
        con_var_red = [rf for rf in con_var if rf not in ['cholesterol_z', 'sbp_z', 'dbp_z', 'hdl_z', 'ldl_z', 'triglycerides_z']] 
        
        # continuous outcomes --> OLS
        m0_res, m1_res, m2_res = run_ols_models(df, m1_cov, m2_cov, con_var)
        m0_res.to_csv(f'{OUTDIR}supp_disease_ols_m0_{sex}.csv', index=True)
        m1_res.to_csv(f'{OUTDIR}supp_disease_ols_m1_{sex}.csv', index=True)
        m2_res.to_csv(f'{OUTDIR}supp_disease_ols_m2_{sex}.csv', index=True)
        _, _, m2_res_red = run_ols_models(df, m1_cov, m2_cov, con_var_red)
        m2_res_red.to_csv(f'{OUTDIR}disease_ols_m2_{sex}.csv', index=True)
        plot_hbar_effects(m0_res, 'ols', 'm0', sex, OUTDIR, supp_fig=True)
        plot_hbar_effects(m1_res, 'ols', 'm1', sex, OUTDIR, supp_fig=True)
        plot_hbar_effects(m2_res, 'ols', 'm2', sex, OUTDIR, supp_fig=True)
        plot_hbar_effects(m2_res_red, 'ols', 'm2', sex, OUTDIR, supp_fig=False)

        # binary outcomes --> logistic regression
        m0_res, m1_res, m2_res = run_logit_models(df, m1_cov, m2_cov, bin_var)
        m0_res.to_csv(f'{OUTDIR}supp_disease_logit_m0_{sex}.csv', index=True)
        m1_res.to_csv(f'{OUTDIR}supp_disease_logit_m1_{sex}.csv', index=True)
        m2_res.to_csv(f'{OUTDIR}disease_logit_m2_{sex}.csv', index=True)
        plot_hbar_effects(m0_res, 'logit', 'm0', sex, OUTDIR, supp_fig=True)
        plot_hbar_effects(m1_res, 'logit', 'm1', sex, OUTDIR, supp_fig=True)
        plot_hbar_effects(m2_res, 'logit', 'm2', sex, OUTDIR, supp_fig=False)

    # supplementary figure (ols models including raw cholesterol and bp)
    combined_sexes_hbar_effects(f'{OUTDIR}supp_disease_ols_m2_both.csv', 
                                f'{OUTDIR}supp_disease_ols_m2_female.csv', 
                                f'{OUTDIR}supp_disease_ols_m2_male.csv', 
                                'ols', 'fdr', OUTDIR, supp_fig=True)

    # main figure (all sexes and ols and logit on same figure)
    all_combined_hbar_effects(
        OUTDIR+'disease_ols_m2_both.csv',
        OUTDIR+'disease_ols_m2_female.csv',
        OUTDIR+'disease_ols_m2_male.csv',
        OUTDIR+'disease_logit_m2_both.csv',
        OUTDIR+'disease_logit_m2_female.csv',
        OUTDIR+'disease_logit_m2_male.csv',
        OUTDIR
        )
    
    # Female stratified analysis
    df = pd.read_csv(f'{DATADIR}disease_assoc_imputed_simple_female.csv')
    # stratified by age
    df_y = df[df['age']<55]
    print(f'Younger group size: {len(df_y)}')
    df_o = df[df['age']>=55]
    print(f'Older group size: {len(df_o)}')
    # stratified by menopause status
    df_pre = df[df['had_menopause']==0]
    print(f'Premenopausal group size: {len(df_pre)}')
    df_post = df[df['had_menopause']==1]
    print(f'Postmenopausal group size: {len(df_post)}')
    # define covariates, continuous and binary outcomes
    m1_cov = ['age_z', 'age2_z', 'height_z', 'height2_z', 'ethnicity_w', 'genetic_pca_p22009_1', 'genetic_pca_p22009_2', 'genetic_pca_p22009_3', 'genetic_pca_p22009_4', 'genetic_pca_p22009_5', 'genetic_pca_p22009_6', 'genetic_pca_p22009_7', 'genetic_pca_p22009_8', 'genetic_pca_p22009_9', 'genetic_pca_p22009_10']
    m2_cov = m1_cov + ['edu_cat', 'income_cat', 'townsend_z']
    con_var = [col for col in df.columns if col.endswith('_z') and col not in m2_cov+['delta_cole_z', 'testosterone_z', 'cholesterol_z', 'sbp_z', 'dbp_z', 'hdl_z', 'ldl_z', 'triglycerides_z', 'age_menopause_z']]
    bin_var = [rf for rf in BIN_VAR_ALL if rf not in ['med_hrt', 'med_contr', 'had_menopause']]
    # how to name the result file
    res_names = ['younger', 'older', 'premeno', 'postmeno']
    # linear models
    for i, data in enumerate([df_y, df_o, df_pre, df_post]):
        # continuous outcomes
        _, _, m2_res = run_ols_models(data, m1_cov, m2_cov, con_var)
        m2_res.to_csv(f'{OUTDIR}disease_ols_m2_f_{res_names[i]}.csv', index=True)
        # binary outcomes
        _, _, m2_res = run_logit_models(data, m1_cov, m2_cov, bin_var)
        m2_res.to_csv(f'{OUTDIR}disease_logit_m2_f_{res_names[i]}.csv', index=True)
    
    female_strat_hbar_effects(
        OUTDIR+'disease_ols_m2_f_younger.csv',
        OUTDIR+'disease_ols_m2_f_older.csv',
        OUTDIR+'disease_ols_m2_male.csv',
        OUTDIR+'disease_logit_m2_f_younger.csv',
        OUTDIR+'disease_logit_m2_f_older.csv',
        OUTDIR+'disease_logit_m2_male.csv',
        OUTDIR+'disease_m2_fdr_pvals.csv',
        OUTDIR,
        'younger_older',
        ['<55 years', '\u226555 years']
    )

    female_strat_hbar_effects(
        OUTDIR+'disease_ols_m2_f_premeno.csv',
        OUTDIR+'disease_ols_m2_f_postmeno.csv',
        OUTDIR+'disease_ols_m2_male.csv',
        OUTDIR+'disease_logit_m2_f_premeno.csv',
        OUTDIR+'disease_logit_m2_f_postmeno.csv',
        OUTDIR+'disease_logit_m2_male.csv',
        OUTDIR+'disease_m2_fdr_pvals.csv',
        OUTDIR,
        'pre_post_meno',
        ['premen.', 'postmen.']
    )


    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))