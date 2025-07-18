'''
Plot survival analysis results in fully adjusted models (socio-demographics and Framingham covariates).
Compare HR in females and males with a z-test, and add an asterisk when significant.
'''


import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import statsmodels.api as sm
from statsmodels.stats.multitest import fdrcorrection
from scipy.stats import norm

# labels for plotting
LABEL_DICT = {
    'date_death_event': 'Death',
    'date_dementia_event': 'Dementia',
    'date_stroke_event': 'Stroke',
    'date_mi_event': 'MI',
    'date_ihd_event': 'IHD',
    'date_nic_event': 'NIC',
    'date_thrombotic_event': 'Thrombosis',
    'date_cvd_event': 'CVD',
    'date_cancer_event': 'Cancer',
    'date_copd_event': 'COPD'
    }

def z_test(b1, b2, se1, se2):
    # z test for difference in means
    z = (b1 - b2) / np.sqrt(se1**2 + se2**2)
    # two-tailed p-value
    p = norm.sf(abs(z))*2
    return z, p

def surv_hbar_effects(
        b_res_path,
        f_res_path,
        m_res_path,
        plot_outdir,
        result_outdir,
        fontsize=13,
        v_offset=0.22, 
        signif='fdr'
        ):
    '''
    Horizontal bars effect plots for all sexes on a single figure.
    P-values are corrected for the number of events x sex categories.
    '''
    # read results (usecols index column + results columns)
    b_res = pd.read_csv(b_res_path, index_col=0, usecols=[0, 9, 10, 11, 12, 13, 14]).rename(columns={'mva_hr': 'hr', 'mva_p': 'p', 'mva_ci_lo': 'ci_lo', 'mva_ci_hi': 'ci_hi', 'mva_b': 'b', 'mva_se': 'se'})
    f_res = pd.read_csv(f_res_path, index_col=0, usecols=[0, 9, 10, 11, 12, 13, 14]).rename(columns={'mva_hr': 'hr', 'mva_p': 'p', 'mva_ci_lo': 'ci_lo', 'mva_ci_hi': 'ci_hi', 'mva_b': 'b', 'mva_se': 'se'})
    m_res = pd.read_csv(m_res_path, index_col=0, usecols=[0, 9, 10, 11, 12, 13, 14]).rename(columns={'mva_hr': 'hr', 'mva_p': 'p', 'mva_ci_lo': 'ci_lo', 'mva_ci_hi': 'ci_hi', 'mva_b': 'b', 'mva_se': 'se'})

    # z-test for OLS and logit effects
    z_res = pd.DataFrame(columns=['z', 'p', 'p_corr'])
    for pheno in b_res.index:
        z, zp = z_test(f_res.loc[pheno, 'b'],
                       m_res.loc[pheno, 'b'],
                       f_res.loc[pheno, 'se'],
                       m_res.loc[pheno, 'se'])
        z_res.loc[pheno, 'z'] = z
        z_res.loc[pheno, 'p'] = zp
    # correction for multiple testing
    if signif == 'bonferroni':
        z_res['p_corr'] = z_res['p'] * (len(b_res))
    elif signif == 'fdr':
        _, p_fdr = fdrcorrection(z_res['p'])
        z_res['p_corr'] = p_fdr
    # save z-test results
    z_res.to_csv(result_outdir + 'surv_fm_z_results.csv')
    print(f'Z-test results saved to {result_outdir}surv_fm_z_results.csv')

    # order events by effect size
    def sort_phenos_by_effect(res_df, effect_col, method='max_abs'):
        '''
        Sort phenotypes by effect size and return their order.
        effect_col is the name of the column with effect (e.g. 'b' or 'hr')
        If method is 'max_abs', sort by max absolute value of effect size.
        If method is 'max_avg', sort by max effect size after averaging the available effects.
        '''
        phenos = res_df.index.unique()
        if method == 'max_abs':
            highest_b = pd.DataFrame(index=phenos, columns=[effect_col])
            for pheno in phenos:
                p_res = res_df.loc[res_df.index == pheno]
                if len(p_res) > 1:
                    p_res = p_res.loc[p_res[effect_col].abs() == p_res[effect_col].abs().max()]
                # highest effect for this phenotype
                highest_b.loc[pheno] = p_res.iloc[0][[effect_col]]
            highest_b = highest_b.sort_values(by=effect_col, ascending=True)
            i_list = highest_b.index.tolist()
        elif method == 'max_avg':
            avg_b = pd.DataFrame(index=phenos, columns=[effect_col])
            for pheno in phenos:
                p_res = res_df.loc[res_df.index == pheno]
                # average effect for this phenotype
                avg_b.loc[pheno] = p_res[[effect_col]].mean()
            avg_b = avg_b.sort_values(by=effect_col, ascending=True)
            i_list = avg_b.index.tolist()
        return i_list
    
    res_list = [b_res, f_res, m_res]
    all_res = pd.concat(res_list, axis=0)
    i_list = sort_phenos_by_effect(all_res, 'hr', method='max_avg')
    
    # p-values correction for multiple testing (n events x 3 sex categories)
    n_tests = len(all_res)
    if signif == 'bonferroni':
        for res in res_list:
            res['p_corr'] = res['p'] * n_tests
    elif signif == 'fdr':
        all_p = pd.concat([res['p'] for res in res_list], axis=0)
        _, p_fdr = fdrcorrection(all_p, alpha=0.05, method='indep', is_sorted=False)
        b_res['p_corr'] = p_fdr[:len(b_res)]
        f_res['p_corr'] = p_fdr[len(b_res):len(b_res)+len(f_res)]
        m_res['p_corr'] = p_fdr[len(b_res)+len(f_res):]

    # legend for colors and significance markers
    male_sig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='-', markersize=7, label='Male, FDR p<0.05')
    female_sig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='-', markersize=8, label='Female, FDR p<0.05')
    both_sig = mlines.Line2D([], [], color='black', marker='o', linestyle='-', markersize=8, label='Combined, FDR p<0.05')
    male_nonsig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='--', markerfacecolor='none', markersize=7, label='Male, FDR p≥0.05')
    female_nonsig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='--', markerfacecolor='none', markersize=8, label='Female, FDR p≥0.05')
    both_nonsig = mlines.Line2D([], [], color='black', marker='o', linestyle='--', markerfacecolor='none', markersize=8, label='Combined, FDR p≥0.05')

    # plot
    fig, ax = plt.subplots(figsize=(8, len(b_res) * 0.5))
    for i, pheno in enumerate(i_list):
        # both sexes effect size
        hr = b_res.loc[pheno, 'hr']
        p = b_res.loc[pheno, 'p_corr']
        ci_lo = b_res.loc[pheno, 'ci_lo']
        ci_hi = b_res.loc[pheno, 'ci_hi']
        if p < 0.05:
            ax.scatter(hr, i, marker='o', color='black', s=30)
            ax.plot([ci_lo, ci_hi], [i, i], color='black', lw=1)
        else:
            ax.scatter(hr, i, marker='o', color='white', edgecolor='black', s=30)
            ax.plot([ci_lo, ci_hi], [i, i], color='black', lw=1, linestyle='--')
        # asterisk and vertical dashed line if z-test significant
        if pheno in z_res.index and z_res.loc[pheno, 'p'] < 0.05:
            h_offset = 0.1
            ax.text(hr+h_offset, i-0.1, '*', fontsize=fontsize, color='black', ha='left', va='center')#, fontweight='bold')
            ax.plot([hr+h_offset-0.01, hr+h_offset-0.01], [i-0.3, i+0.3], color='black', lw=1, linestyle='--', alpha=0.5)
        # female effect size
        hr = f_res.loc[pheno, 'hr']
        p = f_res.loc[pheno, 'p_corr']
        ci_lo = f_res.loc[pheno, 'ci_lo']
        ci_hi = f_res.loc[pheno, 'ci_hi']
        if p < 0.05:
            ax.scatter(hr, i-v_offset, marker='^', color='tab:orange', s=32)
            ax.plot([ci_lo, ci_hi], [i-v_offset, i-v_offset], color='tab:orange', lw=1)
        else:
            ax.scatter(hr, i-v_offset, marker='^', color='white', edgecolor='tab:orange', s=32)
            ax.plot([ci_lo, ci_hi], [i-v_offset, i-v_offset], color='tab:orange', lw=1, linestyle='--')
        # male effect size
        hr = m_res.loc[pheno, 'hr']
        p = m_res.loc[pheno, 'p_corr']
        ci_lo = m_res.loc[pheno, 'ci_lo']
        ci_hi = m_res.loc[pheno, 'ci_hi']
        if p < 0.05:
            ax.scatter(hr, i+v_offset, marker='s', color='tab:blue', s=26)
            ax.plot([ci_lo, ci_hi], [i+v_offset, i+v_offset], color='tab:blue', lw=1)
        else:
            ax.scatter(hr, i+v_offset, marker='s', color='white', edgecolor='tab:blue', s=26)
            ax.plot([ci_lo, ci_hi], [i+v_offset, i+v_offset], color='tab:blue', lw=1, linestyle='--')
    ax.set_xlabel('Hazard ratio', fontsize=fontsize)
    ax.set_xticks(np.arange(0.8, 1.6, 0.1))
    ax.set_xticklabels(np.round(np.arange(0.8, 1.6, 0.1), 1), fontsize=fontsize)
    ax.set_yticks(range(len(i_list)))
    ax.set_yticklabels([LABEL_DICT[pheno] for pheno in i_list], fontsize=fontsize)
    ax.axvline(1, color='black', lw=1, alpha=0.6)
    ax.set_ylim(-0.5, len(i_list) - 0.5)
    ax.grid(True, linestyle='--', alpha=0.6)
    fig.legend(handles=[male_sig, female_sig, both_sig, male_nonsig, female_nonsig, both_nonsig], 
               loc='lower right', bbox_to_anchor=(0.97, 0.12), frameon=True, fontsize=11)
    plt.tight_layout()
    fig.savefig(f'{plot_outdir}surv_full_cov_effects_hbar.jpg', dpi=300)
    print(f'Plot saved to {plot_outdir}surv_full_cov_effects_hbar.jpg')
    plt.close()

if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    OUTDIR = '../plots/'
    DATADIR = '../results/'
    
    surv_hbar_effects(
        DATADIR+'surv_full_cov_results_both.csv',
        DATADIR+'surv_full_cov_results_female.csv',
        DATADIR+'surv_full_cov_results_male.csv',
        OUTDIR,
        DATADIR,
        fontsize=13,
        v_offset=0.22,
        signif='fdr'
    )

    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))