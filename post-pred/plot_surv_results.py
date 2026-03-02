'''
Plot survival analysis results in fully adjusted models (socio-demographics and Framingham covariates).
Compare HR in females and males with a z-test, and add an asterisk when significant.
Plot relative importance of RAG and covariates (% log-likelihood chi2 change when variable is removed).
Compare female stratified groups with z-test (younger vs older and pre- vs post-menopause) and plot HRs.

Bash command:
nice nohup python3.7 -u plot_surv_results.py >> ./out/plot_surv_results.out &
'''

import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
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
    'date_copd_event': 'COPD',
    'age_z': 'Age',
    'previous_event': 'Previous event',
    'sex_m': 'Sex',
    'smoking_status': 'Smoking',
    'med_bp': 'BP med.',
    'bmi_z': 'BMI',
    'hdl_z': 'HDL',
    'diabetes': 'Diabetes',
    'sbp_z': 'SBP',
    'edu_cat': 'Education',
    'cholesterol_z': 'Cholesterol',
    'idp_z': 'RAG',
    'income_cat': 'Income',
    'townsend_z': 'Townsend',
    'height_z': 'Height',
    'ethnicity_w': 'Ethnicity'
    }

def z_test(b1, b2, se1, se2):
    # z test for difference in means
    z = (b1 - b2) / np.sqrt(se1**2 + se2**2)
    # two-tailed p-value
    p = norm.sf(abs(z))*2
    return z, p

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

def surv_hbar_effects(
        b_res_path,
        f_res_path,
        m_res_path,
        plot_outdir,
        result_outdir,
        fontsize=13,
        v_offset=0.22, 
        signif='fdr',
        annot=None,
        annot_size=None,
        annot_xcoord=None,
        annot_ycoord=None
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
    male_sig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='-', markersize=7, label=r'Male $p_{FDR}$<0.05')
    female_sig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='-', markersize=8, label=r'Female $p_{FDR}$<0.05')
    both_sig = mlines.Line2D([], [], color='black', marker='o', linestyle='-', markersize=8, label=r'Combined $p_{FDR}$<0.05')
    male_nonsig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='--', markerfacecolor='none', markersize=7, label=r'Male $p_{FDR}$≥0.05')
    female_nonsig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='--', markerfacecolor='none', markersize=8, label=r'Female $p_{FDR}$≥0.05')
    both_nonsig = mlines.Line2D([], [], color='black', marker='o', linestyle='--', markerfacecolor='none', markersize=8, label=r'Combined $p_{FDR}$≥0.05')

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
    if annot is not None: # annotate figure panel letter
        ax.text(annot_xcoord, annot_ycoord, annot, transform=ax.transAxes, fontsize=annot_size, va='top', ha='left', fontweight='bold')
    fig.legend(handles=[male_sig, female_sig, both_sig, male_nonsig, female_nonsig, both_nonsig], 
               loc='lower right', bbox_to_anchor=(0.97, 0.12), frameon=True, fontsize=11)
    plt.tight_layout()
    fig.savefig(f'{plot_outdir}surv_full_cov_effects_hbar.jpg', dpi=300)
    print(f'Plot saved to {plot_outdir}surv_full_cov_effects_hbar.jpg')
    plt.close()

    return b_res, f_res, m_res

def surv_hbar_importance(
        outcome_list,
        importance_dir,
        plot_outdir,
        file_nm='surv_importance_hbar',
        log_scale=False,
        fontsize=13,
        annot=None,
        annot_size=None,
        annot_xcoord=None,
        annot_ycoord=None,
        show_legend=True
        ):
    # initialize figure
    if len(outcome_list) == 10:
        fig, axs = plt.subplots(2, 5, figsize=(20, 8))
    elif len(outcome_list) == 9:
        fig, axs = plt.subplots(3, 3, figsize=(12, 12))
    elif len(outcome_list) == 8:
        fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    elif len(outcome_list) == 6:
        fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    elif len(outcome_list) == 4:
        fig, axs = plt.subplots(2, 2, figsize=(8, 8))
    else:
        fig, axs = plt.subplots(1, len(outcome_list), figsize=(5 * len(outcome_list), 5))

    if len(outcome_list) == 1:
        axs = [axs]
    else:
        axs = axs.flatten()

    for i, outcome in enumerate(outcome_list):
        # read importance results
        imp_b = pd.read_csv(f'{importance_dir}surv_{outcome}_mva_importance_both.csv', index_col=1)
        imp_f = pd.read_csv(f'{importance_dir}surv_{outcome}_mva_importance_female.csv', index_col=1)
        imp_m = pd.read_csv(f'{importance_dir}surv_{outcome}_mva_importance_male.csv', index_col=1)

        # add dummy "sex_m" row to female and male tables
        imp_f.loc['sex_m'] = 0.0
        imp_m.loc['sex_m'] = 0.0

        # re-order female and male tables to match combined order
        imp_f = imp_f.reindex(imp_b.index)
        imp_m = imp_m.reindex(imp_b.index)

        if log_scale:
            # clip values below 1% to avoid log-scale issues
            imp_b_plot = imp_b['percent_mva'].clip(lower=0.1)
            imp_f_plot = imp_f['percent_mva'].clip(lower=0.1)
            imp_m_plot = imp_m['percent_mva'].clip(lower=0.1)

            # plot horizontal bars
            y_pos = np.arange(len(imp_b))
            axs[i].barh(y_pos - 0.2, imp_b_plot, height=0.2, color='black', label='Combined')
            axs[i].barh(y_pos, imp_f_plot, height=0.2, color='tab:orange', label='Female')
            axs[i].barh(y_pos + 0.2, imp_m_plot, height=0.2, color='tab:blue', label='Male')

            # set log scale
            axs[i].set_xscale('log')
            axs[i].set_xticks([0.1, 1, 10, 100])
            axs[i].set_xticklabels(['0.1', '1', '10', '100'], fontsize=fontsize)
            axs[i].set_xlim(0.1, 100)
            if show_legend:
                axs[i].annotate(
                    'Values <0.1% clipped',
                    xy=(0.01, 0.01),
                    xycoords='axes fraction',
                    fontsize=fontsize-4,
                    alpha=0.6
                )

        else:
            # plot horizontal bars
            y_pos = np.arange(len(imp_b))
            axs[i].barh(y_pos - 0.2, imp_b['percent_mva'], height=0.2, color='black', label='Combined')
            axs[i].barh(y_pos, imp_f['percent_mva'], height=0.2, color='tab:orange', label='Female')
            axs[i].barh(y_pos + 0.2, imp_m['percent_mva'], height=0.2, color='tab:blue', label='Male')

        ## THIS IS FOR INLET PLOTS, DELETE IF NOT USED
        # # subdominant variables (without top k variables above 15%)
        # top_k = max((imp_b['percent_mva'] > 15).sum(), (imp_f['percent_mva'] > 15).sum(), (imp_m['percent_mva'] > 15).sum())
        # imp_b_sub = imp_b.iloc[top_k:]
        # imp_f_sub = imp_f.iloc[top_k:]
        # imp_m_sub = imp_m.iloc[top_k:]

        # y_pos_sub = np.arange(len(imp_b_sub))

        # if max(imp_b['percent_mva'].max(), imp_f['percent_mva'].max(), imp_m['percent_mva'].max()) > 45:
        #     # add inset for subdominant variables
        #     axins = inset_axes(
        #         axs[i],
        #         width="45%",     # relative to parent
        #         height="45%",
        #         loc="lower right",
        #         borderpad=2
        #     )
        #     axins.barh(y_pos_sub - 0.2, imp_b_sub['percent_mva'], height=0.2, color='black')
        #     axins.barh(y_pos_sub,       imp_f_sub['percent_mva'], height=0.2, color='tab:orange')
        #     axins.barh(y_pos_sub + 0.2, imp_m_sub['percent_mva'], height=0.2, color='tab:blue')
        #     # configure inset axis
        #     axins.set_yticks(y_pos_sub)
        #     axins.set_yticklabels(
        #         [LABEL_DICT.get(v, v) for v in imp_b_sub.index],
        #         fontsize=fontsize-4
        #     )
        #     # put RAG label in bold
        #     for j, var in enumerate(imp_b_sub.index):
        #         if var == 'idp_z':
        #             axins.get_yticklabels()[j].set_fontweight('bold')
            # axins.invert_yaxis()
            # # zoom to sub-leading range
            # xmax = max(
            #     imp_b_sub['percent_mva'].max(),
            #     imp_f_sub['percent_mva'].max(),
            #     imp_m_sub['percent_mva'].max()
            # )
            # axins.set_xlim(0, xmax * 1.1)
            # axins.set_title(f"Excluding top predictors", fontsize=fontsize-3)
            # axins.grid(True, linestyle='--', alpha=0.5)

        axs[i].set_yticks(y_pos)
        axs[i].set_yticklabels([LABEL_DICT.get(var, var) for var in imp_b.index], fontsize=fontsize)
        # put RAG label in bold
        for j, var in enumerate(imp_b.index):
            if var == 'idp_z':
                axs[i].get_yticklabels()[j].set_fontweight('bold')
        axs[i].set_xlabel('Contribution (%)', fontsize=fontsize)
        axs[i].set_title(f'{LABEL_DICT.get(outcome, outcome)}', fontsize=fontsize+2)
        axs[i].invert_yaxis()
        axs[i].grid(True, linestyle='--', alpha=0.6)
        if show_legend:
            axs[i].legend(loc='lower right', bbox_to_anchor=(0.97, 0.05), fontsize=fontsize-2)
    if annot is not None: # annotate figure panel letter
        axs[0].text(annot_xcoord, annot_ycoord, annot, transform=axs[0].transAxes, fontsize=annot_size, va='top', ha='left', fontweight='bold')
    plt.tight_layout()
    fig.savefig(f'{plot_outdir}{file_nm}.jpg', dpi=300)
    print(f'Plot saved to {plot_outdir}{file_nm}.jpg')
    plt.close()

def surv_hbar_female_strat(
        g1_res_path,
        g2_res_path,
        m_res,
        plot_outdir,
        result_outdir,
        outname,
        group_labels,
        fontsize=13,
        v_offset=0.22, 
        signif='fdr',
        annot=None,
        annot_size=None,
        annot_xcoord=None,
        annot_ycoord=None
        ):
    '''
    Horizontal bars effect plots for female stratified analysis, including males for reference.
    Z-test is used to compare effects between groups.
    P-values are corrected for the number of events x strata.
    'signif' -- 'bonferroni', 'fdr' or None (uncorrected)
    '''
    # read results (usecols index column + results columns)
    g1_res = pd.read_csv(g1_res_path, index_col=0, usecols=[0, 3, 4, 5, 6, 7, 8]).rename(columns={'mva_hr': 'hr', 'mva_p': 'p', 'mva_ci_lo': 'ci_lo', 'mva_ci_hi': 'ci_hi', 'mva_b': 'b', 'mva_se': 'se'})
    g2_res = pd.read_csv(g2_res_path, index_col=0, usecols=[0, 3, 4, 5, 6, 7, 8]).rename(columns={'mva_hr': 'hr', 'mva_p': 'p', 'mva_ci_lo': 'ci_lo', 'mva_ci_hi': 'ci_hi', 'mva_b': 'b', 'mva_se': 'se'})

    # z-test to compare effects in strata
    z_res = pd.DataFrame(columns=['z', 'p', 'p_corr'])
    for pheno in g1_res.index:
        z, zp = z_test(g1_res.loc[pheno, 'b'],
                       g2_res.loc[pheno, 'b'],
                       g1_res.loc[pheno, 'se'],
                       g2_res.loc[pheno, 'se'])
        z_res.loc[pheno, 'z'] = z
        z_res.loc[pheno, 'p'] = zp
    # correction for multiple testing
    if signif == 'bonferroni':
        z_res['p_corr'] = z_res['p'] * (len(g1_res))
    elif signif == 'fdr':
        _, p_fdr = fdrcorrection(z_res['p'])
        z_res['p_corr'] = p_fdr
    # save z-test results
    z_res.to_csv(result_outdir + f'surv_{outname}_z_results.csv')
    print(f'Z-test results saved to {result_outdir}surv_{outname}_z_results.csv')
    
    # order events by effect size
    res_list = [g1_res, g2_res]
    all_res = pd.concat(res_list, axis=0)
    i_list = sort_phenos_by_effect(all_res, 'hr', method='max_avg')
    
    # p-values correction for multiple testing (n outcomes x 2 strata)
    n_tests = len(all_res)
    if signif == 'bonferroni':
        for res in res_list:
            res['p_corr'] = res['p'] * n_tests
    elif signif == 'fdr':
        all_p = pd.concat([res['p'] for res in res_list], axis=0)
        _, p_fdr = fdrcorrection(all_p, alpha=0.05, method='indep', is_sorted=False)
        g1_res['p_corr'] = p_fdr[:len(g1_res)]
        g2_res['p_corr'] = p_fdr[len(g1_res):len(g1_res)+len(g2_res)]

    # legend for colors and significance markers
    g1_sig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='-', markersize=8, label='Female '+group_labels[0]+r' $p_{FDR}$<0.05')
    g2_sig = mlines.Line2D([], [], color='crimson', marker='o', linestyle='-', markersize=8, label='Female '+group_labels[1]+r' $p_{FDR}$<0.05')
    male_sig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='-', markersize=7, label=r'Male $p_{FDR}$<0.05')
    g1_nonsig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='--', markerfacecolor='none', markersize=8, label='Female '+group_labels[0]+r' $p_{FDR}$≥0.05')
    g2_nonsig = mlines.Line2D([], [], color='crimson', marker='o', linestyle='--', markerfacecolor='none', markersize=8, label='Female '+group_labels[1]+r' $p_{FDR}$≥0.05')
    male_nonsig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='--', markerfacecolor='none', markersize=7, label=r'Male $p_{FDR}$≥0.05')

    # plot
    fig, ax = plt.subplots(figsize=(8, len(g1_res) * 0.5))
    for i, pheno in enumerate(i_list):
        # group 1 effect size
        hr = g1_res.loc[pheno, 'hr']
        p = g1_res.loc[pheno, 'p_corr']
        ci_lo = g1_res.loc[pheno, 'ci_lo']
        ci_hi = g1_res.loc[pheno, 'ci_hi']
        if p < 0.05:
            ax.scatter(hr, i+v_offset, marker='^', color='tab:orange', s=32)
            ax.plot([ci_lo, ci_hi], [i+v_offset, i+v_offset], color='tab:orange', lw=1)
        else:
            ax.scatter(hr, i+v_offset, marker='^', color='white', edgecolor='tab:orange', s=32)
            ax.plot([ci_lo, ci_hi], [i+v_offset, i+v_offset], color='tab:orange', lw=1, linestyle='--')

        # group 2 effect size
        hr = g2_res.loc[pheno, 'hr']
        p = g2_res.loc[pheno, 'p_corr']
        ci_lo = g2_res.loc[pheno, 'ci_lo']
        ci_hi = g2_res.loc[pheno, 'ci_hi']
        if p < 0.05:
            ax.scatter(hr, i, marker='o', color='crimson', s=30)
            ax.plot([ci_lo, ci_hi], [i, i], color='crimson', lw=1)
        else:
            ax.scatter(hr, i, marker='o', color='white', edgecolor='crimson', s=30)
            ax.plot([ci_lo, ci_hi], [i, i], color='crimson', lw=1, linestyle='--')

        # asterisk and vertical dashed line if z-test significant
        if pheno in z_res.index and z_res.loc[pheno, 'p'] < 0.05:
            h_offset = 0.1
            ax.text(hr+h_offset, i+0.1, '*', fontsize=fontsize, color='black', ha='left', va='center')#, fontweight='bold')
            ax.plot([hr+h_offset-0.01, hr+h_offset-0.01], [i-0.05, i+0.35], color='black', lw=1, linestyle='--', alpha=0.5)

        # male effect size
        hr = m_res.loc[pheno, 'hr']
        p = m_res.loc[pheno, 'p_corr']
        ci_lo = m_res.loc[pheno, 'ci_lo']
        ci_hi = m_res.loc[pheno, 'ci_hi']
        if p < 0.05:
            ax.scatter(hr, i-v_offset, marker='s', color='tab:blue', s=20)
            ax.plot([ci_lo, ci_hi], [i-v_offset, i-v_offset], color='tab:blue', lw=1)
        else:
            ax.scatter(hr, i-v_offset, marker='s', color='white', edgecolor='tab:blue', s=20)
            ax.plot([ci_lo, ci_hi], [i-v_offset, i-v_offset], color='tab:blue', lw=1, linestyle='--')
    ax.set_xlabel('Hazard ratio', fontsize=fontsize)
    ax.set_xticks(np.arange(0.4, 2.4, 0.2))
    ax.set_xticklabels(np.round(np.arange(0.4, 2.4, 0.2), 1), fontsize=fontsize)
    ax.set_yticks(range(len(i_list)))
    ax.set_yticklabels([LABEL_DICT[pheno] for pheno in i_list], fontsize=fontsize)
    ax.axvline(1, color='black', lw=1, alpha=0.6)
    ax.set_xlim(0.4, 2.4)
    ax.set_ylim(-0.5, len(i_list) - 0.5)
    ax.grid(True, linestyle='--', alpha=0.6)
    if annot is not None: # annotate figure panel letter
        ax.text(annot_xcoord, annot_ycoord, annot, transform=ax.transAxes, fontsize=annot_size, va='top', ha='left', fontweight='bold')
    fig.legend(handles=[g1_sig, g2_sig, male_sig, g1_nonsig, g2_nonsig, male_nonsig], 
               loc='lower right', bbox_to_anchor=(0.97, 0.12), frameon=True, fontsize=11)
    plt.tight_layout()
    fig.savefig(f'{plot_outdir}surv_f_strat_{outname}_effects_hbar.jpg', dpi=300)
    print(f'Plot saved to {plot_outdir}surv_f_strat_{outname}_effects_hbar.jpg')
    plt.close()
    


if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    OUTDIR = './plots/'
    DATADIR = './results/surv/'
    
    # Figure 3, panel a
    _, _, m_res = surv_hbar_effects( # m_res used for female stratified plots
        DATADIR+'surv_full_cov_results_both.csv',
        DATADIR+'surv_full_cov_results_female.csv',
        DATADIR+'surv_full_cov_results_male.csv',
        OUTDIR,
        DATADIR,
        fontsize=13,
        v_offset=0.22,
        signif='fdr',
        annot='a',
        annot_size=15,
        annot_xcoord=-0.16, 
        annot_ycoord=1.07
    )

    # Figure 3, panel b
    surv_hbar_importance(
        outcome_list=['date_death_event'],
        importance_dir=DATADIR,
        plot_outdir=OUTDIR,
        file_nm='surv_importance_hbar_death',
        log_scale=True,
        fontsize=13,
        annot='b',
        annot_size=15,
        annot_xcoord=-0.32,
        annot_ycoord=1.06,
        show_legend=True
    )
    
    # Figure 3, panel c
    surv_hbar_importance(
        outcome_list=['date_copd_event', 'date_stroke_event', 'date_dementia_event', 
                      'date_thrombotic_event', 'date_cvd_event', 'date_cancer_event'],
        importance_dir=DATADIR,
        plot_outdir=OUTDIR,
        file_nm='surv_importance_hbar_2x3',
        log_scale=True,
        fontsize=13,
        annot='c',
        annot_size=18,
        annot_xcoord=-0.4,
        annot_ycoord=1.07,
        show_legend=False
    )

    # Supp. figure
    surv_hbar_importance(
        outcome_list=['date_ihd_event', 'date_nic_event', 'date_mi_event'],
        importance_dir=DATADIR,
        plot_outdir=OUTDIR,
        file_nm='surv_importance_hbar_supp',
        log_scale=True,
        fontsize=13,
        annot=None,
        show_legend=True
    )

    # Female stratified by age
    surv_hbar_female_strat(
        g1_res_path=DATADIR+'surv_full_cov_results_younger_f.csv',
        g2_res_path=DATADIR+'surv_full_cov_results_older_f.csv',
        m_res=m_res,
        plot_outdir=OUTDIR,
        result_outdir=DATADIR,
        outname='younger_older',
        group_labels=['<55 years', '\u226555 years'],
        fontsize=13,
        v_offset=0.22, 
        signif='fdr',
        annot=None,
        annot_size=None,
        annot_xcoord=None,
        annot_ycoord=None
    )

    # Female stratified by menopause status
    surv_hbar_female_strat(
        g1_res_path=DATADIR+'surv_full_cov_results_premeno_f.csv',
        g2_res_path=DATADIR+'surv_full_cov_results_postmeno_f.csv',
        m_res=m_res,
        plot_outdir=OUTDIR,
        result_outdir=DATADIR,
        outname='pre_post_meno',
        group_labels=['premen.', 'postmen.'],
        fontsize=13,
        v_offset=0.22, 
        signif='fdr',
        annot=None,
        annot_size=None,
        annot_xcoord=None,
        annot_ycoord=None
    )

    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))