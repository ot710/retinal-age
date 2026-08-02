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
from matplotlib.legend_handler import HandlerBase
from matplotlib.text import Text
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import statsmodels.api as sm
from statsmodels.stats.multitest import fdrcorrection
from scipy.stats import norm

# publication fonts: prefer Arial, fall back to metric-compatible Liberation Sans;
# keep text editable (not outlined) in vector (PDF/PS) output
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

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

class _AsteriskHandler(HandlerBase):
    '''Legend handler that draws the z-test '*' as regular text (matching the
    in-plot annotation glyph) at a font size independent of the legend text.'''
    def __init__(self, fontsize, color='black', **kwargs):
        self._fontsize = fontsize
        self._color = color
        super().__init__(**kwargs)

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        star = Text(width / 2. - xdescent, height / 2. - ydescent, '*',
                    fontsize=self._fontsize, color=self._color, ha='center', va='center')
        star.set_transform(trans)
        return [star]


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

def _compute_effects(b_res_path, f_res_path, m_res_path, result_outdir, signif='fdr'):
    '''
    Read full-covariate results for combined/female/male, run the female-vs-male
    z-test, order phenotypes by effect size and correct p-values for multiple
    testing. Returns b_res, f_res, m_res (with 'p_corr'), z_res and the plot order.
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
    return b_res, f_res, m_res, z_res, i_list


def _effects_legend_handles(male_ms=7, female_ms=8, both_ms=8, linewidth=1.5, marker_edge_lw=None, sig_marker_edge_lw=None):
    # legend handles for combined/female/male significance markers
    male_sig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='-', markeredgewidth=sig_marker_edge_lw, linewidth=linewidth, markersize=male_ms, label=r'Male $p_{FDR}$<0.05')
    female_sig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='-', markeredgewidth=sig_marker_edge_lw, linewidth=linewidth, markersize=female_ms, label=r'Female $p_{FDR}$<0.05')
    both_sig = mlines.Line2D([], [], color='black', marker='o', linestyle='-', markeredgewidth=sig_marker_edge_lw, linewidth=linewidth, markersize=both_ms, label=r'Combined $p_{FDR}$<0.05')
    male_nonsig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='--', markerfacecolor='none', markeredgewidth=marker_edge_lw, linewidth=linewidth, markersize=male_ms, label=r'Male $p_{FDR}$≥0.05')
    female_nonsig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='--', markerfacecolor='none', markeredgewidth=marker_edge_lw, linewidth=linewidth, markersize=female_ms, label=r'Female $p_{FDR}$≥0.05')
    both_nonsig = mlines.Line2D([], [], color='black', marker='o', linestyle='--', markerfacecolor='none', markeredgewidth=marker_edge_lw, linewidth=linewidth, markersize=both_ms, label=r'Combined $p_{FDR}$≥0.05')
    # invisible proxy; the '*' is drawn as text by _AsteriskHandler (see legend call)
    asterisk = mlines.Line2D([], [], linestyle='None', marker='None', label=r'Z-test $p$<0.05')
    return [male_sig, female_sig, both_sig, male_nonsig, female_nonsig, both_nonsig, asterisk]


def _draw_effects(ax, b_res, f_res, m_res, z_res, i_list, fontsize=13, v_offset=0.22,
                  s_both=30, s_female=32, s_male=26, lw=1, edge_lw=None, fill_edge_lw=None):
    # draw combined/female/male HRs with CIs and z-test asterisks onto ax
    for i, pheno in enumerate(i_list):
        # both sexes effect size
        hr = b_res.loc[pheno, 'hr']
        p = b_res.loc[pheno, 'p_corr']
        ci_lo = b_res.loc[pheno, 'ci_lo']
        ci_hi = b_res.loc[pheno, 'ci_hi']
        if p < 0.05:
            ax.scatter(hr, i, marker='o', color='black', s=s_both, linewidths=fill_edge_lw)
            ax.plot([ci_lo, ci_hi], [i, i], color='black', lw=lw)
        else:
            ax.scatter(hr, i, marker='o', color='white', edgecolor='black', s=s_both, linewidths=edge_lw)
            ax.plot([ci_lo, ci_hi], [i, i], color='black', lw=lw, linestyle='--')
        # asterisk and vertical dashed line if z-test significant
        if pheno in z_res.index and z_res.loc[pheno, 'p'] < 0.05:
            h_offset = 0.1
            ax.text(hr+h_offset, i-0.1, '*', fontsize=fontsize*1.5, color='black', ha='left', va='center')
            ax.plot([hr+h_offset-0.01, hr+h_offset-0.01], [i-0.3, i+0.3], color='black', lw=lw, linestyle='--', alpha=0.5)
        # female effect size
        hr = f_res.loc[pheno, 'hr']
        p = f_res.loc[pheno, 'p_corr']
        ci_lo = f_res.loc[pheno, 'ci_lo']
        ci_hi = f_res.loc[pheno, 'ci_hi']
        if p < 0.05:
            ax.scatter(hr, i-v_offset, marker='^', color='tab:orange', s=s_female, linewidths=fill_edge_lw)
            ax.plot([ci_lo, ci_hi], [i-v_offset, i-v_offset], color='tab:orange', lw=lw)
        else:
            ax.scatter(hr, i-v_offset, marker='^', color='white', edgecolor='tab:orange', s=s_female, linewidths=edge_lw)
            ax.plot([ci_lo, ci_hi], [i-v_offset, i-v_offset], color='tab:orange', lw=lw, linestyle='--')
        # male effect size
        hr = m_res.loc[pheno, 'hr']
        p = m_res.loc[pheno, 'p_corr']
        ci_lo = m_res.loc[pheno, 'ci_lo']
        ci_hi = m_res.loc[pheno, 'ci_hi']
        if p < 0.05:
            ax.scatter(hr, i+v_offset, marker='s', color='tab:blue', s=s_male, linewidths=fill_edge_lw)
            ax.plot([ci_lo, ci_hi], [i+v_offset, i+v_offset], color='tab:blue', lw=lw)
        else:
            ax.scatter(hr, i+v_offset, marker='s', color='white', edgecolor='tab:blue', s=s_male, linewidths=edge_lw)
            ax.plot([ci_lo, ci_hi], [i+v_offset, i+v_offset], color='tab:blue', lw=lw, linestyle='--')
    ax.set_xlabel('Hazard ratio', fontsize=fontsize)
    ax.set_xticks(np.arange(0.8, 1.6, 0.1))
    ax.set_xticklabels(np.round(np.arange(0.8, 1.6, 0.1), 1), fontsize=fontsize)
    ax.set_yticks(range(len(i_list)))
    ax.set_yticklabels([LABEL_DICT[pheno] for pheno in i_list], fontsize=fontsize)
    ax.axvline(1, color='black', lw=lw, alpha=0.6)
    ax.set_ylim(-0.5, len(i_list) - 0.5)
    ax.grid(True, linestyle='--', alpha=0.6)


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
    b_res, f_res, m_res, z_res, i_list = _compute_effects(b_res_path, f_res_path, m_res_path, result_outdir, signif)

    # legend for colors and significance markers
    male_sig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='-', markersize=7, label=r'Male $p_{FDR}$<0.05')
    female_sig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='-', markersize=8, label=r'Female $p_{FDR}$<0.05')
    both_sig = mlines.Line2D([], [], color='black', marker='o', linestyle='-', markersize=8, label=r'Combined $p_{FDR}$<0.05')
    male_nonsig = mlines.Line2D([], [], color='tab:blue', marker='s', linestyle='--', markerfacecolor='none', markersize=7, label=r'Male $p_{FDR}$≥0.05')
    female_nonsig = mlines.Line2D([], [], color='tab:orange', marker='^', linestyle='--', markerfacecolor='none', markersize=8, label=r'Female $p_{FDR}$≥0.05')
    both_nonsig = mlines.Line2D([], [], color='black', marker='o', linestyle='--', markerfacecolor='none', markersize=8, label=r'Combined $p_{FDR}$≥0.05')
    # invisible proxy; the '*' is drawn as text by _AsteriskHandler in the legend call
    asterisk = mlines.Line2D([], [], linestyle='None', marker='None', label=r'Z-test $p$<0.05')

    # plot
    fig, ax = plt.subplots(figsize=(8, len(b_res) * 0.5))
    _draw_effects(ax, b_res, f_res, m_res, z_res, i_list, fontsize=fontsize, v_offset=v_offset)
    if annot is not None: # annotate figure panel letter
        ax.text(annot_xcoord, annot_ycoord, annot, transform=ax.transAxes, fontsize=annot_size, va='top', ha='left', fontweight='bold')
    fig.legend(handles=[male_sig, female_sig, both_sig, male_nonsig, female_nonsig, both_nonsig, asterisk], 
               handler_map={asterisk: _AsteriskHandler(1.7 * 11)},
               loc='lower right', bbox_to_anchor=(0.97, 0.12), frameon=True, fontsize=11)
    plt.tight_layout()
    fig.savefig(f'{plot_outdir}surv_full_cov_effects_hbar.jpg', dpi=300)
    print(f'Plot saved to {plot_outdir}surv_full_cov_effects_hbar.jpg')
    plt.close()

    return b_res, f_res, m_res

def _draw_importance(
        ax,
        outcome,
        importance_dir,
        fontsize=13,
        title_fontsize=None,
        legend_fontsize=None,
        note_fontsize=None,
        log_scale=False,
        show_legend=True
        ):
    # relative-importance horizontal bars for a single outcome drawn onto ax
    if title_fontsize is None:
        title_fontsize = fontsize + 2
    if legend_fontsize is None:
        legend_fontsize = fontsize - 2
    if note_fontsize is None:
        note_fontsize = fontsize - 4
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

    y_pos = np.arange(len(imp_b))
    if log_scale:
        # clip values below 1% to avoid log-scale issues
        imp_b_plot = imp_b['percent_mva'].clip(lower=0.1)
        imp_f_plot = imp_f['percent_mva'].clip(lower=0.1)
        imp_m_plot = imp_m['percent_mva'].clip(lower=0.1)

        # plot horizontal bars
        ax.barh(y_pos - 0.2, imp_b_plot, height=0.2, color='black', label='Combined')
        ax.barh(y_pos, imp_f_plot, height=0.2, color='tab:orange', label='Female')
        ax.barh(y_pos + 0.2, imp_m_plot, height=0.2, color='tab:blue', label='Male')

        # set log scale
        ax.set_xscale('log')
        ax.set_xticks([0.1, 1, 10, 100])
        ax.set_xticklabels(['0.1', '1', '10', '100'], fontsize=fontsize)
        ax.set_xlim(0.1, 100)
        if show_legend:
            ax.annotate(
                'Values <0.1% clipped',
                xy=(0.01, 0.01),
                xycoords='axes fraction',
                fontsize=note_fontsize,
                alpha=0.6
            )
    else:
        # plot horizontal bars
        ax.barh(y_pos - 0.2, imp_b['percent_mva'], height=0.2, color='black', label='Combined')
        ax.barh(y_pos, imp_f['percent_mva'], height=0.2, color='tab:orange', label='Female')
        ax.barh(y_pos + 0.2, imp_m['percent_mva'], height=0.2, color='tab:blue', label='Male')

    ax.set_yticks(y_pos)
    ax.set_yticklabels([LABEL_DICT.get(var, var) for var in imp_b.index], fontsize=fontsize)
    # put RAG label in bold
    for j, var in enumerate(imp_b.index):
        if var == 'idp_z':
            ax.get_yticklabels()[j].set_fontweight('bold')
    ax.set_xlabel('Contribution (%)', fontsize=fontsize)
    ax.set_title(f'{LABEL_DICT.get(outcome, outcome)}', fontsize=title_fontsize)
    ax.invert_yaxis()
    ax.grid(True, linestyle='--', alpha=0.6)
    if show_legend:
        ax.legend(loc='lower right', bbox_to_anchor=(0.97, 0.05), fontsize=legend_fontsize)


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
        _draw_importance(axs[i], outcome, importance_dir, fontsize=fontsize, log_scale=log_scale, show_legend=show_legend)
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
    # invisible proxy; the '*' is drawn as text by _AsteriskHandler in the legend call
    asterisk = mlines.Line2D([], [], linestyle='None', marker='None', label=r'Z-test $p$<0.05')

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
    fig.legend(handles=[g1_sig, g2_sig, male_sig, g1_nonsig, g2_nonsig, male_nonsig, asterisk], 
               handler_map={asterisk: _AsteriskHandler(1.7 * 11)},
               loc='lower right', bbox_to_anchor=(0.97, 0.12), frameon=True, fontsize=11)
    plt.tight_layout()
    fig.savefig(f'{plot_outdir}surv_f_strat_{outname}_effects_hbar.jpg', dpi=300)
    print(f'Plot saved to {plot_outdir}surv_f_strat_{outname}_effects_hbar.jpg')
    plt.close()
    

def figure_3(
        datadir='./results/surv/',
        plot_outdir='./plots/',
        outname='fig3'
        ):
    '''
    Assemble the publication version of Figure 3 as a single editable vector PDF.
    Canvas 180 x 185 mm; panel areas (mm):
        a (upper left)  112 x 68  -- full-covariate HRs (combined/female/male)
        b (upper right)  68 x 68  -- relative importance for Death
        c (lower, full) 180 x 117 -- relative importance for 6 outcomes (2 x 3)
    Arial font; axes 6 pt, legends 5 pt, panel titles 7 pt, panel letters bold.
    '''
    mm = 1 / 25.4
    axes_fs, legend_fs, title_fs, letter_fs = 6, 5, 7, 8

    fig = plt.figure(figsize=(180 * mm, 185 * mm), constrained_layout=True)
    # rows: top 68 mm (panels a and b), bottom 117 mm (panel c)
    top_sf, bottom_sf = fig.subfigures(2, 1, height_ratios=[68, 117])
    # top row: panel a 112 mm, panel b 68 mm
    a_sf, b_sf = top_sf.subfigures(1, 2, width_ratios=[112, 68])

    # panel a -- full-covariate effects (combined/female/male)
    b_res, f_res, m_res, z_res, i_list = _compute_effects(
        datadir + 'surv_full_cov_results_both.csv',
        datadir + 'surv_full_cov_results_female.csv',
        datadir + 'surv_full_cov_results_male.csv',
        datadir,
        signif='fdr'
    )
    ax_a = a_sf.subplots()
    _draw_effects(ax_a, b_res, f_res, m_res, z_res, i_list, fontsize=axes_fs, v_offset=0.22,
                  s_both=11, s_female=11, s_male=10, lw=0.6, edge_lw=0.7, fill_edge_lw=0.7)
    handles = _effects_legend_handles(male_ms=2.8, female_ms=3, both_ms=3, linewidth=0.6, marker_edge_lw=0.7, sig_marker_edge_lw=0.7)
    ax_a.legend(handles=handles, handler_map={handles[-1]: _AsteriskHandler(1.7 * legend_fs)},
                loc='lower right', frameon=True, fontsize=legend_fs)
    a_sf.text(0.01, 0.99, 'a', fontsize=letter_fs, fontweight='bold', va='top', ha='left')

    # panel b -- relative importance for Death
    ax_b = b_sf.subplots()
    _draw_importance(ax_b, 'date_death_event', datadir, fontsize=axes_fs,
                     title_fontsize=title_fs, legend_fontsize=legend_fs,
                     note_fontsize=legend_fs, log_scale=True, show_legend=True)
    b_sf.text(0.02, 0.99, 'b', fontsize=letter_fs, fontweight='bold', va='top', ha='left')

    # panel c -- relative importance for six outcomes (2 x 3)
    c_outcomes = ['date_copd_event', 'date_stroke_event', 'date_dementia_event',
                  'date_thrombotic_event', 'date_cvd_event', 'date_cancer_event']
    axs_c = bottom_sf.subplots(2, 3).flatten()
    for ax_c, outcome in zip(axs_c, c_outcomes):
        _draw_importance(ax_c, outcome, datadir, fontsize=axes_fs,
                         title_fontsize=title_fs, legend_fontsize=legend_fs,
                         note_fontsize=legend_fs, log_scale=True, show_legend=False)
    bottom_sf.text(0.005, 0.99, 'c', fontsize=letter_fs, fontweight='bold', va='top', ha='left')

    # thinner subplot contour (axes spines) for all panels
    for panel_ax in [ax_a, ax_b, *axs_c]:
        for spine in panel_ax.spines.values():
            spine.set_linewidth(0.5)

    fig.savefig(f'{plot_outdir}{outname}.pdf')
    print(f'Figure 3 saved to {plot_outdir}{outname}.pdf')
    plt.close()


if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    OUTDIR = './plots/'
    DATADIR = './results/surv/'
    
    # Figure 3a
    _, _, m_res = surv_hbar_effects( # m_res used for female stratified plots
        DATADIR+'surv_full_cov_results_both.csv',
        DATADIR+'surv_full_cov_results_female.csv',
        DATADIR+'surv_full_cov_results_male.csv',
        OUTDIR,
        DATADIR,
        fontsize=13,
        v_offset=0.22,
        signif='fdr',
        annot=None,
        annot_size=15,
        annot_xcoord=-0.16, 
        annot_ycoord=1.07
    )

    # Figure 3b
    surv_hbar_importance(
        outcome_list=['date_death_event'],
        importance_dir=DATADIR,
        plot_outdir=OUTDIR,
        file_nm='surv_importance_hbar_death',
        log_scale=True,
        fontsize=13,
        annot=None,
        annot_size=15,
        annot_xcoord=-0.32,
        annot_ycoord=1.06,
        show_legend=True
    )
    
    # Figure 3c
    surv_hbar_importance(
        outcome_list=['date_copd_event', 'date_stroke_event', 'date_dementia_event', 
                      'date_thrombotic_event', 'date_cvd_event', 'date_cancer_event'],
        importance_dir=DATADIR,
        plot_outdir=OUTDIR,
        file_nm='surv_importance_hbar_2x3',
        log_scale=True,
        fontsize=13,
        annot=None,
        annot_size=18,
        annot_xcoord=-0.4,
        annot_ycoord=1.07,
        show_legend=False
    )

    # Figure 3 (assembled publication version, single editable vector PDF)
    figure_3(datadir=DATADIR, plot_outdir=OUTDIR)

    # Supp. figure 6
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

    # Female stratified by age (Supp. figure 7b)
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

    # Female stratified by menopause status (Supp. figure 7a)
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