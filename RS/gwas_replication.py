'''
GWAS replication analysis: UK Biobank lead SNPs/genes vs Rotterdam Study.

Bash command:
nice nohup python3.8 -u gwas_replication.py >> ./out/gwas_replication.out &
'''

import os
import pandas as pd
pd.set_option('display.max_rows', 50)
pd.set_option('display.max_columns', None)
import numpy as np
from scipy.stats import pearsonr
from adjustText import adjust_text

import matplotlib.pyplot as plt
import seaborn as sns

LEAD_SNPS = '/HDD/data/olga/gwas-sumstats/retinal-age-gap/UKB/delta_cole_lead_snps.csv'
UKB_GENES = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/age_delta_sig_genes.csv'
UKB_STATS = '/HDD/data/olga/gwas-sumstats/retinal-age-gap/UKB/age_delta_delta_cole__sumstats.tsv'
RS_STATS = '/HDD/data/olga/gwas-sumstats/retinal-age-gap/RS_combined/meta_rag2_with_rsid.txt'
RS_GENES = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/results/pascalx/RS/rag__genescorer_results.csv'
FIG_DIR = '/NVME/decrypted/scratch/olga/retinal-age/post-pred/plots/both/gwas/'


def get_annotations(df, p_col, fdr=0.05):

    df['thres'] = fdr * np.arange(1, len(df)+1) / len(df)
    df['passed'] = df[p_col] <= df['thres']

    if not df['passed'].any():
        print('No p-values passed the threshold')
        x = np.array([])
        y = np.array([])
        txt = np.array([])

    else:
        # find the number of the last row that passed the threshold (i.e. can be used with iloc)
        last_passed = df[df['passed']].index[-1]
        last_iloc = df.index.get_loc(last_passed)

        x = df['expected_pvals'].iloc[0:last_iloc+1].values
        y = df[p_col].iloc[0:last_iloc+1].values
        txt = df.index[0:last_iloc+1]

    n_replicated = len(x)
    n_tested = len(df)

    return x, y, txt, n_replicated, n_tested


# UKB lead SNPs
ukb_hits = pd.read_csv(LEAD_SNPS, sep='\t')
ukb_hits['snp'] = ukb_hits['CHROM'].astype(str).str.replace('chr', '') + ':' + ukb_hits['POS'].astype(str)
# Load saved RS hits (if not first run)
rs_hits = pd.read_csv(RS_GENES.replace('__genescorer_results.csv', '_candidate_snps.csv'))

# If first run
# RS stats in UKB hits
rs = pd.read_csv(RS_STATS, sep=' ')
rs_hits = rs[rs['MarkerName'].isin(ukb_hits['snp'])].reset_index(drop=True)
# fill in missing RSIDs from UKB lead SNPs
for i in range(len(rs_hits)):
    if rs_hits.loc[i, 'RSID'] == '.':
        rsid = ukb_hits.loc[ukb_hits['snp'] == rs_hits.loc[i, 'MarkerName'], 'ID'].values[0]
        rs_hits.loc[i, 'RSID'] = rsid
    else:
        assert rs_hits.loc[i, 'RSID'] == ukb_hits.loc[ukb_hits['snp'] == rs_hits.loc[i, 'MarkerName'], 'ID'].values[0]
# exclude rows where Allele1==Allele2
rs_hits = rs_hits[rs_hits['Allele1'] != rs_hits['Allele2']].reset_index(drop=True)

# Save to avoid rerunning each time (comment after first run)
rs_hits.to_csv(RS_GENES.replace('__genescorer_results.csv', '_candidate_snps.csv'), index=False)

# Fill missing rsid in rs stats from ukb stats to perform gene scoring in PascalX
ukb = pd.read_csv(UKB_STATS, sep='\t', usecols=['CHROM', 'GENPOS', 'SNP'])
ukb['MarkerName'] = ukb['CHROM'].astype(str).str.replace('chr', '') + ':' + ukb['GENPOS'].astype(str)
rs = pd.read_csv(RS_STATS, sep=' ')
print('UKB', 'RS', 'SNP intersect')
print(len(ukb), len(rs), len(set(ukb['MarkerName']).intersection(set(rs['MarkerName']))))
rs_full_id = rs.merge(ukb[['MarkerName', 'SNP']], on='MarkerName', how='left')
# fill missing RSID with value from SNP column
rs_full_id.loc[rs_full_id['RSID'] == '.', 'RSID'] = rs_full_id['SNP']
# ensure RSID is not the last column (otherwise PascalX fails)
assert rs_full_id.columns[-1] != 'RSID'
print('RS with rsid:', len(rs_full_id), len(rs_full_id['RSID'].dropna()), len(rs_full_id['RSID'].unique()))
rs_full_id.to_csv(RS_STATS.replace('.txt', '_full.txt'), sep=' ', index=False)

# UKB significant genes
ukb_genes = pd.read_csv(UKB_GENES)
# RS stats in sig genes
rs = pd.read_csv(RS_GENES)
rs_genes = rs[rs['gene_name'].isin(ukb_genes['gene'])]
rs_genes.to_csv(RS_GENES.replace('__genescorer_results.csv', '_repl_genes.csv'), index=False)

ukb_hits.index = ukb_hits['ID']
ukb_genes.index = ukb_genes['gene']
plot_titles = ['Rotterdam Study SNPs', 'Rotterdam Study Genes', 'SNPs effect sizes']
plot_annots = ['a', 'b', 'c']
index_cols = ['RSID', 'gene_name']
pval_cols = ['P-value', 'pval']
markers = ['^', 'o']
n_annotated = [8, 12]
ukb_lengths = [len(ukb_hits), len(ukb_genes)]

f, axs = plt.subplots(1, 3, figsize=(16.5, 5.5))

# define spacing between subplots
plt.subplots_adjust(wspace=0.2, hspace=0.3)

# make bounding box boldface
for ax in axs.flatten():
    for axis in ['top', 'bottom', 'left', 'right']:
        ax.spines[axis].set_linewidth(2)

for i, df in enumerate([rs_hits, rs_genes]):
    # SNPs replication (column 0), gene replication (column 1)
    ax = axs[i]
    df = df.sort_values(pval_cols[i]).reset_index(drop=True)
    df.index = df[index_cols[i]]
    n_tests = len(df)
    ranks = [i + 1 for i in range(n_tests)]

    bh_curve_wrong = -np.log10(0.05 / np.linspace(1, df.shape[0] + 1, num=df.shape[0]))
    expected_pvals = [-np.log10(rank / (n_tests + 1)) for rank in ranks]
    bh_curve_1 = [-np.log10(0.05 * i / n_tests) for i in ranks]
    bh_curve_5 = [-np.log10(0.5 * i / n_tests) for i in ranks]
    df['expected_pvals'] = expected_pvals

    scatter = ax.scatter(expected_pvals, -np.log10(df[pval_cols[i]]), marker=markers[i], label=None, color='blue')
    ax.plot(expected_pvals, bh_curve_1, color='red', label='FDR=0.05')
    ax.plot(expected_pvals, bh_curve_5, color='orange', label='FDR=0.5')
    ax.plot(expected_pvals, expected_pvals, color='black', label='Expected')

    ax.set_xlabel('Expected -log10(p)')
    ax.set_ylabel('Observed -log10(p)')

    x, y, txt, n_replicated, n_tested = get_annotations(df, pval_cols[i], fdr=0.05)
    print('Replicated:', txt)
    ax.set_title(f'{plot_titles[i]}', fontweight='bold')

    # add dynamic range to ylim
    ax.set_ylim(0, max(max(bh_curve_1), max(-np.log10(df[pval_cols[i]])))*1.25)

    # y ticks every 2 units
    ax.set_yticks(range(0, int(ax.get_ylim()[1])+2, 2))

    # annotate top points
    annotations = []
    for j, txt in enumerate(txt[0:n_annotated[i]]):
        annotations.append(ax.text(x[j], -np.log10(y[j]), txt, fontsize=11))

    # adjust text
    adjust_text(annotations, arrowprops=dict(arrowstyle='->', color='green', linewidth=2,), max_move=15, ax=ax)

    if len(ukb_hits) != len(df):
        ax.text(0.05, 0.97, str(n_replicated) + ' of ' + str(n_tested) + ' replicated\n(' + str(ukb_lengths[i] - len(df)) + ' missing)', transform=ax.transAxes, verticalalignment='top', horizontalalignment='left', fontsize=10)
    else:
        ax.text(0.05, 0.97, str(n_replicated) + ' of ' + str(n_tested) + ' replicated', transform=ax.transAxes, verticalalignment='top', horizontalalignment='left', fontsize=10)

    # add subplot annotation
    ax.text(-0.15, 1.05, plot_annots[i], transform=ax.transAxes, fontsize=16, fontweight='bold')

# SNP effect sizes in RS vs UKB
ax = axs[2]
merged = rs_hits[['RSID', 'Effect', 'StdErr', 'Allele1', 'Allele2']].merge(
    ukb_hits[['BETA', 'SE', 'REF', 'ALT']], left_on='RSID', right_index=True, how='inner').reset_index(drop=True)
# ensure alleles match
for i in range(len(merged)):
    if (merged.loc[i, 'Allele1'] == merged.loc[i, 'ALT'].lower()) and (merged.loc[i, 'Allele2'] == merged.loc[i, 'REF'].lower()):
        continue
    elif (merged.loc[i, 'Allele1'] == merged.loc[i, 'REF'].lower()) and (merged.loc[i, 'Allele2'] == merged.loc[i, 'ALT'].lower()):
        # flip effect size
        merged.loc[i, 'BETA'] = -merged.loc[i, 'BETA']
    else:
        print('Alleles do not match for SNP', merged.loc[i, 'index'])
        print(merged.loc[i, ['Allele1', 'Allele2', 'REF', 'ALT']])

# scatterplot effect sizes wth error bars
ax.errorbar(merged['BETA'], merged['Effect'], xerr=merged['SE'], yerr=merged['StdErr'], fmt='o', ecolor='lightgray', elinewidth=2, capsize=0, color='blue')
ax.set_xlabel('UK Biobank '+r'$\beta$')
ax.set_ylabel('Rotterdam Study '+r'$\beta$')
ax.set_title(plot_titles[2], fontweight='bold')
# add y=x line
ax.plot([-0.1, 0.1], [-0.1, 0.1], color='grey', linestyle='dotted')
ax.set_xlim(-0.1, 0.1)
ax.set_ylim(-0.1, 0.1)
ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
ax.axvline(0, color='black', linewidth=0.5, linestyle='--')
# calculate Pearson's correlation and p-value
r, p = pearsonr(merged['BETA'], merged['Effect'])
ax.text(0.05, 0.97, f'r = {r:.2f}\np = {p:.2e}', transform=ax.transAxes, verticalalignment='top', horizontalalignment='left', fontsize=10)
ax.text(-0.15, 1.05, plot_annots[2], transform=ax.transAxes, fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'gwas_replication_snps_genes.jpg'), dpi=300)
