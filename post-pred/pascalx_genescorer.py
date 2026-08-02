'''
PascalX gene scoring.

Bash commands (pixi-pascal env has python3.8):
cd /NVME/decrypted/scratch/olga/pixi-pascal
pixi shell
cd /NVME/decrypted/scratch/olga/retinal-age/post-pred
nice nohup python -u pascalx_genescorer.py >> ./out/pascalx_genescorer.out &
'''

import sys
sys.path.append('/SSD/home/olga/PascalX')
# from PascalX import genome # comment after 1st run
from PascalX import genescorer
import pascalx_config as cfg
import os
import datetime
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


## Download genome annotation (comment after 1st run)
# print('Downloading genome annotation')
# D = genome.genome()
# D.get_ensembl_annotation(cfg.genome_dir, genetype='protein_coding, lncRNA', version='GRCh37')
# print(f'Download complete for {cfg.genome_dir}')

print(f'Phenotypes to score: {cfg.gwas}')

os.makedirs(cfg.out_dir, exist_ok = True)
for g in cfg.gwas:
    if not os.path.exists(f'{cfg.out_dir}{g}{cfg.out_sfx}__genescorer_results.csv'): # avoid rerunning if already done
        print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        
        # Load genescorer
        print('Loading genescorer')
        Scorer = genescorer.chi2sum(window=cfg.window, MAF=cfg.maf, gpu=cfg.gpu)

        # Load reference panel
        print('Loading reference panel')
        Scorer.load_refpanel(cfg.refpanel_dir, keepfile=cfg.keepfile, parallel=22)

        # Load genome annotation
        print('Loading genome annotation')
        Scorer.load_genome(cfg.genome_dir)

        # Load GWAS summary statistics
        print('Loading GWAS:', g)
        # Get rscol and pcol indices based on column names
        gwas_file = f'{cfg.gwas_pfx}{g}{cfg.gwas_sfx}'
        cols = pd.read_csv(f'{cfg.gwas_dir}{gwas_file}', sep=cfg.delim, nrows=0).columns.tolist()
        rscol = cols.index(cfg.rscol)
        pcol = cols.index(cfg.pcol)
        Scorer.load_GWAS(f'{cfg.gwas_dir}{gwas_file}', rscol=rscol, pcol=pcol, delimiter=cfg.delim, header=True)
        print('Loading complete')

        # # Plot a random gene (PoC)
        # print('Plotting a random gene')
        # fig = plt.figure()
        # Scorer.plot_genesnps('SNRNP40', show_correlation=True)
        # fig.savefig(f'{cfg.out_dir}{g}_SNRNP40_genesnps.png')
        # plt.close()

        # Gene scoring
        print('Gene scoring')
        R = Scorer.score_all(parallel=cfg.n_cpu, nobar=True)
        print('Gene scoring complete')

        # Manhattan plot
        print('Manhattan plot')
        if len(R[0]) == 0:
            print(f'No genes found for {g}, skipping Manhattan plot and output saving')
            print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')
            continue
        else:
            bonf_thresh = 0.05 / len(R[0])
            print(f'Bonferroni threshold: {bonf_thresh}')
            fig = plt.figure(figsize=(15,6))
            Scorer.plot_Manhattan(R[0], sigLine=bonf_thresh, logsigThreshold=-1*np.log10(bonf_thresh), labelSig=True)
            fig.savefig(f'{cfg.plot_dir}{g}{cfg.out_sfx}__manhattan.png')
            plt.close()
            print(f'Manhattan plot saved to {cfg.plot_dir}{g}{cfg.out_sfx}__genescorer_manhattan.png')

        # Save output
        print('Saving output')
        filename = f'{g}{cfg.out_sfx}'
        f = open(f'{cfg.out_dir}{filename}__genescorer.p', 'wb')
        pickle.dump(R, f)
        f.close()
        df = pd.DataFrame(R[0])
        df.rename(columns={0: 'gene_name', 1: 'pval', 2: 'n_snps'}, inplace=True)
        df.to_csv(f'{cfg.out_dir}{filename}__genescorer_results.csv', index=False)
        print(f'Genescorer results saved for {g}')
        print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')