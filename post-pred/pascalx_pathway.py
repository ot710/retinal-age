'''
PascalX pathway scoring.

Bash commands (pixi-pascal env has python3.8):
cd /NVME/decrypted/scratch/olga/pixi-pascal
pixi shell
cd /NVME/decrypted/scratch/olga/retinal-age/post-pred
nice nohup python -u pascalx_pathway.py >> ./out/pascalx_pathway.out &
'''

import sys
import io
sys.path.append('/SSD/home/olga/PascalX')
from PascalX import genescorer
from PascalX import pathway
import pascalx_config as cfg
import os
import datetime
import pickle
import pandas as pd

print(f'Phenotypes to score: {cfg.gwas}')
os.makedirs(cfg.out_dir, exist_ok = True)
ptw_annot = cfg.pathway_file.split('/')[-1].split('.')[-5]
for g in cfg.gwas:
    if not os.path.exists(f'{cfg.out_dir}{g}{cfg.out_sfx}__{ptw_annot}__pathway_results.csv'):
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

        # Load gene scores
        print('Loading gene scores')
        csv_file = f'{cfg.out_dir}{g}{cfg.out_sfx}__genescorer_results.csv'
        txt_file = f'{cfg.out_dir}temp.txt'
        with open(csv_file, "r") as infile, open(txt_file, "w") as outfile:
            for line in infile:
                outfile.write(line.replace(",", "\t"))
        R = Scorer.load_scores(txt_file, header=True)
        print('Loading complete')

        # Chi2rank pathway scoring
        print(f'Scoring pathways based on {ptw_annot} annotations')
        P = pathway.chi2rank(Scorer, fuse=True)
        M = P.load_modules(cfg.pathway_file, ncol=cfg.pathway_ncol, fcol=2)
        RESULT = P.score(M, parallel=cfg.n_cpu, nobar=True)

        # Save results
        print('Saving output')
        filename = f'{g}{cfg.out_sfx}'
        f = open(f'{cfg.out_dir}{filename}__{ptw_annot}__pathway.p', 'wb')
        pickle.dump(RESULT, f)
        f.close()
        df = pd.DataFrame(RESULT[0])
        df.rename(columns={0: 'pathway_name', 1: 'genes', 2: 'genes_pvals', 3: 'pval'}, inplace=True)
        df.to_csv(f'{cfg.out_dir}{filename}__{ptw_annot}__pathway_results.csv', index=False)
        print(f'Pathway results saved for {g}')

        if os.path.exists(txt_file): os.remove(txt_file)

        print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')
