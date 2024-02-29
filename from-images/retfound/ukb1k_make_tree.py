# nice nohup python3.7 -u ukb1k_make_tree.py >> ./out/ukb1k_make_tree.out &

import numpy as np
import pandas as pd
import shutil
from PIL import Image
from sklearn.model_selection import train_test_split
import os
from datetime import datetime

# print datetime
start = datetime.now()
print(start.strftime('%d/%m/%Y %H:%M:%S'))

## Create dataset from 1000 random UKB subjects
# UKB subjects that passed QC
qc_df_o = pd.read_csv('/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/qc/zekavat_centercropped_percentile25.txt', sep = '\t', header=None)

# only _0 for cov simplicity in 1k test but later take all '21016'
qc_df = qc_df_o[qc_df_o[0].str.contains('21016_0')].reset_index(drop=True)
qc_df['ids'] = qc_df[0].apply(lambda x: int(x.split('_')[0]))
qc_df = qc_df.rename(columns={0: 'directory'})
print(len(qc_df), 'subjects with right fundus image at instance 0 passed QC')

# add sex and high blood pressure (hbp) for classification
cov_dir = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/diseases_cov/2022_11_23_covar_fix_diseases_cov.csv'
cov_cols = ['eid', 'sex', '6150-0.0', '6150-0.1', '6150-0.2', '6150-0.3']
cov = pd.read_csv(cov_dir, usecols=cov_cols)
cov['6150-0.0'].replace(-3, np.nan) # set "prefer not to answer" to nan
cov.dropna(subset=['sex', '6150-0.0'], inplace=True) # drop nans on sex or hbp
cov['hbp'] = (
    (cov['6150-0.0']==4)|(cov['6150-0.1']==4)|(cov['6150-0.2']==4)|(cov['6150-0.3']==4)
    ).astype(int)
cov.drop(columns=['6150-0.0','6150-0.1','6150-0.2','6150-0.3'], inplace=True)

# merge qc_df and cov
df = qc_df.merge(cov, left_on='ids', right_on='eid', how='inner').drop(columns=['ids'])

# select 1000 random subjects
df_1k = df.sample(n=1000, replace=False, random_state=33).reset_index(drop=True)
print('randomly selected', len(df_1k[df_1k['sex']==0]), 'females and', len(df_1k[df_1k['sex']==1]), 'males')


## Build data tree for RETFound sex classifier
data_path = '/NVME/decrypted/ukbb/fundus/raw/CLRIS_cropped/'
tree_path = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/ukb1k_data/'

female = df_1k.loc[df_1k['sex']==0, 'directory']
male = df_1k.loc[df_1k['sex']==1, 'directory']

# split in train, val and test data (60/20/20%)
female_train_all, female_test = train_test_split(female, test_size=0.2,random_state=33)
female_train, female_val = train_test_split(female_train_all, test_size=0.2,random_state=33)
male_train_all, male_test = train_test_split(male, test_size=0.2,random_state=33)
male_train, male_val = train_test_split(male_train_all, test_size=0.2,random_state=33)

# create tree folders
os.makedirs(os.path.dirname(tree_path+'train/'), exist_ok=True)
os.makedirs(os.path.dirname(tree_path+'train/female/'), exist_ok=True)
os.makedirs(os.path.dirname(tree_path+'train/male/'), exist_ok=True)
os.makedirs(os.path.dirname(tree_path+'val/'), exist_ok=True)
os.makedirs(os.path.dirname(tree_path+'val/female/'), exist_ok=True)
os.makedirs(os.path.dirname(tree_path+'val/male/'), exist_ok=True)
os.makedirs(os.path.dirname(tree_path+'test/'), exist_ok=True)
os.makedirs(os.path.dirname(tree_path+'test/female/'), exist_ok=True)
os.makedirs(os.path.dirname(tree_path+'test/male/'), exist_ok=True)

# copy images to tree folders
print('copying female_train data')
for i in female_train:
    shutil.copy(data_path+i, tree_path+'train/female/{}'.format(i))
print('done')

print('copying male_train data')
for i in male_train:
    shutil.copy(data_path+i, tree_path+'train/male/{}'.format(i))
print('done')

print('copying female_val data')
for i in female_val:
    shutil.copy(data_path+i, tree_path+'val/female/{}'.format(i))
print('done')

print('copying male_val data')
for i in male_val:
    shutil.copy(data_path+i, tree_path+'val/male/{}'.format(i))
print('done')

print('copying female_test data')
for i in female_test:
    shutil.copy(data_path+i, tree_path+'test/female/{}'.format(i))
print('done')

print('copying male_test data')
for i in male_test:
    shutil.copy(data_path+i, tree_path+'test/male/{}'.format(i))
print('done')

end = datetime.now()
print(end.strftime('%d/%m/%Y %H:%M:%S'))
print('END OF SCRIPT')