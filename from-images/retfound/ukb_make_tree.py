# nice nohup python3.7 ot_ukb_make_tree.py >> ot_ukb_make_tree.out &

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

## Create dataset
# UKB subjects that passed QC
qc_df = pd.read_csv('/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/qc/zekavat_centercropped_percentile25.txt', sep = '\t', header=None)
qc_df['eid'] = qc_df[0].apply(lambda x: int(x.split('_')[0]))
qc_df['instance'] = qc_df[0].apply(lambda x: int(x.split('_')[2]))
qc_df = qc_df.rename(columns={0: 'directory'})
print(len(qc_df), 'subjects with fundus image passed QC')

# add sex and age COMPUTE EXACT AGE FROM DATES!
cov_dir = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/diseases_cov/2022_11_23_covar_fix_diseases_cov.csv'
cov_cols = ['eid', 'sex', 'age_center_both']
cov = pd.read_csv(cov_dir, usecols=cov_cols)
cov.dropna(subset=['sex', 'age_center_both'], inplace=True) # drop nans on sex or age

# age class (5 more or less balanced classes)
cov.loc[cov['age_center_both']<50, 'age_class'] = 1
cov.loc[(cov['age_center_both']>=50)&(cov['age_center_both']<57), 'age_class'] = 2
cov.loc[(cov['age_center_both']>=57)&(cov['age_center_both']<62), 'age_class'] = 3
cov.loc[(cov['age_center_both']>=62)&(cov['age_center_both']<67), 'age_class'] = 4
cov.loc[cov['age_center_both']>=67, 'age_class'] = 5

# merge qc_df and cov
df = qc_df.merge(cov, left_on='eid', right_on='eid', how='inner').drop(columns=['age_center_both'])


## Build data tree for RETFound age class prediction

def img_flip_copy(iname, dpath, tpath): # img name, source data and destination tree paths
    if '_21015_' in iname: # left eye images
        # read image
        img = Image.open(dpath+iname)
        # horizontal flip and save
        out = img.transpose(Image.FLIP_LEFT_RIGHT)
        out.save(tpath+iname)
    elif '_21016_' in iname: # right eye images
        # copy image as is
        shutil.copy(dpath+iname, tpath+iname)

def make_cls_tree(cls, cls_name, dpath, tpath):
    # split in train, val and test data (60/20/20%)
    train_all, test = train_test_split(cls, test_size=0.2,random_state=33)
    train, val = train_test_split(train_all, test_size=0.2,random_state=33)

    # create tree folders if not exist
    os.makedirs(os.path.dirname(f'{tpath}train/{cls_name}/'), exist_ok=True)
    os.makedirs(os.path.dirname(f'{tpath}val/{cls_name}/'), exist_ok=True)
    os.makedirs(os.path.dirname(f'{tpath}test/{cls_name}/'), exist_ok=True)

    # copy images to tree folders (flipping left eye images)
    print('copying', cls_name, 'train data')
    for i in train:
        img_flip_copy(i, dpath, f'{tpath}train/{cls_name}/')
    print('done')
    print('copying', cls_name, 'val data')
    for j in val:
        img_flip_copy(j, dpath, f'{tpath}val/{cls_name}/')
    print('done')
    print('copying', cls_name, 'test data')
    for k in test:
        img_flip_copy(k, dpath, f'{tpath}test/{cls_name}/')
    print('done')

data_path = '/NVME/decrypted/ukbb/fundus/raw/CLRIS_cropped/'
tree_path = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/ukb_data/'

cls1 = df.loc[df['age_class']==1, 'directory']
cls2 = df.loc[df['age_class']==2, 'directory']
cls3 = df.loc[df['age_class']==3, 'directory']
cls4 = df.loc[df['age_class']==4, 'directory']
cls5 = df.loc[df['age_class']==5, 'directory']

cls_list = [cls1, cls2, cls3, cls4, cls5]
cls_names = ['a_under50', 'b_50to57', 'c_57to62', 'd_62to67', 'e_67plus']

# run
for c in range(len(cls_list)):
    make_cls_tree(cls_list[c], cls_names[c], data_path, tree_path)

end = datetime.now()
print(end.strftime('%d/%m/%Y %H:%M:%S'))
print('END OF SCRIPT')