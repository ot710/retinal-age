# nice nohup python3.7 -u ukb_make_tree.py --target SBP_both --no_left_flip >> ./out/ukb_make_tree.out &
# --target can be sex, age_center_both, SBP_both

import argparse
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

# parse arguments
parser = argparse.ArgumentParser(description='Create data tree for RETFound classification')
parser.add_argument('--target', type=str, help='Target variable name as in covar file')
parser.add_argument('--left_flip', action='store_true', help='Flip left eye images')
parser.add_argument('--no_left_flip', dest='left_flip', action='store_false', help='Do not flip left eye images')
args = parser.parse_args()
# print arguments
print('left_flip =', args.left_flip)
print('target =', args.target)

## Create dataset
# UKB subjects that passed QC
qc_df = pd.read_csv('/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/qc/zekavat_centercropped_percentile25.txt', sep = '\t', header=None)
qc_df['eid'] = qc_df[0].apply(lambda x: int(x.split('_')[0]))
qc_df['instance'] = qc_df[0].apply(lambda x: int(x.split('_')[2]))
qc_df = qc_df.rename(columns={0: 'directory'})
print(len(qc_df), 'subjects with fundus image passed QC')

# add sex, age and sbp
cov_dir = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/diseases_cov/2022_11_23_covar_fix_diseases_cov.csv'
cov_cols = ['eid', 'sex', 'age_center_both', 'SBP_both']
cov = pd.read_csv(cov_dir, usecols=cov_cols)
cov.dropna(subset=[args.target], inplace=True) # drop nans on target

# format target
if args.target=='age_center_both':
    # age class (5 more or less balanced classes)
    cov.loc[cov['age_center_both']<50, 'age_class'] = 1
    cov.loc[(cov['age_center_both']>=50)&(cov['age_center_both']<57), 'age_class'] = 2
    cov.loc[(cov['age_center_both']>=57)&(cov['age_center_both']<62), 'age_class'] = 3
    cov.loc[(cov['age_center_both']>=62)&(cov['age_center_both']<67), 'age_class'] = 4
    cov.loc[cov['age_center_both']>=67, 'age_class'] = 5

elif args.target=='SBP_both':
    # sbp class (5 more or less balanced classes)
    cov.loc[cov['SBP_both']<120, 'sbp_class'] = 1
    cov.loc[(cov['SBP_both']>=120)&(cov['SBP_both']<130), 'sbp_class'] = 2
    cov.loc[(cov['SBP_both']>=130)&(cov['SBP_both']<140), 'sbp_class'] = 3
    cov.loc[(cov['SBP_both']>=140)&(cov['SBP_both']<150), 'sbp_class'] = 4
    cov.loc[cov['SBP_both']>=150, 'sbp_class'] = 5

# merge qc_df and cov
df = qc_df.merge(cov, left_on='eid', right_on='eid', how='inner')


## Build data tree for RETFound classification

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
        if args.left_flip==True:
            img_flip_copy(i, dpath, f'{tpath}train/{cls_name}/')
        else:
            shutil.copy(dpath+i, f'{tpath}train/{cls_name}/{i}')
    print('done')
    print('copying', cls_name, 'val data')
    for j in val:
        if args.left_flip==True:
            img_flip_copy(j, dpath, f'{tpath}val/{cls_name}/')
        else:
            shutil.copy(dpath+j, f'{tpath}val/{cls_name}/{j}')
    print('done')
    print('copying', cls_name, 'test data')
    for k in test:
        if args.left_flip==True:
            img_flip_copy(k, dpath, f'{tpath}test/{cls_name}/')
        else:
            shutil.copy(dpath+k, f'{tpath}test/{cls_name}/{k}')
    print('done')

data_path = '/NVME/decrypted/ukbb/fundus/raw/CLRIS_cropped/'
tree_path = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/ukb_data/'

if args.target=='age_center_both':
    cls1 = df.loc[df['age_class']==1, 'directory']
    cls2 = df.loc[df['age_class']==2, 'directory']
    cls3 = df.loc[df['age_class']==3, 'directory']
    cls4 = df.loc[df['age_class']==4, 'directory']
    cls5 = df.loc[df['age_class']==5, 'directory']

    cls_list = [cls1, cls2, cls3, cls4, cls5]
    cls_names = ['a_under50', 'b_50to57', 'c_57to62', 'd_62to67', 'e_67plus']

elif args.target=='SBP_both':
    cls1 = df.loc[df['sbp_class']==1, 'directory']
    cls2 = df.loc[df['sbp_class']==2, 'directory']
    cls3 = df.loc[df['sbp_class']==3, 'directory']
    cls4 = df.loc[df['sbp_class']==4, 'directory']
    cls5 = df.loc[df['sbp_class']==5, 'directory']

    cls_list = [cls1, cls2, cls3, cls4, cls5]
    cls_names = ['a_under120', 'b_120to130', 'c_130to140', 'd_140to150', 'e_150plus']

# run
for c in range(len(cls_list)):
    make_cls_tree(cls_list[c], cls_names[c], data_path, tree_path)

end = datetime.now()
print(end.strftime('%d/%m/%Y %H:%M:%S'))
print('END OF SCRIPT')