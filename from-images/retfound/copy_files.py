'''
Copy files from a source directory to a target directory based on labels in an annotation file.
This script was created to generate temporary folder trees for RETFound saliency maps.

Bash command:
nice nohup python3 -u copy_files.py >> ./out/copy_files.out &
'''

import config as cfg
import csv
import os
import shutil
import datetime


def copy_files(annot_file_path, source_dir, target_dir, target_set, eye_filter=None, age_filter=None):
    # Get age quartiles bounds if necessary
    if age_filter is not None:
        with open(annot_file_path, newline='') as csvfile:
            reader = csv.reader(csvfile)
            ages = []
            for row in reader:
                if len(row) < 3:
                    continue
                _, age, label = row
                if label.strip() == target_set:
                    ages.append(float(age.strip()))
        ages.sort()
        if age_filter == 'youngest_quartile':
            # Get the bottom quartile
            q1 = ages[int(len(ages) * 0.25)]
            print(f'Youngest quartile upper bound: {q1}')
        elif age_filter == 'oldest_quartile':
            # Get the top quartile
            q3 = ages[int(len(ages) * 0.75)]
            print(f'Oldest quartile lower bound: {q3}')

    c=0
    # Create target directory and copy files
    os.makedirs(target_dir, exist_ok=True)
    with open(annot_file_path, newline='') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if len(row) < 3:
                continue  # skip malformed lines
            filename, age, label = row
            if label.strip() == target_set:
                if eye_filter is not None:
                    if eye_filter == 'left':
                        if '_21015_' not in filename:
                            continue
                    elif eye_filter == 'right':
                        if '_21016_' not in filename:
                            continue
                # Copy the file
                source_file = os.path.join(source_dir, filename.strip())
                if age_filter == 'youngest_quartile':
                    if float(age.strip()) <= q1:
                        if os.path.isfile(source_file):
                            shutil.copy2(source_file, target_dir)
                            c+=1
                        else:
                            print(f'File not found: {filename}')
                elif age_filter == 'oldest_quartile':
                    if float(age.strip()) >= q3:
                        if os.path.isfile(source_file):
                            shutil.copy2(source_file, target_dir)
                            c+=1
                        else:
                            print(f'File not found: {filename}')
                else:
                    if os.path.isfile(source_file):
                        shutil.copy2(source_file, target_dir)
                        c+=1
                    else:
                        print(f'File not found: {filename}')
    print((f'Number of files: {c}'))


if __name__ == "__main__":
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    annot_file_path = cfg.annot_file
    source_dir = cfg.cfi_data_dir
    checkpoint_fold_dict = {
                            'fold1/checkpoint-best.pth': '4',
                            'fold2/checkpoint-best.pth': '0',
                            'fold3/checkpoint-best.pth': '1',
                            'fold4/checkpoint-best.pth': '2',
                            'fold5/checkpoint-best.pth': '3'
                            }
    data_dir = '/NVME/decrypted/scratch/olga/data/retinal-age'

    # Copy files for each checkpoint (both eyes), for cfg.sex_group
    for ckpt, set in checkpoint_fold_dict.items():
        for eye_filter in ['left', 'right']:
            target_dir = os.path.join(data_dir, cfg.sex_group, f'set{set}', eye_filter)
            print(f'Copying files for {cfg.sex_group} set{set} {eye_filter} eyes...')
            copy_files(annot_file_path, source_dir, target_dir, set, eye_filter)
            print(f'Copied files from {source_dir} to {target_dir}')
            print('Done:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

    # Copy left eye files for youngest and oldest 25%, for cfg.sex_group
    eye_filter = 'left'
    for age_filter in ['youngest_quartile', 'oldest_quartile']:
        for ckpt, set in checkpoint_fold_dict.items():
            target_dir = os.path.join(data_dir, cfg.sex_group, f'set{set}', age_filter, eye_filter)
            print(f'Copying files for {cfg.sex_group} set{set} {age_filter} {eye_filter} eyes...')
            copy_files(annot_file_path, source_dir, target_dir, set, eye_filter, age_filter)
            print(f'Copied files from {source_dir} to {target_dir}')
            print('Done:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

    print('END OF SCRIPT')