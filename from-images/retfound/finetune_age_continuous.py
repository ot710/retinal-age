'''
Fine-tune RETFound to predict continuous age values.
The model was kept as close as possible to the original classifier implementation.
Run this script within the retfound conda environment:
$ conda activate retfound
$ nice nohup python -u finetune_age_continuous.py >> ./out/finetune_age_continuous.out &
'''

# General
import config as cfg
import os
import random
import math
import numpy as np
import pandas as pd
import datetime

# RETFound
import sys
sys.path.append(cfg.retfound_dir)
import models_vit
from util.pos_embed import interpolate_pos_embed
import util.lr_decay as lrd
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from timm.models.layers import trunc_normal_

# PyTorch
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import torchvision
from torchvision import transforms, models
from torchvision.io import read_image

# Plotting
import matplotlib.pyplot as plt


# Set seed and device
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def set_device():
    # Ensure that all operations are deterministic on GPU (if used) for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set the device to GPU if available, otherwise to CPU
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


# Create annotation file
def calc_age(yob, mob, ad):
    if pd.isna(yob) or pd.isna(mob) or pd.isna(ad):
        return None
    dob = pd.Timestamp(year=yob, month=mob, day=1)
    return (ad - dob) / pd.Timedelta(days=365.25)

def format_target():
    # 34-0.0: year of birth
    # 52-0.0: month of birth
    # 53-0.0, 53-1.0: date of assessment
    # 31-0.0: sex
    cols = ['eid', '34-0.0', '52-0.0', '53-0.0', '53-1.0', '31-0.0']
    # Old UKB file
    df = pd.read_csv(cfg.ukb_data_path, usecols=cols)

    # Convert to datetime format
    df['53-0.0'] = pd.to_datetime(df['53-0.0'])
    df['53-1.0'] = pd.to_datetime(df['53-1.0'])

    # Calculate age row-wise
    df['age_00'] = df.apply(lambda row: calc_age(row['34-0.0'], row['52-0.0'], row['53-0.0']), axis=1)
    df['age_01'] = df.apply(lambda row: calc_age(row['34-0.0'], row['52-0.0'], row['53-1.0']), axis=1)

    # Rename sex
    df = df.rename(columns={'31-0.0': 'sex'})
    
    return df[['eid', 'age_00', 'age_01', 'sex']]

def get_inconsistent_sex_ids(cov_file):
    # Output a list of inconsistent sex ids in string format
    cov_df = pd.read_csv(cov_file, usecols=['eid', 'sex', 'Aneuploidy', 'Genetic_Sex'])
    inc_sex_list = cov_df.loc[
        (cov_df['Aneuploidy']==1) | (cov_df['Genetic_Sex']!=cov_df['sex']), 'eid'].tolist()
    print(f'{len(inc_sex_list)} inconsistent sex individuals found')
    return inc_sex_list

def age_match(df1, df2, id_col='eid', inst_col='instance', age_col='age', caliper=0.1):
    '''
    Input two dataframes, return two lists of ids with matched ages
    df1: male (or smaller group)
    df2: female (or larger group)
    '''

    # Concatenate id and instance columns
    df1[id_col] = df1[id_col].astype(str) + '_' + df1[inst_col].astype(str)
    df2[id_col] = df2[id_col].astype(str) + '_' + df2[inst_col].astype(str)

    # Match ids
    ids1 = df1[id_col].unique()
    print(f'df1 has {len(ids1)} unique ids')
    ids2 = df2[id_col].unique()
    print(f'df2 has {len(ids2)} unique ids')
    matched_ids1 = []
    matched_ids2 = []
    print(f'Matching ids on column "{age_col}" with caliper of {caliper} year ...')
    for i, id1 in enumerate(ids1):
        if i % 1000 == 0:
            now = datetime.datetime.now()
            print(now.strftime("%Y-%m-%d %H:%M:%S"))
            print(f'{i} ids processed')
            print(f'\t{len(matched_ids1)} ids matched')
        age1 = df1[df1[id_col] == id1][age_col].values[0]
        for id2 in ids2:
            age2 = df2[df2[id_col] == id2][age_col].values[0]
            if abs(age1 - age2) <= caliper:
                matched_ids1.append(id1)
                matched_ids2.append(id2)
                # Remove id2 from ids2 to avoid matching it again
                ids2 = ids2[ids2 != id2]
                break
    print(f'Done matching: {len(matched_ids1)} ids matched')
    return matched_ids1, matched_ids2

def save_matched_ids(matched_ids1, matched_ids2, out_path):
    # Save matched ids in a .csv file
    matched_ids = pd.DataFrame({'male': matched_ids1, 'female': matched_ids2})
    matched_ids.to_csv(out_path, index=False)
    print(f'Matched ids saved to {out_path}')
    return matched_ids

def id_random_split(df, n_folds=5):
    # Split unique eids into 5 folds
    eids = df['eid'].unique()
    np.random.shuffle(eids)
    folds = np.array_split(eids, n_folds)
    # Dictionary to map each eid to a fold
    eid_to_fold = {}
    for fold_index, fold in enumerate(folds):
        for eid in fold:
            eid_to_fold[eid] = fold_index
    # Map this back to df
    df['fold'] = df['eid'].map(eid_to_fold)
    return df

def create_df():
    if cfg.use_qc_imgs:
        # Images that passed QC
        qc_df = pd.read_csv(cfg.qc_data_path, sep = '\t', header=None)
        print(f'{len(qc_df)} images passed QC')
    else:
        # All images
        if not os.path.isfile(f'{cfg.data_dir}/all_img_names.txt'):
            image_files = os.listdir(cfg.cfi_data_dir)
            image_files = [f for f in image_files if f.endswith('.png')]
            with open(f'{cfg.data_dir}/all_img_names.txt', 'w') as f:
                for item in image_files:
                    f.write("%s\n" % item)
        qc_df = pd.read_csv(f'{cfg.data_dir}/all_img_names.txt', header=None)

    qc_df['eid'] = qc_df[0].apply(lambda x: int(x.split('_')[0]))
    qc_df['instance'] = qc_df[0].apply(lambda x: int(x.split('_')[2]))
    qc_df = qc_df.rename(columns={0: 'image'})
    print('qc_df', qc_df.shape)

    # Ages at instances 0 and 1, sex and eid
    age_df = format_target()
    print('age_df', age_df.shape)

    # Merge and format
    df = qc_df.merge(age_df, on='eid', how='left')
    print('merged', df.shape)
    df.loc[df['instance']==0, 'age'] = df['age_00']
    df.loc[df['instance']==1, 'age'] = df['age_01']
    if cfg.sex_group != 'both':
        # Remove inconsistent sex ids
        inc_sex_ids = get_inconsistent_sex_ids(cfg.sex_cov_data_path)
        df = df[~df['eid'].isin(inc_sex_ids)]
        # Create age-matched cohorts if doesn't already exist
        if not os.path.isfile(cfg.age_matched_sexes_path):
            matched_ids1, matched_ids2 = age_match(df.loc[df['sex']==1], df.loc[df['sex']==0])
            matched_ids = save_matched_ids(matched_ids1, matched_ids2, cfg.age_matched_sexes_path)
        else:
            matched_ids = pd.read_csv(cfg.age_matched_sexes_path)
        if cfg.sex_group == 'female':
            print('females pre-matching', df.loc[df['sex']==0].shape)
            df = df[df['sex']==0]
            df['female'] = df['eid'].astype(str) + '_' + df['instance'].astype(str)
            df = df.merge(matched_ids['female'], how='right').drop(columns=['female'])  
        elif cfg.sex_group == 'male':
            print('males pre-matching', df.loc[df['sex']==1].shape)
            df = df[df['sex']==1]
            df['male'] = df['eid'].astype(str) + '_' + df['instance'].astype(str)
            df = df.merge(matched_ids['male'], how='right').drop(columns=['male'])
    df = id_random_split(df)
    print('Size of each fold:')
    print(df['fold'].value_counts())    
    df = df.drop(columns=['eid', 'instance', 'age_00', 'age_01', 'sex'])
    print('final', df.shape)

    # Save without index and header
    df.to_csv(cfg.annot_file, index=False, header=False)
    print('Data saved to', cfg.annot_file)


# Custom image dataset using annotation file for labels
class CustImgDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_name = self.img_labels.iloc[idx, 0]
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = read_image(img_path)
        label = self.img_labels.iloc[idx, 1]
        if self.transform:
            # Convert to PIL Image
            image = transforms.ToPILImage()(image)
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label, img_name
    
    def get_fold(self, idx):
        return self.img_labels.iloc[idx, 2]
    

# Make datasets and loaders
def get_data():
    # Data transformation
    test_transform = transforms.Compose([
        transforms.Resize(cfg.img_size),
        transforms.ToTensor(), # rescales RGB values in [0, 255] to [0, 1]
        transforms.Normalize(mean=[0.485, 0.456, 0.406], # Imagenet mean and std
                             std=[0.229, 0.224, 0.225])
    ])
    # For training add some augmentation
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(cfg.img_size, scale=(0.8,1.0), ratio=(0.9,1.1)),
        transforms.RandomRotation(20), # rotation with a maximum angle of 20 degrees
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    # Define annotation file
    if cfg.poc:
        # Proof-of-concept (reduced dataset): read first n lines and save as .csv
        poc_annotation_file = pd.read_csv(cfg.annot_file, nrows=cfg.poc_n+1)
        if cfg.use_qc_imgs:
            poc_annotation_file.to_csv(cfg.annot_file.replace('_qc', '_'+str(cfg.poc_n)), index=False, header=False)
            annotation_file = cfg.annot_file.replace('_qc', '_'+str(cfg.poc_n))
        else:
            poc_annotation_file.to_csv(cfg.annot_file.replace('_all', '_'+str(cfg.poc_n)), index=False, header=False)
            annotation_file = cfg.annot_file.replace('_all', '_'+str(cfg.poc_n))
    else:
        annotation_file = cfg.annot_file

    dataset = CustImgDataset(annotations_file=annotation_file, img_dir=cfg.cfi_data_dir)

    # Function to filter dataset by fold
    def get_fold_dataset(dataset, fold, transform):
        indices = [i for i in range(len(dataset)) if dataset.get_fold(i) == fold]
        return torch.utils.data.Subset(CustImgDataset(annotations_file=cfg.annot_file, img_dir=cfg.cfi_data_dir, transform=transform), indices)

    # Get train, validation and test datasets using fold information
    train_set0 = torch.utils.data.ConcatDataset([get_fold_dataset(dataset, fold=0, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=1, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=2, transform=train_transform)])

    train_set1 = torch.utils.data.ConcatDataset([get_fold_dataset(dataset, fold=1, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=2, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=3, transform=train_transform)])

    train_set2 = torch.utils.data.ConcatDataset([get_fold_dataset(dataset, fold=2, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=3, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=4, transform=train_transform)])

    train_set3 = torch.utils.data.ConcatDataset([get_fold_dataset(dataset, fold=3, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=4, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=0, transform=train_transform)])

    train_set4 = torch.utils.data.ConcatDataset([get_fold_dataset(dataset, fold=4, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=0, transform=train_transform),
                                                 get_fold_dataset(dataset, fold=1, transform=train_transform)])
    # Test transforms for validation and test sets
    val_set0 = get_fold_dataset(dataset, fold=3, transform=test_transform)
    val_set1 = get_fold_dataset(dataset, fold=4, transform=test_transform)
    val_set2 = get_fold_dataset(dataset, fold=0, transform=test_transform)
    val_set3 = get_fold_dataset(dataset, fold=1, transform=test_transform)
    val_set4 = get_fold_dataset(dataset, fold=2, transform=test_transform)
    test_set0 = get_fold_dataset(dataset, fold=4, transform=test_transform)
    test_set1 = get_fold_dataset(dataset, fold=0, transform=test_transform)
    test_set2 = get_fold_dataset(dataset, fold=1, transform=test_transform)
    test_set3 = get_fold_dataset(dataset, fold=2, transform=test_transform)
    test_set4 = get_fold_dataset(dataset, fold=3, transform=test_transform)

    return train_set0, train_set1, train_set2, train_set3, train_set4, val_set0, val_set1, val_set2, val_set3, val_set4, test_set0, test_set1, test_set2, test_set3, test_set4

def make_loader(dataset, train):
    if train: # train loader
        loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True, pin_memory=True, num_workers=cfg.num_workers)
    else: # val and test loaders
        loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, drop_last=False, num_workers=cfg.num_workers)
    return loader
    

# Model
def make_model(device, eval_only=False, ckpt_dir=None):
    model = models_vit.__dict__['vit_large_patch16'](
        num_classes=1,
        img_size=224,
        drop_path_rate=0,
        global_pool=True, # in torch 1.7 for ViT global_pool=True or 'avg' was ignored, not the case anymore in torch 2.3
    )
    if eval_only: # load from saved checkpoint
        checkpoint = torch.load(ckpt_dir, map_location='cpu')
    else: # load pretrained RETFound checkpoint
        checkpoint = torch.load(cfg.retfound_ckpt, map_location='cpu')
    checkpoint_model = checkpoint['model']
    state_dict = model.state_dict()
    for k in ['head.weight', 'head.bias']:
        if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
            print(f"Removing key {k} from pretrained checkpoint")
            del checkpoint_model[k]
    interpolate_pos_embed(model, checkpoint_model)
    msg = model.load_state_dict(checkpoint_model, strict=False)
    print(msg)
    # If global_pool True, which is the default here
    assert set(msg.missing_keys) == {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}
    # Manually initialize fc layer
    trunc_normal_(model.head.weight, std=2e-5)
    model.to(device)
    return model

# Optimizer
def make_optimizer(model):
    # Build optimizer with layer-wise lr decay (lrd)
    param_groups = lrd.param_groups_lrd(model, cfg.weight_decay,
        no_weight_decay_list=model.no_weight_decay(),
        layer_decay=cfg.layer_decay)
    return optim.AdamW(param_groups, lr=cfg.lr)

# LR scheduler adapted from RETFound code
def adjust_learning_rate(optimizer, epoch):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < cfg.warmup_epochs:
        lr = cfg.lr * epoch / cfg.warmup_epochs 
    else:
        lr = cfg.min_lr + (cfg.lr - cfg.min_lr) * 0.5 * \
            (1. + math.cos(math.pi * (epoch - cfg.warmup_epochs) / (cfg.epochs - cfg.warmup_epochs)))
    for param_group in optimizer.param_groups:
        if 'lr_scale' in param_group:
            param_group['lr'] = lr * param_group['lr_scale']
        else:
            param_group['lr'] = lr
    return lr

# Loss
def make_criterion():
    if cfg.criterion == 'mae':
        return nn.L1Loss()
    elif cfg.criterion == 'mse':
        return nn.MSELoss()

# Save model
def save_model(model, optimizer, epoch, train_loss, val_loss, fold):
    # Save model and optimizer
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'total_n_epochs': cfg.epochs,
        'best_model_train_loss': train_loss,
        'best_model_val_loss': val_loss
        },
        f'{cfg.out_dir}/fold{fold+1}/checkpoint-best.pth')
    print(f'Model saved to {cfg.out_dir}/fold{fold+1}/checkpoint-best.pth')

# Training
def train_model(model, train_loader, val_loader, optimizer, criterion, device, fold):
    set_seed(42)
    train_losses = []
    val_losses = []
    min_val_loss = float('inf')
    for epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        data_iter_step = 0
        for inputs, labels, file_names in train_loader:
            # we use a per iteration (instead of per epoch) lr scheduler
            adjust_learning_rate(optimizer, data_iter_step / len(train_loader) + epoch) # update lr
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs).to(device) # forward pass
            if outputs.size(0) == 1:  # last batch might have only 1 sample
                outputs = outputs.view_as(labels)  # reshape to match label shape
            loss = criterion(outputs.squeeze() if outputs.dim() > 1 else outputs, labels) # no squeeze if dim=1 (already reshaped to match labels)
            loss.backward()
            optimizer.step() # update weights
            running_loss += loss.item()
            data_iter_step += 1
        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)
        print(f'Epoch {epoch+1}/{cfg.epochs} - Train loss: {epoch_loss:.4f}')

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels, file_names in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs).to(device)
                if outputs.size(0) == 1:  # last batch might have only 1 sample
                    outputs = outputs.view_as(labels)  # reshape to match label shape
                loss = criterion(outputs.squeeze() if outputs.dim() > 1 else outputs, labels) # no squeeze if dim=1 (already reshaped to match labels)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        print(f'\tValidation Loss: {val_loss:.4f}')

        # Save best model
        if val_loss < min_val_loss:
            min_val_loss = val_loss
            save_model(model, optimizer, epoch, epoch_loss, val_loss, fold)
    
    # Plot losses from epoch 3 onwards
    plt.plot(train_losses[3:], label='Training loss')
    plt.plot(val_losses[3:], label='Validation loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{cfg.out_dir}/fold{fold+1}/{cfg.loss_plot_nm}{cfg.plot_fmt}')
    print(f'Loss plot saved to {cfg.out_dir}/fold{fold+1}/{cfg.loss_plot_nm}{cfg.plot_fmt}')
    plt.close()


# Testing
def test_model(model, test_loader, criterion, device, fold):
    model.eval()
    # Initialize test loss and df to store file names, true and predicted values
    test_loss = 0.0
    true_pred_df = pd.DataFrame({'file': [], 'true': [], 'pred': []})
    # Calculate test loss
    with torch.no_grad():
        for inputs, labels, file_names in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs).to(device)
            if outputs.size(0) == 1:  # last batch might have only 1 sample
                outputs = outputs.view_as(labels)  # reshape to match label shape
            loss = criterion(outputs.squeeze() if outputs.dim() > 1 else outputs, labels) # no squeeze if dim=1 (already reshaped to match labels)
            test_loss += loss.item()
            # Append file names, true and predicted ages to df
            batch_df = pd.DataFrame({
                'file': file_names,
                'true': labels.cpu().numpy(),
                'pred': outputs.squeeze().cpu().numpy()
            })
            true_pred_df = pd.concat([true_pred_df, batch_df], ignore_index=True)
    test_loss /= len(test_loader)
    print(f'Test Loss: {test_loss:.4f}')
    
    # Save true and predicted ages
    true_pred_df.to_csv(f'{cfg.out_dir}/fold{fold+1}/{cfg.true_pred_nm}.csv', index=False)
    print(f'True and predicted ages saved to {cfg.out_dir}/fold{fold+1}/{cfg.true_pred_nm}.csv')
    
    # Plot true vs predicted ages
    plt.scatter(true_pred_df['true'], true_pred_df['pred'], alpha=0.5, s=5)
    plt.plot([true_pred_df[['true', 'pred']].min().min(), true_pred_df[['true', 'pred']].max().max()],
             [true_pred_df[['true', 'pred']].min().min(), true_pred_df[['true', 'pred']].max().max()], color='red')
    plt.xlabel('True age')
    plt.ylabel('Predicted age')
    mae = np.abs(true_pred_df['true'] - true_pred_df['pred']).mean()
    r2 = np.corrcoef(true_pred_df['true'], true_pred_df['pred'])[0, 1]**2
    plt.annotate(f'MAE: {mae:.2f}', (0.05, 0.9), xycoords='axes fraction')
    plt.annotate(f'R2: {r2:.2f}', (0.05, 0.85), xycoords='axes fraction')
    plt.tight_layout()
    plt.savefig(f'{cfg.out_dir}/fold{fold+1}/{cfg.true_pred_nm}{cfg.plot_fmt}')
    print(f'True vs predicted plot saved to {cfg.out_dir}/fold{fold+1}/{cfg.true_pred_nm}{cfg.plot_fmt}')
    plt.close()


if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))

    # Print config
    for k, v in vars(cfg).items():
        print(f'{k}: {v}')

    # Set seed and device
    set_seed(33)
    device = set_device()

    # Create output directory
    os.makedirs(cfg.out_dir, exist_ok=True)

    # Create annotation file (if not already created)
    if not os.path.isfile(cfg.annot_file):
        create_df()
    else:
        print('Annotation file already exists.')

    # Five-fold rotation of train, val and test sets
    train_set0, train_set1, train_set2, train_set3, train_set4, val_set0, val_set1, val_set2, val_set3, val_set4, test_set0, test_set1, test_set2, test_set3, test_set4 = get_data()
    train_sets = [train_set0, train_set1, train_set2, train_set3, train_set4]
    val_sets = [val_set0, val_set1, val_set2, val_set3, val_set4]
    test_sets = [test_set0, test_set1, test_set2, test_set3, test_set4]

    for i in range(5):
        print(f'\n----- Fold {i+1} -----')
        print(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        os.makedirs(f'{cfg.out_dir}/fold{i+1}', exist_ok=True)
        train_set = train_sets[i]
        val_set = val_sets[i]
        test_set = test_sets[i]
        train_loader = make_loader(train_set, train=True)
        val_loader = make_loader(val_set, train=False)
        test_loader = make_loader(test_set, train=False)
        print('Number of images in each set:', len(train_set), len(val_set), len(test_set))

        if cfg.eval_only:
            # Eval only (test from saved model)
            print('Evaluation only')
            if cfg.other_sex_model_eval:
                # Load model trained on other sex
                if cfg.sex_group == 'male':
                    ckpt_dir = f'{cfg.out_dir.replace("/male", "/female")}/fold{i+1}/checkpoint-best.pth'
                elif cfg.sex_group == 'female':
                    ckpt_dir = f'{cfg.out_dir.replace("/female", "/male")}/fold{i+1}/checkpoint-best.pth'
            else:
                # Load model trained on same sex
                ckpt_dir = f'{cfg.out_dir}/fold{i+1}/checkpoint-best.pth'
            print(f'Loading model from {ckpt_dir}')
            model = make_model(device, eval_only=True, ckpt_dir=ckpt_dir)
            criterion = make_criterion()
            test_model(model, test_loader, criterion, device, i)

        else:
            # Make model, optimizer, criterion
            model = make_model(device)
            # print(model)
            optimizer = make_optimizer(model)
            criterion = make_criterion()

            # Train, test and save model
            train_model(model, train_loader, val_loader, optimizer, criterion, device, i)
            # Reload model from saved (best) checkpoint
            ckpt_dir = f'{cfg.out_dir}/fold{i+1}/checkpoint-best.pth'
            print(f'Loading best model from {ckpt_dir}')
            model = make_model(device, eval_only=True, ckpt_dir=ckpt_dir)
            test_model(model, test_loader, criterion, device, i)

    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))