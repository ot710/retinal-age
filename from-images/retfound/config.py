## Directories
# RETFound fork directory
retfound_dir = '/NVME/decrypted/scratch/olga/RETFound_MAE'
# RETFound pretrained checkpoints
retfound_ckpt = retfound_dir+'/RETFound_cfp_weights.pth'
# File with old UKB data extraction
ukb_data_path = '/NVME/decrypted/ukbb/labels/1_data_extraction/ukb34181.csv'
# Covariate file with sex inconsistency data
sex_cov_data_path = '/NVME/decrypted/scratch/2024_05_03_covariates.csv'
# Folder with raw cropped retinal images
cfi_data_dir = '/NVME/decrypted/ukbb/fundus/raw/CLRIS_cropped'
# File with QCed eids
qc_data_path = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/qc/zekavat_centercropped_percentile25.txt'
# My data directory
data_dir = '/NVME/decrypted/scratch/olga/data/retinal-age'
# Age-matching file with male-female matched ids
age_matched_sexes_path = f'{data_dir}/age_matched_sexes.csv'

## Analysis parameters
sex_group = 'both' # 'female', 'male' or 'both'
use_qc_imgs = True
eval_only = False
other_sex_model_eval = False # default False, if True eval_only must be True

# Annotation file (_qc for QCed images, _all for non-QCed images, opt. prefix female_ or male_)
if sex_group == 'both':
    if use_qc_imgs:
        annot_file = f'{data_dir}/old_eid_age_qc.csv' # brynhild
        # annot_file = '/SSD/home/olga/data/retinal-age/old_eid_age_qc.csv' # kriemhild
    else:
        annot_file = f'{data_dir}/old_eid_age_all.csv' # brynhild
        # annot_file = '/SSD/home/olga/data/retinal-age/old_eid_age_all.csv' # kriemhild
else:
    if use_qc_imgs:
        annot_file = f'{data_dir}/{sex_group}_old_eid_age_qc.csv' # brynhild
        # annot_file = f'/SSD/home/olga/data/retinal-age/{sex_group}_old_eid_age_qc.csv' # kriemhild
    else:
        annot_file = f'{data_dir}/{sex_group}_old_eid_age_all.csv' # brynhild
        # annot_file = f'/SSD/home/olga/data/retinal-age/{sex_group}_old_eid_age_all.csv' # kriemhild

# Folder where new checkpoints, plots and true/pred ages will be saved
out_dir = f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/{sex_group}' # brynhild
# out_dir = f'/SSD/home/olga/output/retfound/finetune_ukb/age_50ep/{sex_group}' # kriemhild

# Folder where latents will be saved
latent_dir = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/latents/'

## Output names
loss_plot_nm = 'losses'
if other_sex_model_eval:
    true_pred_nm = 'test_osm_true_pred' # osm = other sex model
else:
    true_pred_nm = 'test_true_pred'
# Plot files format
plot_fmt = '.png'

## Data loader
img_size = (224, 224)
batch_size = 16 # 32 crashes brynhild gpu
num_workers = 4
poc = False # use smaller proof-of-concept dataset
poc_n = 1120 # number of samples in PoC dataset (used if poc=True)

## Model
drop_path_rate = 0.2
warmup_epochs = 10
blr = 0.005
lr = blr * batch_size / 256 # 0.005 * 16 / 256 = 0.0003125
min_lr = 1e-06
epochs = 50
criterion = 'mae'
weight_decay = 0.05 # AdamW default 0.01
layer_decay = 0.65