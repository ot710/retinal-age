## Directories
# RETFound-Green pretrained checkpoint (download to this location)
retfound_green_ckpt = '/HDD2/data/olga/checkpoints/RETFound_Green/retfoundgreen_statedict.pth'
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
        annot_file = f'{data_dir}/old_eid_age_qc.csv'
    else:
        annot_file = f'{data_dir}/old_eid_age_all.csv'
else:
    if use_qc_imgs:
        annot_file = f'{data_dir}/{sex_group}_old_eid_age_qc.csv'
    else:
        annot_file = f'{data_dir}/{sex_group}_old_eid_age_all.csv'

# Folder where new checkpoints will be saved
ckpt_out_dir = f'/HDD2/data/olga/checkpoints/RETFound_Green/age_finetune_ukb/{sex_group}'

# Folder where plots and true/pred ages will be saved
results_out_dir = f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound-green/results/{sex_group}'

# Folder where latents will be saved
latent_dir = f'/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound-green/latents/{sex_group}'

## Output names
loss_plot_nm = 'losses'
if other_sex_model_eval:
    true_pred_nm = 'test_osm_true_pred' # osm = other sex model
else:
    true_pred_nm = 'test_true_pred'
# Plot files format
plot_fmt = '.png'

## Data loader
img_size = (392, 392)
batch_size = 16 # 32 crashes brynhild gpu
num_workers = 4
poc = True # use smaller proof-of-concept dataset
poc_n = 1120 # number of samples in PoC dataset (used if poc=True)

## Model
warmup_epochs = 10
blr = 0.005
lr = blr * batch_size / 256 # 0.005 * 16 / 256 = 0.0003125
min_lr = 1e-06
epochs = 10 # set to 20
criterion = 'mae'
weight_decay = 0.05 # AdamW default 0.01