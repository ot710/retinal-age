## Directories
# RETFound fork directory
retfound_dir = '/NVME/decrypted/scratch/olga/RETFound_MAE'
# Folder with raw cropped retinal images
data_dir = '/NVME/decrypted/ukbb/fundus/raw/CLRIS_cropped'
# Annotation file (_qc for QCed images, _all for non-QCed images, opt. prefix female_ or male_)
# annot_file = '/NVME/decrypted/scratch/olga/data/retinal-age/female_old_eid_age_qc.csv' # brynhild
annot_file = '/SSD/home/olga/data/retinal-age/old_eid_age_qc.csv' # kriemhild
sex_group = 'both' # 'female', 'male' or 'both'
use_qc_imgs = True
# RETFound pretrained checkpoints
retfound_ckpt = '/NVME/decrypted/scratch/olga/RETFound_MAE/RETFound_cfp_weights.pth'
# Folder where new checkpoints, plots and true/pred ages will be saved
# out_dir = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/female' # brynhild
out_dir = '/SSD/home/olga/output/retfound/finetune_ukb/age_50ep/both' # kriemhild
# Plots/files names
loss_plot_nm = 'losses'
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