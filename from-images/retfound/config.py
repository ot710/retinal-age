## Directories
# RETFound fork directory
retfound_dir = '/NVME/decrypted/scratch/olga/RETFound_MAE'
# Folder with raw cropped retinal images
data_dir = '/NVME/decrypted/ukbb/fundus/raw/CLRIS_cropped'
# Annotation file (_qc for QCed images, _all for non-QCed images)
annot_file = '/NVME/decrypted/scratch/olga/data/retinal-age/old_eid_age_qc.csv'
use_qc_imgs = True
# RETFound pretrained checkpoints
retfound_ckpt = '/NVME/decrypted/scratch/olga/RETFound_MAE/RETFound_cfp_weights.pth'
# Folder where new checkpoints will be saved
ckpt_dir = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep'
# Loss plot name
loss_plot_nm = 'losses.png'

## Data loader
img_size = (224, 224)
batch_size = 16 # 32 crashes the gpu
num_workers = 4
poc = False # use smaller proof-of-concept dataset
poc_n = 1120 # number of samples in PoC dataset (used if poc=True)

## Model
drop_path_rate = 0.2
warmup_epochs = 10
blr = 0.005
lr = blr * batch_size / 256
min_lr = 1e-06
epochs = 50
criterion = 'mae'
weight_decay = 0.05
layer_decay = 0.65