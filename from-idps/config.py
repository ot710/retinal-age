## Directories and files
# Explicit vascular IDPs
exp_idp_path = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/participant_phenotype/'
exp_idp_file = '2022_11_23_covar_fix_raw.csv'
# LVs from RETFound
ret_path = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/'
ret_pre_lvs = 'pretrained_latent.pkl' # pretrained model
ret_age_cls_lvs = 'age_cls_50ep_latent.pkl' # fine-tuned model
# Covariates for multitrait paper
cov_path = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/diseases_cov/'
cov_file = '2022_11_23_covar_fix_diseases_cov.csv'
# Old application UKB file (old eids)
old_ukb_path = '/NVME/decrypted/ukbb/labels/1_data_extraction/'
old_ukb_file = 'ukb34181.csv'
# Where to save data (preprocessed)
data_path = '/NVME/decrypted/scratch/olga/data/retinal-age/'
# Where to save results
out_res_path = '/NVME/decrypted/scratch/olga/retinal-age/from-idps/results/'
out_fig_path = '/NVME/decrypted/scratch/olga/retinal-age/from-idps/figures/'


## Data Preprocessing
# Main 17 explicit vascular IDPs
exp_17_idps = 'mean_angle_taa,mean_angle_tva,tau1_vein,tau1_artery,ratio_AV_DF,eq_CRAE,ratio_CRAE_CRVE,D_A_std,D_V_std,eq_CRVE,ratio_VD,VD_orig_artery,bifurcations,VD_orig_vein,medianDiameter_artery,medianDiameter_vein,ratio_AV_medianDiameter'.split(',')


# Covariates
cat_cov = ['instance','assessment_centre_both','genotype_measurement_batch']
inc_eye_cov = True # whether to include eye shape variables as covariates
eye_cov = ['spherical_power_both','spherical_power_both_2','cylindrical_power_both','cylindrical_power_both_2']
n_pcs = 20 # number of PCs to include as covariates

# Train-test split
test_size = 0.2


## ElasticNetCV parameters
encv_l1_ratios = [0, .001, .01, .05, .1, .3, .5, .7, .9, .95, .99, .999, 1] # 0=Ridge, 1=Lasso
encv_alphas = [0, .001, .01, .1, .3, .5, .7, .9, 1] # regularization strength
# encv_eps=0.001 # length of path (alpha_min / alpha_max)
# encv_n_alphas = 500 # number of alphas along the regularization path, used for each l1_ratio
encv_max_iter = 5000
encv_tol = 0.0001 # tolerance for optimization (stops when dual gap<tol)
encv_cv = 5 # kfolds
encv_n_jobs = 16 # number of CPUs


## LogisticRegressionCV parameters
lrcv_cs = [.01, .1, 1, 10, 100] # inverse regularization strength
lrcv_l1_ratios = [0, .01, .05, .1, .3, .5, .7, .9, .95, .99, 1] # 0=Ridge, 1=Lasso
lrcv_max_iter = 5000
lrcv_tol = 0.0001 # tolerance for optimization (stops when dual gap<tol)
lrcv_cv = 5 # kfolds
lrcv_n_jobs = 16 # number of CPUs


## XGBoost parameters
# with continous target (e.g. age)
xgb_base_params_con_tgt = {'objective': 'reg:squarederror', # loss function, try 'reg:absoluteerror' and compare
                           'tree_method': 'gpu_hist', # run on GPU
                           'eta': 0.1, # learning rate
                           'gamma': 0, # min loss reduction required to continue
                           'max_depth': 6, # of a tree, keep within [3,10] range to prevent overfitting
                           'min_child_weight': 1, # min sum of weights in child leaf to continue
                           'subsample': 0.8, # row subsampling to prevent overfitting
                           'colsample_bytree': 0.8 # column subsampling (proportion of columns to use)
                           }
# with binary target (e.g sex)
xgb_base_params_bin_tgt = {'objective': 'binary:logistic', # loss function
                           'tree_method': 'gpu_hist', # run on GPU
                           'eta': 0.1, # learning rate
                           'gamma': 0, # min loss reduction required to continue
                           'max_depth': 6, # of a tree, keep within [3,10] range to prevent overfitting
                           'min_child_weight': 1, # min sum of weights in child leaf to continue
                           'subsample': 0.8, # row subsampling to prevent overfitting
                           'colsample_bytree': 0.8 # column subsampling (proportion of columns to use)
                           }
xgb_nfold = 5 # number of folds for cross-validation
# Tuning grids
xgb_max_depth = range(3,8,2) # range(1,10,2)
xgb_min_child_weight = range(1,6,2) # range(1,8,2)
xgb_subsample = [0.6, 0.75, 0.9] # [0.65, 0.75, 0.85, 0.95]
xgb_colsample = [0.6, 0.75, 0.9] # [0.65, 0.75, 0.85, 0.95]
xgb_alpha_grid = [1e-4, 1e-2, 0.1, 1, 10, 100, 200]
xgb_eta_grid = [0.3, 0.1, 0.01, 0.001]

