# Directories and files
idp_path = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/participant_phenotype/'
idp_file = '2022_11_23_covar_fix_raw.csv'
cov_path = '/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT/diseases_cov/'
cov_file = '2022_11_23_covar_fix_diseases_cov.csv'
data_path = '/NVME/decrypted/scratch/olga/data/retinal-age/'

# IDP list
idp_list = 'mean_angle_taa,mean_angle_tva,tau1_vein,tau1_artery,ratio_AV_DF,eq_CRAE,ratio_CRAE_CRVE,D_A_std,D_V_std,eq_CRVE,ratio_VD,VD_orig_artery,bifurcations,VD_orig_vein,medianDiameter_artery,medianDiameter_vein,ratio_AV_medianDiameter'.split(',')

# Covariates
eye_cov = True # whether to include eye shape variables as covariates
n_pcs = 20 # number of PCs to include as covariates

# Train-test split
test_size = 0.25

# ElasticNetCV params
encv_l1_ratios = [0, .001, .01, .05, .1, .3, .5, .7, .9, .95, .99, .999, 1] # 0=Ridge, 1=Lasso
encv_alphas = [0, .001, .01, .1, .3, .5, .7, .9, 1]
# encv_eps=0.001 # length of path (alpha_min / alpha_max)
# encv_n_alphas = 500 # number of alphas along the regularization path, used for each l1_ratio
encv_max_iter = 5000
encv_tol = 0.0001 # tolerance for optimization (stops when dual gap<tol)
encv_cv = 5 # kfolds
encv_n_jobs = 1 # number of CPUs

# XGBoost params
xgb_params = {'objective': 'reg:squarederror', # loss function, try 'reg:absoluteerror' and compare
              'eta': 0.1, # learning rate
              'gamma': 0, # min loss reduction required to continue
              'max_depth': 6, # of a tree, keep within [3,10] range to prevent overfitting
              'min_child_weight': 1, # min sum of weights in child leaf to continue
              'subsample': 0.8, # row subsampling to prevent overfitting
              'colsample_bytree': 0.8 # column subsampling (proportion of columns to use)
              }




