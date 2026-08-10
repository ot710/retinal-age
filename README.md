# Sex-specific retinal age project - extended analyses

This branch contains extended and exploratory analyses that were not included in the published paper. Scripts are organized by topic below. Code used for the paper is on the [`main`](https://github.com/ot710/retinal-age/tree/main) branch.

### 1. Age prediction from image-derived phenotypes (IDPs)
Age is predicted from RETFound latent variables (LVs) (all 1024 or subsets of principal components) or from explicit vascular IDPs (the full set or 17 main traits).  
In `from-idps/`:  
- `data_preprocessing.py` merges covariates, target, and IDPs, then train-test splits, z-scores, and saves the preprocessed data.  
- `elasticnet_run.py` fits ElasticNet models; `quick_run.sh` runs the ElasticNet pipeline.  
- `xgb_run.py` fits XGBoost models.  
- `plot_true_pred.py` plots chronological age against predicted age for each method.  

### 2. Age prediction from retinal images
In `from-images/cnn/`:  
- `test_notebook.ipynb` tests ResNet50 on fundus images; preliminary accuracy was lower than RETFound (ViT architecture), so this approach was not pursued further.  

In `from-images/retfound-green/`:  
- `finetune_age_continuous.py` fine-tunes RETFound-Green for age prediction; accuracy was lower than with RETFound-MAE, so this approach was not pursued further.  

In `from-images/retfound/`:  
- `ukb_make_tree.py` creates the data folder tree for the original RETFound classification task (early tests with age-class prediction).  
- `LR_latent_compare.ipynb` compares RETFound LVs from left, right, and left-flipped eyes, and identifies LVs that strongly separate left and right eyes.  
- `latent_compare.py` compares RETFound LVs in participants with and without cataract surgery, and compares age–LVs correlations across training, validation, and test samples.  

### 3. Additional genetic analyses
In `post-pred/`:  
- `ldsc_h2.sh` estimates retinal age gap (RAG) heritability using LD score regression (later replaced by GREML, which gave more precise estimates).  
- `pascalx_pathway.py`, linked to `pascalx_config.py`, runs PascalX pathway analysis; `pascalx_results.py` extracts significant pathways from the raw outputs. Pathway analysis was not completed: the appropriate gene-set annotation still needs to be chosen.  

### 4. Rotterdam Study model validation
In `RS/`:  
- `exposure.ipynb` and `image_intensity.ipynb` explore exposure parameters and image intensity in the Rotterdam Study dataset.  

### 5. Miscellaneous
In `post-pred/`:  
- `plot_surv_results_retfit.py` assesses the relative contribution of RetFit, an additional phenotype, to disease outcomes, and compares it to RAG.  
