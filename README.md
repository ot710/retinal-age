# Sex-specific retinal age project

### 1. Fine-tuning of [RETFound](https://github.com/rmaphoh/RETFound_MAE) to predict age from raw (cropped) fundus images from the UK Biobank
In `from-images/retfound/`:  
- `finetune_age_continuous.py`, linked to `config.py`, trains combined, female, and male models  

### 2. Post-processing of age predictions
In `post-pred/`:  
- `merge_pred.py` merges predictions from the five test folds of each model, averages left and right eye predictions, and computes retinal age gap (RAG) for all subjects  
- `correct_age_bias.py` applies correction for regression-to-the-mean bias  
- `compare_sexes_delta.py` compares male to female RAG  

### 3. Model validation in the Rotterdam Study
- `RS/` contains scipts used for post-processing of age predictions and male-female RAG comparison  
- TO DO: add the script used to obtain age predictions from model checkpoints  

### 4. GWAS of RAG
In `post-pred/`:  
- `gwas_phenofiles.py` prepares the phenofile and covariate file for Regenie
- `compare_sexes_effects.py` compares female to male RAG heritability with a z-test

TO DO: link to GWAS, GREML, and PascalX analysis code  

### 5. Disease association and survival analysis
In `post-pred/`:  
- `disease_data_prep.py` and `rap_disease_data_prep.py` prepare the data for analysis on the local server and the UKB-RAP respectively  
- `disease_assoc.py` and `rap_disease_assoc.py` run the disease association on the local server and the UKB-RAP respectively  
- `surv_analysis.R` and `rap_surv_analysis.R` run the survival analysis on the local server and the UKB-RAP respectively  
- `plot_surv_results.py` creates a similar plot to disease associations but for survival analysis results. 

### 6. Model saliency and attention mapping
In `from-images/retfound/`:  
- `copy_files.py` generates temporary folder trees for saliency maps

The code to generate saliency maps is [here](https://github.com/YatingPan/ocular-llm-explainability)  
TO DO: link to attention maps code  

### 7. Correlation between model latent variables and interpretable image features
In `from-images/retfound/`:  
- `latent_extract.py` extracts the model latent variables for individual images  

In `post-pred/`:  
- `latent_tif_corr.py` computes pairwise correlation between latents and image features  
