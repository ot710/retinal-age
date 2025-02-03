# Adapted from a script by Dennis Bontempi, this script runs survival analysis.
# Outputs: Kaplan-Meier curves, Cox proportional hazards models, and histograms of the risk score.

# Bash command:
# $ nice nohup Rscript surv_analysis.R <outcome_var> >> ./out/surv_analysis.out &
# where <outcome_var> is the date of event e.g. "date_death_0_0" or "date_mi_0_0"

library(survival)
library(survminer)

library(plyr)
library(dplyr)
library(tidyr)
library(stringr)
library(lubridate)

library(patchwork)
library(ggplot2)
library(ggthemes)
library(ggbeeswarm)

library(reshape2)
library(scales)

# set working directory (must be the root of the project)
wd <- "/NVME/decrypted/scratch/olga/retinal-age/post-pred"
print(wd)
source(file.path(wd, "stats/utils.R"))
source(file.path(wd, "stats/sa_utils.R"))

# ------ Analysis Parameters  ------

# the name of the column to be used as the IDP
SELECTED_IDP = "delta_cole"

# columns storing 1/0 values for event and time-to-event column
# read outcome argument passed in bash command
args <- commandArgs(trailingOnly = TRUE)
print(paste("Outcome:", args))
EVENT_DATE_COL = args[1]
EVENT_COL = str_replace_all(args[1], "date_", "")
# EVENT_DATE_COL = "date_death_0_0"
# EVENT_COL = "death_0_0"

#EVENT_DATE_COL = "date_mi_0_0"
#EVENT_COL = "mi_0_0"

# cap survival AT N years
CAP_YEARS = 11
cap_days = 365.25*CAP_YEARS

LAST_REFRESH = ymd("2021-12-31")

# ------ Data Loading ------

# FIXME: local dev on brynhild. The original location of the data is:
# "/NVME/decrypted/scratch/multitrait/UK_BIOBANK_PREPRINT"
data_base_path = "/NVME/decrypted/scratch/olga/data/retinal-age"

if(!exists("phenotypes_df")) {
  phenotypes_fn = "disease_pheno.csv"
  phenotypes_df_file_path = file.path(data_base_path, phenotypes_fn)
  phenotypes_df = read.csv(file = phenotypes_df_file_path, stringsAsFactors = FALSE)
}

if(!exists("covar_df")) {
  # covar_fn = "disease_cov_outcomes.csv"
  # covar_fn = "disease_cov_imp_simple_outcomes.csv"
  covar_fn = "disease_cov_imp_iter_outcomes.csv"
  covar_file_path = file.path(data_base_path, covar_fn)
  covar_df = read.csv(file = covar_file_path, stringsAsFactors = FALSE)
}

# carotid_phenotypes = c(
#   "delta_cole"
# )

# # keep covars if they contain "_0" in their name; generate a list
# carotid_covars = covar_df %>%
#   select(
#     "eid",
#     "sex",
#     "date_death_0_0",
#     "cause_death_0_0",
#     "date_dementia_0_0",
#     "date_ad_0_0",
#     "date_vd_0_0",
#     "date_ath_0_0",
#     "date_ischemia_0_0",
#     "date_stroke_0_0",
#     "date_nstemi_0_0",
#     "date_stemi_0_0",
#     "date_mi_0_0",
#     "ldl_0_0",
#     "hdl_0_0",
#     "triglycerides_0_0",
#     "testosterone_0_0",
#     "townsend_0_0",
#     "pack_years_0_0",
#     "smoking_0_0",
#     "alcohol_0_0",
#     "standing_height_0_0",
#     "bmi_0_0",
#     matches("_0")
#   ) %>%
#   names()

# covariates to be used in multivariate Cox models as formula (HYPERTENSION OR SBP/DBP?)
cox_covars_both <- "sex_m + age_0_0_z + ethnicity_w + townsend_0_0_z + income_0_0 + education + hypertension + dyslipidemia + diabetes + bmi_0_0_z + smoking_0_0 + alcohol_0_0 + sleep_duration_0_0_z"
cox_covars_f <- "age_0_0_z + ethnicity_w + townsend_0_0_z + income_0_0 + education + hypertension + dyslipidemia + diabetes + bmi_0_0_z + smoking_0_0 + alcohol_0_0 + sleep_duration_0_0_z + med_hrt"
cox_covars_m <- "age_0_0_z + ethnicity_w + townsend_0_0_z + income_0_0 + education + hypertension + dyslipidemia + diabetes + bmi_0_0_z + smoking_0_0 + alcohol_0_0 + sleep_duration_0_0_z + testosterone_0_0_z"

df <- merge(
  x = phenotypes_df,
  y = covar_df,
  by.x = "eid",
  by.y = "eid",
)

# # set sex=0 --> "F" and sex=1 --> "M"
# df$sex_numeric <- df$sex

# df$sex <- as.factor(ifelse(df$sex == 0, "F", "M"))
# df$sex <- as.factor(df$sex)

df_m <- df[which(df$sex_m == 1), ]
df_f <- df[which(df$sex_m == 0), ]

# for the time being, keep only the values associated with the first visit (*_0)
# FIXME: in the near future, we will need to consider the first visit for each subject
#        so that even (*_3) will count for survival analysis etc.
# df <- df %>%
#   select(
#     all_of(carotid_covars),
#     all_of(carotid_phenotypes),
#     matches("*_0_0"),
#   )

# drop the patients with a negative EID (dropped out of the study)
df <- df %>%
  filter(eid > 0)

# drop the rows with missing data in the phenotype column
df <- df[complete.cases(df[, grep("delta_", names(df))]), ]

# in every column, if the value is set to "" (empty string), replace it with NA
df <- df %>%
  mutate(across(contains("date"), ~ na_if(.x, ""))) %>%
  mutate(across(contains("date"), ~ ymd(.x)))

df <- df %>%
  mutate(across(contains("cause_death"), ~ na_if(.x, "")))

# keep the subjects with a NA value in EVENT_DATE_COL and the subjects for
# which the date of the MI event is after the imaging date
df <- df %>%
  filter(is.na(.data[[EVENT_DATE_COL]]) | .data[[EVENT_DATE_COL]] > image_date_0_0)

# Set the EVENT_COL (event column)
df$event = ifelse(is.na(df[[EVENT_DATE_COL]]), 0, 1)

# compute follow-up time (days) for the subjects 
df$fup_time = ifelse(
  df$event == 1,
  as.numeric(difftime(df[[EVENT_DATE_COL]], df$image_date_0_0, units = "days")),
  as.numeric(difftime(LAST_REFRESH, df$image_date_0_0, units = "days"))
)

# income, education, smoking and alcohol as factors
df$income_0_0 = as.factor(df$income_0_0)
df$education = as.factor(df$education)
df$smoking_0_0 = as.factor(df$smoking_0_0)
df$alcohol_0_0 = as.factor(df$alcohol_0_0)

# # the blood pressure measurement to use is defined as the average between
# # the two readings for SBP and DBP IF the subjects have two measurements
# # otherwise, a single measurement is used
# df <- df %>%
#   mutate(sbp = ifelse(!is.na(sbp_0_0) & !is.na(sbp_0_1), 
#                       (sbp_0_0 + sbp_0_1) / 2, 
#                       coalesce(sbp_0_0, sbp_0_1)))
# df <- df %>%
#   mutate(dbp = ifelse(!is.na(dbp_0_0) & !is.na(dbp_0_1), 
#                       (dbp_0_0 + dbp_0_1) / 2, 
#                       coalesce(dbp_0_0, dbp_0_1)))

# # define hypertension as patients with SBP > 140 or DBP > 90
# df$hypertension = ifelse(df$sbp > 140 | df$dbp > 90, 1, 0)

# # define diabetes as patients with a non-na age_diabetes_0_0
# df$diabetes = ifelse(!is.na(df$age_diabetes_0_0), 1, 0)

# # define ethnicity as a factor based on the first digit
# df$ethnicity = ifelse(str_starts(as.character(df$ethnicity_0_0), "1"), "white",
#                       ifelse(str_starts(as.character(df$ethnicity_0_0), "2"), "mixed",
#                              ifelse(str_starts(as.character(df$ethnicity_0_0), "3"), "asian",
#                                     ifelse(str_starts(as.character(df$ethnicity_0_0), "4"), "black", "other"))))

# # for smoking, alcohol, sleep, income, and education, replace -1, -3 and -7 with NA
# vars_w_neg = c("smoking_0_0", "alcohol_0_0", "sleep_duration_0_0", "income_0_0", "ea_0_0", "ea_0_1", "ea_0_2", "ea_0_3", "ea_0_4", "ea_0_5")
# for(var in vars_w_neg){
#   df[[var]] = ifelse(df[[var]] %in% c(-1, -3, -7), NA, df[[var]])
# }
# df$smoking_0_0 = ifelse(df$smoking_0_0 %in% c(-1, -3, -7), NA, df$smoking_0_0)
# df$alcohol_0_0 = ifelse(df$alcohol_0_0 %in% c(-1, -3, -7), NA, df$alcohol_0_0)
# df$sleep_duration_0_0 = ifelse(df$sleep_duration_0_0 %in% c(-1, -3, -7), NA, df$sleep_duration_0_0)
# df$income_0_0 = ifelse(df$income_0_0 %in% c(-1, -3, -7), NA, df$income_0_0)
# df$ea_0_0 = ifelse(df$ea_0_0 %in% c(-1, -3, -7), NA, df$ea_0_0)
# df$ea_0_1 = ifelse(df$ea_0_1 %in% c(-1, -3, -7), NA, df$ea_0_1)
# df$ea_0_2 = ifelse(df$ea_0_2 %in% c(-1, -3, -7), NA, df$ea_0_2)
# df$ea_0_3 = ifelse(df$ea_0_3 %in% c(-1, -3, -7), NA, df$ea_0_3)
# df$ea_0_4 = ifelse(df$ea_0_4 %in% c(-1, -3, -7), NA, df$ea_0_4)
# df$ea_0_5 = ifelse(df$ea_0_5 %in% c(-1, -3, -7), NA, df$ea_0_5)

# # define education as the minimum value of non-NA education columns
# df$education_0 = apply(df[, grep("^ea_", names(df))], 1, function(x) {
#   if (all(is.na(x))) {
#     NA
#   } else {
#     min(x, na.rm = TRUE)
#   }
# })

# ------ Risk Score Definition ------

df$idp_risk = df[, SELECTED_IDP]

#idp_quant = quantile(df$idp_risk, c(0.00, 0.5, 0.99, 1.00))
# idp_quant = quantile(df$idp_risk, c(0.00, 0.5, 1.00)) # median split
idp_quant = quantile(df$idp_risk, c(0.00, 0.25, 0.5, 0.75, 1.00)) # quartiles
# idp_quant = quantile(df$idp_risk, c(0.00, 0.2, 0.4, 0.6, 0.8, 1.00)) # quintiles
n_quantiles = length(idp_quant) - 1

df$idp_risk_group = NA

for(idx in seq_along(idp_quant[1:n_quantiles])){
  
  df$idp_risk_group[which(df$idp_risk >= idp_quant[[idx]] &
                            df$idp_risk <= idp_quant[[idx + 1]])] = idx
}

df$idp_risk_group = factor(df$idp_risk_group)

# define the standardized (continuous) risk score
df$idp_z = scale(df$idp_risk)

# ---- Custom Plotting Theme ----

# custom theme with title centered and of specified size
custom_theme = theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 18))
ggtheme = theme_classic2(base_size = 16, base_family = "sans") + custom_theme

# ------ Risk Histogram (Whole) ------

# palette_all = c("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7209b7")
#palette_all = c("#1f77b4", "#ff7f0e", "#d62728")
# palette_all = c("#1f77b4","#d62728")
palette_all = c("#1f77b4", "#2ca02c", "#ff7f0e", "#d62728")

# group_names = c("Very Low", "Low", "Moderate", "High", "Very High")
#group_names = c("Low", "Moderate", "High")
# group_names = c("&gt; median", "&lt; median")
group_names = c("Very Low", "Low", "High", "Very High")

plotRiskHist(
  title = "Distribution of Values by Risk Group",
  df = df,
  min_x = min(df$idp_risk),
  max_x = max(df$idp_risk),
  bins = 100,
  idp_name = paste0(SELECTED_IDP, "_risk"),
  risk_score_col = idp_risk,
  risk_group_col = idp_risk_group,
  group_names = group_names,
  palette = palette_all,
  ggtheme = ggtheme
)

# save the plot
# ggsave(file = file.path(wd, "plots/both/surv_delta_cole_risk_hist.pdf"), width = 10, height = 6, dpi = 300)

# ------ KM Curves (Whole) ------

fit <- survfit(Surv(fup_time, event) ~ idp_risk_group, data = df)
fit_diff = survdiff(Surv(fup_time, event) ~ idp_risk_group, data = df)

min_y = min(fit$surv) - min(fit$surv)/20
pval_coord = c(0, .98)
pval_method_coord = c(0, .975)

plotKM(
  title = paste0("KM Curves (Whole Cohort, n=", nrow(df), ")", sep = ""),
  max_t = cap_days,
  min_y = min_y,
  survfit_obj = fit,
  group_names = group_names,
  palette = palette_all,
  pval_coord = pval_coord,
  pval_method_coord = pval_method_coord,
  ggtheme = ggtheme
)

# ggsave(file = file.path(wd, "plots/both/surv_delta_cole_km.pdf"), width = 10, height = 6, dpi = 300)

# ------ COX UVA (Whole) ------

# using quantiles risk groups
# uva <- coxph(Surv(fup_time, event) ~ idp_risk_group, data = df)
# using continuous standardized risk score
# uva <- coxph(Surv(fup_time, event) ~ idp_z, data = df)
# uva_summary = summary(uva)

# cat(sprintf("UVA - Whole cohort (n = %s; %d events)\n", uva$n, uva$nevent)) 

# if(n_quantiles < 3){
#   print(uva_summary)
# } else {
#   uva_res_obj = groupUVCox(uva_summary)
#   print(uva_res_obj$table)
# }

# save table
# write.csv(uva_res_obj$table, file = file.path(wd, "results/both/surv_delta_cole_uva.csv"))

# ------ COX MVA (Whole) ------

# using quantiles risk groups
# mva <- coxph(
#   as.formula(paste("Surv(fup_time, event) ~ idp_risk_group +", cox_covars_both)), data = df)
# using continuous standardized risk score
mva <- coxph(
  as.formula(paste("Surv(fup_time, event) ~ idp_z +", cox_covars_both)), data = df)
mva_summary = summary(mva)
mva_res_obj = groupUVCox(mva_summary)

cat(sprintf("\n\nMVA - Whole cohort (n = %s; %d events)\n", mva$n, mva$nevent)) 
print(mva_res_obj$table)

# write.csv(mva_res_obj$table, file = file.path(wd, "results/both/surv_delta_cole_mva.csv"))

# # ------ KM Curves (Females) ------

# palette_females = c("#ffc971", "#ffb627", "#ff9505", "#e2711d", "#cc5803")
# palette_females = c("#ffc971", "#ff9505", "#cc5803")
# palette_females = c("#ffc971", "#cc5803")
palette_females = c("#ffc971", "#ffb627", "#ff9505", "#cc5803")

df_females = df[which(df$sex_m == 0), ]

# re-define the risk group on females only (very different CLD distribution)
# idp_quant_f = quantile(df_females$idp_risk, c(0.00, 0.5, 1.00)) # median split
idp_quant_f = quantile(df_females$idp_risk, c(0.00, 0.25, 0.5, 0.75, 1.00)) # quartiles
# idp_quant_f = quantile(df_females$idp_risk, c(0.00, 0.2, 0.4, 0.6, 0.8, 1.00)) # quintiles
n_quantiles_f = length(idp_quant_f) - 1

df_females$idp_risk_group_f = NA

for(idx in seq_along(idp_quant_f[1:n_quantiles_f])){
  
  df_females$idp_risk_group_f[which(df_females$idp_risk >= idp_quant_f[[idx]] &
                                      df_females$idp_risk <= idp_quant_f[[idx + 1]])] = idx
}

df_females$idp_risk_group_f = factor(df_females$idp_risk_group_f)

# continuous risk standardized among females
df_females$idp_z_f = scale(df_females$idp_risk)

fit <- survfit(Surv(fup_time, event) ~ idp_risk_group_f, data = df_females)
fit_diff = survdiff(Surv(fup_time, event) ~ idp_risk_group_f, data = df_females)

plotKM(
  title = paste0("KM Curves (Females, n=", nrow(df_females), ")", sep = ""),
  max_t = cap_days,
  min_y = min_y,
  survfit_obj = fit,
  group_names = group_names,
  palette = palette_females,
  pval_coord = pval_coord,
  pval_method_coord = pval_method_coord,
  ggtheme = ggtheme
)

# ggsave(file = file.path(wd, "plots/both/surv_female_delta_cole_km.pdf"), width = 10, height = 6, dpi = 300)

# # ------ COX UVA (Females) ------

# # using quantiles risk groups
# # uva <- coxph(Surv(fup_time, event) ~ idp_risk_group_f, data = df_females)
# # using continuous standardized risk score
# uva <- coxph(Surv(fup_time, event) ~ idp_z_f, data = df_females)
# uva_summary = summary(uva)

# cat(sprintf("\n\nUVA - Females (n = %s; %d events)\n", uva$n, uva$nevent)) 

# if(n_quantiles < 3){
#   print(uva_summary)
# } else {
#   uva_res_obj = groupUVCox(uva_summary)
#   print(uva_res_obj$table)
# }

# # write.csv(uva_res_obj$table, file = file.path(wd, "results/both/surv_female_delta_cole_uva.csv"))

# ------ COX MVA (Females) ------

# using quantiles risk groups
# mva <- coxph(
#   as.formula(paste("Surv(fup_time, event) ~ idp_risk_group +", cox_covars_f)),  data = df_females)
# using continuous standardized risk score
mva <- coxph(
  as.formula(paste("Surv(fup_time, event) ~ idp_z_f +", cox_covars_f)),  data = df_females)
mva_summary = summary(mva)
mva_res_obj = groupUVCox(mva_summary)

cat(sprintf("\n\nMVA - Females (n = %s; %d events)\n", mva$n, mva$nevent)) 
print(mva_res_obj$table)

# write.csv(mva_res_obj$table, file = file.path(wd, "results/both/surv_female_delta_cole_mva.csv"))

# # ------ KM Curves (Males) ------

# palette_males = c("#83d0cb", "#5ea6af", "#397c93", "#266785", "#145277")
# palette_males = c("#83d0cb", "#397c93", "#145277")
# palette_males = c("#83d0cb", "#145277")
palette_males = c("#83d0cb", "#5ea6af", "#266785", "#145277")

df_males = df[which(df$sex_m == 1), ]

# idp_quant_m = quantile(df_males$idp_risk, c(0.00, 0.5, 1.00)) # median split
idp_quant_m = quantile(df_males$idp_risk, c(0.00, 0.25, 0.5, 0.75, 1.00)) # quartiles
# idp_quant_m = quantile(df_males$idp_risk, c(0.00, 0.2, 0.4, 0.6, 0.8, 1.00)) # quintiles
n_quantiles_m = length(idp_quant_m) - 1

df_males$idp_risk_group_m = NA

for(idx in seq_along(idp_quant_m[1:n_quantiles_m])){
  
  df_males$idp_risk_group_m[which(df_males$idp_risk >= idp_quant_m[[idx]] &
                                    df_males$idp_risk <= idp_quant_m[[idx + 1]])] = idx
}

df_males$idp_risk_group_m = factor(df_males$idp_risk_group_m)

# continuous risk standardized among males
df_males$idp_z_m = scale(df_males$idp_risk)

fit <- survfit(Surv(fup_time, event) ~ idp_risk_group_m, data = df_males)
fit_diff = survdiff(Surv(fup_time, event) ~ idp_risk_group_m, data = df_males)

plotKM(
  title = paste0("KM Curves (Males, n=", nrow(df_males), ")", sep = ""),
  max_t = cap_days,
  min_y = min_y,
  survfit_obj = fit,
  group_names = group_names,
  palette = palette_males,
  pval_coord = pval_coord,
  pval_method_coord = pval_method_coord,
  ggtheme = ggtheme
)

# ggsave(file = file.path(wd, "plots/both/surv_male_delta_cole_km.pdf"), width = 10, height = 6, dpi = 300)

# # ------ COX UVA (Males) ------

# # using quantiles risk groups
# # uva <- coxph(Surv(fup_time, event) ~ idp_risk_group_m, data = df_males)
# # using continuous standardized risk score
# uva <- coxph(Surv(fup_time, event) ~ idp_z_m, data = df_males)
# uva_summary = summary(uva)

# cat(sprintf("\n\nUVA - Males (n = %s; %d events)\n", uva$n, uva$nevent)) 

# if(n_quantiles < 3){
#   print(uva_summary)
# } else {
#   uva_res_obj = groupUVCox(uva_summary)
#   print(uva_res_obj$table)
# }

# write.csv(uva_res_obj$table, file = file.path(wd, "results/both/surv_male_delta_cole_uva.csv"))

# ------ COX MVA (Males) ------

# using quantiles risk groups
# mva <- coxph(
#   as.formula(paste("Surv(fup_time, event) ~ idp_risk_group +", cox_covars_m)),  data = df_males)
# using continuous standardized risk score
mva <- coxph(
  as.formula(paste("Surv(fup_time, event) ~ idp_z_m +", cox_covars_m)),  data = df_males)
mva_summary = summary(mva)
mva_res_obj = groupUVCox(mva_summary)

cat(sprintf("\n\nMVA - Males (n = %s; %d events)\n", mva$n, mva$nevent)) 
print(mva_res_obj$table)

# write.csv(mva_res_obj$table, file = file.path(wd, "results/both/surv_male_delta_cole_mva.csv"))
