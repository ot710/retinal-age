# Adapted from a script by Dennis Bontempi, this script runs survival analysis.
# Outputs: Kaplan-Meier curves, Cox proportional hazards models, and histograms of the risk score.

# Bash command:
# $ nice nohup Rscript surv_analysis.R >> ./out/surv_analysis.out &

suppressMessages(library(survival))
suppressMessages(library(survminer))

suppressMessages(library(plyr))
suppressMessages(library(dplyr))
suppressMessages(library(tidyr))
suppressMessages(library(stringr))
suppressMessages(library(lubridate))

suppressMessages(library(patchwork))
suppressMessages(library(ggplot2))
suppressMessages(library(ggthemes))
suppressMessages(library(ggbeeswarm))

suppressMessages(library(reshape2))
suppressMessages(library(scales))

# set working directory (must be the root of the project)
wd <- "/NVME/decrypted/scratch/olga/retinal-age/post-pred"
print(wd)
source(file.path(wd, "stats/utils.R"))
source(file.path(wd, "stats/sa_utils.R"))

# ------ Analysis Parameters  ------

# the name of the column to be used as the IDP
SELECTED_IDP = "delta_cole_z"

# list of outcomes to be used in the analysis
OUTCOMES = c(
  "date_death",
  "date_dementia",
  # "date_ad",
  # "date_vd",
  # "date_ath",
  # "date_ischemia",
  "date_stroke",
  "date_mi",
  "date_cancer",
  "date_copd"
)

# cap survival AT N years
CAP_YEARS = 11
cap_days = 365.25*CAP_YEARS

LAST_REFRESH = ymd("2021-12-31")

# ------ Data Loading ------

DATA_DIR = "/NVME/decrypted/scratch/olga/data/retinal-age"
df_b <- read.csv(file = file.path(DATA_DIR, "surv_data_both.csv"), stringsAsFactors = FALSE)
df_f <- read.csv(file = file.path(DATA_DIR, "surv_data_female.csv"), stringsAsFactors = FALSE)
df_m <- read.csv(file = file.path(DATA_DIR, "surv_data_male.csv"), stringsAsFactors = FALSE)

# covariates to be used in multivariate Cox models as formula
# cox_covars_both <- "sex_m + age_0_0_z + ethnicity_w + townsend_0_0_z + income_0_0 + education + hypertension + dyslipidemia + diabetes + bmi_0_0_z + smoking_0_0 + alcohol_0_0 + sleep_duration_0_0_z"
# cox_covars_f <- "age_0_0_z + ethnicity_w + townsend_0_0_z + income_0_0 + education + hypertension + dyslipidemia + diabetes + bmi_0_0_z + smoking_0_0 + alcohol_0_0 + sleep_duration_0_0_z + med_hrt"
# cox_covars_m <- "age_0_0_z + ethnicity_w + townsend_0_0_z + income_0_0 + education + hypertension + dyslipidemia + diabetes + bmi_0_0_z + smoking_0_0 + alcohol_0_0 + sleep_duration_0_0_z + testosterone_0_0_z"
# Framingham covariates + SES
cox_covars_b <- "sex_m + age_z + age2_z + ethnicity_w + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking + cholesterol_z + med_bp"
cox_covars_f <- "age_z + age2_z + ethnicity_w + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking + cholesterol_z + med_bp"
cox_covars_m <- "age_z + age2_z + ethnicity_w + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking + cholesterol_z + med_bp"

# ------ Data Formatting ------

# function that formats data
format_data <- function(df) {
  # drop the patients with a negative EID (dropped out of the study)
  df <- df %>%
    filter(eid > 0)

  # drop the rows with missing data in the phenotype column
  df <- df[complete.cases(df[, SELECTED_IDP]), ]

  # in every column, if the value is set to "" (empty string), replace it with NA
  df <- df %>%
    mutate(across(contains("date"), ~ na_if(.x, ""))) %>%
    mutate(across(contains("date"), ~ ymd(.x)))

  df <- df %>%
    mutate(across(contains("cause_death"), ~ na_if(.x, "")))
  
  # income, education and smoking as factors
  df$income_cat = as.factor(df$income_cat)
  df$edu_cat = as.factor(df$edu_cat)
  df$smoking = as.factor(df$smoking)

  return(df)
}

# ------ Analysis Functions ------

# function that filters data and runs survival analysis for a given outcome and dataset
run_surv_analysis <- function(data, outcome_col, n_quantiles = 2, sex = NULL) {
  # df copy of data
  df = data

  # keep the subjects with a NA value in outcome_col and the subjects for
  # which the date of the event is after the imaging date
  df <- df %>%
    filter(is.na(.data[[outcome_col]]) | .data[[outcome_col]] > image_date)

  # Set the event column
  df$event = ifelse(is.na(df[[outcome_col]]), 0, 1)

  # compute follow-up time (days) for the subjects 
  df$fup_time = ifelse(
    df$event == 1,
    as.numeric(difftime(df[[outcome_col]], df$image_date, units = "days")),
    as.numeric(difftime(LAST_REFRESH, df$image_date, units = "days"))
  )

  # ------ Risk Score Definition ------

  df$idp_z = df[, SELECTED_IDP]

  if (n_quantiles == 2){
    idp_quant = quantile(df$idp_z, c(0.00, 0.5, 1.00))  # median split
  } else if (n_quantiles == 3){
    idp_quant = quantile(df$idp_z, c(0.00, 0.33, 0.66, 1.00)) # tertiles
  } else if (n_quantiles == 4){
    idp_quant = quantile(df$idp_z, c(0.00, 0.25, 0.5, 0.75, 1.00)) # quartiles
  } else if (n_quantiles == 5){
    idp_quant = quantile(df$idp_z, c(0.00, 0.2, 0.4, 0.6, 0.8, 1.00)) # quintiles
  } else {
    stop("Invalid number of quantiles (should be 2, 3, 4, or 5)")
  }

  df$idp_risk_group = NA

  for (idx in seq_along(idp_quant[1:n_quantiles])){ 
    df$idp_risk_group[which(df$idp_z >= idp_quant[[idx]] &
                              df$idp_z <= idp_quant[[idx + 1]])] = idx
  }

  df$idp_risk_group = factor(df$idp_risk_group)

  # ---- Custom Plotting Theme ----

  # custom theme with title centered and of specified size
  custom_theme = theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 18))
  ggtheme = theme_classic2(base_size = 16, base_family = "sans") + custom_theme

  # ------ Risk Histogram ------

  if (sex == 'both'){
    if (n_quantiles == 2){
      group_names <- c("> median", "< median")
      palette = c("#1f77b4","#d62728")
    } else if (n_quantiles == 3){
      group_names = c("Low", "Moderate", "High")
      palette = c("#1f77b4", "#ff7f0e", "#d62728")
    } else if (n_quantiles == 4){
      group_names = c("Very Low", "Low", "High", "Very High")
      palette = c("#1f77b4", "#2ca02c", "#ff7f0e", "#d62728")
    } else if (n_quantiles == 5){
      group_names = c("Very Low", "Low", "Moderate", "High", "Very High")
      palette = c("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7209b7")
    }
  } else if (sex == 'female'){
    if (n_quantiles == 2){
      group_names <- c("> median", "< median")
      palette = c("#ffc971", "#cc5803")
    } else if (n_quantiles == 3){
      group_names = c("Low", "Moderate", "High")
      palette = c("#ffc971", "#ff9505", "#cc5803")
    } else if (n_quantiles == 4){
      group_names = c("Very Low", "Low", "High", "Very High")
      palette = c("#ffc971", "#ffb627", "#ff9505", "#cc5803")
    } else if (n_quantiles == 5){
      group_names = c("Very Low", "Low", "Moderate", "High", "Very High")
      palette = c("#ffc971", "#ffb627", "#ff9505", "#e2711d", "#cc5803")
    }
  } else if (sex == 'male'){
    if (n_quantiles == 2){
      group_names <- c("> median", "< median")
      palette = c("#83d0cb", "#145277")
    } else if (n_quantiles == 3){
      group_names = c("Low", "Moderate", "High")
      palette = c("#83d0cb", "#397c93", "#145277")
    } else if (n_quantiles == 4){
      group_names = c("Very Low", "Low", "High", "Very High")
      palette = c("#83d0cb", "#5ea6af", "#266785", "#145277")
    } else if (n_quantiles == 5){
      group_names = c("Very Low", "Low", "Moderate", "High", "Very High")
      palette = c("#83d0cb", "#5ea6af", "#397c93", "#266785", "#145277")
    }
  }

  risk_hist <- plotRiskHist(
    title = "Distribution of Values by Risk Group",
    df = df,
    min_x = min(df$idp_z),
    max_x = max(df$idp_z),
    bins = 100,
    idp_name = paste0(SELECTED_IDP),
    risk_score_col = idp_z,
    risk_group_col = idp_risk_group,
    group_names = group_names,
    palette = palette,
    ggtheme = ggtheme
  )

  # save the plot
  ggsave(file = file.path(wd, "plots", sex, paste0("surv_risk_hist_", n_quantiles, "_quant.jpg")), width = 10, height = 6, dpi = 300)

  # ------ KM Curves ------

  fit <- survfit(Surv(fup_time, event) ~ idp_risk_group, data = df)
  fit_diff = survdiff(Surv(fup_time, event) ~ idp_risk_group, data = df)

  min_y = min(fit$surv) - min(fit$surv)/200
  pval_coord = c(0, .98)
  pval_method_coord = c(0, .975)

  km_plot <- plotKM(
    df = df,
    title = paste0("KM Curves (sex=", sex, ", n=", nrow(df), ")"),
    max_t = cap_days,
    min_y = min_y,
    fit = fit,
    group_names = group_names,
    palette = palette,
    pval_coord = pval_coord,
    pval_method_coord = pval_method_coord,
    ggtheme = ggtheme
  )

  # save the plot
  ggsave(file = file.path(wd, "plots", sex, paste0("surv_", outcome_col, "_km_", n_quantiles, "_quant.jpg")), km_plot$plot, width = 10, height = 6, dpi = 300)

  # ------ COX UVA ------

  # # using quantiles risk groups
  # uva <- coxph(Surv(fup_time, event) ~ idp_risk_group, data = df)
  # using continuous standardized risk score
  uva <- coxph(Surv(fup_time, event) ~ idp_z, data = df)
  uva_summary = summary(uva)

  cat(sprintf("UVA - sex %s (n = %s; %d events for %s)\n", sex, uva$n, uva$nevent, outcome_col)) 

  if(n_quantiles < 3){
    print(uva_summary)
  } else {
    uva_res_obj = groupUVCox(uva_summary, n_quantiles)
    print(uva_res_obj$table)
  }

  # save table
  # write.csv(uva_res_obj$table, file = file.path(wd, "results/both/surv_delta_cole_uva.csv"))

  # ------ COX MVA ------

  if (sex == 'both'){
    cox_covars <- cox_covars_b
  } else if (sex == 'female'){
    cox_covars <- cox_covars_f
  } else if (sex == 'male'){
    cox_covars <- cox_covars_m
  }

  # # using quantiles risk groups
  # mva <- coxph(
  #   as.formula(paste("Surv(fup_time, event) ~ idp_risk_group +", cox_covars)), data = df)
  # using continuous standardized risk score
  mva <- coxph(
    as.formula(paste("Surv(fup_time, event) ~ idp_z +", cox_covars)), data = df)
  mva_summary = summary(mva)
  mva_res_obj = groupUVCox(mva_summary, n_quantiles)

  hr = mva_res_obj$raw$HR
  p = mva_summary$coefficients[1, "Pr(>|z|)"]
  ci_lo = mva_res_obj$raw$lower95
  ci_hi = mva_res_obj$raw$upper95

  cat(sprintf("\n\nMVA - sex %s (n = %s; %d events for %s)\n", sex, mva$n, mva$nevent, outcome_col)) 
  print(mva_res_obj$table)

  # write.csv(mva_res_obj$table, file = file.path(wd, "results/both/surv_delta_cole_mva.csv"))

  return(list(
    hr = hr,
    p = p,
    ci_lo = ci_lo,
    ci_hi = ci_hi
  ))
}

# function to loop over outcomes and save MVA results
multi_outcome_loop <- function(df, sex) {
  # initialize results dataframe
  results <- data.frame(
    hr = rep(NA, length(OUTCOMES)),
    p = rep(NA, length(OUTCOMES)),
    ci_lo = rep(NA, length(OUTCOMES)),
    ci_hi = rep(NA, length(OUTCOMES)),
    row.names = OUTCOMES
  )
  # loop over outcomes and populate results
  for (outcome in OUTCOMES) {
    print(paste("\nOutcome:", outcome))
    results[outcome, ] <- run_surv_analysis(df, outcome, n_quantiles = 2, sex = sex)
  }
  # save results
  write.csv(results, file = file.path(wd, "results", sex, paste0("surv_outcomes_mva.csv")))
}

# run analysis
for (sex in c("both", "female", "male")) {
  print(paste("Sex group:", sex))
  if (sex == "both") {
    df = df_b
  } else if (sex == "female") {
    df = df_f
  } else if (sex == "male") {
    df = df_m
  }
  df = format_data(df)
  multi_outcome_loop(df, sex)
}
print("END OF SCRIPT")
