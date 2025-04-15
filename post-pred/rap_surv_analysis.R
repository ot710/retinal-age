# Adapted from a script by Dennis Bontempi, this script runs survival analysis on the UKB RAP.
# Outputs: Kaplan-Meier curves, Cox proportional hazards models, and histograms of the risk score.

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

wd <- getwd()
# load custom libraries
source(file.path(wd, "src", "utils.R"))
source(file.path(wd, "src", "sa_utils.R"))

# ------ Analysis Parameters  ------

# the name of the column to be used as the IDP
SELECTED_IDP = "delta_cole_z"

# list of outcomes to be used in the analysis
OUTCOMES = c(
  "date_death_event",
  "date_dementia_event",
  "date_idh_event",
  "date_mi_event",
  "date_nic_event",
  "date_stroke_event",
  "date_thrombotic_event",
  "date_cvd_event",
  "date_cancer_event",
  "date_copd_event"
)

# cap survival AT N years
CAP_YEARS = 15
cap_days = 365.25*CAP_YEARS

LAST_REFRESH = ymd("2025-01-01")

N_QUANTILES = 2

# ------ Data Loading ------

df_b <- read.csv(file = file.path(wd, "data", "surv_data_both.csv"), stringsAsFactors = FALSE)
df_f <- read.csv(file = file.path(wd, "data", "surv_data_female.csv"), stringsAsFactors = FALSE)
df_m <- read.csv(file = file.path(wd, "data", "surv_data_male.csv"), stringsAsFactors = FALSE)

# Framingham covariates + SES
# cox_covars_b <- "sex_m + age_z + age2_z + height_z + height2_z + ethnicity_w + genetic_pca_p22009_1 + genetic_pca_p22009_2 + genetic_pca_p22009_3 + genetic_pca_p22009_4 + genetic_pca_p22009_5 + genetic_pca_p22009_6 + genetic_pca_p22009_7 + genetic_pca_p22009_8 + genetic_pca_p22009_9 + genetic_pca_p22009_10 + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
# cox_covars_f <- "age_z + age2_z + height_z + height2_z + ethnicity_w + genetic_pca_p22009_1 + genetic_pca_p22009_2 + genetic_pca_p22009_3 + genetic_pca_p22009_4 + genetic_pca_p22009_5 + genetic_pca_p22009_6 + genetic_pca_p22009_7 + genetic_pca_p22009_8 + genetic_pca_p22009_9 + genetic_pca_p22009_10 + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
# cox_covars_m <- "age_z + age2_z + height_z + height2_z + ethnicity_w + genetic_pca_p22009_1 + genetic_pca_p22009_2 + genetic_pca_p22009_3 + genetic_pca_p22009_4 + genetic_pca_p22009_5 + genetic_pca_p22009_6 + genetic_pca_p22009_7 + genetic_pca_p22009_8 + genetic_pca_p22009_9 + genetic_pca_p22009_10 + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"

# Reduce number and collinearity of covariates
# cox_covars_b <- "sex_m + age_z + height_z + ethnicity_w  + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
# cox_covars_f <- "age_z + height_z + ethnicity_w + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
# cox_covars_m <- "age_z + height_z + ethnicity_w + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
# OUT_NAME = "surv_full_cov_results"

# Same as Dennis
# cox_covars_b <- "sex_m + age_z + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
# cox_covars_f <- "age_z + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
# cox_covars_m <- "age_z + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"

# Minimal set of covariates (age and sex)
cox_covars_b <- "sex_m + age_z"
cox_covars_f <- "age_z"
cox_covars_m <- "age_z"
OUT_NAME = "surv_mini_cov_results"

print("Analysis with covariates:")
print(paste("Both sexes:", cox_covars_b))
print(paste("Females:", cox_covars_f))
print(paste("Males:", cox_covars_m))


# ------ Data Formatting ------

# function that formats data
format_data <- function(df) {

  # drop the rows with missing data in the phenotype column
  df <- df[complete.cases(df[, SELECTED_IDP]), ]
  
  # in every column, if the value is set to "" (empty string), replace it with NA
  df <- df %>%
    mutate(across(contains("date"), ~ na_if(.x, ""))) %>%
    mutate(across(contains("date"), ~ ymd(.x)))

  # income, education and smoking as factors
  df$income_cat = as.factor(df$income_cat)
  df$edu_cat = as.factor(df$edu_cat)
  df$smoking_status = as.factor(df$smoking_status)

  return(df)
}

# ------ Analysis Functions ------

# function that filters data and runs survival analysis for a given outcome and dataset
run_surv_analysis <- function(data, outcome_col, n_quantiles = 2, sex = NULL) {
  # df copy of data
  df = data

  # Set the event column
  df$event = ifelse(is.na(df[[outcome_col]]), 0, 1)

  # compute follow-up time (days) for the subjects 
  df$fup_time = ifelse(
    df$event == 1,
    as.numeric(difftime(df[[outcome_col]], df$attendance_date, units = "days")),
    as.numeric(difftime(LAST_REFRESH, df$attendance_date, units = "days"))
  )
  
  # previous event column
  # extract disease name from outcome_col
  disease_name <- sub("^date_(.*)_event$", "\\1", outcome_col)
  # previous column name
  previous_col <- paste0("had_previous_", disease_name, "_event")
  # assign value to df$previous_event
  df$previous_event <- df[[previous_col]]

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
  dir.create(file.path(wd, "plots"), showWarnings=FALSE, recursive=TRUE)
  ggsave(file = file.path(wd, "plots", paste0("surv_risk_hist_", n_quantiles, "_quant_", sex, ".jpg")), width = 10, height = 6, dpi = 300)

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
  ggsave(file = file.path(wd, "plots", paste0("surv_", outcome_col, "_km_", n_quantiles, "_quant_", sex, ".jpg")), km_plot$plot, width = 10, height = 6, dpi = 300)

  
  # ------ COX UVA AND MVA ------
  # UVA
  uva <- coxph(
    as.formula(paste("Surv(fup_time, event) ~ idp_z ")), data = df)
  uva_summary = summary(uva)
  cat(sprintf("UVA - sex %s (n = %s; %d events for %s)\n", sex, uva$n, uva$nevent, outcome_col)) 
  print(uva_summary)
  
  uva_hr = exp(uva$coefficients[1])
  uva_p = uva_summary$coefficients[1, "Pr(>|z|)"]
  uva_ci_lo = uva_summary$conf.int[1, "lower .95"]
  uva_ci_hi = uva_summary$conf.int[1, "upper .95"]
  
  # MVA
  if (sex == 'both'){
    cox_covars <- cox_covars_b
  } else if (sex == 'female'){
    cox_covars <- cox_covars_f
  } else if (sex == 'male'){
    cox_covars <- cox_covars_m
  }
  if (disease_name %in% c("idh", "mi", "nic", "stroke", "thrombotic", "cvd", "cancer")) {
    cox_covars <- paste(cox_covars, "+ previous_event")
  }
  mva <- coxph(
    as.formula(paste("Surv(fup_time, event) ~ idp_z +", cox_covars)), data = df)
  mva_summary = summary(mva)
  
  mva_res_obj = groupUVCox(mva_summary, n_quantiles)
  mva_hr = mva_res_obj$raw$HR
  mva_p = mva_summary$coefficients[1, "Pr(>|z|)"]
  mva_ci_lo = mva_res_obj$raw$lower95
  mva_ci_hi = mva_res_obj$raw$upper95
  
  cat(sprintf("\n\nMVA - sex %s (n = %s; %d events for %s)\n", sex, mva$n, mva$nevent, outcome_col)) 
  print(mva_res_obj$table)

  return(list(
    uva_hr = uva_hr,
    uva_p = uva_p,
    uva_ci_lo = uva_ci_lo,
    uva_ci_hi = uva_ci_hi,
    mva_hr = mva_hr,
    mva_p = mva_p,
    mva_ci_lo = mva_ci_lo,
    mva_ci_hi = mva_ci_hi
  ))
}

# function to loop over outcomes and save UVA and MVA results
multi_outcome_loop <- function(df, sex, out_name) {
  # initialize results dataframes
  results <- data.frame(
    uva_hr = rep(NA, length(OUTCOMES)),
    uva_p = rep(NA, length(OUTCOMES)),
    uva_ci_lo = rep(NA, length(OUTCOMES)),
    uva_ci_hi = rep(NA, length(OUTCOMES)),
    mva_hr = rep(NA, length(OUTCOMES)),
    mva_p = rep(NA, length(OUTCOMES)),
    mva_ci_lo = rep(NA, length(OUTCOMES)),
    mva_ci_hi = rep(NA, length(OUTCOMES)),
    row.names = OUTCOMES
  )
  # loop over outcomes and populate results
  for (outcome in OUTCOMES) {
    print(paste("Outcome:", outcome))
    results[outcome, ] <- run_surv_analysis(df, outcome, n_quantiles = N_QUANTILES, sex = sex)
  }
  # save results
  dir.create(file.path(wd, "results"), showWarnings=FALSE, recursive=TRUE)
  write.csv(results, file = file.path(wd, "results", paste0(out_name,"_",sex,".csv")))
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
  multi_outcome_loop(df, sex, OUT_NAME)
}
print("END OF SCRIPT")

