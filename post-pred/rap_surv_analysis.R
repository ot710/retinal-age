# Adapted from a script by Dennis Bontempi, this script runs survival analysis.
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
  "date_ihd_event",
  "date_mi_event",
  "date_nic_event",
  "date_stroke_event",
  "date_thrombotic_event",
  "date_cvd_event",
  "date_cancer_event",
  "date_copd_event"
)

# Framingham risk score variables
FRS_VARS = c("frs", "rfrs", "frs_no_events", "rfrs_no_events")
FRS_RISK_GROUPS = c("frs_risk_group", "rfrs_risk_group", "frs_no_events_risk_group", "rfrs_no_events_risk_group")
FRS_LABELS = c("FRS", "Retinal FRS", "FRS (excl. previous CVD events)", "Retinal FRS (excl. previous CVD events)")

# cap survival AT N years
CAP_YEARS = 14
cap_days = 365.25*CAP_YEARS

LAST_REFRESH = ymd("2025-01-01")

N_QUANTILES = 3

# ------ Data Loading ------

df_b <- read.csv(file = file.path(wd, "data_updated", "surv_data_both.csv"), stringsAsFactors = FALSE)
df_f <- read.csv(file = file.path(wd, "data_updated", "surv_data_female.csv"), stringsAsFactors = FALSE)
df_m <- read.csv(file = file.path(wd, "data_updated", "surv_data_male.csv"), stringsAsFactors = FALSE)

# Framingham covariates + SES (avoiding multicollinearity between covariates)
cox_covars_b <- "sex_m + age_z + height_z + ethnicity_w + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
cox_covars_f <- "age_z + height_z + ethnicity_w + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
cox_covars_m <- "age_z + height_z + ethnicity_w + townsend_z + income_cat + edu_cat + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
OUT_NAME = "surv_full_cov_results"

# # Same as Dennis
# cox_covars_b <- "sex_m + age_z + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
# cox_covars_f <- "age_z + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"
# cox_covars_m <- "age_z + sbp_z + hdl_z + diabetes + bmi_z + smoking_status + cholesterol_z + med_bp"

# # Minimal set of covariates (age and sex)
# cox_covars_b <- "sex_m + age_z"
# cox_covars_f <- "age_z"
# cox_covars_m <- "age_z"
# OUT_NAME = "surv_mini_cov_results"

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
  
  # FRS and retinal FRS removing previous CVD events
  df$frs_no_events = with(df, ifelse(had_previous_cvd_event == 1, NA, frs))
  df$rfrs_no_events = with(df, ifelse(had_previous_cvd_event == 1, NA, rfrs))
  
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
  
  # framingham risk score groups based on thresholds (<10%, 10-20%, >=20%)
  df$frs_risk_group = NA
  df$frs_risk_group[which(df$frs < 0.1)] = 1
  df$frs_risk_group[which(df$frs >= 0.1 & df$frs < 0.2)] = 2
  df$frs_risk_group[which(df$frs >= 0.2)] = 3
  df$frs_risk_group = factor(df$frs_risk_group)
  
  df$rfrs_risk_group = NA
  df$rfrs_risk_group[which(df$rfrs < 0.1)] = 1
  df$rfrs_risk_group[which(df$rfrs >= 0.1 & df$rfrs < 0.2)] = 2
  df$rfrs_risk_group[which(df$rfrs >= 0.2)] = 3
  df$rfrs_risk_group = factor(df$rfrs_risk_group)
  
  df$frs_no_events_risk_group = NA
  df$frs_no_events_risk_group[which(df$frs_no_events <0.1)] = 1
  df$frs_no_events_risk_group[which(df$frs_no_events >= 0.1 & df$frs_no_events < 0.2)] = 2
  df$frs_no_events_risk_group[which(df$frs_no_events >= 0.2)] = 3
  df$frs_no_events_risk_group = factor(df$frs_no_events_risk_group)
  
  df$rfrs_no_events_risk_group = NA
  df$rfrs_no_events_risk_group[which(df$rfrs_no_events < 0.1)] = 1
  df$rfrs_no_events_risk_group[which(df$rfrs_no_events >= 0.1 & df$rfrs_no_events < 0.2)] = 2
  df$rfrs_no_events_risk_group[which(df$rfrs_no_events >= 0.2)] = 3
  df$rfrs_no_events_risk_group = factor(df$rfrs_no_events_risk_group)
  
  # ---- Custom Plotting Theme ----
  
  # custom theme with title centered and of specified size
  custom_theme = theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 18))
  ggtheme = theme_classic2(base_size = 16, base_family = "sans") + custom_theme
  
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
  
  # ------ Risk Histogram ------
  
  for (i in seq_along(FRS_VARS)) {
    frs_var = FRS_VARS[i]
    risk_group = FRS_RISK_GROUPS[i]
    label = FRS_LABELS[i]
    low_ = round(100*mean(df[[risk_group]] == 1, na.rm = T),1)
    high_ = round(100*mean(df[[risk_group]] == n_quantiles, na.rm = T),1)
    risk_hist <- plotRiskHist(
      title = paste0("Distribution of Values by Risk Group (Low=", low_,
                     "%, High=", high_, "%)"),
      df = df,
      min_x = min(df[[frs_var]], na.rm = T),
      max_x = max(df[[frs_var]], na.rm = T),
      xlabel = label,
      bins = 100,
      risk_score_col = frs_var,
      risk_group_col = risk_group,
      group_names = group_names,
      palette = palette,
      ggtheme = ggtheme
    )
    
    # save the plot (for variables that are not z-scored)
    dir.create(file.path(wd, "plots"), showWarnings=FALSE, recursive=TRUE)
    ggsave(file = file.path(wd, "plots", paste0(frs_var, "_risk_hist_", sex, ".jpg")), width = 10, height = 6, dpi = 300)
  }
  
  # ------ KM Curves ------
  
  fit <- survfit(Surv(fup_time, event) ~ idp_risk_group, data = df)
  # fit_diff = survdiff(Surv(fup_time, event) ~ idp_risk_group, data = df) # not used right now?
  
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
  
  # compare FRS to retinal FRS to RAG tertiles (low vs high)
  fit_frs <- survfit(Surv(fup_time, event) ~ frs_no_events_risk_group, data = df)
  fit_rfrs <- survfit(Surv(fup_time, event) ~ rfrs_no_events_risk_group, data = df)
  
  km_df <- bind_rows(
    extract_extreme_groups(fit, "RAG", n_quantiles),
    extract_extreme_groups(fit_frs, "FRS", n_quantiles),
    extract_extreme_groups(fit_rfrs, "rFRS", n_quantiles)
  )
  
  model_palette <- c(
    "RAG" = "#1f78b4",
    "FRS" = "black",
    "rFRS" = "#e31a1c"
  )
  
  # KM plot showing lowest and highest groups for the 2 FRS on the same plot
  km_3_models_extremes_plot <- plot_km_extremes(
    km_df = km_df,
    max_t = cap_days,
    min_y = min(fit_frs$surv) - min(fit_frs$surv)/20,
    n_quantiles = N_QUANTILES,
    title = "",
    # title = paste0("KM Curves Comparison for ", sex, " sample (n=", nrow(df), ")"),
    ggtheme = ggtheme,
    model_palette = model_palette
  )
  ggsave(file = file.path(wd, "plots", paste0("surv_", outcome_col, "_frs_rag_comparison_km_", sex, ".jpg")), km_3_models_extremes_plot, width = 6, height = 4, dpi = 300)
  
  # ------ COX UVA AND MVA ------
  # UVA
  uva <- coxph(
    as.formula(paste("Surv(fup_time, event) ~ idp_z ")), data = df)
  uva_summary = summary(uva)
  cat(sprintf("UVA - sex %s (n = %s; %d events for %s)\n", sex, uva$n, uva$nevent, outcome_col)) 
  print(uva_summary)
  
  uva_hr = uva_summary$conf.int[1, "exp(coef)"]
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
  if (disease_name %in% c("ihd", "mi", "nic", "stroke", "thrombotic", "cvd", "cancer")) {
    cox_covars <- paste(cox_covars, "+ previous_event")
  }
  mva <- coxph(
    as.formula(paste("Surv(fup_time, event) ~ idp_z +", cox_covars)), data = df)
  mva_summary = summary(mva)
  
  mva_res_obj = groupUVCox(mva_summary, n_quantiles)
  mva_hr = mva_summary$conf.int[1, "exp(coef)"]
  mva_p = mva_summary$coefficients[1, "Pr(>|z|)"]
  mva_ci_lo = mva_summary$conf.int[1, "lower .95"]
  mva_ci_hi = mva_summary$conf.int[1, "upper .95"]
  mva_b <- mva_summary$coefficients[1, "coef"]
  mva_se <- mva_summary$coefficients[1, "se(coef)"]
  
  cat(sprintf("\n\nMVA - sex %s (n = %s; %d events for %s)\n", sex, mva$n, mva$nevent, outcome_col)) 
  print(mva_res_obj$table)
  
  # Nested model without idp_z
  mva_reduced <- coxph(
    as.formula(paste("Surv(fup_time, event) ~", cox_covars)), data = df)
  mva_red_summary <- summary(mva_reduced)
  
  # likelihood ratio test
  lr_test <- anova(mva_reduced, mva, test = "LRT")
  cat(sprintf("Likelihood Ratio Test p-value for adding %s: %g\n", SELECTED_IDP, lr_test$`Pr(>|Chi|)`[2]))
  
  # C-index comparison
  c_full <- mva_summary$concordance[1]
  c_full_se <- mva_summary$concordance[2]
  c_red <- mva_red_summary$concordance[1]
  c_red_se <- mva_red_summary$concordance[2]
  cat(sprintf("C-index (full): %.3f (se = %.3f)\n", c_full, c_full_se))
  cat(sprintf("C-index (reduced): %.3f (se = %.3f)\n", c_red, c_red_se))
  # bootstrap statistical comparison of C-indices
  set.seed(33)
  B <- 200
  delta_c <- numeric(B)
  for (b in seq_len(B)) {
    # Print progress every 20 iterations
    if (b %% 20 == 0) {
      cat("Bootstrap iteration:", b, "of", B, "\n")
    }
    # Resample rows with replacement
    idx <- sample(seq_len(nrow(df)), replace = TRUE)
    df_boot <- df[idx, ]
    # Fit full and reduced Cox models on bootstrap sample
    mva_boot <- coxph(as.formula(paste("Surv(fup_time, event) ~ idp_z +", cox_covars)), data = df_boot)
    mva_red_boot <- coxph(as.formula(paste("Surv(fup_time, event) ~", cox_covars)), data = df_boot)
    # Extract C-index from model summary
    c_full_boot <- summary(mva_boot)$concordance[1]
    c_red_boot <- summary(mva_red_boot)$concordance[1]
    # Store ΔC
    delta_c[b] <- c_full_boot - c_red_boot
  }
  # summarize bootstrap results
  delta_hat <- c_full - c_red
  ci <- quantile(delta_c, c(0.025, 0.975), na.rm = TRUE)
  pval <- 2 * min(
    mean(delta_c <= 0, na.rm = TRUE),
    mean(delta_c >= 0, na.rm = TRUE)
  )
  cat(sprintf(
    "ΔC = %.4f (95%% CI %.4f–%.4f), p = %.4g\n",
    delta_hat, ci[1], ci[2], pval
  ))
  
  # ------ COMPARISON BETWEEN IDP AND OTHER PREDICTORS ------
  # list of variables to compare
  vars <- c("idp_z", unlist(strsplit(cox_covars, " + ", fixed = TRUE)))
  
  # remove missing variables (same sample for all compared models)
  df_comp <- df %>%
    select(all_of(vars), fup_time, event) %>%
    drop_na()
  
  # null model and its log-likelihood
  uva_null <- coxph(Surv(fup_time, event) ~ 1, data = df_comp)
  ll_null  <- as.numeric(logLik(uva_null))
  # full model's log likelihood
  ll_full  <- as.numeric(logLik(mva))
  
  results <- data.frame(
    variable = vars,
    chisq_uva = NA,
    chisq_mva = NA,
    df_uva = NA,
    df_mva = NA,
    p_uva = NA,
    p_mva = NA
  )
  
  # loop across variables
  for (i in seq_along(vars)) {
    v <- vars[i]
    
    ### --- UNIVARIATE MODEL --- ###
    uva_formula <- as.formula(
      paste("Surv(fup_time, event) ~", v)
    )
    
    uva_v <- coxph(uva_formula, data = df_comp)
    ll_uva <- as.numeric(logLik(uva_v))
    
    chisq_uva <- 2 * (ll_uva - ll_null)
    df_uva <- attr(logLik(uva_v), "df") - attr(logLik(uva_null), "df")
    p_uva <- pchisq(chisq_uva, df_uva, lower.tail = FALSE)
    
    ### --- LEAVE-ONE-OUT MULTIVARIATE MODEL --- ###
    vars_minus_v <- setdiff(vars, v)
    
    mva_minus_formula <- as.formula(
      paste("Surv(fup_time, event) ~", paste(vars_minus_v, collapse = " + "))
    )
    
    mva_minus <- coxph(mva_minus_formula, data = df_comp)
    ll_minus <- as.numeric(logLik(mva_minus))
    
    chisq_mva <- 2 * (ll_full - ll_minus)
    df_mva <- attr(logLik(mva), "df") - attr(logLik(mva_minus), "df")
    p_mva <- pchisq(chisq_mva, df_mva, lower.tail = FALSE)
    
    # store results
    results$chisq_uva[i] <- chisq_uva
    results$chisq_mva[i] <- chisq_mva
    results$df_uva[i] <- df_uva
    results$df_mva[i] <- df_mva
    results$p_uva[i] <- p_uva
    results$p_mva[i] <- p_mva
  }
  
  # convert to percent contribution
  results$percent_uva <-
    100 * results$chisq_uva / sum(results$chisq_uva)
  results$percent_mva <-
    100 * results$chisq_mva / sum(results$chisq_mva)
  
  # order variables by uni/multivariate contribution
  results_uva <- results[order(results$chisq_uva, decreasing = TRUE), ]
  results_mva <- results[order(results$chisq_mva, decreasing = TRUE), ]
  
  # plots
  outfile <- file.path(wd, "plots", paste0("surv_", outcome_col, "_importance_", sex, ".jpg"))
  jpeg(outfile, width = 4000, height = 2000, res = 300)
  op <- par(no.readonly = TRUE)
  par(mfrow = c(1,2), mar = c(8,4,3,1))
  
  # univariate importance
  barplot(results_uva$percent_uva,
          names.arg = results_uva$variable,
          las = 2,
          ylab = "Percent contribution (%)",
          main = "Univariate importance")
  
  # multivariate importance
  barplot(results_mva$percent_mva,
          names.arg = results_mva$variable,
          las = 2,
          ylab = "Percent contribution (%)",
          main = "Independent importance")
  
  par(op)
  dev.off()
  print(results)
  
  # order results by percent_mva and save as csv
  results_ordered <- results[order(results$percent_mva, decreasing = TRUE), ]
  write.csv(results_ordered, file = file.path(wd, "results", paste0("surv_", outcome_col, "_importance_", sex, ".csv")), row.names = FALSE)
  
  # Base results list
  results <- list(
    uva_n = uva$n,
    uva_nevent = uva$nevent,
    uva_hr = uva_hr,
    uva_p = uva_p,
    uva_ci_lo = uva_ci_lo,
    uva_ci_hi = uva_ci_hi,
    mva_n = mva$n,
    mva_nevent = mva$nevent,
    mva_hr = mva_hr,
    mva_p = mva_p,
    mva_ci_lo = mva_ci_lo,
    mva_ci_hi = mva_ci_hi,
    mva_b = mva_b,
    mva_se = mva_se,
    lrt_stat = lr_test$`Chisq`[2],
    lrt_p = lr_test$`Pr(>|Chi|)`[2],
    c_diff = delta_hat,
    c_lo = ci[1],
    c_hi = ci[2],
    c_p = pval
  )
  
  # Female stratified analysis
  if (sex == "female") {
    # stratified by age (<55 vs >=55)
    df_y <- df %>% filter(age < 55)
    df_o <- df %>% filter(age >= 55)
    # stratified by menopause status
    df_pre <- df %>% filter(had_menopause == 0)
    df_post <- df %>% filter(had_menopause == 1)
    run_f_strat_mva <- function(df_strat, strat_name, cox_covars) {
      mva_strat <- coxph(
        as.formula(paste("Surv(fup_time, event) ~ idp_z +", cox_covars)), data = df_strat)
      mva_strat_summary = summary(mva_strat)
      
      mva_strat_hr = mva_strat_summary$conf.int[1, "exp(coef)"]
      mva_strat_p = mva_strat_summary$coefficients[1, "Pr(>|z|)"]
      mva_strat_ci_lo = mva_strat_summary$conf.int[1, "lower .95"]
      mva_strat_ci_hi = mva_strat_summary$conf.int[1, "upper .95"]
      mva_strat_b <- mva_strat_summary$coefficients[1, "coef"]
      mva_strat_se <- mva_strat_summary$coefficients[1, "se(coef)"]
      
      return(list(
        n = mva_strat$n,
        nevent = mva_strat$nevent,
        hr = mva_strat_hr,
        p = mva_strat_p,
        ci_lo = mva_strat_ci_lo,
        ci_hi = mva_strat_ci_hi,
        b = mva_strat_b,
        se = mva_strat_se
      ))
    }
    results_y <- run_f_strat_mva(df_y, "younger", cox_covars)
    results_o <- run_f_strat_mva(df_o, "older", cox_covars)
    results_pre <- run_f_strat_mva(df_pre, "premenopause", cox_covars)
    results_post <- run_f_strat_mva(df_post, "postmenopause", cox_covars)
    
    # add stratified results to base results
    results$female_stratified <- list(
      younger = results_y,
      older = results_o,
      premenopause = results_pre,
      postmenopause = results_post
    )
  }
  
  return(results)
}

# function to loop over outcomes and save UVA and MVA results
multi_outcome_loop <- function(df, sex, out_name) {
  # initialize results dataframes
  results <- data.frame(
    uva_n = rep(NA, length(OUTCOMES)),
    uva_nevent = rep(NA, length(OUTCOMES)),
    uva_hr = rep(NA, length(OUTCOMES)),
    uva_p = rep(NA, length(OUTCOMES)),
    uva_ci_lo = rep(NA, length(OUTCOMES)),
    uva_ci_hi = rep(NA, length(OUTCOMES)),
    mva_n = rep(NA, length(OUTCOMES)),
    mva_nevent = rep(NA, length(OUTCOMES)),
    mva_hr = rep(NA, length(OUTCOMES)),
    mva_p = rep(NA, length(OUTCOMES)),
    mva_ci_lo = rep(NA, length(OUTCOMES)),
    mva_ci_hi = rep(NA, length(OUTCOMES)),
    mva_b = rep(NA, length(OUTCOMES)),
    mva_se = rep(NA, length(OUTCOMES)),
    lrt_stat = rep(NA, length(OUTCOMES)),
    lrt_p = rep(NA, length(OUTCOMES)),
    c_diff = rep(NA, length(OUTCOMES)),
    c_lo = rep(NA, length(OUTCOMES)),
    c_hi = rep(NA, length(OUTCOMES)),
    c_p = rep(NA, length(OUTCOMES)),
    row.names = OUTCOMES
  )
  if (sex == "female") {
    results_y <- data.frame(
      mva_n = rep(NA, length(OUTCOMES)),
      mva_nevent = rep(NA, length(OUTCOMES)),
      mva_hr = rep(NA, length(OUTCOMES)),
      mva_p = rep(NA, length(OUTCOMES)),
      mva_ci_lo = rep(NA, length(OUTCOMES)),
      mva_ci_hi = rep(NA, length(OUTCOMES)),
      mva_b = rep(NA, length(OUTCOMES)),
      mva_se = rep(NA, length(OUTCOMES)),
      row.names = OUTCOMES
    )
    results_o <- data.frame(
      mva_n = rep(NA, length(OUTCOMES)),
      mva_nevent = rep(NA, length(OUTCOMES)),
      mva_hr = rep(NA, length(OUTCOMES)),
      mva_p = rep(NA, length(OUTCOMES)),
      mva_ci_lo = rep(NA, length(OUTCOMES)),
      mva_ci_hi = rep(NA, length(OUTCOMES)),
      mva_b = rep(NA, length(OUTCOMES)),
      mva_se = rep(NA, length(OUTCOMES)),
      row.names = OUTCOMES
    )
    results_pre <- data.frame(
      mva_n = rep(NA, length(OUTCOMES)),
      mva_nevent = rep(NA, length(OUTCOMES)),
      mva_hr = rep(NA, length(OUTCOMES)),
      mva_p = rep(NA, length(OUTCOMES)),
      mva_ci_lo = rep(NA, length(OUTCOMES)),
      mva_ci_hi = rep(NA, length(OUTCOMES)),
      mva_b = rep(NA, length(OUTCOMES)),
      mva_se = rep(NA, length(OUTCOMES)),
      row.names = OUTCOMES
    )
    results_post <- data.frame(
      mva_n = rep(NA, length(OUTCOMES)),
      mva_nevent = rep(NA, length(OUTCOMES)),
      mva_hr = rep(NA, length(OUTCOMES)),
      mva_p = rep(NA, length(OUTCOMES)),
      mva_ci_lo = rep(NA, length(OUTCOMES)),
      mva_ci_hi = rep(NA, length(OUTCOMES)),
      mva_b = rep(NA, length(OUTCOMES)),
      mva_se = rep(NA, length(OUTCOMES)),
      row.names = OUTCOMES
    )
  }
  # loop over outcomes and populate results
  for (outcome in OUTCOMES) {
    print(paste("Outcome:", outcome))
    res <- run_surv_analysis(df, outcome, n_quantiles = N_QUANTILES, sex = sex)
    results[outcome, ] <- res[names(results)]
    if (sex == "female" && !is.null(res$female_stratified)) {
      results_y[outcome, ] <- res$female_stratified$younger
      results_o[outcome, ] <- res$female_stratified$older
      results_pre[outcome, ] <- res$female_stratified$premenopause
      results_post[outcome, ] <- res$female_stratified$postmenopause
    }
  }
  # save results
  dir.create(file.path(wd, "results"), showWarnings=FALSE, recursive=TRUE)
  write.csv(results, file = file.path(wd, "results", paste0(out_name,"_",sex,".csv")))
  write.csv(results_y, file = file.path(wd, "results", paste0(out_name,"_younger_f.csv")))
  write.csv(results_o, file = file.path(wd, "results", paste0(out_name,"_older_f.csv")))
  write.csv(results_pre, file = file.path(wd, "results", paste0(out_name,"_premeno_f.csv")))
  write.csv(results_post, file = file.path(wd, "results", paste0(out_name,"_postmeno_f.csv")))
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
