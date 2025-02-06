# UTILS FUNCTIONS FOR SURVIVAL ANALYSIS


# ---- Differences between baseline and follow-up covariates ----

#' Calculate the number of subjects with missing follow-up covariate,
#' but non-missing baseline covariate, and vice versa.
#' 
#' @param df A data frame.
#' @param baseline_covar Name of the baseline covariate.
#' @param fup_covar Name of the follow-up covariate.
#' @param covar_name Name of the covariate (for printing purposes)
#' 
#' @example checkMissingInstances(
#'    df = df,
#'    baseline_covar = "bmi_0_0",
#'    fup_covar = "bmi_2_0",
#'    covar_name = "BMI"
#'    )
#'    
checkMissingInstances <- function(df, baseline_covar, fup_covar, covar_name){
  
  # total number of non-NAs in the baseline covariate
  total_baseline = nrow(df %>% filter(!is.na(.data[[baseline_covar]])))
  
  # total number of non-NAs in the follow-up covariate
  total_fup = nrow(df %>% filter(!is.na(.data[[fup_covar]])))
  
  # subjects with missing follow-up covariate, but non-missing baseline covariate
  missing_fup <- df %>%
    filter(is.na(.data[[fup_covar]])) %>%
    select(eid, baseline_covar, fup_covar)
  
  # subjects with missing baseline covariate, but non-missing follow-up covariate
  missing_baseline = df %>%
    filter(is.na(.data[[baseline_covar]])) %>%
    select(eid, baseline_covar, fup_covar)
  
  missing_fup = nrow(missing_fup %>% filter(!is.na(.data[[baseline_covar]])))
  missing_baseline = nrow(missing_baseline %>% filter(!is.na(.data[[fup_covar]])))
  
  cat("Non-NAs in the baseline covariate for", covar_name, ":", total_baseline, "\n")
  cat("Non-NAs in the follow-up covariate for", covar_name, ":", total_fup, "\n")
  cat("Subjects with missing follow-up but non-missing baseline", covar_name, ":", missing_fup, "\n")
  cat("Subjects with missing baseline but non-missing follow-up", covar_name, ":", missing_baseline)
  
}


# ---- Differences between date of report and imaging date ----

#' Calculate the number of subject for which the imaging date comes after
#' the date of report of the outcome/event.
#' 
#' @param df A data frame.
#' @param date_report_col Name of the column containing the date of report.
#' @param date_imaging_col Name of the column containing the imaging date.
#' 
#' @return A data frame with all the subjects for which the imaging date 
#' comes after the date of report.
#' 
#' @example checkDateDifference(
#'   df = df,
#'   date_report_col = "date_dementia_0_0",
#'   date_imaging_col = "image_date_2_0"
#'   )
#' 
checkDateDifference <- function(df, date_report_col, date_imaging_col){
  
  # subjects for which the imaging date comes after the date of report
  date_diff = df %>%
    filter(.data[[date_report_col]] > .data[[date_imaging_col]])
  
  return(date_diff)
}

# ---- Risk Distribution ----

#' Plot styled risk-distribution histogram.
#' 
#' @param title Title of the plot.
#' @param df A data frame.
#' @param min_x Minimum x-axis value.
#' @param max_x Maximum x-axis value.
#' @param risk_score_col Name of the column containing the risk score.
#' @param risk_group_col Name of the column containing the risk group.
#' @param group_names Names of the groups.
#' @param palette A color palette.
#' @param ggtheme A ggplot2 theme.
#' 
#' @return A ggplot object.
#' 
#' @example plotRiskHist(
#'    title = "Distribution of Values by Risk Group",
#'    df = df,
#'    min_x = .95,
#'    max_x = 1,
#'    bins = 90,
#'    risk_score_col = tau_risk,
#'    risk_group_col = tau_risk_group,
#'    group_names = c("Very low", "Low", "Moderate", "High", "Very high"),
#'    palette = palette_all,
#'    ggtheme = ggtheme
#'    )
#'    
plotRiskHist <- function(title, df, min_x, max_x, bins, idp_name, risk_score_col, risk_group_col, group_names, palette, ggtheme){

  hist_plot_obj <- ggplot(
    df,
    aes(x = {{risk_score_col}}, fill = {{risk_group_col}} )
    ) + 
    geom_histogram(
      bins = bins,
      alpha = 0.6,
      position = "stack",
      colour = "black",
      lwd = 0.25,
      linetype = 1
    ) +
    scale_fill_manual(
      values = palette,
      labels = group_names,
      name = "Risk Group"
      ) +
    ggtitle(title) +
    xlim(min_x, max_x) +
    xlab("Age delta (z-score)") +
    theme_minimal() + ggtheme
  
  return(hist_plot_obj)
}
  
# ---- KM plotting and styling ----

#' Plot styled Kaplan-Meier curves.
#' 
#' @param max_t Maximum time to plot.
#' @param min_y Minimum y-axis value.
#' @param survfit_obj A survfit object.
#' @param group_names Names of the groups.
#' @param palette A color palette.
#' @param pval_coord Coordinates for the p-value.
#' @param pval_method_coord Coordinates for the p-value method.
#' 
#' @return A ggplot object.
#' 
#' @example plotKM(
#'    max_t = 365.25*8,
#'    min_y = .95,
#'    survfit_obj = survfit(Surv(fup_death, is.dead) ~ risk_group, data = df),
#'    group_names = c("Very low", "Low", "Moderate", "High", "Very high"),
#'    palette = c("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7209b7"),
#'    pval_coord = c(0, .98),
#'    pval_method_coord = c(0, .975)
#'    )
#' 
plotKM <- function(df, title, max_t, min_y, fit, group_names, palette, pval_coord, pval_method_coord, ggtheme){

  # function documentation: http://rpkgs.datanovia.com/survminer/reference/ggsurvplot.html
  km_plot_obj <- ggsurvplot(
    data = df,
    fit = fit,
    title = title,
    surv.scale = "percent",
    size = 0.5,
    ylim = c(min_y, 1),
    ## -- risk table --
    risk.table = TRUE,
    tables.theme = theme_cleantable(),
    risk.table.height = 0.25,
    ## -- conf int and censor --
    conf.int = TRUE, 
    conf.int.style = "step",
    censor = FALSE,
    censor.size = 1,
    ## -- log rank and stats --
    pval = TRUE,
    pval.method = TRUE,
    pval.method.coord = pval_coord,
    pval.coord = pval_method_coord,
    log.rank.weights = "1",
    ## -- axes --
    xlim = c(0, max_t),
    xscale = "d_y",
    break.time.by = 365.25,
    xlab = 'Time (Years)',
    ylab = "Survival Probability [%]",
    ## -- legend and theme --
    legend.labs = group_names,
    palette = palette,
    legend = "none",
    ggtheme = ggtheme,
    font.family = "sans"
    )
  
  # return the plot object
  return(km_plot_obj)
}

# ---- COX UVA (groups) -----

#' Perform univariate Cox regression analysis (risk groups) and style the output.
#' 
#' @param uva_summary A summary object from a Cox regression analysis.
#' 
#' @return An object/list containing the styled table and raw data.
#' 
#' @example uva_res_obj <- coxph(Surv(time_to_event, is.dead) ~ risk_group, data = df)
#'    print(uva_res_obj$table)
#'    
groupUVCox <- function(uva_summary, n_quantiles){
  
  uva_res = data.frame(
    round(uva_summary$conf.int[,-2], 5), 
    "p-value" = round(uva_summary$coefficients[ , "Pr(>|z|)"], 20)
    )
  
  # prep vectors for the (biomarker only) forest plot
  uva_risk_hr = uva_res$exp.coef.[1:n_quantiles-1]
  uva_risk_lower95 = uva_res$lower..95[1:n_quantiles-1]
  uva_risk_upper95 = uva_res$upper..95[1:n_quantiles-1]
  uva_risk_pval = round(uva_res$p.value[1:n_quantiles-1], 5)
  uva_risk_pval[which(uva_risk_pval < 0.001)] = "< 0.001"
  
  uva_res$p.value = round(uva_res$p.value, 5)
  uva_res$p.value[which(uva_res$p.value < 0.001)] = "< 0.001"
  
  uva_res$CI = paste(
    uva_res$lower..95,
    "-",
    uva_res$upper..95,
    sep = ""
    )
  
  uva_res = uva_res[, c("exp.coef.","CI","p.value")]
  
  uva_res_table = rename(
    uva_res,
    c(
      "HR" = "exp.coef.",
      "p value" = "p.value"
      )
    )
  
  uva_res_raw = c()
  uva_res_raw$HR = uva_risk_hr
  uva_res_raw$lower95 = uva_risk_lower95
  uva_res_raw$upper95 = uva_risk_upper95
  uva_res_raw$pval = uva_risk_pval
  
  uva_res_obj = c()
  uva_res_obj$table = uva_res_table
  uva_res_obj$raw = uva_res_raw
  
  return(uva_res_obj)
}

