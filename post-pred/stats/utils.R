# UTILS FUNCTIONS FOR THE STATS OF THE DEEP CAROTID PROJECT

# --- association analysis - Correlation Tables ---

#' Compute correlation table for IMT or CCAD measurements with another covariate.
#' 
#' @param long_df A long-format data frame.
#' @param col1_prefix Prefix of the first column (IMT or CCAD).
#' @param col1_suffix Suffix of the first column (visit_id etc.).
#' @param col2 Name of the second column (covariate).
#' @param corr_method Correlation method (optional; defaults to "pearson").
#' 
#' @return A data frame with the correlation values and p-values.
#' 
#' @example GetAnglesCorrTable(long_df, "mean_imt_", "_2_0", "age")
#' 
GetAnglesCorrTable <- function(long_df, col1_prefix, col1_suffix, col2, corr_method = "pearson") {
  
  cor_df <- data.frame(
    angle = c(120, 150, 210, 240),
    cor = rep(NA, 4),
    p.value = rep(NA, 4)
  )
  
  for (i in 1:4) {
    res <- cor.test(
      df[[paste0(col1_prefix, c(120, 150, 210, 240)[i], col1_suffix)]],
      df[[col2]],
      method = corr_method
    )
    
    cor_df$cor[i] <- res$estimate
    cor_df$p.value[i] <- res$p.value
    cor_df$trait <- col1_prefix
  }
  
  return (cor_df)
}

# ---- Association Analysis - DF Group/Cat.s Summary ----

GetCategorySummary <- function(df_with_category, merge_labels, cat_col = "category") {
 
  df_with_category$category <- df_with_category[[cat_col]]
  
  category_summary <- df_with_category %>%
    group_by(category) %>%
    summarize(
      count = n(),
      percentage = (n() / nrow(df_with_category)) * 100
    ) %>%
    mutate(percentage = round(percentage, 2)) 
  
  # Calculate the number of subjects per category for labeling
  category_summary <- df_with_category %>%
    group_by(category) %>%
    summarize(count = n()) %>%
    mutate(label = paste0(category, " (n=", count, ")"))
  
  # Merge labels back into the main dataframe
  if(merge_labels == TRUE) {
    df_with_category <- df_with_category %>%
    left_join(category_summary, by = "category")
  }
  
  return(category_summary)
}

# ---- Association Analysis - Boxplots ----

#' Plot styled boxplots with beeswarm plots.
#' 
#' @param title Title of the plot.
#' @param df_with_category A data frame with a column "category" to group the observations.
#' @param val_column A column storing the value that should be plotted on the y axis.
#' @param min_y Minimum x-axis value.
#' @param max_y Maximum x-axis value.
#' @param palette A color palette.
#' @param x_lab Maximum y-axis value.
#' @param y_lab Maximum y-axis value.
#' @param cat_names Names of the categories.
#' @param comp_list A list of comparisons to be made (using `stat_compare_means`).
#' @param ggtheme A ggplot2 theme.
#' @param pt_size Size of the points (optional; defaults to 1/10).
#' @param pt_alpha Alpha value of the points (optional; defaults to 1/15).
#' @param pt_cex Spread of the points (optional; defaults to 1/10).
#' 
#' @return A ggplot object.
#' 
#' @example plotCatSwarmBoxPlots(
#'    title = "Blood pressure for subject with a cIMT measurement",
#'    df_with_category = df_with_category,
#'    val_column = "mean_imt_120_2_0",
#'    min_y = 100,
#'    max_y = 2000,
#'    palette = custom_palette,
#'    x_lab = "Blood Pressure Category",
#'    y_lab = "Mean cIMT [µm] (Right, 120°)",
#'    cat_names = c("Low", "Healthy", "High-Normal", "Stage 1", "Stage 2", "Stage 3"),
#'    comp_list = list(
#'      c("Low", "Healthy"),
#'      c("Healthy", "High-Normal"),
#'      c("High-Normal", "Stage 1"),
#'      c("Stage 1", "Stage 2"),
#'      c("Stage 2", "Stage 3")
#'      ),
#'    ggtheme = ggtheme
#'    )
#' 
plotCatSwarmBoxPlots <- function(title, df_with_category, val_column, min_y, max_y, palette, x_lab, y_lab, cat_names, cat_labels, comp_list, ggtheme, pt_size = 1/10, pt_alpha = 1/15, pt_cex = 1/10, cat_col = "category") {
  
  df_with_category$category <- df_with_category[[cat_col]]
  
  boxplot <- ggplot(
    df_with_category,
    aes(
      x = category,
      y = !!sym(val_column),
      fill = category
      )
    ) +
    geom_beeswarm(
      aes(
        x = category,
        y = !!sym(val_column),
        colour = category,
        group = category
        ),
      priority = 'density',
      size = pt_size,
      alpha = pt_alpha,
      cex = pt_cex,
      show.legend = FALSE
    ) + 
    geom_boxplot(
      outlier.shape = NA,
      alpha = 0.5
      ) + 
    scale_colour_manual(values = palette) +
    scale_fill_manual(values = palette) +
    ggtheme + 
    labs(
      title = title,
      x = x_lab,
      y = y_lab,
      fill = cat_names
    ) +
    theme(
      panel.grid.major = element_line(color = "grey95", size = 0.2),
      axis.text.x = element_text(angle = 45, hjust = 1),  
      panel.grid.minor = element_blank()
    ) +
    scale_x_discrete(labels = cat_labels) +
    stat_compare_means(
      method = "t.test",
      comparisons = comp_list, 
      label = "p.signif",
      hide.ns = TRUE,
      label.y = max_y*0.875,
      bracket.size = 0.3
    ) +
    scale_y_continuous(limits = c(min_y, max_y), expand = c(0, 0))
  
  t_test_results <- pairwise.t.test(
    df_with_category[[val_column]], 
    as.numeric(df_with_category[[cat_col]]), 
    p.adjust.method = "bonferroni"
    )
  
  p_value_matrix <- as.matrix(t_test_results$p.value)
  
  # Print the p-values without the scientific notation, but with two decimal places
  print(formatC(p_value_matrix, format = "f", digits = 4))
  print(p_value_matrix)
  
  boxplot
}
