###############################################################################
# Figure 4: combined Manhattan (panel a) + Miami (panel b) plot
#
# Panel a: GWAS of retinal age gap (combined sexes)
# Panel b: sex-stratified Miami plot (female up / male down)
#
# Publication params:
#   - single editable vector PDF (cairo_pdf; text stays text, not outlines)
#   - Arial font (fontconfig substitutes Liberation Sans if Arial absent)
#   - axes / ticks 7 pt, gene labels 5 pt plain, panel letters a/b bold 8 pt
#   - figure size 180 x 150 mm
#   - dense SNP scatter rasterised (ggrastr, 600 dpi) so the PDF stays small
#
# Plot-ready SNP tables are cached to ./out/fig4_data_cache.rds after the first
# run (reading the full sumstats is slow). Delete that file to force a reload.
###############################################################################

library(data.table)
library(ggplot2)
library(dplyr)
library(scales)
library(ggrepel)
library(purrr)
library(rlang)
library(yaml)
library(patchwork)
library(ggrastr)

# Set working directory
setwd("/NVME/decrypted/scratch/olga/retinal-age/post-pred")

# ---------------------------------------------------------------------------
# Publication styling (shared by both panels)
# ---------------------------------------------------------------------------
base_family  <- "Arial"   # fontconfig falls back to Liberation Sans if absent
text_fs      <- 7         # axes, ticks, axis titles (pt)
gene_fs      <- 5         # gene annotation labels (pt)
letter_fs    <- 8         # panel letters a / b (pt, bold)
line_lw      <- 0.18      # axis lines / ticks (~0.5 pt, in mm)
repel_size   <- gene_fs / .pt
raster_dpi   <- 600
point_size   <- 0.5       # SNP scatter size (mm)
point_stroke <- 0         # no border so size alone controls the marker
segment_col  <- "grey35"  # gene–SNP leader lines

pub_theme <- theme_minimal(base_size = text_fs, base_family = base_family) +
  theme(
    text = element_text(size = text_fs, family = base_family),
    axis.text = element_text(size = text_fs, colour = "black"),
    axis.title = element_text(size = text_fs),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    axis.line = element_line(colour = "black", linewidth = line_lw),
    axis.ticks = element_line(colour = "black", linewidth = line_lw),
    legend.position = "none",
    plot.margin = margin(2, 2, 2, 2)
  )

# Chromosome lengths (GRCh37), shared by both panels
chromosome_lengths <- data.frame(
  chr = c(1:23),
  length = c(248956422, 242193529, 198295559, 190214555, 181538259, 170805979, 159345973, 145138636, 138394717, 133797422,
             135086622, 133275309, 114364328, 107043718, 101991189, 90338345, 83257441, 80373285, 58617616, 64444167,
             46709983, 50818468, 156040895)
)
chromosome_lengths$chr <- as.numeric(as.character(chromosome_lengths$chr))
chromosome_lengths <- chromosome_lengths %>%
  arrange(chr) %>%
  mutate(cumulative_start = c(0, cumsum(length)[-n()]))

# Custom axis squash transformation (compress the -from..to region by 'factor')
squash_axis <- function(from = -2, to = 2, factor = 8) {
  trans <- function(x) {
    x2 <- x
    idx <- !is.na(x) & x > from & x < to
    x2[idx] <- from + (x[idx] - from) / factor
    idx_hi <- !is.na(x) & x >= to
    x2[idx_hi] <- from + (to - from) / factor + (x[idx_hi] - to)
    idx_lo <- !is.na(x) & x <= from
    x2[idx_lo] <- x[idx_lo]
    x2
  }
  inv <- function(x) {
    x2 <- x
    idx <- !is.na(x) & x > from & x < from + (to - from) / factor
    x2[idx] <- from + (x[idx] - from) * factor
    idx_hi <- !is.na(x) & x >= from + (to - from) / factor
    x2[idx_hi] <- to + (x[idx_hi] - (from + (to - from) / factor))
    idx_lo <- !is.na(x) & x <= from
    x2[idx_lo] <- x[idx_lo]
    x2
  }
  trans_new("squash", trans, inv)
}

###############################################################################
# DATA PREP (slow, cached). Produces the plot-ready objects:
#   combined      : both-sexes SNPs (adjusted_pos, Log2P, color)
#   Gene_SNPs_m   : annotated genes for panel a (adjusted_pos, Log2P, Gene)
#   measured_snps : female+male SNPs (adjusted_pos, Log10p_trans2, color)
#   Gene_SNPs_F/M : annotated genes for panel b (adjusted_pos, Log10p_trans2, Gene)
###############################################################################
cache_file <- "./out/fig4_data_cache.rds"

if (file.exists(cache_file)) {
  message("Loading cached SNP data from ", cache_file, " (delete it to force a reload)...")
  cache         <- readRDS(cache_file)
  combined      <- cache$combined
  Gene_SNPs_m   <- cache$Gene_SNPs_m
  measured_snps <- cache$measured_snps
  Gene_SNPs_F   <- cache$Gene_SNPs_F
  Gene_SNPs_M   <- cache$Gene_SNPs_M
} else {
  message("No cache found -- reading full sumstats (slow, ~15 min)...")

  # Read GTF gene annotation once (shared by both panels)
  gencode <- fread("./results/gwas/gencode.v45lift37.basic.annotation.gtf", skip = 5, sep = "\t", header = FALSE)
  gencode <- gencode[V3 == "gene", .(CHROM = V1, START = V4, END = V5, INFO = V9)]
  gencode[, Gene := sub('.*gene_name "(.*?)";.*', '\\1', INFO)]
  gencode[, INFO := NULL]

  assign_top_snps_to_genes <- function(snp_df, gene_info) {
    purrr::map_dfr(seq_len(nrow(gene_info)), function(i) {
      chr <- gene_info$CHROM[i]; start <- gene_info$START[i]; end <- gene_info$END[i]; gene <- gene_info$Gene[i]
      snps_in_gene <- snp_df %>% filter(CHROM == chr, GENPOS >= start, GENPOS <= end, !is.na(P))
      if (nrow(snps_in_gene) == 0) return(NULL)
      top_snp <- snps_in_gene %>% filter(P == min(P)) %>% slice(1)
      top_snp$Gene <- gene
      return(top_snp)
    })
  }
  assign_top_snps_to_genes_cond <- function(snp_df, gene_info, condition_value) {
    gene_info <- gene_info[!duplicated(gene_info$Gene), ]
    snp_df_filtered <- snp_df %>% filter(condition == condition_value)
    purrr::map_dfr(seq_len(nrow(gene_info)), function(i) {
      chr <- gene_info$CHROM[i]; start <- gene_info$START[i]; end <- gene_info$END[i]; gene <- gene_info$Gene[i]
      snps_in_gene <- snp_df_filtered %>% filter(CHROM == chr, GENPOS >= start, GENPOS <= end, !is.na(P))
      if (nrow(snps_in_gene) == 0) return(NULL)
      top_snp <- snps_in_gene %>% filter(P == min(P)) %>% slice(1)
      top_snp$Gene <- gene
      return(top_snp)
    })
  }

  # ---- Panel a data (both sexes) ------------------------------------------
  message("  reading both-sexes sumstats...")
  combined <- fread("./results/gwas/both/age_delta_delta_cole__sumstats.tsv")
  X_Info <- fread("./results/gwas/both/ukb_mfi_chrX_v3.txt",
                  col.names = c("ID", "rsID", "POS", "A0", "A1", "MAF", "A1_2", "INFO"))
  maf_threshold  <- 0.01
  info_threshold <- 0.9
  combined <- combined %>%
    dplyr::mutate(INFO = ifelse(CHROM == 23, X_Info[match(GENPOS, X_Info$POS), INFO], INFO)) %>%
    dplyr::filter(.data[["FRQ"]] > !!maf_threshold & .data[["INFO"]] > !!info_threshold) %>%
    select(SNP, CHROM, GENPOS, P)
  combined$CHROM[combined$CHROM == "X"] <- 23
  combined$CHROM <- as.numeric(as.character(combined$CHROM))
  combined$log10p <- -log10(combined$P)
  combined$Log2P  <- sign(combined$log10p) * log2(abs(combined$log10p) + 1)
  combined <- combined %>%
    left_join(chromosome_lengths, by = c("CHROM" = "chr")) %>%
    mutate(adjusted_pos = GENPOS + cumulative_start)

  genes_m <- fread("./results/gwas/both/age_delta_sig_genes_thinned.csv")
  colnames(genes_m) <- c("gene", "P")
  gene_info_m <- gencode[Gene %in% genes_m$gene]
  gene_info_m <- gene_info_m[!duplicated(gene_info_m$Gene), ]
  gene_info_m$CHROM <- gsub("chr", "", gene_info_m$CHROM)
  gene_info_m$CHROM[gene_info_m$CHROM == "X"] <- 23
  gene_info_m$CHROM <- as.numeric(gene_info_m$CHROM)
  Gene_SNPs_m <- assign_top_snps_to_genes(combined, gene_info_m)
  Gene_SNPs_m$Log2P <- sign(-log10(Gene_SNPs_m$P)) * log2(abs(-log10(Gene_SNPs_m$P)) + 1)

  # ---- Panel b data (female up / male down) -------------------------------
  message("  reading female + male sumstats...")
  Female <- fread("./results/gwas/female/age_deltaF_delta_cole__sumstats.tsv", sep = "\t") %>%
    filter(FRQ > 0.01, INFO > 0.9) %>% select(SNP, CHROM, GENPOS, P)
  Male <- fread("./results/gwas/male/age_deltaM_delta_cole__sumstats.tsv", sep = "\t") %>%
    filter(FRQ > 0.01, INFO > 0.9) %>% select(SNP, CHROM, GENPOS, P)
  Female$condition <- "Female"; Male$condition <- "Male"
  Female$Log10p_trans2 <- -log10(Female$P)
  Male$Log10p_trans2   <-  log10(Male$P)
  Female$Log10p_trans2 <- sign(Female$Log10p_trans2) * log2(abs(Female$Log10p_trans2) + 1)
  Male$Log10p_trans2   <- sign(Male$Log10p_trans2)   * log2(abs(Male$Log10p_trans2) + 1)
  measured_snps <- bind_rows(Female, Male)
  measured_snps$CHROM[measured_snps$CHROM == "X"] <- 23
  measured_snps$CHROM <- as.numeric(as.character(measured_snps$CHROM))
  measured_snps <- measured_snps %>%
    left_join(chromosome_lengths, by = c("CHROM" = "chr")) %>%
    mutate(adjusted_pos = GENPOS + cumulative_start)

  # Colors (from Post_GWAS config if available, else defaults)
  if (file.exists("~/git/Post_GWAS/config.yaml")) {
    config <- yaml.load_file("~/git/Post_GWAS/config.yaml")
    color_codes <- config$colors
  } else {
    warning("config.yaml not found! Using default colors.")
    color_codes <- list(Female_fair = "#FDBE85", Female_dark = "#FF7F0E",
                        Male_fair = "#A6CEE3", Male_dark = "#1F77B4")
  }
  measured_snps <- measured_snps %>%
    mutate(color = case_when(
      condition == "Female" & CHROM %% 2 == 1 ~ color_codes$Female_fair,
      condition == "Female" & CHROM %% 2 == 0 ~ color_codes$Female_dark,
      condition == "Male"   & CHROM %% 2 == 1 ~ color_codes$Male_fair,
      condition == "Male"   & CHROM %% 2 == 0 ~ color_codes$Male_dark,
      TRUE ~ "#000000"
    ))

  genes_F <- fread("./results/gwas/female/age_deltaF_sig_genes_thinned.csv", header = TRUE)
  colnames(genes_F) <- c("gene", "P")
  genes_M <- fread("./results/gwas/male/age_deltaM_sig_genes_thinned.csv", header = TRUE)
  colnames(genes_M) <- c("gene", "P")
  gene_info_F <- gencode[Gene %in% genes_F$gene]; gene_info_F <- gene_info_F[!duplicated(gene_info_F$Gene), ]
  gene_info_M <- gencode[Gene %in% genes_M$gene]; gene_info_M <- gene_info_M[!duplicated(gene_info_M$Gene), ]
  gene_info_F$CHROM <- gsub("chr", "", gene_info_F$CHROM); gene_info_F$CHROM[gene_info_F$CHROM == "X"] <- 23
  gene_info_M$CHROM <- gsub("chr", "", gene_info_M$CHROM); gene_info_M$CHROM[gene_info_M$CHROM == "X"] <- 23
  Gene_SNPs_F <- assign_top_snps_to_genes_cond(measured_snps, gene_info_F, "Female")
  Gene_SNPs_M <- assign_top_snps_to_genes_cond(measured_snps, gene_info_M, "Male")
  Gene_SNPs_F$Log10p_trans2 <- sign(-log10(Gene_SNPs_F$P)) * log2(abs(-log10(Gene_SNPs_F$P)) + 1)
  Gene_SNPs_M$Log10p_trans2 <- sign(log10(Gene_SNPs_M$P))  * log2(abs(log10(Gene_SNPs_M$P)) + 1)

  # ---- Reduce to plot-ready columns and cache -----------------------------
  combined$color <- ifelse(combined$CHROM %% 2 == 0, "grey50", "black")
  combined      <- combined      %>% select(adjusted_pos, Log2P, color)
  measured_snps <- measured_snps %>% select(adjusted_pos, Log10p_trans2, color)
  Gene_SNPs_m   <- Gene_SNPs_m   %>% select(adjusted_pos, Log2P, Gene)
  Gene_SNPs_F   <- Gene_SNPs_F   %>% select(adjusted_pos, Log10p_trans2, Gene)
  Gene_SNPs_M   <- Gene_SNPs_M   %>% select(adjusted_pos, Log10p_trans2, Gene)

  dir.create(dirname(cache_file), showWarnings = FALSE, recursive = TRUE)
  saveRDS(list(combined = combined, Gene_SNPs_m = Gene_SNPs_m,
               measured_snps = measured_snps, Gene_SNPs_F = Gene_SNPs_F,
               Gene_SNPs_M = Gene_SNPs_M), cache_file)
  message("Cached plot-ready SNP data to ", cache_file)
}

###############################################################################
# PLOT BUILD
###############################################################################

chr_bg_m <- chromosome_lengths %>%
  mutate(xmin = cumulative_start, xmax = cumulative_start + length,
         fill = ifelse(chr %% 2 == 0, "#F0F0F0", "#FFFFFF"))
chr_bg_mi <- chromosome_lengths %>%
  mutate(xmin = cumulative_start, xmax = cumulative_start + length,
         fill = ifelse(chr %% 2 == 0, "white", "grey95"))

log_thresh_trans <- sign(-log10(5e-8)) * log2(abs(-log10(5e-8)) + 1)
log2_thresh_F <- sign(-log10(5e-8)) * log2(abs(-log10(5e-8)) + 1)
log2_thresh_M <- sign( log10(5e-8)) * log2(abs( log10(5e-8)) + 1)

log10p_ticks_m <- c(4, 8, 16, 32, 64, 128, 256)
breaks_trans_m <- log2(log10p_ticks_m + 1)
labels_trans_m <- as.character(log10p_ticks_m)

log10p_ticks_mi <- c(4, 8, 16, 32, 64, 128)
breaks_trans_mi <- c(-rev(log2(log10p_ticks_mi + 1)), log2(log10p_ticks_mi + 1))
labels_trans_mi <- as.character(c(rev(log10p_ticks_mi), log10p_ticks_mi))

# ---- Panel a: Manhattan --------------------------------------------------
message("Building panel a (Manhattan)...")
p_a <- ggplot() +
  geom_rect(data = chr_bg_m,
            aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf, fill = fill),
            inherit.aes = FALSE) +
  scale_fill_identity() +
  ggrastr::rasterise(
    geom_point(data = combined, aes(x = adjusted_pos, y = Log2P, color = color),
               size = point_size, stroke = point_stroke),
    dpi = raster_dpi
  ) +
  scale_color_identity() +
  geom_hline(yintercept = log_thresh_trans, color = "red", linewidth = 0.3) +
  scale_x_continuous(
    breaks = chromosome_lengths$cumulative_start + chromosome_lengths$length / 2,
    labels = ifelse(chromosome_lengths$chr == 23, "X", chromosome_lengths$chr),
    expand = c(0, 0)
  ) +
  scale_y_continuous(trans = squash_axis(from = -2, to = 2, factor = 8),
                     breaks = breaks_trans_m, labels = labels_trans_m, expand = c(0, 0)) +
  labs(x = "Chromosome", y = expression(-log[10](p))) +
  pub_theme +
  geom_point(data = Gene_SNPs_m, aes(x = adjusted_pos, y = Log2P),
             color = "black", size = 0.5, shape = 21, stroke = 0.3) +
  geom_text_repel(
    data = Gene_SNPs_m, aes(x = adjusted_pos, y = Log2P, label = Gene),
    size = repel_size, color = "black", fontface = "plain", family = base_family,
    direction = "both", nudge_y = 2.7,
    box.padding = 0.8, point.padding = 0.5,
    segment.size = 0.1, segment.colour = segment_col,
    force = 2, max.overlaps = Inf, min.segment.length = 0.1
  )

# ---- Panel b: Miami ------------------------------------------------------
message("Building panel b (Miami)...")
p_b <- ggplot() +
  geom_rect(data = chr_bg_mi,
            aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf, fill = fill),
            inherit.aes = FALSE) +
  scale_fill_identity() +
  ggrastr::rasterise(
    geom_point(data = measured_snps, aes(x = adjusted_pos, y = Log10p_trans2, color = color),
               size = point_size, stroke = point_stroke),
    dpi = raster_dpi
  ) +
  scale_color_identity() +
  scale_x_continuous(
    breaks = chromosome_lengths$cumulative_start + chromosome_lengths$length / 2,
    labels = ifelse(chromosome_lengths$chr == 23, "X", chromosome_lengths$chr),
    expand = c(0, 0)
  ) +
  scale_y_continuous(trans = squash_axis(from = -2, to = 2, factor = 7),
                     breaks = breaks_trans_mi, labels = labels_trans_mi, expand = c(0, 0)) +
  labs(x = "Chromosome", y = expression(-log[10](p))) +
  pub_theme +
  geom_point(data = Gene_SNPs_F, aes(x = adjusted_pos, y = Log10p_trans2),
             color = "black", size = 0.5, shape = 21, stroke = 0.3) +
  geom_point(data = Gene_SNPs_M, aes(x = adjusted_pos, y = Log10p_trans2),
             color = "black", size = 0.5, shape = 21, stroke = 0.3) +
  geom_text_repel(
    data = Gene_SNPs_F, aes(x = adjusted_pos, y = Log10p_trans2, label = Gene),
    size = repel_size, color = "black", fontface = "plain", family = base_family,
    direction = "both", nudge_y = 1.7,
    box.padding = 0.8, point.padding = 0.5,
    segment.size = 0.1, segment.colour = segment_col,
    force = 2, max.overlaps = Inf, min.segment.length = 0.1
  ) +
  geom_text_repel(
    data = Gene_SNPs_M, aes(x = adjusted_pos, y = Log10p_trans2, label = Gene),
    size = repel_size, color = "black", fontface = "plain", family = base_family,
    direction = "both", nudge_y = -2,
    box.padding = 0.8, point.padding = 0.5,
    segment.size = 0.1, segment.colour = segment_col,
    force = 1, max.overlaps = Inf, min.segment.length = 0.1
  ) +
  geom_hline(yintercept = log2_thresh_F, color = "red", linewidth = 0.3) +
  geom_hline(yintercept = log2_thresh_M, color = "red", linewidth = 0.3)

# ---- Combine panels a (top) and b (bottom) into Figure 4 -----------------
message("Assembling Figure 4...")
fig4 <- p_a / p_b +
  plot_layout(heights = c(1, 1.15)) +
  plot_annotation(tag_levels = "a") &
  theme(plot.tag = element_text(size = letter_fs, face = "bold", family = base_family))

out_pdf <- "./plots/gwas/fig4.pdf"
ggsave(out_pdf, fig4, device = cairo_pdf, width = 180, height = 150, units = "mm")
message("Figure 4 saved to ", out_pdf)
