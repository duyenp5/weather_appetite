# =============================================================
# Step 4 - K-means clustering of dishes (H2), comparing three feature sets
#   Version A  "simple" : per-100 g values as given by Gemini
#                         (log for skewed nutrients, then z-score)
#   Version B  "composition": energy density + macro shares of
#                         energy + a reduced set of micronutrients,
#                         with equal weight per feature block
#   Version C  "nutrients only": Version B without temperature and
#                         liquid, i.e. a pure nutrient profile
# Input : dish features estimated with Gemini Flash 3.5 in Step 3
#         (data/03_nutrition_results_gem35.csv, values per 100 g)
# Output: data/04_clustering_results/
#
# HOW TO RUN
#   1. Run the whole script once. It stops after Part 4 and saves
#      the silhouette plots in data/04_clustering_results/.
#   2. Look at the plots, then set K_A, K_B and K_C below.
#   3. Run the whole script again. It now fits, checks stability,
#      and compares the three versions.
# =============================================================

# ---- Settings (edit these) -----------------------------------
DATA_DIR   <- here::here("data")
OUT_DIR    <- here::here("data", "04_clustering_results")
INPUT_FILE <- file.path(DATA_DIR, "03_nutrition_results_gem35.csv")
K_A <- 5        # chosen k for Version A, e.g. 4
K_B <- 5        # chosen k for Version B, e.g. 4
K_C <- 5        # chosen k for Version C, e.g. 4
K_RANGE <- 2:8   # k values to try
USE_LOG_A <- TRUE  # FALSE = Version A with plain z-scores only

# ---- Part 0. Packages ----------------------------------------
# install.packages(c("dplyr", "readr", "cluster", "mclust",
#                    "ggplot2", "stringi", "tidyr", "here"))
suppressPackageStartupMessages({
  library(dplyr); library(readr); library(tidyr)
  library(cluster); library(mclust); library(ggplot2); library(stringi)
})
set.seed(2026)
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
out <- function(f) file.path(OUT_DIR, f)   # where every output file goes
# If Vietnamese names print as <U+00E0>, run:
# Sys.setlocale("LC_ALL", "en_US.UTF-8")
norm_vi <- function(x) stri_trans_nfc(trimws(stri_trans_tolower(x)))

# ---- Part 1. Load and recode drinks --------------------------
gem <- read_csv(INPUT_FILE, show_col_types = FALSE) |>
  mutate(dish = norm_vi(dish))
stopifnot(!anyDuplicated(gem$dish))

# liquid_pct (0-100) from Gemini defines drinks directly:
# liquid = share of the item that is liquid.
gem <- gem |>
  mutate(liquid    = liquid_pct / 100,
         is_liquid = liquid_pct >= 50,             # for profiling only
         is_drink  = liquid_pct >= 90 & !as.logical(is_soup_based))
cat("Items:", nrow(gem), "| drinks (liquid >= 90%, not soup):", sum(gem$is_drink),
    "| mostly liquid (>= 50%):", sum(gem$is_liquid), "\n")

# ---- Part 1b. English names for outputs ----------------------
cand <- read_csv(file.path(DATA_DIR, "01_dish_candidates.csv"),
                 show_col_types = FALSE)
names(cand)          # check the column names, then set these two:
VI_COL <- "dish"  # column with the Vietnamese name
EN_COL <- "english_name"  # column with the English name

en_map <- cand |>
  transmute(dish = norm_vi(.data[[VI_COL]]),
            dish_en = trimws(.data[[EN_COL]])) |>
  distinct(dish, .keep_all = TRUE)

gem <- gem |>
  left_join(en_map, by = "dish") |>
  mutate(dish_en = coalesce(dish_en, dish))   # keep Vietnamese if no match

no_en <- gem$dish[gem$dish_en == gem$dish]
if (length(no_en)) warning("No English name for: ", paste(no_en, collapse = ", "))

# ---- Part 2. Version A: simple per-100 g features ------------
# All nutrient columns as Gemini gave them. Nutrients are right-
# skewed (vitamin A, C, iron, calcium), so log1p() stops a few
# extreme dishes from dominating. Temperature is NOT logged: it
# can be negative (iced drinks) and is already roughly symmetric.
nutrients <- c("calories_kcal", "protein_g", "fat_g", "carbohydrates_g",
               "fiber_g", "sugar_g", "sodium_mg", "potassium_mg",
               "calcium_mg", "iron_mg", "zinc_mg", "magnesium_mg",
               "vitamin_a_mcg", "vitamin_c_mg")

XA <- gem |> select(all_of(nutrients)) |> as.matrix()
if (USE_LOG_A) XA <- log1p(XA)
XA <- cbind(XA, temp_c = gem$serving_temperature_c, liquid = gem$liquid)
rownames(XA) <- gem$dish
XA_s <- scale(XA)                     # every column: mean 0, sd 1

# ---- Part 3. Version B: composition + weighted blocks --------
# Block 1 "energy & composition": how dense, and where the energy
#   comes from (not affected by how much broth Gemini assumed).
# Block 2 "micronutrients": a reduced set. Iron, zinc and magnesium
#   correlate 0.75-0.92 with protein or potassium, so they would
#   mostly re-count "meaty" dishes; we keep sodium, potassium,
#   calcium and vitamin C (the one that is nearly independent).
# Block 3 "serving context": temperature and liquid.
gem <- gem |>
  mutate(kcal_macro    = 4 * protein_g + 9 * fat_g + 4 * carbohydrates_g,
         denom         = pmax(calories_kcal, kcal_macro, 1),
         protein_share = 4 * protein_g / denom,
         fat_share     = 9 * fat_g / denom,
         sugar_share   = 4 * sugar_g / denom,
         carb_share    = 4 * carbohydrates_g / denom,   # profiling only
         log_kcal      = log1p(calories_kcal))
low <- gem$calories_kcal < 10        # tea, black coffee: shares unstable
gem[low, c("protein_share", "fat_share", "sugar_share", "carb_share")] <- 0

blocks <- list(
  energy  = c("log_kcal", "protein_share", "fat_share", "sugar_share"),
  micro   = c("sodium_mg", "potassium_mg", "calcium_mg", "vitamin_c_mg"),
  context = c("serving_temperature_c", "liquid"))

XB <- gem |> select(all_of(unlist(blocks, use.names = FALSE))) |> as.matrix()
XB[, blocks$micro] <- log1p(XB[, blocks$micro])
rownames(XB) <- gem$dish
XB_s <- scale(XB)
# Equal weight per block: a block with p columns gets weight 1/sqrt(p),
# so each block contributes the same total variance to the distance.
for (b in blocks) XB_s[, b] <- XB_s[, b] / sqrt(length(b))

# ---- Part 3b. Version C: nutrients only ---------------------
# Same features and block weights as Version B, minus the
# "context" block (temperature, liquid). Comparing B with C shows
# how much the clusters depend on serving context vs nutrients.
blocks_C <- blocks[c("energy", "micro")]
XC_s <- scale(XB[, unlist(blocks_C, use.names = FALSE)])
for (b in blocks_C) XC_s[, b] <- XC_s[, b] / sqrt(length(b))

write_csv(as.data.frame(round(cor(XA), 2)) |> mutate(var = colnames(XA), .before = 1),
          out("A_feature_correlations.csv"))
write_csv(as.data.frame(round(cor(XB), 2)) |> mutate(var = colnames(XB), .before = 1),
          out("B_feature_correlations.csv"))

# ---- Part 4. Silhouette by k (then STOP to look) -------------
sil_table <- function(Xs, label) {
  d <- dist(Xs)
  lapply(K_RANGE, function(k) {
    km <- kmeans(Xs, k, nstart = 100, iter.max = 100)
    data.frame(version = label, k = k,
               avg_silhouette = mean(silhouette(km$cluster, d)[, 3]),
               wss = km$tot.withinss)
  }) |> bind_rows()
}
diag_k <- bind_rows(sil_table(XA_s, "A simple"), sil_table(XB_s, "B composition"),
                    sil_table(XC_s, "C nutrients only"))
print(diag_k)
write_csv(diag_k, out("silhouette_by_k.csv"))

p_sil <- ggplot(diag_k, aes(k, avg_silhouette, colour = version)) +
  geom_line() + geom_point() + scale_x_continuous(breaks = K_RANGE) +
  labs(title = "Average silhouette by k", y = "Average silhouette width") +
  theme(plot.background = element_rect(colour = "black", fill = "white", linewidth = 0.6))
p_wss <- ggplot(diag_k, aes(k, wss, colour = version)) +
  geom_line() + geom_point() + scale_x_continuous(breaks = K_RANGE) +
  labs(title = "Within-cluster sum of squares (elbow)", y = "WSS") +
  theme(plot.background = element_rect(colour = "black", fill = "white", linewidth = 0.6))
ggsave(out("silhouette_by_k.png"), p_sil, width = 6, height = 3.5, dpi = 200)
ggsave(out("elbow_by_k.png"), p_wss, width = 6, height = 3.5, dpi = 200)
print(p_sil)

if (is.na(K_A) || is.na(K_B) || is.na(K_C)) {
  best <- diag_k |> group_by(version) |> slice_max(avg_silhouette, n = 1)
  message("\nSTOP: look at silhouette_by_k.png and elbow_by_k.png in ", OUT_DIR, ".\n",
          "Highest silhouette -> ", paste(best$version, "k =", best$k, collapse = "; "),
          "\nPrefer a smaller k if it is within ~0.02 of the best.\n",
          "Write your choice and the date in your notes, set K_A, K_B and K_C ",
          "at the top, and run the script again.")
  stop("Choose K_A, K_B and K_C first.", call. = FALSE)
}

# ---- Part 5. Fit, stability, profiles ------------------------
fit_version <- function(Xs, k, label) {
  set.seed(2026)
  km  <- kmeans(Xs, k, nstart = 100, iter.max = 100)
  sil <- silhouette(km$cluster, dist(Xs))[, 3]
  # stability across seeds
  ari_seed <- sapply(1:50, function(s) { set.seed(s)
    adjustedRandIndex(km$cluster, kmeans(Xs, k, nstart = 100)$cluster) })
  # stability across bootstrap samples of dishes
  ari_boot <- sapply(1:200, function(b) {
    idx <- sample(nrow(Xs), replace = TRUE)
    kb  <- kmeans(Xs[idx, ], k, nstart = 50)
    near <- apply(Xs, 1, function(x) which.min(colSums((t(kb$centers) - x)^2)))
    adjustedRandIndex(km$cluster, near) })
  stab <- data.frame(version = label, k = k, avg_silhouette = mean(sil),
                     seed_ARI_median = median(ari_seed),
                     boot_ARI_median = median(ari_boot),
                     boot_ARI_p05 = unname(quantile(ari_boot, .05)))
  list(cluster = factor(km$cluster), sil = sil, stab = stab)
}

profile_clusters <- function(cl, sil, label) {
  gem |> mutate(cluster = cl, sil = sil) |>
    group_by(cluster) |>
    summarise(version = label, n = n(),
              share_liquid = mean(is_liquid), share_drink = mean(is_drink),
              temp_c = median(serving_temperature_c),
              across(c(protein_share, fat_share, carb_share, sugar_share),
                     ~ round(median(.x), 2)),
              across(all_of(nutrients), median),   # every nutrient, per 100 g
              mean_sil = mean(sil),
              examples = paste(head(dish_en[order(-sil)], 6), collapse = ", "),
              .groups = "drop")
}

fA <- fit_version(XA_s, K_A, "A simple")
fB <- fit_version(XB_s, K_B, "B composition")
fC <- fit_version(XC_s, K_C, "C nutrients only")
print(bind_rows(fA$stab, fB$stab, fC$stab))
write_csv(bind_rows(fA$stab, fB$stab, fC$stab), out("stability.csv"))
# Rough guide for bootstrap ARI: > 0.8 stable, 0.6-0.8 moderate, < 0.6 weak

profA <- profile_clusters(fA$cluster, fA$sil, "A simple")
profB <- profile_clusters(fB$cluster, fB$sil, "B composition")
profC <- profile_clusters(fC$cluster, fC$sil, "C nutrients only")
print(profA, width = Inf); print(profB, width = Inf); print(profC, width = Inf)
write_csv(bind_rows(profA, profB, profC), out("cluster_profiles.csv"))
# For Version C, share_liquid and temp_c in the profile are NOT used
# to form clusters: they show whether nutrients alone separate hot
# soups from cold drinks.

# ---- Part 6. PCA plots ---------------------------------------
pca_plot <- function(Xs, cl, label) {
  pc <- prcomp(Xs); ve <- round(100 * summary(pc)$importance[2, 1:2])
  df <- df <- data.frame(pc$x[, 1:2], cluster = cl, dish = gem$dish_en)
  p <- ggplot(df, aes(PC1, PC2, colour = cluster)) + geom_point(size = 2) +
    geom_text(aes(label = dish), size = 2.2, vjust = -0.8,
              check_overlap = TRUE, show.legend = FALSE) +
    labs(title = paste("Version", label),
         x = paste0("PC1 (", ve[1], "%)"), y = paste0("PC2 (", ve[2], "%)")) +
    theme(plot.background = element_rect(colour = "black", fill = "white", linewidth = 0.6))
  ggsave(paste0(out("pca_"), substr(label, 1, 1), ".png"), p,
         width = 8, height = 6, dpi = 200)
  write_csv(data.frame(var = rownames(pc$rotation), round(pc$rotation[, 1:2], 2)),
            paste0(out("pca_loadings_"), substr(label, 1, 1), ".csv"))
}
pca_plot(XA_s, fA$cluster, "A simple")
pca_plot(XB_s, fB$cluster, "B composition")
pca_plot(XC_s, fC$cluster, "C nutrients only")

# ---- Part 7. Compare the three versions ------------------------
# ARI: 1 = identical grouping, 0 = no more agreement than chance
ari <- data.frame(pair = c("A vs B", "A vs C", "B vs C"),
                  ARI = round(c(adjustedRandIndex(fA$cluster, fB$cluster),
                                adjustedRandIndex(fA$cluster, fC$cluster),
                                adjustedRandIndex(fB$cluster, fC$cluster)), 2))
print(ari); write_csv(ari, out("agreement_between_versions.csv"))
print(table(A = fA$cluster, B = fB$cluster))   # which clusters map onto which
print(table(B = fB$cluster, C = fC$cluster))

# Do nutrients alone recover serving context? (Version C)
print(gem |> mutate(cluster_C = fC$cluster) |>
        group_by(cluster_C) |>
        summarise(n = n(), share_liquid = mean(is_liquid),
                  share_hot_45plus = mean(serving_temperature_c >= 45),
                  median_temp = median(serving_temperature_c)))

assign <- gem |>
  transmute(dish, dish_en, is_drink, is_liquid, temp_c = serving_temperature_c,
            cluster_A = fA$cluster, sil_A = round(fA$sil, 2),
            cluster_B = fB$cluster, sil_B = round(fB$sil, 2),
            cluster_C = fC$cluster, sil_C = round(fC$sil, 2)) |>
  arrange(cluster_B, cluster_C)
write_csv(assign, out("cluster_assignments_A_B_C.csv"))

# Dishes sitting between clusters in either version
print(assign |> filter(sil_A < 0 | sil_B < 0 | sil_C < 0))

writeLines(capture.output(sessionInfo()), out("sessionInfo.txt"))