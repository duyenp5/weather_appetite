# =============================================================================
# Step 6 - Weather and dish search interest
# H3 (exploratory): do dish clusters respond differently to monthly weather
# anomalies in Google Trends search interest?
#
# Design
#   unit     dish x city x month. Each Trends series is scaled to its own 0-100,
#            so dishes are never added up; we compare how each series moves.
#   outcome  log(1 + interest)
#   weather  city-month anomalies vs that city's calendar-month normal:
#              rain_a  heavy-rain-day share (>= 10 mm), per +RAIN_SCALE pp
#              heat_a  mean apparent temperature, per +1 C
#   Fixed effects (FE)       
#            dish_city^year       each series' yearly level (incl. Trends level
#                                 jumps such as the Jan 2022 collection change)
#            dish_city^cal_month  each series' usual seasonality
#            city_ym              anything common to all dishes in a city-month
#            dish_city[[tet_share]]  each series' own Tet bump
#   result   cluster effects relative to the AVERAGE dish (sum-to-zero contrast)
#
# Inputs : dish clusters from Step 4; weather and Google Trends data from Step 5
# Outputs: results/h3_*.csv, results/h3_cluster_effects.png
# Needs  : install.packages(c("fixest","data.table","ggplot2","stringi","sandwich","lmtest","here"))
# =============================================================================

suppressPackageStartupMessages({
  library(data.table); library(fixest); library(ggplot2)
  library(sandwich); library(lmtest); library(here)
})

# ---- Settings ---------------------------------------------------------------
PATH_TRENDS   <- here::here("data", "05_google_trends", "google_trends_monthly.csv")
PATH_WEATHER  <- here::here("data", "05_weather_openmeteo", "weather_monthly.csv")
PATH_CLUSTERS <- here::here("data", "04_clustering_results", "cluster_assignments_A_B_C.csv")   # raw clustering output
PATH_PREDS    <- here::here("preregistration", "predictions.csv")
OUT_DIR       <- here::here("results")

EXCLUDE_YEARS  <- c(2020, 2021)   # COVID-19 waves and lockdowns
MAX_ZERO_SHARE <- 0.30            # same cut as the Trends fallback rule
RAIN_SCALE     <- 10              # report rain per +10 percentage points of days
TET_HALF_WIDTH <- 7               # Tet window: first day of Tet +/- 7 days
FOOD_CATEGORY  <- 71              # Trends "Food & Drink" category id

# ---- Cluster labels (set by hand) ------------------------------------------
# The clustering step (Step 4) outputs numbered clusters only. Labels are given
# here, by hand, from each cluster's feature profile (median kcal, liquid %,
# serving temperature, sugar). The weather expectation and its source are kept
# in separate columns: labels describe WHAT a cluster is, not how we expect it
# to respond, so the label itself does not build in the hypothesis.
# NOTE: these expectations were written after the Ha Noi / HCMC results were
# seen, so the H3 test on those cities remains exploratory.
CLUSTER_COL <- "cluster_B"        # which clustering version to use (A, B or C)

CLUSTER_TAGS <- data.table::fread(text = '
cluster|label|profile|weather_expectation|reference
1|Light cold drinks|Liquid ~100%, ~36 kcal/100 g, mostly iced|Rain -, heat +|H3; Chen et al. (2026)
2|Hot soup-based dishes|Liquid ~60%, served ~75 C, ~72 kcal/100 g|Rain +, heat -|H3; Morakinyo et al. (2019): rain does not reliably cool, so any rain link may be behavioural
3|Sweet/milky drinks & desserts|High sugar, mostly cold, liquid ~90%|No clear direction|Leshem (2017): lower sweet preference in summer, but cold items may rise in heat
4|Savory solid food|Solid, ~198 kcal/100 g, high protein and sodium|Heat -|Chen et al. (2026): heat lowers protein and meat intake
5|Fruit & plain starch|Fruit, plain rice, boiled corn and sweet potato; low fat and sodium|No clear direction|Harvest timing may drive search (supply, not appetite)
', sep = "|")

REF_CLUSTER       <- "Savory solid food"     # only for estimation; results are vs average
SENS_DROP_CLUSTER <- "Fruit & plain starch"  # sensitivity: harvest-timing confound
GEO_TO_CITY    <- c("VN-HN" = "ha_noi", "VN-SG" = "ho_chi_minh")

# First day of Tet. Verify against an official calendar.
TET_DATES <- as.IDate(c("2016-02-08","2017-01-28","2018-02-16","2019-02-05",
                        "2020-01-25","2021-02-12","2022-02-01","2023-01-22",
                        "2024-02-10","2025-01-29"))

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)
norm_name <- function(x) stringi::stri_trans_nfc(trimws(tolower(x)))

# ---- 1. Trends ---------------------------------------------------------------
tr <- fread(PATH_TRENDS, encoding = "UTF-8")
tr[, city := GEO_TO_CITY[geo]]
tr[, `:=`(year = as.integer(substr(month, 1, 4)),
          cal_month = as.integer(substr(month, 6, 7)))]
tr[, period := fcase(year <= 2019, "2016-19", year <= 2021, "2020-21", default = "2022-25")]
# Sparse-series share is measured on the analysis years and then applied to
# every period, so all period comparisons use the same set of series.
zs <- tr[!year %in% EXCLUDE_YEARS, .(zero_share = mean(interest == 0)), by = .(dish, city)]
tr <- merge(tr, zs, by = c("dish", "city"))
tr[, y := log1p(interest)]

# ---- 2. Weather anomalies (normals from all years: COVID did not change weather)
wx <- fread(PATH_WEATHER)
wx[, cal_month := as.integer(substr(month, 6, 7))]
wx[, `:=`(
  rain_a = (heavy_rain_day_pct - mean(heavy_rain_day_pct)) / RAIN_SCALE,
  heat_a = apparent_temp_mean_c - mean(apparent_temp_mean_c),
  wet_a  = (rainy_day_pct - mean(rainy_day_pct)) / RAIN_SCALE,
  prcp_a = log1p(precip_mm_per_day) - mean(log1p(precip_mm_per_day))
), by = .(city, cal_month)]

# ---- 3. Tet: share of the month's days inside the Tet window -----------------
days <- data.table(d = seq(as.IDate("2016-01-01"), as.IDate("2025-12-31"), by = 1))
days[, in_win := sapply(d, function(x) any(abs(as.integer(x - TET_DATES)) <= TET_HALF_WIDTH))]
tet <- days[, .(tet_share = mean(in_win)), by = .(month = format(d, "%Y-%m"))]

# ---- 4. Clusters and panel -----------------------------------------------------
# Vietnamese `dish` is the join key with Trends; `dish_en` is for printing only.
cl <- fread(PATH_CLUSTERS, encoding = "UTF-8")
stopifnot(c("dish", "dish_en", CLUSTER_COL) %in% names(cl))
cl <- cl[, .(dish, dish_en, cluster = as.integer(get(CLUSTER_COL)))]

# Every cluster number must have exactly one label, and vice versa
unlabelled <- setdiff(unique(cl$cluster), CLUSTER_TAGS$cluster)
unused     <- setdiff(CLUSTER_TAGS$cluster, unique(cl$cluster))
if (length(unlabelled)) stop("No label for cluster(s): ", paste(unlabelled, collapse = ", "),
                             " in ", CLUSTER_COL, ". Check CLUSTER_TAGS.")
if (length(unused)) stop("Label(s) for cluster(s) not in ", CLUSTER_COL, ": ",
                         paste(unused, collapse = ", "), ". Check CLUSTER_TAGS.")
stopifnot(!anyDuplicated(CLUSTER_TAGS$label),
          REF_CLUSTER %in% CLUSTER_TAGS$label, SENS_DROP_CLUSTER %in% CLUSTER_TAGS$label)

cl <- merge(cl, CLUSTER_TAGS[, .(cluster, cluster_name = label)], by = "cluster")
fwrite(merge(CLUSTER_TAGS, cl[, .(n_dishes = .N, examples = paste(head(dish_en, 4), collapse = "; ")),
                              by = cluster], by = "cluster"),
       file.path(OUT_DIR, "h3_cluster_tags.csv"))

cl[, dish_key := norm_name(dish)]; tr[, dish_key := norm_name(dish)]
miss <- setdiff(unique(tr$dish_key), cl$dish_key)
if (length(miss)) warning("No cluster for: ", paste(miss, collapse = "; "))

panel <- merge(tr, cl[, .(dish_key, dish_en, cluster_name)], by = "dish_key")
panel <- merge(panel, wx[, .(city, month, rain_a, heat_a, wet_a, prcp_a)], by = c("city", "month"))
panel <- merge(panel, tet, by = "month", all.x = TRUE)
panel[, `:=`(dish_city = paste(dish, city, sep = "|"), city_ym = paste(city, month, sep = "|"))]
panel[, cluster_name := relevel(factor(cluster_name), ref = REF_CLUSTER)]

main <- panel[!year %in% EXCLUDE_YEARS & zero_share <= MAX_ZERO_SHARE]
fwrite(unique(panel[!year %in% EXCLUDE_YEARS & zero_share > MAX_ZERO_SHARE,
                    .(dish, dish_en, city, keyword, zero_share)]),
       file.path(OUT_DIR, "h3_dropped_sparse_series.csv"))
message(sprintf("Kept %d of %d dish-city series.", uniqueN(main$dish_city), uniqueN(panel$dish_city)))
fwrite(wx[!as.integer(substr(month, 1, 4)) %in% EXCLUDE_YEARS,
          .(cor_rain_heat = cor(rain_a, heat_a), sd_rain = sd(rain_a), sd_heat = sd(heat_a)), by = city],
       file.path(OUT_DIR, "h3_anomaly_summary.csv"))

# ---- 5. Model + contrast vs the average dish ------------------------------------
FE <- "dish_city^year + dish_city^cal_month + city_ym + dish_city[[tet_share]]"
VC <- ~ city_ym + dish

fit_contrast <- function(df, label, rain = "rain_a", heat = "heat_a") {
  f <- as.formula(sprintf("y ~ i(cluster_name, %s, ref = REF_CLUSTER) + i(cluster_name, %s, ref = REF_CLUSTER) | %s",
                          rain, heat, FE))
  m <- feols(f, data = df, cluster = VC)
  b <- coef(m); V <- vcov(m); nm <- names(b)
  n <- df[, uniqueN(dish_city), by = cluster_name]; setkey(n, cluster_name)
  cls <- sort(as.character(n$cluster_name)); wts <- n[cls]$V1 / sum(n$V1)
  dfree <- uniqueN(df$dish) - 1
  rbindlist(lapply(c(rain, heat), function(w) {
    L <- t(sapply(cls, function(k) as.numeric(nm == sprintf("cluster_name::%s:%s", k, w))))
    C <- L - matrix(wts %*% L, nrow(L), ncol(L), byrow = TRUE)
    est <- drop(C %*% b); se <- sqrt(diag(C %*% V %*% t(C)))
    data.table(model = label, weather = ifelse(w == heat, "heat", "rain"), cluster = cls,
               n_series = n[cls]$V1, pct = 100 * est,
               lo = 100 * (est - 1.96 * se), hi = 100 * (est + 1.96 * se),
               p = 2 * pt(abs(est / se), dfree, lower.tail = FALSE))
  }))
}

res <- rbindlist(list(
  fit_contrast(main, "all_cities"),
  fit_contrast(main[city == "ha_noi"], "ha_noi"),
  fit_contrast(main[city == "ho_chi_minh"], "ho_chi_minh"),
  # sensitivity
  fit_contrast(main, "sens_log_precip", rain = "prcp_a"),
  fit_contrast(main, "sens_wet_1mm", rain = "wet_a"),
  fit_contrast(panel[!year %in% EXCLUDE_YEARS & zero_share <= 0.20], "sens_zero_20"),
  fit_contrast(main[category == FOOD_CATEGORY], "sens_food_category_only"),
  # Fruit searches may follow harvest timing (supply), not appetite: check the
  # other clusters' results do not depend on it.
  fit_contrast(main[cluster_name != SENS_DROP_CLUSTER], "sens_no_fruit"),
  # stability across periods (2020-21 shown for comparison only)
  fit_contrast(panel[period == "2016-19" & zero_share <= MAX_ZERO_SHARE], "period_2016_19"),
  fit_contrast(panel[period == "2020-21" & zero_share <= MAX_ZERO_SHARE], "period_2020_21"),
  fit_contrast(panel[period == "2022-25" & zero_share <= MAX_ZERO_SHARE], "period_2022_25")
))
fwrite(res, file.path(OUT_DIR, "h3_cluster_vs_average.csv"))

# Joint tests: do clusters differ at all in their response?
m_both <- feols(as.formula(sprintf("y ~ i(cluster_name, rain_a, ref = REF_CLUSTER) + i(cluster_name, heat_a, ref = REF_CLUSTER) | %s", FE)),
                data = main, cluster = VC)
joint <- rbind(
  data.table(weather = "rain", as.data.table(wald(m_both, keep = "rain_a", print = FALSE))),
  data.table(weather = "heat", as.data.table(wald(m_both, keep = "heat_a", print = FALSE))))
fwrite(joint, file.path(OUT_DIR, "h3_joint_tests.csv"))

# ---- 6. Dish level: residuals after all fixed effects, then per-series slopes ----
m0 <- feols(as.formula(sprintf("y ~ 1 | %s", FE)), data = main)
main[obs(m0), e := resid(m0)]
dish_res <- main[!is.na(e), {
  fit <- lm(e ~ 0 + rain_a + heat_a, data = .SD[order(month)])
  ct <- coeftest(fit, vcov = NeweyWest(fit, lag = 3, prewhite = FALSE))
  list(weather = c("rain", "heat"), pct = 100 * ct[, 1], se = 100 * ct[, 2], p = ct[, 4])
}, by = .(dish, dish_en, city, cluster_name, keyword, category)]
dish_res[, q := p.adjust(p, method = "BH"), by = weather]
fwrite(dish_res, file.path(OUT_DIR, "h3_dish_coefficients.csv"))

# Do dish responses replicate across cities?
wide <- dcast(dish_res, dish + weather ~ city, value.var = "pct")
fwrite(wide[, .(r_cross_city = cor(ha_noi, ho_chi_minh, use = "complete.obs"), n = sum(complete.cases(.SD))),
            by = weather, .SDcols = c("ha_noi", "ho_chi_minh")],
       file.path(OUT_DIR, "h3_dish_cross_city.csv"))

# ---- 7. Compare with predictions, if a predictions file exists -------------------
if (file.exists(PATH_PREDS)) {
  pr <- fread(PATH_PREDS)  # cluster, weather, predicted_sign (+ / - / none), basis, date_written
  chk <- merge(res[model == "all_cities"], pr, by = c("cluster", "weather"), all.x = TRUE)
  chk[, observed_sign := fifelse(lo > 0, "+", fifelse(hi < 0, "-", "unclear"))]
  fwrite(chk, file.path(OUT_DIR, "h3_prediction_check.csv"))
}

# ---- 8. Figures ---------------------------------------------------------------
# Solid interval = 95% CI excludes zero; dashed = it does not (not significant).
WEATHER_LABELS <- c(rain = sprintf("Heavy-rain days (>= 10 mm), +%d pp", RAIN_SCALE),
                    heat = "Apparent temperature, +1 \u00b0C")
SAMPLE_COLOURS <- c(
  "All cities"                                   = "#1CAE7A",
  "Hà Nội (humid subtropical, cool winter)"      = "#2A77D8",
  "Hồ Chí Minh City (tropical, hot year-round)"  = "#E8622C"
)
# Place each sample a little above/below its row so intervals and points line up
dodge_y <- function(d, row_col, n_offsets) {
  d[, row := as.numeric(factor(get(row_col)))]
  d[, y := row + (as.numeric(sample) - (n_offsets + 1) / 2) * -0.22]
  d
}
sig_lines <- scale_linetype_manual(values = c("TRUE" = "solid", "FALSE" = "22"),
                                   labels = c("TRUE" = "95% CI excludes 0", "FALSE" = "Not significant"),
                                   name = NULL)

CAPTION_SIZE <- 7      
CAPTION_WRAP <- list(cluster = 150, dish = 70)  
LABEL_MARGIN <- 150    

SAMPLE_SHAPES <- setNames(c(16, 17, 15), names(SAMPLE_COLOURS))  # circle, triangle, square

# caption: one string per line; long lines are wrapped to `width` characters
make_caption <- function(lines, width) {
  paste(vapply(lines, function(x) paste(strwrap(x, width), collapse = "\n"), ""),
        collapse = "\n")
}

theme_paper <- function() {
  theme_minimal(base_size = 7) +
    theme(
      legend.position       = "bottom",
      legend.box            = "vertical",
      legend.box.just       = "left",
      legend.box.spacing = unit(1, "pt"),
      legend.spacing.y   = unit(0, "pt"),
      legend.box.margin     = margin(0,0,0,0),
      legend.text = element_text(size = 6),
      panel.grid.minor      = element_blank(),
      panel.border          = element_rect(colour = "grey60", fill = NA, linewidth = 0.4),  # panel border
      plot.background       = element_rect(colour = "grey20", fill = "white", linewidth = 0.6),  # chart border
      plot.caption          = element_text(size = CAPTION_SIZE, hjust = 0, colour = "grey30", lineheight = 0.95),
      plot.caption.position = "plot"
    )
}
city_guides <- guides(colour = guide_legend(nrow = 1, order = 1),
                      shape  = guide_legend(nrow = 1, order = 1))

# 8a. Cluster effects
pd <- res[model %in% c("all_cities", "ha_noi", "ho_chi_minh")]
pd[, sample := factor(model, c("all_cities", "ha_noi", "ho_chi_minh"), names(SAMPLE_COLOURS))]
pd[, weather := factor(WEATHER_LABELS[weather], WEATHER_LABELS)]
pd[, sig := factor(lo > 0 | hi < 0, levels = c(TRUE, FALSE))]
pd <- dodge_y(pd, "cluster", 3)
rows_a <- levels(factor(pd$cluster))

cap_a <- make_caption(c(
  "Estimates are % differences in search interest relative to the average dish in the same city and month, per +10 pp heavy-rain days (>= 10 mm) and per +1 \u00B0C apparent temperature.",
  "95% CIs; SEs clustered by city-month and dish.",
  "Sample period: 2016-2019 and 2022-2025."
), CAPTION_WRAP$cluster)

p <- ggplot(pd, aes(pct, y, colour = sample, shape = sample)) +
  geom_vline(xintercept = 0, colour = "grey55", linewidth = 0.3) +
  geom_linerange(aes(xmin = lo, xmax = hi, linetype = sig), linewidth = 0.6) +
  geom_point(size = 2) +
  scale_y_continuous(breaks = seq_along(rows_a), labels = rows_a, expand = expansion(add = 0.5)) +
  facet_wrap(~weather, scales = "free_x") +
  scale_colour_manual(values = SAMPLE_COLOURS) +
  scale_shape_manual(values = SAMPLE_SHAPES) + sig_lines + city_guides +
  labs(x = "Search interest vs. the average dish in the same city and month (%)", y = NULL,
       colour = NULL, shape = NULL, caption = cap_a) +
  theme_paper()
ggsave(file.path(OUT_DIR, "h3_cluster_effects.png"), p, width = 8, height = 4.6, dpi = 300, bg = "white")

# 8b. Noticeable dishes (selection rule unchanged)
dish_res[, `:=`(lo = pct - 1.96 * se, hi = pct + 1.96 * se)]
wide_p <- dcast(dish_res, dish_en + weather ~ city, value.var = c("pct", "p"))
rep_both <- wide_p[p_ha_noi < 0.10 & p_ho_chi_minh < 0.10 &
                     sign(pct_ha_noi) == sign(pct_ho_chi_minh), .(dish_en, weather)]
by_fdr   <- unique(dish_res[q < 0.10, .(dish_en, weather)])
picked   <- unique(rbind(rep_both, by_fdr))
fwrite(picked, file.path(OUT_DIR, "h3_dishes_selected.csv"))

if (nrow(picked)) {
  dd <- merge(dish_res, picked, by = c("dish_en", "weather"))
  dd[, sample := factor(fifelse(city == "ha_noi", names(SAMPLE_COLOURS)[2], names(SAMPLE_COLOURS)[3]),
                        names(SAMPLE_COLOURS)[2:3])]
  dd[, sig := factor(lo > 0 | hi < 0, levels = c(TRUE, FALSE))]
  dd[, flag := fifelse(q < 0.10, "*", "")]
  # wrap long dish labels so the left margin can stay narrow
  dd[, label := vapply(sprintf("%s (%s)", dish_en, cluster_name),
                       function(x) paste(strwrap(x, 34), collapse = "\n"), "")]
  dd[, weather := factor(WEATHER_LABELS[weather], WEATHER_LABELS)]
  ord <- dd[, .(m = mean(pct)), by = .(weather, label)][order(weather, m)]
  ord[, row := seq_len(.N), by = weather]
  dd <- merge(dd, ord[, .(weather, label, row)], by = c("weather", "label"))
  dd[, y := row + (as.numeric(sample) - 1.5) * -0.25]
  lab_map <- ord[, .(row, label, weather)]
  
  cap_b <- make_caption(c(
    "Shown: dishes with q < 0.10 (Benjamini-Hochberg) in either city (*), or p < 0.10 in both cities with the same sign.",
    "Estimates are % differences in search interest relative to the average dish in the same city and month.",
    "95% CIs, Newey-West SEs."
  ), CAPTION_WRAP$dish)
  
  p2 <- ggplot(dd, aes(pct, y, colour = sample, shape = sample)) +
    geom_vline(xintercept = 0, colour = "grey55", linewidth = 0.3) +
    geom_linerange(aes(xmin = lo, xmax = hi, linetype = sig), linewidth = 0.6) +
    geom_point(size = 2) +
    geom_text(aes(x = hi, label = flag), hjust = -0.6, vjust = 0.75, size = 3.5, show.legend = FALSE) +
    geom_text(data = lab_map, aes(x = -Inf, y = row, label = label), inherit.aes = FALSE,
              hjust = 1.02, size = 3.2, colour = "grey25", lineheight = 0.9) +
    coord_cartesian(clip = "off") +
    scale_y_continuous(breaks = NULL, expand = expansion(add = 0.5)) +
    facet_wrap(~weather, scales = "free", ncol = 1) +
    scale_colour_manual(values = SAMPLE_COLOURS[2:3]) +
    scale_shape_manual(values = SAMPLE_SHAPES[2:3]) + sig_lines + city_guides +
    labs(x = "Search interest vs. the average dish in the same city and month (%)", y = NULL,
         colour = NULL, shape = NULL, caption = cap_b) +
    theme_paper() +
    theme(plot.margin = margin(8, 10, 8, LABEL_MARGIN))
  ggsave(file.path(OUT_DIR, "h3_dish_effects.png"), p2,
         width = 7.5, height = 2.4 + 0.45 * nrow(picked), dpi = 300, bg = "white")
}
message("Done.")