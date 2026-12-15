# 05_brms_models.R  --  Thamno-2026 / Keitt analysis (2026-12-14)
#
# Keitt's hierarchical model, S_ijk = b0 + b_k genus_k + b_jk species_jk + e_ijk, fit in brms.
# READING USED HERE (Jason: confirm with Dr. Keitt):
#   S = the per-species standardized effect of resistance distance on song distance
#       (from 04_species_mrm.py: slope of z(song) ~ z(resistance), BirdNET Euclidean, R_MAX 1000),
#   with a genus effect and a species-within-genus effect; each S carries its jackknife SE as
#   known measurement error (a phylogenetically nested random-effects meta-analysis):
#
#     M1:  S_resist         | se(se_resist)         ~ 1 + (1 | genus) + (1 | genus:species)
#     M2:  S_resist_partial | se(se_resist_partial) ~ 1 + (1 | genus) + (1 | genus:species)
#          (resistance effect after removing geographic distance)
#     M3:  as M1 with the R_MAX 100 raster (sensitivity)
#
#   Pairwise version (one row per pair of recordings of a species; z-scores within species):
#     M4:  song_z ~ resist_z + (1 + resist_z || genus/species) + (1 | mm(rec_a, rec_b))
#          ("||" = intercept and slope uncorrelated. FIX 2026-12-14: the correlated version "|" segfaults
#          at the start of sampling in this rstan 2.32.7 / conda-forge build (any model with a random-slope
#          correlation does, tested on toy data); the meta-models M1-M3 are unaffected.)
#          The multi-membership term (1 | mm(rec_a, rec_b)) gives each recording a random effect
#          shared by all pairs it is in (MLPE; Clarke et al. 2002), so pairs are not treated as
#          independent. At most 20 recordings per species (see 04_species_mrm.py) to keep it tractable.
#
# Priors (weakly informative on the standardized scale): intercept / slope normal(0, 0.5);
# group SDs half-student_t(3, 0, 0.25); residual sigma (M4) half-student_t(3, 0, 1).
# Sampler: rstan (cmdstanr not installed), 4 chains (M1-M3) / 2 chains x 3000 iter (M4).
#
# Inputs:  OUT/models/species_mrm.csv, OUT/models/pairs_for_brms.csv
# Outputs: OUT/brms/  *_summary.txt, *_fixed.csv, *_ranef_species.csv, convergence.csv,
#          priors.txt, sessionInfo.txt, *.rds (fitted models)

suppressPackageStartupMessages({library(brms); library(data.table)})
args <- commandArgs(trailingOnly = TRUE)
OUT <- Sys.getenv("THAMNO_OUT", "../output/run_2026-12-14")
RUN_PAIRWISE <- !("--no-pairwise" %in% args)
RUN_META <- !("--only-pairwise" %in% args)
if (file.exists(file.path(OUT, "CLOUD_RUN.txt"))) stop("THAMNO_OUT points at the cloud run folder; set a new one")
dir.create(file.path(OUT, "brms"), showWarnings = FALSE, recursive = TRUE)
o <- function(...) file.path(OUT, "brms", ...)
options(mc.cores = 2)
set.seed(1)

tab <- fread(file.path(OUT, "models", "species_mrm.csv"))
pri_meta <- c(prior(normal(0, 0.5), class = Intercept),
              prior(student_t(3, 0, 0.25), class = sd))

conv <- list()
report <- function(fit, name) {
  s <- summary(fit)
  capture.output(print(s), file = o(paste0(name, "_summary.txt")))
  fx <- as.data.frame(s$fixed); fx$term <- rownames(fx)
  fwrite(fx, o(paste0(name, "_fixed.csv")))
  rh <- rhat(fit); ne <- neff_ratio(fit)
  np <- nuts_params(fit); div <- sum(np$Value[np$Parameter == "divergent__"])
  conv[[name]] <<- data.table(model = name, max_rhat = max(rh, na.rm = TRUE),
                              min_bulk_ess = min(c(s$fixed$Bulk_ESS, unlist(lapply(s$random, function(r) r$Bulk_ESS)))),
                              min_tail_ess = min(c(s$fixed$Tail_ESS, unlist(lapply(s$random, function(r) r$Tail_ESS)))),
                              min_neff_ratio = min(ne, na.rm = TRUE), divergences = div,
                              n_obs = nobs(fit))
  # posterior probability that the overall effect is > 0
  dr <- as_draws_df(fit)
  b <- if ("b_resist_z" %in% names(dr)) dr$b_resist_z else dr$b_Intercept
  conv[[name]]$p_effect_gt_0 <<- mean(b > 0)
  fwrite(conv[[name]], o(paste0("convergence_", name, ".csv")))
  saveRDS(fit, o(paste0(name, ".rds")))
  print(s)
}

meta_fit <- function(d, yvar, sevar, name) {
  d <- copy(d); d[, y := get(yvar)]; d[, se := get(sevar)]
  f <- bf(y | se(se) ~ 1 + (1 | genus) + (1 | genus:species))
  fit <- brm(f, data = d, prior = pri_meta, chains = 4, iter = 4000, warmup = 2000,
             control = list(adapt_delta = 0.995, max_treedepth = 12), seed = 1, refresh = 0,
             backend = "rstan")
  report(fit, name)
  # species-level posterior means of S (shrunken estimates)
  nd <- unique(d[, .(genus, species)])
  ep <- fitted(fit, newdata = nd[, se := 0], re_formula = NULL)
  fwrite(cbind(nd[, .(genus, species)], raw = d$y[match(nd$species, d$species)], ep),
         o(paste0(name, "_species_estimates.csv")))
  gp <- coef(fit)$genus[, , "Intercept"]
  fwrite(data.table(genus = rownames(gp), gp), o(paste0(name, "_genus_estimates.csv")))
  fit
}

main <- tab[song_metric == "euclid" & raster == "R1000"]
r100 <- tab[song_metric == "euclid" & raster == "R100"]
if (RUN_META) {
  m1 <- meta_fit(main, "S_resist", "se_resist", "M1_S_resist_R1000")
  m2 <- meta_fit(main, "S_resist_partial", "se_resist_partial", "M2_S_resist_partial_R1000")
  m3 <- meta_fit(r100, "S_resist", "se_resist", "M3_S_resist_R100")
  capture.output(prior_summary(m1), file = o("priors.txt"))
}

if (RUN_PAIRWISE) {
  pr <- fread(file.path(OUT, "models", "pairs_for_brms.csv"))
  pr[, `:=`(rec_a = factor(rec_a), rec_b = factor(rec_b))]
  pri_pair <- c(prior(normal(0, 0.5), class = Intercept), prior(normal(0, 0.5), class = b),
                prior(student_t(3, 0, 0.25), class = sd), prior(student_t(3, 0, 1), class = sigma))
  t0 <- Sys.time()
  m4 <- brm(song_z ~ resist_z + (1 + resist_z || genus/species) + (1 | mm(rec_a, rec_b)),
            data = pr, prior = pri_pair, chains = 2, iter = 3000, warmup = 1500,
            control = list(adapt_delta = 0.99, max_treedepth = 12),   # attempt 1 (1500 iter, adapt_delta 0.9): Rhat 1.04, bulk ESS 68, 11 divergences seed = 1, refresh = 100, backend = "rstan",
            cores = 1)   # FIX 2026-12-14: 2 parallel chains died ("parallel jobs did not deliver results", likely memory); run chains in sequence
  cat("M4 sampling time (min):", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
  report(m4, "M4_pairwise_R1000")
  sl <- coef(m4)$`genus:species`[, , "resist_z"]
  fwrite(data.table(species = rownames(sl), sl), o("M4_pairwise_R1000_species_slopes.csv"))
  capture.output(prior_summary(m4), file = o("priors.txt"), append = TRUE)
}

fwrite(rbindlist(lapply(list.files(o(), "^convergence_.*csv$", full.names = TRUE), fread), fill = TRUE),
       o("convergence.csv"))
capture.output(sessionInfo(), file = o("sessionInfo.txt"))
cat("done\n")
