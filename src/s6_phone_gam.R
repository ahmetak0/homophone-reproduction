# Step 6 (paper Sec. 3.2): GAMs on phone-logit trajectories, one per segment per pair.
# baseline: one smooth of normalized time
# target  : one smooth of time per homophone (word identity)
# both    : duration + time x duration interaction, random effects for audio
#           source (speaker), preceding word, following word; pause indicators.
# Delta AIC = AIC(baseline) - AIC(target)  (higher = stronger word effect)
# The two models differ in fixed effects (word), so they are fitted by maximum likelihood
# (method = "ML"); REML scores are not comparable across fixed-effect structures.
# Usage: Rscript s6_phone_gam.R [ML|fREML]   (default ML; fREML only as a fast check)
suppressMessages(library(mgcv))
args <- commandArgs(trailingOnly = TRUE)
METHOD <- if (length(args) >= 1) args[1] else "ML"
fit <- function(f, x) if (METHOD == "ML") bam(f, data = x, method = "ML", nthreads = 1) else
  bam(f, data = x, method = "fREML", discrete = TRUE, nthreads = 2)
OUT <- if (METHOD == "ML") "results/phone_gam_daic.csv" else "results/phone_gam_daic_fREML.csv"
d <- read.csv("data/phone_logits_long.csv", stringsAsFactors = TRUE)
for (v in c("word", "spk", "pw", "nw", "pair", "segment")) d[[v]] <- factor(d[[v]])
d$pre_pause <- factor(d$pre_pause); d$post_pause <- factor(d$post_pause)

res <- list(); preds <- list()
for (p in levels(d$pair)) for (s in levels(droplevels(d$segment[d$pair == p]))) {
  x <- droplevels(subset(d, pair == p & segment == s))
  t0 <- Sys.time()
  # pause indicators enter only when they vary in this subset (else no contrast)
mk_common <- function(x) {
  f <- "s(dur, k=5) + ti(time, dur, k=c(5,5)) + s(spk, bs='re') + s(pw, bs='re') + s(nw, bs='re')"
  for (v in c("pre_pause", "post_pause")) if (nlevels(droplevels(x[[v]])) > 1) f <- paste(f, "+", v)
  f
}
  common <- mk_common(x)
  f0 <- as.formula(paste("logit ~ s(time, k=10) +", common))
  f1 <- as.formula(paste("logit ~ word + s(time, by=word, k=10) +", common))
  m0 <- fit(f0, x)
  m1 <- fit(f1, x)
  dAIC <- AIC(m0) - AIC(m1)
  res[[length(res) + 1]] <- data.frame(pair = p, segment = s, dAIC = dAIC, n = nrow(x))
  # predicted smooths (fixed effects only), median duration, no pauses
  g <- expand.grid(time = seq(min(x$time), max(x$time), length = 60), word = levels(x$word))
  g$dur <- median(x$dur); g$spk <- levels(x$spk)[1]; g$pw <- levels(x$pw)[1]; g$nw <- levels(x$nw)[1]
  g$pre_pause <- factor("0", levels = levels(x$pre_pause)); g$post_pause <- factor("0", levels = levels(x$post_pause))
  pr <- predict(m1, g, se.fit = TRUE, exclude = c("s(spk)", "s(pw)", "s(nw)"))
  preds[[length(preds) + 1]] <- data.frame(pair = p, segment = s, time = g$time, word = g$word,
                                            fit = pr$fit, se = pr$se.fit)
  cat(sprintf("%-18s %-4s dAIC = %7.2f  (%.0fs)\n", p, s, dAIC, as.numeric(Sys.time() - t0, units = "secs")))
  flush.console()
}
res <- do.call(rbind, res)
write.csv(res, OUT, row.names = FALSE)
if (METHOD == "ML") write.csv(do.call(rbind, preds), "results/phone_gam_preds.csv", row.names = FALSE)
cat("method:", METHOD, "\n")
pm <- aggregate(dAIC ~ pair, res, mean)
cat(sprintf("\nMEAN dAIC over segment models = %.2f (SE %.2f); models = %d\n",
            mean(res$dAIC), sd(res$dAIC) / sqrt(nrow(res)), nrow(res)))
cat(sprintf("largest pair: %s (%.2f) | smallest pair: %s (%.2f)\n",
            pm$pair[which.max(pm$dAIC)], max(pm$dAIC), pm$pair[which.min(pm$dAIC)], min(pm$dAIC)))
pp <- aggregate(dAIC ~ pair, res, max)
cat(sprintf("pairs with >= 1 segment dAIC > 0: %d / %d\n", sum(pp$dAIC > 0), nrow(pp)))
