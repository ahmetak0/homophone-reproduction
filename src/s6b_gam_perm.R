# Step 6b (our addition): permutation null distribution of Delta AIC, PER SEGMENT MODEL.
# For each pair, word labels are shuffled across tokens (a token's whole trajectory keeps
# one label) N_PERM times; for every segment the baseline and target GAMs are refitted on
# each shuffle. This gives each of the 90 segment models its own null distribution and a
# permutation p-value  p = (1 + #{null >= real}) / (N_PERM + 1), corrected for 90 tests
# with Benjamini-Hochberg (FDR).
#
# Fitting: fREML + discrete (fast). This is justified because on the REAL labels the
# fREML Delta AIC agrees with the ML Delta AIC (checked over all 90 models, see
# s6c_compare.R); an ML null would take ~15 h on 2 CPUs.
# Usage: Rscript s6b_gam_perm.R [N_PERM]   (default 20)
suppressMessages(library(mgcv))
set.seed(1)
N_PERM <- as.integer(commandArgs(trailingOnly = TRUE)[1]); if (is.na(N_PERM)) N_PERM <- 20
d <- read.csv("data/phone_logits_long.csv", stringsAsFactors = TRUE)
for (v in c("spk", "pw", "nw", "pair", "segment")) d[[v]] <- factor(d[[v]])
d$pre_pause <- factor(d$pre_pause); d$post_pause <- factor(d$post_pause)
mk_common <- function(x) {
  f <- "s(dur, k=5) + ti(time, dur, k=c(5,5)) + s(spk, bs='re') + s(pw, bs='re') + s(nw, bs='re')"
  for (v in c("pre_pause", "post_pause")) if (nlevels(droplevels(x[[v]])) > 1) f <- paste(f, "+", v)
  f
}
fitd <- function(x) {
  common <- mk_common(x)
  m0 <- bam(as.formula(paste("logit ~ s(time, k=10) +", common)), data = x, method = "fREML", discrete = TRUE, nthreads = 2)
  m1 <- bam(as.formula(paste("logit ~ word + s(time, by=word, k=10) +", common)), data = x, method = "fREML", discrete = TRUE, nthreads = 2)
  AIC(m0) - AIC(m1)
}

res <- list(); t0 <- Sys.time()
for (p in levels(d$pair)) {
  xp <- droplevels(subset(d, pair == p))
  tok <- unique(xp[, c("tok_id", "word")])
  labs <- lapply(seq_len(N_PERM), function(r) setNames(sample(as.character(tok$word)), tok$tok_id))
  for (s in levels(xp$segment)) {
    x <- droplevels(subset(xp, segment == s))
    for (r in seq_len(N_PERM)) {
      x$word <- factor(labs[[r]][as.character(x$tok_id)])
      res[[length(res) + 1]] <- data.frame(pair = p, segment = s, perm = r, dAIC = fitd(x))
    }
  }
  cat(sprintf("%-18s done (%.0f min)\n", p, as.numeric(Sys.time() - t0, units = "mins"))); flush.console()
}
res <- do.call(rbind, res)
write.csv(res, "results/phone_gam_daic_perm.csv", row.names = FALSE)
cat(sprintf("\n%d permutations x %d segment models = %d null fits\n", N_PERM,
            nrow(unique(res[, c("pair", "segment")])), nrow(res)))
