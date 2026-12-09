# Step 6c: (1) ML vs fREML Delta AIC agreement on real labels;
# (2) permutation tests of the word effect, at two levels:
#   GLOBAL : statistic = mean Delta AIC over all segment models. Each permutation round
#            (same shuffled labels for all segments of a pair) gives one null mean.
#            Exact permutation p = (1 + #{null mean >= real mean}) / (N + 1).
#   SEGMENT: empirical p per model (resolution 1/(N+1), uncorrected), plus an approximate
#            p from a normal fit to that model's N null values, BH-FDR corrected over models.
#            With N = 20 the empirical p cannot go below 0.048, which is too coarse for FDR
#            over 90 tests -> the normal approximation is reported as approximate.
ml <- read.csv("results/phone_gam_daic.csv")
fr <- read.csv("results/phone_gam_daic_fREML.csv")
pm <- read.csv("results/phone_gam_daic_perm.csv")
m <- merge(ml, fr, by = c("pair", "segment"), suffixes = c(".ML", ".fREML"))
cat(sprintf("ML vs fREML (real labels, %d models): r = %.4f, mean |diff| = %.2f, max |diff| = %.2f\n",
            nrow(m), cor(m$dAIC.ML, m$dAIC.fREML), mean(abs(m$dAIC.ML - m$dAIC.fREML)),
            max(abs(m$dAIC.ML - m$dAIC.fREML))))
N <- max(pm$perm)

# GLOBAL
null_means <- tapply(pm$dAIC, pm$perm, mean)
real_mean <- mean(ml$dAIC)
p_glob <- (1 + sum(null_means >= real_mean)) / (N + 1)
cat(sprintf("\nGLOBAL: real mean dAIC (ML) = %.2f | null means over %d rounds: mean %.2f, max %.2f | p = %.3f\n",
            real_mean, N, mean(null_means), max(null_means), p_glob))

# SEGMENT
key <- paste(ml$pair, ml$segment); pk <- paste(pm$pair, pm$segment)
for (i in seq_len(nrow(ml))) {
  nl <- pm$dAIC[pk == key[i]]
  ml$null_mean[i] <- mean(nl); ml$null_sd[i] <- sd(nl); ml$null_max[i] <- max(nl)
  ml$p_emp[i] <- (1 + sum(nl >= ml$dAIC[i])) / (length(nl) + 1)
  ml$z[i] <- (ml$dAIC[i] - mean(nl)) / sd(nl)
}
ml$p_norm <- pnorm(ml$z, lower.tail = FALSE)
ml$q_norm <- p.adjust(ml$p_norm, "BH")
write.csv(ml, "results/phone_gam_daic_tested.csv", row.names = FALSE)
pp <- aggregate(cbind(sig = q_norm < .05) ~ pair, ml, any)
cat(sprintf("SEGMENT: null mean dAIC (all fits) = %.2f\n", mean(pm$dAIC)))
cat(sprintf("  real > all %d permutations (p_emp = %.3f): %d / %d models\n", N, 1 / (N + 1),
            sum(ml$p_emp == 1 / (N + 1)), nrow(ml)))
cat(sprintf("  normal-approx. BH-FDR q < .05: %d / %d models (%.0f%%); pairs with >= 1: %d / %d\n",
            sum(ml$q_norm < .05), nrow(ml), 100 * mean(ml$q_norm < .05), sum(pp$sig), nrow(pp)))
cat(sprintf("  paper criterion dAIC > 0: %d / %d models\n", sum(ml$dAIC > 0), nrow(ml)))
