# Step 8 (paper Sec. 3.3, Fig. 3): does semantic discriminability (CE logit)
# predict acoustic discriminability (spectral logit)?
# scaled-t residuals; smooths for CE logit, duration, word frequency;
# tensor product for preceding/following word probabilities; pause indicators.
suppressMessages(library(mgcv))
d <- read.csv("data/spectral_ce_logits.csv")
d$pre_pause <- factor(d$pre_pause); d$post_pause <- factor(d$post_pause)
m <- gam(spectral_logit ~ s(ce_logit) + s(dur) + s(logfreq, k = 6) + te(p_prev, p_next) +
           pre_pause + post_pause, data = d, family = scat(), method = "REML")
sink("results/ce_gam_summary.txt"); print(summary(m)); sink()
print(summary(m)$s.table)
# simple check of direction: linear-only version
m_lin <- gam(spectral_logit ~ ce_logit + s(dur) + s(logfreq, k = 6) + te(p_prev, p_next) +
               pre_pause + post_pause, data = d, family = scat(), method = "REML")
cat(sprintf("linear CE slope = %.4f (p = %.3g)\n",
            coef(m_lin)["ce_logit"], summary(m_lin)$p.table["ce_logit", 4]))
# partial effects for plotting
mk <- function(v, grid) {
  nd <- data.frame(ce_logit = median(d$ce_logit), dur = median(d$dur), logfreq = median(d$logfreq),
                   p_prev = median(d$p_prev), p_next = median(d$p_next),
                   pre_pause = factor("0", levels(d$pre_pause)), post_pause = factor("0", levels(d$post_pause)))
  nd <- nd[rep(1, length(grid)), ]; nd[[v]] <- grid
  p <- predict(m, nd, type = "terms", se.fit = TRUE)
  term <- grep(paste0("^s\\(", v, "\\)"), colnames(p$fit))
  data.frame(var = v, x = grid, fit = p$fit[, term], se = p$se.fit[, term])
}
q <- function(v) seq(quantile(d[[v]], .02), quantile(d[[v]], .98), length = 80)
pe <- rbind(mk("ce_logit", q("ce_logit")), mk("dur", q("dur")), mk("logfreq", q("logfreq")))
write.csv(pe, "results/ce_gam_partial.csv", row.names = FALSE)
# te(p_prev, p_next) surface
gx <- expand.grid(p_prev = seq(quantile(d$p_prev, .02), quantile(d$p_prev, .98), length = 40),
                  p_next = seq(quantile(d$p_next, .02), quantile(d$p_next, .98), length = 40))
gx$ce_logit <- median(d$ce_logit); gx$dur <- median(d$dur); gx$logfreq <- median(d$logfreq)
gx$pre_pause <- factor("0", levels(d$pre_pause)); gx$post_pause <- factor("0", levels(d$post_pause))
pt <- predict(m, gx, type = "terms")
gx$fit <- pt[, grep("^te\\(", colnames(pt))]
write.csv(gx[, c("p_prev", "p_next", "fit")], "results/ce_gam_te.csv", row.names = FALSE)
