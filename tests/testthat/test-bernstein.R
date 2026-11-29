# Independent reference implementation of the Bernstein CRF estimator (the
# original R code), given the copula grid `Chat` with dimnames 0:m.
reference_bernstein_crf <- function(s1, s2, m, tau1, tau2, Chat) {
  w1 <- (s1 - tau1) / (1 - tau1)
  w2 <- (s2 - tau2) / (1 - tau2)
  sums <- numeric(4)
  for (k in 0:m) {
    for (l in 0:m) {
      pmk <- choose(m, k) * w1^k * (1 - w1)^(m - k)
      pml <- choose(m, l) * w2^l * (1 - w2)^(m - l)
      pmk_acc <- pmk * (k - m * w1) / (w1 * (1 - w1))
      pml_acc <- pml * (l - m * w2) / (w2 * (1 - w2))
      chat <- Chat[as.character(k), as.character(l)]
      sums <- sums + chat * c(pmk * pml, pmk_acc * pml, pmk * pml_acc, pmk_acc * pml_acc)
    }
  }
  sums[1] * sums[4] / (sums[2] * sums[3])
}

# Survival copula on the Bernstein grid, following its definition: the share
# of subjects surviving the grid quantiles of both margins, inverse probability
# of censoring weighted.
reference_copula <- function(time1, time2, km1, km2, kmc, m, max_c) {
  tau1 <- min(km1$surv)
  tau2 <- min(km2$surv)
  quantile_time <- function(km, f) {
    hit <- which(km$surv <= f)
    if (length(hit) == 0) max(km$time) else km$time[min(hit)]
  }
  censoring_survival <- function(t) {
    if (t > max_c) return(0)
    if (t < min(kmc$time)) return(1)
    kmc$surv[max(which(kmc$time <= t))]
  }
  grid <- 0:m / m
  inv1 <- vapply(tau1 + (1 - tau1) * grid, quantile_time, numeric(1), km = km1)
  inv2 <- vapply(tau2 + (1 - tau2) * grid, quantile_time, numeric(1), km = km2)
  out <- outer(seq_along(inv1), seq_along(inv2), Vectorize(function(k, l) {
    G <- censoring_survival(max(inv1[k], inv2[l]))
    if (G <= 1e-10) return(0)
    sum(time1 > inv1[k] & time2 > inv2[l]) / (length(time1) * G)
  }))
  dimnames(out) <- list(as.character(0:m), as.character(0:m))
  out
}

univariate_data <- function(n = 80, seed = 21) {
  set.seed(seed)
  T1 <- rexp(n)
  T2 <- rexp(n)
  C <- rexp(n, 0.3)
  biSurv(pmin(T1, C), pmin(T2, C), event1 = T1 <= C, event2 = T2 <= C)
}

test_that("Bernstein fits reproduce the reference estimator", {
  y <- univariate_data()
  expect_true(y@univariate)
  m <- 6
  f <- fit(y, method = "bernstein", control = list(m = m), progress = FALSE)

  d <- y@data
  km1 <- survival::survfit(survival::Surv(d[, "time1"], d[, "event1"]) ~ 1)
  km2 <- survival::survfit(survival::Surv(d[, "time2"], d[, "event2"]) ~ 1)
  kmc <- survival::survfit(survival::Surv(d[, "timec"], d[, "eventc"]) ~ 1)
  Chat <- reference_copula(d[, "time1"], d[, "time2"], km1, km2, kmc, m, max(d[, "timec"]))
  expect_equal(unname(f@copula), unname(Chat))

  new_data <- data.frame(t1 = c(0.2, 0.5, 1), t2 = c(0.6, 0.3, 0.8))
  surv_at <- function(km, t) {
    s <- summary(km, times = sort(t), extend = TRUE)$surv
    s[order(order(t))]
  }
  expected <- mapply(
    reference_bernstein_crf,
    s1 = surv_at(km1, new_data$t1),
    s2 = surv_at(km2, new_data$t2),
    MoreArgs = list(m = m, tau1 = min(km1$surv), tau2 = min(km2$surv), Chat = Chat)
  )

  expect_equal(predict(f, new_data = new_data, log = FALSE)$.pred, expected)
  expect_equal(predict(f, new_data = new_data)$.pred, log(expected))
  expect_length(fitted(f), nrow(d))
  expect_output(print(f), "order m = 6")
})

test_that("Bernstein requires univariately censored data", {
  # Margin 1 censored at 1.5, while the observed time of margin 2 is later
  y <- biSurv(c(1.5, 0.4, 0.8), c(2, 0.6, 0.3), event1 = c(0, 1, 1))
  expect_false(y@univariate)
  expect_error(fit(y, method = "bernstein", progress = FALSE), "univariate")
})

test_that("univariate censoring requires censored and event times to be consistent", {
  # Subject 1 censored in both margins at 2; subject 2 censored in margin 1 at
  # 1.5 after its event in margin 2
  expect_true(biSurv(c(2, 1.5, 0.3), c(2, 0.7, 0.9), event1 = c(0, 0, 1), event2 = c(0, 1, 1))@univariate)
  # Both margins censored at different times
  expect_false(biSurv(c(2, 1.5), c(2.5, 0.7), event1 = c(0, 1), event2 = c(0, 1))@univariate)
  # No censoring at all
  expect_true(biSurv(c(1, 2), c(3, 4))@univariate)
})

test_that("CRFbern validates its marginal Kaplan-Meier estimates", {
  km <- survival::survfit(survival::Surv(c(1, 2, 3), c(1, 1, 0)) ~ 1)
  args <- list(
    method.args = list(m = 2L), tau = c(0.1, 0.1),
    copula = diag(3), time = cbind(c(1, 2, 3), c(2, 3, 4)), call = quote(f())
  )
  expect_error(
    do.call(CRFparallel:::CRFbern, c(args, list(marginal_km = list(km, km))), quote = TRUE),
    "exactly 3"
  )
  expect_error(
    do.call(CRFparallel:::CRFbern, c(args, list(marginal_km = list(km, km, 1))), quote = TRUE),
    "survfit"
  )
  expect_s3_class(
    do.call(CRFparallel:::CRFbern, c(args, list(marginal_km = list(km, km, km))), quote = TRUE),
    "CRFparallel::CRFbern"
  )
})
