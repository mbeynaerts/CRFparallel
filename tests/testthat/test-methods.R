spline_fit <- function(jackknife = TRUE) {
  i <- seq_len(30)
  y <- biSurv(i / 15, ((i * 7) %% 31) / 15)
  suppressWarnings(fit(
    y, method = "spline", control = list(dim = 5),
    fs.control = list(maxiter = 4), progress = FALSE, jackknife = jackknife
  ))
}

test_that("spline fits warn when the Fellner-Schall method does not converge", {
  i <- seq_len(30)
  y <- biSurv(i / 15, ((i * 7) %% 31) / 15)
  expect_warning(
    fit(y, method = "spline", control = list(dim = 5), fs.control = list(maxiter = 1), progress = FALSE),
    "did not converge"
  )
})

test_that("print methods show the call and coefficients", {
  f <- spline_fit()
  expect_output(print(f), "Call:")
  expect_output(print(f), "beta25")
  set.seed(31)
  p <- fit(biSurv(rexp(30), rexp(30)), method = "polynomial", progress = FALSE)
  expect_output(print(p), "Polynomial of degree 3")
  expect_output(print(p), "beta10")
})

test_that("summary objects print and return a coefficient table", {
  f <- spline_fit()
  s <- summary(f, vcov = "jackknife")
  expect_s3_class(s, "summary.CRF")
  expect_equal(s$vcov, "jackknife")
  tab <- coef(s)
  expect_equal(colnames(tab), c("Estimate", "Std. Error", "2.5 %", "97.5 %"))
  expect_equal(tab[, "Estimate"], coef(f))
  z <- qnorm(0.975)
  expect_equal(unname(tab[, "97.5 %"]), unname(coef(f) + z * sqrt(diag(f@jackknife$vcov))))
  expect_output(print(s), "Covariance: jackknife")
})

test_that("predict uses the requested spline covariance for intervals", {
  f <- spline_fit()
  new_data <- data.frame(t1 = c(0.5, 1), t2 = c(1, 0.5))
  ind <- predict(f, new_data = new_data, se.fit = TRUE, interval = "confidence", level = 0.9)
  jk <- predict(f, new_data = new_data, se.fit = TRUE, interval = "confidence", level = 0.9, vcov = "jackknife")
  z <- qnorm(0.95)

  expect_equal(ind$.pred_upper - ind$.pred, z * ind$.std_error)
  expect_equal(jk$.pred_upper - jk$.pred, z * jk$.std_error)
  expect_false(isTRUE(all.equal(ind$.std_error, jk$.std_error)))
  expect_error(predict(f, level = 1.5, interval = "confidence"), "between 0 and 1")
})

test_that("fitted.values, fitted and logLik work for spline fits", {
  f <- spline_fit(jackknife = FALSE)
  expect_equal(fitted.values(f), fitted(f))
  ll <- logLik(f)
  # Penalization shrinks the effective degrees of freedom below the number of
  # coefficients
  expect_gt(attr(ll, "df"), 0)
  expect_lt(attr(ll, "df"), length(coef(f)))
  expect_equal(attr(ll, "nobs"), 30L)
})
