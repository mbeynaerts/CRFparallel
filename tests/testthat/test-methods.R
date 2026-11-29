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

test_that("spline fits record convergence of the Fellner-Schall method", {
  i <- seq_len(30)
  y <- biSurv(i / 15, ((i * 7) %% 31) / 15)
  stopped <- suppressWarnings(fit(
    y, method = "spline", control = list(dim = 5),
    fs.control = list(maxiter = 2), progress = FALSE
  ))
  expect_false(stopped@converged)
  expect_identical(stopped@iterations, 2L)

  converged <- fit(
    y, method = "spline", control = list(dim = 5), progress = FALSE
  )
  expect_true(converged@converged)
  expect_lt(converged@iterations, 100L)
  expect_output(print(converged), "Converged: yes \\([0-9]+ iterations\\)")
  expect_output(print(stopped), "Converged: no \\(2 iterations\\)")
  expect_true(summary(converged)$converged)
})

test_that("polynomial fits record convergence of the estimating equations", {
  set.seed(31)
  y <- biSurv(rexp(30), rexp(30))
  p <- fit(y, method = "polynomial", progress = FALSE)
  expect_true(p@converged)
  expect_output(print(p), "Converged: yes")

  stopped <- suppressWarnings(fit(
    y, method = "polynomial", nleqslv.control = list(maxit = 1),
    progress = FALSE
  ))
  expect_false(stopped@converged)
  expect_output(print(summary(stopped)), "Converged: no")
  expect_warning(
    fit(y, method = "polynomial", nleqslv.control = list(maxit = 1), progress = FALSE),
    "may not have been solved"
  )
})

test_that("fits store the user's call", {
  set.seed(31)
  y <- biSurv(rexp(30), rexp(30))
  p <- fit(y, method = "polynomial", progress = FALSE)
  expect_identical(p@call[[1]], as.name("fit"))
  expect_identical(p@call$method, "polynomial")
  expect_output(print(p), "fit\\(object = y")
})

test_that("fit errors on unused arguments", {
  y <- biSurv(c(1, 2, 3), c(2, 3, 1))
  expect_error(fit(y, metod = "spline", progress = FALSE), "metod")
})

test_that("fit is the re-exported generics::fit and dispatches for biSurv", {
  expect_identical(CRFparallel::fit, generics::fit)
  set.seed(31)
  y <- biSurv(rexp(30), rexp(30))
  user_env <- new.env(parent = baseenv())
  assign("y", y, envir = user_env)
  p <- evalq(generics::fit(y, progress = FALSE), user_env)
  expect_true(S7::S7_inherits(p, CRFparallel:::CRFpoly))
})

test_that("summary uses the requested confidence level", {
  f <- spline_fit()
  s <- summary(f, level = 0.9)
  tab <- coef(s)
  expect_equal(colnames(tab), c("Estimate", "Std. Error", "5 %", "95 %"))
  z <- qnorm(0.95)
  expect_equal(unname(tab[, "95 %"]), unname(coef(f) + z * sqrt(diag(f@vcov))))
  expect_equal(unname(tab[, "5 %"]), unname(coef(f) - z * sqrt(diag(f@vcov))))
  expect_error(summary(f, level = 1), "between 0 and 1")
  expect_error(summary(f, level = c(0.9, 0.95)), "between 0 and 1")

  set.seed(31)
  p <- fit(biSurv(rexp(30), rexp(30)), method = "polynomial", progress = FALSE)
  pt <- coef(summary(p, level = 0.99))
  expect_equal(colnames(pt), c("Estimate", "Std. Error", "0.5 %", "99.5 %"))
  expect_equal(
    unname(pt[, "99.5 %"]),
    unname(coef(p) + qnorm(0.995) * sqrt(diag(p@vcov)))
  )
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

test_that("summary methods dispatch from outside the package namespace", {
  # Tests run in an environment that inherits from the namespace, where the
  # S3 methods are visible lexically. Evaluate from an environment whose
  # parent is the base namespace, like a user's session, so that only the
  # registered S3 methods can be found.
  s <- summary(spline_fit())
  user_env <- new.env(parent = baseenv())
  assign("s", s, envir = user_env)
  tab <- evalq(stats::coef(s), user_env)
  expect_true(is.matrix(tab))
  expect_equal(colnames(tab), c("Estimate", "Std. Error", "2.5 %", "97.5 %"))
  expect_output(evalq(print(s), user_env), "Covariance: independence")
  expect_output(evalq(print(s), user_env), "Coefficients:")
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

test_that("fitted values follow the data order when the first row is not a double event", {
  i <- seq_len(30)
  t1 <- i / 15
  t2 <- ((i * 7) %% 31) / 15
  y <- biSurv(t1, t2, event1 = c(0, rep(1, 29)), event2 = rep(1, 30))
  new_data <- data.frame(t1 = t1, t2 = t2)

  f <- suppressWarnings(fit(
    y, method = "spline", control = list(dim = 5),
    fs.control = list(maxiter = 4), progress = FALSE
  ))
  expect_equal(fitted(f), predict(f, new_data = new_data)$.pred)
  expect_equal(predict(f)$.pred, fitted(f))

  p <- suppressWarnings(fit(y, method = "polynomial", progress = FALSE))
  expect_equal(fitted(p), predict(p, new_data = new_data)$.pred)
  expect_equal(predict(p)$.pred, fitted(p))
})
