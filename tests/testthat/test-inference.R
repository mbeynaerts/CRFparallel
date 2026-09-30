# Literal likelihood reference: direct risk counts and column-major coefficients.
reference_loglik <- function(y, X1, X2, beta) {
  eta <- X1 %*% matrix(beta, ncol(X1), ncol(X2), byrow = FALSE) %*% t(X2)
  value <- 0
  for (i in seq_len(nrow(y))) {
    for (j in seq_len(nrow(y))) {
      N <- sum(y[, 1] >= y[i, 1] & y[, 2] >= y[j, 2])
      if (N == 0) next
      a <- as.integer(y[j, 1] >= y[i, 1])
      b <- as.integer(y[i, 2] >= y[j, 2])
      value <- value - y[i, 3] * y[j, 4] * (
        a * ((y[i, 1] == y[j, 1]) * eta[i, j] -
          log(N + b * (exp(eta[i, j]) - 1))) +
          b * ((y[i, 2] == y[j, 2]) * eta[i, j] -
            log(N + a * (exp(eta[i, j]) - 1)))
      )
    }
  }
  unname(value)
}

test_that("likelihood derivatives agree with prediction coefficient ordering", {
  on.exit(RcppParallel::setThreadOptions(numThreads = 1), add = TRUE)
  y <- cbind(
    time1 = c(0.2, 0.8, 0.4, 1.1, 0.6),
    time2 = c(0.9, 0.3, 0.7, 0.5, 1.2),
    event1 = 1,
    event2 = 1
  )
  dat <- CRFparallel:::prepare_data(y)
  RcppParallel::setThreadOptions(numThreads = 2)
  X1 <- cbind(1, y[, 1])
  X2 <- cbind(1, y[, 2]^2)
  beta <- c(-0.2, 0.3, -0.1, 0.15)
  steps <- diag(1e-5, length(beta))
  expected.gradient <- vapply(seq_along(beta), function(k) {
    (reference_loglik(y, X1, X2, beta + steps[, k]) -
      reference_loglik(y, X1, X2, beta - steps[, k])) / 2e-5
  }, numeric(1))
  gradient <- function(b) CRFparallel:::gradient_fast(b, dat, X1, X2)
  expected.hessian <- vapply(seq_along(beta), function(k) {
    as.vector((gradient(beta + steps[, k]) - gradient(beta - steps[, k])) / 2e-5)
  }, numeric(length(beta)))

  expect_equal(
    CRFparallel:::loglikC(beta, dat, X1, X2),
    reference_loglik(y, X1, X2, beta)
  )
  expect_equal(as.vector(gradient(beta)), expected.gradient, tolerance = 1e-7)
  for (kernel in c(
    "hessian_fast", "hessian_fast_efficient",
    "hessian_fast_batched", "hessian_fast_batched_parallel"
  )) {
    H <- get(kernel, asNamespace("CRFparallel"))(beta, dat, X1, X2)
    expect_equal(H, expected.hessian, tolerance = 1e-7, info = kernel)
  }
  expect_equal(
    CRFparallel:::tensor_product(X1, X2, beta),
    X1 %*% matrix(beta, 2, 2, byrow = FALSE) %*% t(X2)
  )
})

test_that("tensor penalties act on the intended axes of column-major coefficients", {
  Sx <- matrix(c(2, -1, -1, 3), 2)
  Sy <- diag(c(1, 2, 4))
  beta <- c(1, 3, 2, 5, 4, 6)
  B <- matrix(beta, 2, 3, byrow = FALSE)
  S <- CRFparallel:::construct_tensor_penalty(
    list(X = matrix(0, 1, 2), S = Sx),
    list(X = matrix(0, 1, 3), S = Sy)
  )

  expect_equal(drop(t(beta) %*% S$S1 %*% beta), sum(B * (Sx %*% B)))
  expect_equal(drop(t(beta) %*% S$S2 %*% beta), sum(B * (B %*% Sy)))
})

test_that("polynomial derivatives retain ordering in the shared Hessian worker", {
  y <- cbind(
    time1 = c(0.2, 0.8, 0.4, 1.1, 0.6),
    time2 = c(0.9, 0.3, 0.7, 0.5, 1.2), event1 = 1, event2 = 1
  )
  dat <- CRFparallel:::prepare_data(y)
  X1 <- outer(y[, 1], 0:3, `^`)
  X2 <- outer(y[, 2], 0:3, `^`)
  idx <- CRFparallel:::keep_indices(3, 3)
  beta <- seq(-0.2, 0.15, length.out = 10)
  full <- numeric(16)
  full[idx + 1] <- beta
  expected.gradient <- CRFparallel:::gradient_fast(full, dat, X1, X2)
  expected.hessian <- CRFparallel:::hessian_fast_batched(full, dat, X1, X2)

  expect_equal(
    as.vector(CRFparallel:::gradient_poly_fast(beta, dat, idx, X1, X2)),
    as.vector(expected.gradient)[idx + 1]
  )
  expect_equal(
    CRFparallel:::hessian_poly_batched_parallel(beta, dat, idx, X1, X2),
    expected.hessian[idx + 1, idx + 1]
  )
})

test_that("polynomial prediction uses column-major coefficient ordering", {
  time1 <- c(0.2, 0.8, 0.4)
  time2 <- c(0.9, 0.3, 0.7)
  X1 <- outer(time1, 0:2, `^`)
  X2 <- outer(time2, 0:2, `^`)
  idx <- CRFparallel:::keep_indices(2, 1) + 1L
  coefficients <- c(0.5, 2, 3)
  full <- numeric(9)
  full[idx] <- coefficients
  fit <- CRFparallel::CRFpoly(
    method.args = list(degree = 2L, restrict_degree = 1L),
    model.matrix = CRFparallel:::row_kron(X2, X1),
    idx = idx,
    vcov = diag(3),
    coefficients = coefficients,
    loglik = 0,
    call = quote(CRFparallel::CRFpoly())
  )
  expected <- rowSums((X1 %*% matrix(full, 3, 3)) * X2)

  expect_equal(predict(fit)$.pred, expected)
  expect_equal(
    predict(fit, new_data = data.frame(time1, time2))$.pred,
    expected
  )

  legacy <- fit
  legacy@model.matrix@model.matrix <- CRFparallel:::row_kron(X1, X2)
  expect_equal(predict(legacy)$.pred, expected)
  expect_equal(as.vector(legacy@fitted.values), expected)
})

test_that("jackknife matches direct deleted likelihood derivatives including row swaps", {
  y <- cbind(
    time1 = c(0.2, 0.8, 0.4, 1.1, 0.6),
    time2 = c(0.9, 0.3, 0.7, 0.5, 1.2),
    event1 = c(0, 1, 1, 1, 0), event2 = c(1, 1, 1, 0, 1)
  )
  dat <- CRFparallel:::prepare_data(y)
  prepared <- cbind(dat$X, dat$delta)
  X1 <- cbind(1, prepared[, 1])
  X2 <- cbind(1, prepared[, 2]^2)
  beta <- c(-0.2, 0.3, -0.1, 0.15)
  bread <- diag(c(0.2, 0.3, 0.4, 0.5))
  n <- nrow(y)
  steps <- diag(1e-5, length(beta))
  # Independent numeric gradients of the normalized deleted likelihoods.
  deleted <- t(vapply(seq_len(n), function(i) {
    vapply(seq_along(beta), function(k) {
      (reference_loglik(prepared[-i, ], X1[-i, ], X2[-i, ], beta + steps[, k]) -
        reference_loglik(prepared[-i, ], X1[-i, ], X2[-i, ], beta - steps[, k])) /
        (2e-5 * (n - 1))
    }, numeric(1))
  }, numeric(length(beta))))
  expected.meat <- n^2 * (n - 1) / n *
    crossprod(sweep(deleted, 2, colMeans(deleted)))

  result <- CRFparallel:::jackknife_spline(beta, X1, X2, dat, bread)

  expect_equal(result$score.variance, expected.meat, tolerance = 1e-7)
  expect_equal(result$vcov, bread %*% expected.meat %*% t(bread), tolerance = 1e-7)
  expect_equal(result$nobs, 5L)
  expect_gte(min(eigen(result$vcov, symmetric = TRUE)$values), -1e-10)
})

test_that("deleting the only double event produces finite scores", {
  y <- cbind(
    time1 = c(0.2, 0.8, 0.4), time2 = c(0.9, 0.3, 0.7),
    event1 = c(0, 1, 1), event2 = c(1, 1, 0)
  )
  dat <- CRFparallel:::prepare_data(y)
  result <- CRFparallel:::jackknife_spline(
    c(-0.2, 0.3, -0.1, 0.15), cbind(1, dat$X[, 1]),
    cbind(1, dat$X[, 2]), dat, diag(4)
  )

  expect_equal(sum(!is.finite(result$vcov)), 0L)
})

test_that("spline fits retain both covariances and final Hessians", {
  i <- seq_len(30)
  y <- CRFparallel::biSurv(i / 15, ((i * 7) %% 31) / 15)
  args <- list(
    biSurv = y, method = "spline", control = list(dim = 5),
    fs.control = list(maxiter = 4), progress = FALSE
  )

  enabled <- do.call(CRFparallel::fit, c(args, list(jackknife = TRUE)))
  disabled <- do.call(CRFparallel::fit, c(args, list(jackknife = FALSE)))

  expect_equal(enabled@coefficients@coefficients, disabled@coefficients@coefficients)
  expect_equal(enabled@vcov, disabled@vcov)
  expect_equal(enabled@vcov, 2 * solve(enabled@penalized.hessian))
  expect_equal(dim(enabled@hessian), c(25L, 25L))
  expect_equal(dim(enabled@jackknife$vcov), c(25L, 25L))
  expect_equal(disabled@jackknife, list())
  X <- CRFparallel:::row_kron(
    enabled@splines2@splines2.y,
    enabled@splines2@splines2.x
  )
  expect_equal(
    predict(enabled, se.fit = TRUE)$.std_error,
    sqrt(rowSums((X %*% enabled@jackknife$vcov) * X))
  )
  expect_equal(
    predict(disabled, se.fit = TRUE)$.std_error,
    sqrt(rowSums((X %*% disabled@vcov) * X))
  )
  expect_equal(summary(enabled)$se, sqrt(diag(enabled@jackknife$vcov)))
  expect_equal(summary(disabled)$se, sqrt(diag(disabled@vcov)))
  saved <- tempfile(fileext = ".rds")
  on.exit(unlink(saved), add = TRUE)
  saveRDS(enabled, saved)
  expect_equal(readRDS(saved)@jackknife, enabled@jackknife)
})
