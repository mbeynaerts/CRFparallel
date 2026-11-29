test_that("spline control provides knot margin for spline construction", {
  expect_identical(CRFparallel::spline.control()$knot.margin, 0.001)
})

test_that("spline control provides initial smoothing parameters", {
  expect_identical(CRFparallel::spline.control()$lambda.init, c(1, 1))
})

test_that("risk sets count observations above both margins", {
  x <- c(4, 1, 3, 2)
  y <- c(1, 4, 2, 3)

  expected <- outer(
    seq_along(x),
    seq_along(y),
    Vectorize(function(j, i) {
      sum(x >= x[j] & y >= y[i])
    })
  )

  expect_equal(CRFparallel:::riskset_fast(x, y), expected)
})

test_that("spline penalties match constructed natural spline basis", {
  x <- seq(1, 10, length.out = 20)
  obj <- CRFparallel:::construct_spline(
    t = x,
    delta = rep(1, length(x)),
    dim = 10,
    degree = 3,
    type = "ps"
  )

  expect_equal(dim(obj$S), c(ncol(obj$X), ncol(obj$X)))
})

test_that("integrated spline penalty constructs without band chol failure", {
  x <- seq(1, 10, length.out = 20)
  obj <- CRFparallel:::construct_spline(
    t = x,
    delta = rep(1, length(x)),
    dim = 10,
    degree = 3,
    type = "bs"
  )

  expect_equal(ncol(obj$D), ncol(obj$X))
  expect_equal(dim(obj$S), c(ncol(obj$X), ncol(obj$X)))
})

test_that("band helpers match mgcv", {
  testthat::skip_if_not_installed("mgcv")

  A <- matrix(seq_len(20), 4, 5)
  for (k in -3:4) {
    expect_equal(CRFparallel:::sdiag_cpp(A, k), mgcv::sdiag(A, k))
  }

  B <- matrix(0, 3, 6)
  B[1, ] <- 4
  B[2, 1:5] <- 0.5
  B[3, 1:4] <- 0.1

  expect_equal(CRFparallel:::band_chol_cpp(B), mgcv::bandchol(B))
})

test_that("tensor penalties match tensor coefficient count", {
  x <- seq(1, 10, length.out = 20)
  obj1 <- CRFparallel:::construct_spline(x, rep(1, length(x)), dim = 10)
  obj2 <- CRFparallel:::construct_spline(x, rep(1, length(x)), dim = 10)
  S <- CRFparallel:::construct_tensor_penalty(obj1, obj2)
  ncoef <- ncol(obj1$X) * ncol(obj2$X)

  expect_equal(dim(S$S1), c(ncoef, ncoef))
  expect_equal(dim(S$S2), c(ncoef, ncoef))
})

test_that("CRFspline predict dispatches to S3 BSpline method", {
  x <- seq(1, 10, length.out = 20)
  b1 <- splines2::bSpline(x, degree = 3, intercept = TRUE, df = 6)
  b2 <- splines2::bSpline(x, degree = 3, intercept = TRUE, df = 6)
  coefficients <- seq_len(ncol(b1) * ncol(b2)) / 100
  fit <- CRFparallel:::CRFspline(
    model.matrix = CRFparallel:::row_kron(b2, b1),
    idx = seq_along(coefficients),
    splines2_list = list(b1, b2),
    vcov = diag(length(coefficients)),
    coefficients = coefficients,
    lambda = c(1, 1),
    loglik = 0,
    reml = 0,
    iterations = 1L,
    call = quote(CRFparallel:::CRFspline())
  )
  new_data <- data.frame(t1 = c(2, 5), t2 = c(4, 8))

  pred <- predict(fit, new_data = new_data)
  B <- matrix(coefficients, nrow = ncol(b1), byrow = FALSE)
  new_b1 <- stats::predict(b1, newx = new_data$t1)
  new_b2 <- stats::predict(b2, newx = new_data$t2)
  expected <- rowSums((new_b1 %*% B) * new_b2)

  expect_equal(pred$.pred, as.vector(expected))
  expect_equal(
    predict(fit)$.pred,
    rowSums((b1 %*% B) * b2)
  )
})
