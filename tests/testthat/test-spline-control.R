test_that("spline.control validates dim, degree and start", {
  expect_error(spline.control(dim = 3, degree = 3), "larger than")
  expect_error(spline.control(dim = 5.5), "positive integer")
  expect_error(spline.control(dim = 4, start = rep(0, 4)), "length")
  expect_equal(spline.control(dim = 4)$start, rep(1, 16))
})

test_that("spline.control validates scale and quantile", {
  expect_error(spline.control(scale = "yes"), "scale")
  expect_error(spline.control(scale = NA), "scale")
  expect_error(spline.control(scale = c(TRUE, FALSE)), "scale")
  expect_false(spline.control(scale = FALSE)$scale)
  expect_error(spline.control(type = "bs", quantile = 1), "quantile")
})

test_that("spline.control no longer accepts observed.region", {
  expect_error(spline.control(observed.region = TRUE), "unused argument")
  expect_false("observed.region" %in% names(spline.control()))
})

test_that("spline.control validates user-supplied knots", {
  good <- seq(0, 1, length.out = 4) # dim - degree + 1 knots
  expect_error(spline.control(dim = 6, knots = list(good)), "two numeric vectors")
  expect_error(spline.control(dim = 6, knots = list(good, c(good, 2))), "4 knots")
  expect_error(spline.control(dim = 6, knots = list(good, rev(good))), "strictly increasing")
  expect_error(
    spline.control(dim = 6, knots = list(good, c(0, 0.1, 0.5, 1))),
    "evenly spaced"
  )
  expect_no_error(spline.control(dim = 6, type = "bs", knots = list(good, c(0, 0.1, 0.5, 1))))
})

test_that("user-supplied knots are used for the spline basis", {
  t <- seq(0.1, 0.9, length.out = 20)
  knots <- c(0, 0.25, 0.5, 0.75, 1)
  obj <- CRFparallel:::construct_spline(t, dim = 7, degree = 3, knots = knots)
  expect_equal(as.vector(attr(obj$X, "knots")), c(0.25, 0.5, 0.75))
  expect_equal(as.vector(attr(obj$X, "Boundary.knots")), c(0, 1))

  expect_error(
    CRFparallel:::construct_spline(c(t, 1.5), dim = 7, degree = 3, knots = knots),
    "within the boundary knots"
  )
})

test_that("a basis without interior knots can be constructed", {
  obj <- CRFparallel:::construct_spline(seq(1, 10, length.out = 20), dim = 4, degree = 3)
  expect_equal(ncol(obj$X), 4L)
  expect_length(attr(obj$X, "knots"), 0)
})

test_that("the bs penalty equals the integrated squared derivative", {
  t <- seq(1, 10, length.out = 25)
  for (cfg in list(c(degree = 3, dim = 8), c(degree = 2, dim = 7))) {
    degree <- cfg[["degree"]]
    obj <- CRFparallel:::construct_spline(
      t, dim = cfg[["dim"]], degree = degree, type = "bs", scale = FALSE
    )
    knots <- c(
      attr(obj$X, "Boundary.knots")[1],
      attr(obj$X, "knots"),
      attr(obj$X, "Boundary.knots")[2]
    )
    # Midpoint rule on every knot interval for the (degree - 1)th derivative
    pts <- unlist(lapply(seq_len(length(knots) - 1), function(i) {
      g <- seq(knots[i], knots[i + 1], length.out = 2001)
      (g[-1] + g[-2001]) / 2
    }))
    wts <- rep(diff(knots) / 2000, each = 2000)
    B <- splines2::bSpline(
      pts, degree = degree, intercept = TRUE, knots = attr(obj$X, "knots"),
      Boundary.knots = attr(obj$X, "Boundary.knots"), derivs = degree - 1
    )
    S_ref <- crossprod(unclass(B) * sqrt(wts))
    expect_lt(max(abs(obj$S - S_ref)) / max(abs(S_ref)), 1e-5)
  }
})

test_that("efs.control validates its arguments", {
  expect_error(efs.control(maxiter = 0), "positive integer")
  expect_error(efs.control(REML.tol = -1), "positive number")
  expect_error(efs.control(step.control = "yes"), "TRUE or FALSE")
})
