# Terms t1^a * t2^b of the polynomial model, in column-major order (first
# margin varying fastest), as documented in ?fit.
polynomial_terms <- function(degree, restrict_degree) {
  terms <- expand.grid(a = 0:degree, b = 0:degree)
  terms$keep <- terms$a + terms$b <= restrict_degree
  terms
}

test_that("polynomial control determines the fitted model", {
  set.seed(11)
  t1 <- rexp(40)
  t2 <- rexp(40)
  y <- biSurv(t1, t2)
  new_data <- data.frame(t1 = c(0.2, 0.7, 1.4), t2 = c(0.9, 0.3, 0.6))

  for (cfg in list(c(4, 4), c(3, 2), c(2, 1))) {
    f <- fit(
      y,
      method = "polynomial",
      control = list(degree = cfg[1], restrict_degree = cfg[2]),
      progress = FALSE
    )
    terms <- polynomial_terms(cfg[1], cfg[2])
    kept <- terms[terms$keep, ]

    # One coefficient per term with a + b <= restrict_degree
    expect_equal(length(coef(f)), (cfg[2] + 1) * (cfg[2] + 2) / 2)
    expect_equal(f@degree, as.integer(cfg[1]))

    expected <- vapply(seq_len(nrow(new_data)), function(i) {
      sum(coef(f) * new_data$t1[i]^kept$a * new_data$t2[i]^kept$b)
    }, numeric(1))
    expect_equal(predict(f, new_data = new_data)$.pred, expected)
  }
})

test_that("polynomial logLik is the log-likelihood at the estimate", {
  set.seed(12)
  y_mat <- cbind(time1 = rexp(25), time2 = rexp(25), event1 = 1, event2 = 1)
  y <- biSurv(y_mat[, 1], y_mat[, 2])
  f <- fit(
    y,
    method = "polynomial",
    control = list(degree = 2, restrict_degree = 2),
    progress = FALSE
  )
  terms <- polynomial_terms(2, 2)
  full <- numeric(nrow(terms))
  full[terms$keep] <- coef(f)
  X1 <- outer(y_mat[, 1], 0:2, `^`)
  X2 <- outer(y_mat[, 2], 0:2, `^`)

  ll <- logLik(f)
  expect_equal(as.numeric(ll), -reference_loglik(y_mat, X1, X2, full))
  expect_equal(attr(ll, "df"), 6)
})

test_that("polynomial.control rejects restrict_degree above degree", {
  expect_error(polynomial.control(degree = 2, restrict_degree = 3), "cannot exceed")
  expect_error(polynomial.control(degree = 2.5), "positive integer")
})

test_that("polynomial prediction works for a single new observation", {
  set.seed(13)
  f <- fit(biSurv(rexp(30), rexp(30)), method = "polynomial", progress = FALSE)
  pred <- predict(f, new_data = data.frame(0.5, 0.5), se.fit = TRUE, interval = "confidence")

  expect_equal(nrow(pred), 1L)
  expect_true(pred$.pred_lower < pred$.pred && pred$.pred < pred$.pred_upper)
})
