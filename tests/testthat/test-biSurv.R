test_that("biSurv rejects ties within a margin", {
  expect_error(biSurv(c(1, 2, 2), c(3, 4, 5)), "unique")
  expect_error(biSurv(c(1, 2, 3), c(3, 3, 5)), "unique")
})

test_that("biSurv allows equal times across margins", {
  # Equal times of different margins (also within one subject) are not ties
  y <- biSurv(c(1, 2, 3), c(3, 2, 1))
  expect_equal(unname(y@data[, "time2"]), c(3, 2, 1))
})

test_that("biSurv rejects variables of different lengths", {
  expect_error(biSurv(c(1, 2, 3), c(4, 5)), "same length")
  expect_error(biSurv(c(1, 2, 3), c(4, 5, 6), event1 = c(1, 0)), "same length")
  expect_error(biSurv(c(1, 2, 3), c(4, 5, 6), event2 = c(1, 0, 1, 1)), "same length")
})

test_that("biSurv evaluates arbitrarily named columns in data", {
  d <- data.frame(a = c(1.5, 2.5, 0.5), b = c(3, 1, 2), da = c(1, 0, 1))
  y <- biSurv(a, b, event1 = da, data = d)

  expect_equal(unname(y@data[, "time1"]), d$a)
  expect_equal(unname(y@data[, "time2"]), d$b)
  expect_equal(unname(y@data[, "event1"]), d$da)
  expect_equal(unname(y@data[, "event2"]), c(1, 1, 1))
})

test_that("biSurv converts and validates event indicators", {
  y <- biSurv(
    c(1, 2, 3), c(4, 5, 6),
    event1 = c(TRUE, FALSE, TRUE),
    event2 = factor(c("censored", "event", "event"))
  )
  expect_equal(unname(y@data[, "event1"]), c(1, 0, 1))
  expect_equal(unname(y@data[, "event2"]), c(0, 1, 1))

  expect_error(biSurv(c(1, 2, 3), c(4, 5, 6), event1 = c(0, 2, 1)), "0 \\(censored\\)")
  expect_error(biSurv(c(1, 2, 3), c(4, 5, 6), event1 = c("a", "b", "a")), "numeric, logical")
})

test_that("is.biSurv returns TRUE only for biSurv objects", {
  expect_true(is.biSurv(biSurv(c(1, 2), c(3, 4))))
  expect_false(is.biSurv(1))
  expect_false(is.biSurv(data.frame(time1 = 1, time2 = 2)))
})

test_that("as.data.frame converts a biSurv object", {
  df <- as.data.frame(biSurv(c(1, 2), c(3, 4), event1 = c(1, 0)))
  expect_s3_class(df, "data.frame")
  expect_named(df, c("time1", "time2", "event1", "event2"))
  expect_equal(df$event1, c(1, 0))
})
