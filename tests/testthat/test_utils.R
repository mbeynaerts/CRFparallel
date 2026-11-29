test_that("sym_ginv matches MASS::ginv for symmetric matrices", {
  testthat::skip_if_not_installed("MASS")
  A <- crossprod(matrix(c(
    1, 2, 3,
    2, 4, 6,
    1, 0, 1
  ), ncol = 3))

  expect_equal(CRFparallel:::sym_ginv(A), MASS::ginv(A))
})
