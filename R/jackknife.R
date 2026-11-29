jackknife_spline <- function(coef.vector, X1, X2, datalist, bread, ncores = 1) {
  n <- nrow(datalist$X)
  if (n < 2L) {
    cli::cli_abort(
      "The delete-one jackknife requires at least two observations."
    )
  }

  y <- cbind(datalist$X, datalist$delta)
  colnames(y) <- c("time1", "time2", "event1", "event2")
  full.score <- gradient_spline(coef.vector, X1, X2, datalist = datalist)
  pseudovalues <- matrix(0, n, length(coef.vector))

  for (i in seq_len(n)) {
    retained <- seq_len(n)[-i] # Row index of data kept for gradient calculation
    reduced <- prepare_data(y[retained, , drop = FALSE], ncores = ncores)
    rows <- retained[reduced$row_order]
    deleted.score <- gradient_spline(
      coef.vector,
      X1[rows, , drop = FALSE],
      X2[rows, , drop = FALSE],
      datalist = reduced
    )
    pseudovalues[i, ] <- full.score - deleted.score
  }

  if (any(!is.finite(pseudovalues))) {
    cli::cli_abort(
      "Non-finite scores prevent calculation of the jackknife covariance."
    )
  }
  centered <- sweep(pseudovalues, 2, colMeans(pseudovalues))
  score.variance <- n / (n - 1) * crossprod(centered)
  covariance <- bread %*% score.variance %*% t(bread) # Note that bread should be symmetric, which means this is identical to bread %*% score.variance %*% bread

  list(
    vcov = (covariance + t(covariance)) / 2, # Ensure symmetric matrix
    score.variance = score.variance,
    nobs = n,
    method = "delete-one score sandwich"
  )
}
