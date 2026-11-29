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

