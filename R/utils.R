# Calculate the generalized inverse of a symmetric matrix
sym_ginv <- function(x, tol = sqrt(.Machine$double.eps)) {
  x <- (x + t(x)) / 2
  ev <- eigen(x, symmetric = TRUE)
  keep <- ev$values > max(tol * ev$values[1], 0)
  if (!any(keep)) {
    return(matrix(0, nrow(x), ncol(x)))
  }
  ev$vectors[, keep, drop = FALSE] %*%
    ((1 / ev$values[keep]) * t(ev$vectors[, keep, drop = FALSE]))
}

keep_indices <- function(poly_degree = 3, restrict_degree = 3) {
  dim_mat <- poly_degree + 1

  # Create a column-major dummy matrix to find the indices
  dummy_mat <- matrix(0, nrow = dim_mat, ncol = dim_mat)
  keep_indices <- c()

  k <- 0
  for (j in 1:dim_mat) {
    for (i in 1:dim_mat) {
      # Adjust for R's 1-based indexing: (i-1) + (j-1) <= poly_order
      if ((i - 1) + (j - 1) <= restrict_degree) {
        # This is the linear index (0-based for C++)
        keep_indices <- c(keep_indices, k)
      }
      k <- k + 1
    }
  }

  # Output: indices of coefficients to keep in the (poly_degree+1) x (poly_degree+1) coefficient matrix
  # These indices are C++ indices, for R use keep_indices+1
  return(as.integer(keep_indices))
}

# Check validity of knots supplied in spline.control(). Each element of
# `knots` contains all dim - degree + 1 knots (boundary knots included).
check_knots <- function(knots, type, dim, degree) {
  if (!is.list(knots) || length(knots) != 2) {
    cli::cli_abort(
      "{.arg knots} must be a list of two numeric vectors, one for each margin."
    )
  }
  nk <- dim - degree + 1
  for (k in knots) {
    if (!is.numeric(k) || anyNA(k)) {
      cli::cli_abort("Knots must be numeric vectors without missing values.")
    }
    if (length(k) != nk) {
      cli::cli_abort(c(
        "Each knot vector must contain {.code dim - degree + 1} = {nk} knots.",
        "i" = "Knot vectors include both boundary knots."
      ))
    }
    if (is.unsorted(k, strictly = TRUE)) {
      cli::cli_abort("Knots must be strictly increasing.")
    }
    if (type == "ps" && !isTRUE(all.equal(diff(k), rep(mean(diff(k)), nk - 1)))) {
      cli::cli_abort("Knots must be evenly spaced for type {.val ps}.")
    }
  }
  invisible(knots)
}

# Check that `level` is a single confidence level strictly between 0 and 1
check_level <- function(level) {
  if (
    !is.numeric(level) || length(level) != 1 || is.na(level) ||
      level <= 0 || level >= 1
  ) {
    cli::cli_abort("{.arg level} must be a single number between 0 and 1.")
  }
  invisible(level)
}
