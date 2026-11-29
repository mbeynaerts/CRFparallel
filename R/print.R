print <- S7::new_external_generic("base", "print", "x")

S7::method(print, CRFspline) <- function(
  x,
  digits = max(3L, getOption("digits") - 3L),
  ...
) {
  print_call(x)
  cat(
    "Tensor-product spline with ", length(x@coefficients@coefficients),
    " coefficients\n",
    sep = ""
  )
  cat(
    "Smoothing parameters: ",
    paste(format(x@lambda, digits = digits), collapse = ", "),
    "\n",
    sep = ""
  )
  print_convergence(x@converged, x@iterations)
  cat("\nCoefficients:\n")
  print(stats::coef(x), digits = digits)
  invisible(x)
}

S7::method(print, CRFpoly) <- function(
  x,
  digits = max(3L, getOption("digits") - 3L),
  ...
) {
  print_call(x)
  cat(
    "Polynomial of degree ", x@degree,
    " (terms up to total degree ", x@restrict_degree, ")\n",
    sep = ""
  )
  print_convergence(x@converged)
  cat("\nCoefficients:\n")
  print(stats::coef(x), digits = digits)
  invisible(x)
}

S7::method(print, CRFbern) <- function(x, ...) {
  print_call(x)
  cat("Bernstein estimator of order m = ", x@m, "\n", sep = "")
  invisible(x)
}

print_call <- function(x) {
  cat("Call:\n")
  print(x@call)
  cat("\n")
}

# `iterations` is the number of Fellner-Schall iterations of a spline fit
print_convergence <- function(converged, iterations = NULL) {
  status <- if (isTRUE(converged)) "yes" else "no"
  if (!is.null(iterations)) {
    status <- paste0(status, " (", iterations, " iterations)")
  }
  cat("Converged: ", status, "\n", sep = "")
}
