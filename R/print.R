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
    "\n\n",
    sep = ""
  )
  cat("Coefficients:\n")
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
    " (terms up to total degree ", x@restrict_degree, ")\n\n",
    sep = ""
  )
  cat("Coefficients:\n")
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
