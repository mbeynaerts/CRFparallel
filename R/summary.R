summary <- S7::new_external_generic("base", "summary", "object")

S7::method(summary, CRFspline) <- function(
  object,
  level = 0.95,
  vcov = c("independence", "jackknife"),
  ...
) {
  vcov <- match.arg(vcov)
  out <- summary_table(stats::coef(object), spline_vcov(object, vcov), level)
  out$call <- object@call
  out$method <- "spline"
  out$vcov <- vcov
  out$degree <- attr(object@splines2@splines2.x, "degree")
  out$lambda <- object@lambda
  out$converged <- object@converged
  out$iterations <- object@iterations
  class(out) <- c("summary.CRFspline", "summary.CRF")
  out
}

S7::method(summary, CRFpoly) <- function(object, level = 0.95, ...) {
  out <- summary_table(stats::coef(object), object@vcov, level)
  out$call <- object@call
  out$method <- "polynomial"
  out$degree <- object@degree
  out$restrict_degree <- object@restrict_degree
  out$converged <- object@converged
  class(out) <- c("summary.CRFpoly", "summary.CRF")
  out
}

# Coefficients, standard errors and Wald confidence limits at confidence
# level `level`
summary_table <- function(coefficients, vcov, level = 0.95) {
  check_level(level)
  se <- sqrt(diag(vcov))
  z <- stats::qnorm(1 - (1 - level) / 2)
  list(
    coefficients = coefficients,
    se = stats::setNames(se, names(coefficients)),
    lower = coefficients - z * se,
    upper = coefficients + z * se,
    level = level
  )
}

#' @method coef summary.CRF
#' @export
coef.summary.CRF <- function(object, ...) {
  # Label the confidence limits as stats::confint() does, e.g. "2.5 %"
  probs <- (1 + c(-1, 1) * object$level) / 2
  limits <- paste(
    format(100 * probs, trim = TRUE, scientific = FALSE, digits = 3),
    "%"
  )
  out <- cbind(object$coefficients, object$se, object$lower, object$upper)
  colnames(out) <- c("Estimate", "Std. Error", limits)
  out
}

#' @method print summary.CRF
#' @export
print.summary.CRF <- function(
  x,
  digits = max(3L, getOption("digits") - 3L),
  ...
) {
  cat("Call:\n")
  print(x$call)
  cat("\n")

  if (x$method == "spline") {
    cat("Tensor-product spline of degree ", x$degree, "\n", sep = "")
    cat(
      "Smoothing parameters: ",
      paste(format(x$lambda, digits = digits), collapse = ", "),
      "\n",
      sep = ""
    )
    cat("Covariance: ", x$vcov, "\n", sep = "")
  } else {
    cat(
      "Polynomial of degree ", x$degree,
      " (terms up to total degree ", x$restrict_degree, ")\n",
      sep = ""
    )
  }
  print_convergence(x$converged, x$iterations)

  cat("\nCoefficients:\n")
  print(coef.summary.CRF(x), digits = digits)
  invisible(x)
}
