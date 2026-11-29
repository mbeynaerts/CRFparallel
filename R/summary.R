summary <- S7::new_external_generic("base", "summary", "object")

S7::method(summary, CRFspline) <- function(
  object,
  vcov = c("independence", "jackknife"),
  ...
) {
  vcov <- match.arg(vcov)
  out <- summary_table(stats::coef(object), spline_vcov(object, vcov))
  out$call <- object@call
  out$method <- "spline"
  out$vcov <- vcov
  out$degree <- attr(object@splines2@splines2.x, "degree")
  out$lambda <- object@lambda
  class(out) <- c("summary.CRFspline", "summary.CRF")
  out
}

S7::method(summary, CRFpoly) <- function(object, ...) {
  out <- summary_table(stats::coef(object), object@vcov)
  out$call <- object@call
  out$method <- "polynomial"
  out$degree <- object@degree
  out$restrict_degree <- object@restrict_degree
  class(out) <- c("summary.CRFpoly", "summary.CRF")
  out
}

# Coefficients, standard errors and 95% Wald confidence limits
summary_table <- function(coefficients, vcov) {
  se <- sqrt(diag(vcov))
  z <- stats::qnorm(0.975)
  list(
    coefficients = coefficients,
    se = stats::setNames(se, names(coefficients)),
    p025 = coefficients - z * se,
    p975 = coefficients + z * se
  )
}

#' @method coef summary.CRF
#' @export
coef.summary.CRF <- function(object, ...) {
  cbind(
    Estimate = object$coefficients,
    `Std. Error` = object$se,
    `2.5 %` = object$p025,
    `97.5 %` = object$p975
  )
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

  cat("\nCoefficients:\n")
  print(coef.summary.CRF(x), digits = digits)
  invisible(x)
}
