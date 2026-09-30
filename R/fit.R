#' @export
fit <- S7::new_generic("fit", "biSurv")

#' Fit the cross ratio functions using splines, polynomials or Bernstein polynomials.
#'
#' @param biSurv An object of class `biSurv`.
#' @param method A character string specifying the method to be used for fitting the model. Options are 'spline' for spline-based estimation, 'polynomial' for polynomial-based estimation, and 'bernstein' for Bernstein polynomial-based estimation. Default is 'spline'.
#' @param control An optional list of control parameters for the `nleqslv` optimization algorithm. See [spline.control()] for spline-based estimation, [polynomial.control()] for polynomial-based estimation, and [bernstein.control()] for Bernstein-based estimation.
#' @param nleqslv.control An optional list of control parameters for the `nleqslv` optimization algorithm. See [nleqslv.control()] for details.
#' @param fs.control An optional list of control parameters for the generalized Fellner-Schall method. See [efs.control()] for details.
#' @param ncores An integer specifying the number of cores to use for multi-threading. Default is 1.
#' @param progress Logical indicating whether to print progress messages during model fitting. Default is `TRUE`.
#' @param jackknife Logical indicating whether spline fits additionally calculate
#'   a delete-one score-based sandwich covariance. Default is `TRUE`. Set to
#'   `FALSE` to skip the extra data preparations. Ignored for other methods.
#'
#' @details Coefficients use column-major tensor ordering, with the first
#'   margin varying fastest. Prediction uses the same ordering. Models fitted
#'   using the temporary row-major fitting convention should be refitted.
#'   For spline fits, `@vcov` retains the Hessian-based covariance,
#'   `@hessian` and `@penalized.hessian` retain the final Hessians, and
#'   `@jackknife$vcov` contains the additional sandwich covariance when requested.
#'   The jackknife evaluates scores at the fitted coefficients, recalculates
#'   risk sets after each deletion, and holds knots, smoothing parameters and
#'   penalty scaling fixed. It does not refit models or account for smoothing
#'   selection uncertainty or smoothing bias. `@jackknife` is an empty list when
#'   skipped. Prediction standard errors, confidence intervals and coefficient
#'   summaries use `@jackknife$vcov` when available and otherwise use `@vcov`.
#'   `@jackknife$score.variance` stores the estimated variability of the total
#'   unpenalized score, and `@jackknife$nobs` is the number of observation rows.
#'   Independent observation rows are assumed. The additional covariance is
#'   \eqn{A^{-1} J A^{-T}}, where \eqn{A} is the penalized Hessian and \eqn{J}
#'   is estimated from centered delete-one score pseudovalues.
#'
#' @returns An object of class `CRFspline`, `CRFpoly` or `CRFbern` containing the fitted model parametersn and other relevant information depending on the method used for estimation.
#'
#' @export
method(fit, biSurv) <- function(
  biSurv, # Should be of the form biSurv(time1, time2, event1, event2)
  method = c("polynomial", "spline", "bernstein"),
  control = list(),
  nleqslv.control = list(),
  fs.control = list(),
  ncores = 1,
  progress = TRUE,
  jackknife = TRUE
) {
  # Check that method is valid
  method <- match.arg(method)

  # Initiate and update control parameters
  control.default <- switch(
    method,
    "spline" = spline.control,
    "polynomial" = polynomial.control,
    "bernstein" = bernstein.control
  )

  control.new <- do.call(control.default, control)

  # Initiate and update nleqslv parameters
  # nleqslv.control.default <- nleqslv.control()
  nleqslv.control.new <- do.call(
    get("nleqslv.control", mode = "function"),
    nleqslv.control
  )

  # mf <- model.frame(formula = formula, data = data)
  # y <- model.response(mf)

  if (method == "bernstein" & isFALSE(biSurv@univariate)) {
    cli::cli_abort(
      "Method 'Bernstein' is only available for univariate censored data."
    )
  }

  # Fit model based on specified method
  if (method == "spline") {
    efs.control.new <- do.call(efs.control, fs.control)
    fit <- estimate_spline(
      y = biSurv@data,
      spline.control = control.new,
      efs.control = efs.control.new,
      nleqslv.control = nleqslv.control.new,
      progress = progress,
      ncores = ncores,
      jackknife = jackknife
    )
  } else if (method == "polynomial") {
    fit <- estimate_poly(
      y = biSurv@data,
      nleqslv.control = nleqslv.control.new,
      poly.control = control.new,
      progress = progress,
      ncores = ncores
    )
  } else if (method == "bernstein") {
    fit <- estimate_bernstein(
      data = biSurv@data,
      bernstein.control = control.new,
      progress = progress,
      ncores = ncores
    )
  }

  return(fit)
}
