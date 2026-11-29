#' @export
fit <- S7::new_generic(
  "fit",
  "biSurv",
  function(
    biSurv,
    method = c("polynomial", "spline", "bernstein"),
    control = list(),
    nleqslv.control = list(),
    fs.control = list(),
    ncores = 1,
    progress = TRUE,
    jackknife = FALSE
  ) {
    S7::S7_dispatch()
  }
)

#' Fit the cross ratio functions using splines, polynomials or Bernstein polynomials.
#'
#' @param biSurv An object of class `biSurv`.
#' @param method A character string specifying the estimation method: `"polynomial"` for polynomial-based estimation, `"spline"` for penalized spline-based estimation and `"bernstein"` for Bernstein polynomial-based estimation (only for univariately censored data). Default is `"polynomial"`.
#' @param control An optional list of control parameters for the selected method. See [spline.control()] for spline-based estimation, [polynomial.control()] for polynomial-based estimation, and [bernstein.control()] for Bernstein-based estimation.
#' @param nleqslv.control An optional list of control parameters for the `nleqslv` optimization algorithm. See [nleqslv.control()] for details.
#' @param fs.control An optional list of control parameters for the generalized Fellner-Schall method. See [efs.control()] for details.
#' @param ncores An integer specifying the number of cores to use for multi-threading. Default is 1.
#' @param progress Logical indicating whether to print progress messages during model fitting. Default is `TRUE`.
#' @param jackknife Logical indicating whether to calculate
#'   a delete-one score-based sandwich covariance for spline-based estimation. Default is `FALSE`. Ignored for other methods.
#'
#' @details Coefficients use column-major tensor ordering, with the first
#'   margin varying fastest. For spline fits, `@vcov` retains the Hessian-based
#'   ("independence") covariance, `@hessian` and `@penalized.hessian` retain the
#'   final Hessians, and `@jackknife$vcov` contains the additional sandwich
#'   covariance when requested.
#'   The jackknife evaluates scores at the fitted coefficients, recalculates
#'   risk sets after each deletion, and holds knots, smoothing parameters and
#'   penalty scaling fixed. It does not refit models or account for smoothing
#'   selection uncertainty or smoothing bias. `@jackknife` is an empty list when
#'   skipped. `predict()` and `summary()` use `@vcov` by default; pass
#'   `vcov = "jackknife"` to use `@jackknife$vcov` instead.
#'   `@jackknife$score.variance` stores the estimated variability of the total
#'   unpenalized score, and `@jackknife$nobs` is the number of observation rows.
#'   Independent observation rows are assumed. The additional covariance is
#'   \eqn{A^{-1} J A^{-T}}, where \eqn{A} is the penalized Hessian and \eqn{J}
#'   is estimated from centered delete-one score pseudovalues.
#'
#' @returns An object of class `CRFspline`, `CRFpoly` or `CRFbern` containing the fitted model parameters and other relevant information depending on the method used for estimation. These objects support `predict()`, `fitted()`, `print()` and (except for `CRFbern`) `coef()`, `summary()` and `logLik()`.
#'
#' @aliases fit
#' @export
method(fit, biSurv) <- function(
  biSurv, # Should be of the form biSurv(time1, time2, event1, event2)
  method = c("polynomial", "spline", "bernstein"),
  control = list(),
  nleqslv.control = list(),
  fs.control = list(),
  ncores = 1,
  progress = TRUE,
  jackknife = FALSE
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
  nleqslv.control.new <- do.call(
    get("nleqslv.control", mode = "function"),
    nleqslv.control
  )

  if (method == "bernstein" && isFALSE(biSurv@univariate)) {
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

  fit
}
