#' Fit a cross-ratio function to bivariate survival data
#'
#' Estimates the cross-ratio function (CRF) of bivariate, possibly censored,
#' survival times. `fit()` is the generic re-exported from the
#' \pkg{generics} package; this page documents its method for [biSurv()]
#' objects.
#'
#' @param object A [biSurv()] object.
#' @param method A character string specifying the estimation method:
#'   `"polynomial"` for polynomial-based estimation, `"spline"` for penalized
#'   spline-based estimation and `"bernstein"` for Bernstein polynomial-based
#'   estimation (only for univariately censored data). Default is
#'   `"polynomial"`.
#' @param control An optional list of control parameters for the selected
#'   method. See [spline.control()] for spline-based estimation,
#'   [polynomial.control()] for polynomial-based estimation, and
#'   [bernstein.control()] for Bernstein-based estimation.
#' @param nleqslv.control An optional list of control parameters for the
#'   `nleqslv` solver of the estimating equations. See [nleqslv.control()] for
#'   details. Not used by the Bernstein method.
#' @param fs.control An optional list of control parameters for the
#'   generalized Fellner-Schall method. See [efs.control()] for details. Only
#'   used for spline-based estimation.
#' @param ncores An integer specifying the number of threads used for the
#'   likelihood computations. Default is 1.
#' @param progress Logical indicating whether to print progress messages
#'   during model fitting. Default is `TRUE`.
#' @param jackknife Logical indicating whether to calculate a delete-one
#'   score-based sandwich covariance for spline-based estimation. Default is
#'   `FALSE`. Ignored for other methods.
#' @param ... Not used. Supplying additional arguments is an error.
#'
#' @details
#' The cross-ratio function of two event times \eqn{T_1} and \eqn{T_2} is
#' \deqn{\theta(t_1, t_2) = \frac{\lambda_1(t_1 \mid T_2 = t_2)}{\lambda_1(t_1
#'   \mid T_2 > t_2)},}{theta(t1, t2) = lambda1(t1 | T2 = t2) / lambda1(t1 | T2
#'   > t2),}
#' the ratio of the hazard of \eqn{T_1} given that the second event happened
#' at \eqn{t_2} to the hazard given that it happened later. A value of 1
#' indicates no local dependence, values above 1 positive and values below 1
#' negative dependence.
#'
#' Three estimators are available:
#' * `"polynomial"` models \eqn{\log\theta(t_1, t_2)} with a bivariate
#'   polynomial and estimates it by maximizing a pseudo-likelihood.
#' * `"spline"` models \eqn{\log\theta(t_1, t_2)} with penalized
#'   tensor-product B-splines and maximizes the penalized pseudo-likelihood.
#'   The two smoothing parameters are selected with the generalized
#'   Fellner-Schall method.
#' * `"bernstein"` is a nonparametric estimator based on a Bernstein
#'   smoothed copula. It requires univariate censoring (both margins censored
#'   by the same censoring time), which is detected by [biSurv()].
#'
#' Coefficients use column-major tensor ordering, with the first margin
#' varying fastest.
#'
#' For spline fits, `@vcov` holds the Hessian-based ("independence")
#' covariance, `@hessian` and `@penalized.hessian` the final unpenalized and
#' penalized Hessians, and `@jackknife$vcov` the additional sandwich
#' covariance when requested. The jackknife evaluates scores at the fitted
#' coefficients, recalculates risk sets after each deletion, and holds knots,
#' smoothing parameters and penalty scaling fixed. It does not refit models or
#' account for smoothing selection uncertainty or smoothing bias. `@jackknife`
#' is an empty list when skipped. `predict()` and `summary()` use `@vcov` by
#' default; pass `vcov = "jackknife"` to use `@jackknife$vcov` instead.
#' `@jackknife$score.variance` stores the estimated variability of the total
#' unpenalized score, and `@jackknife$nobs` is the number of observation rows.
#' Independent observation rows are assumed. The additional covariance is
#' \eqn{A^{-1} J A^{-T}}, where \eqn{A} is the penalized Hessian and \eqn{J}
#' is estimated from centered delete-one score pseudovalues.
#'
#' @section Convergence:
#' `@converged` records whether estimation converged. For spline fits, the
#' generalized Fellner-Schall method has converged when a stopping criterion
#' ended the iterations before the maximum number of iterations
#' (`maxiter` in [efs.control()]) was reached; `@iterations` holds the number
#' of iterations that were run. For polynomial fits, the estimating equations
#' have converged when [nleqslv::nleqslv()] reports termination code 1 or 2.
#' A warning is given when estimation did not converge.
#'
#' @returns A fitted model object. Its class depends on `method`:
#'
#' * `"spline"`: a `CRFspline` object with properties `coefficients`,
#'   `lambda` (smoothing parameters), `vcov`, `hessian`, `penalized.hessian`,
#'   `jackknife`, `loglik` (penalized log-likelihood), `reml` (restricted
#'   log-likelihood), `iterations`, `converged`, `fitted.values`, the spline
#'   bases and `call`.
#' * `"polynomial"`: a `CRFpoly` object with properties `coefficients`,
#'   `degree`, `restrict_degree`, `vcov`, `loglik`, `converged`,
#'   `fitted.values` and `call`.
#' * `"bernstein"`: a `CRFbern` object with properties `m`, `tau`,
#'   `marginal_km` (Kaplan-Meier fits of both margins and of the censoring
#'   time), `copula`, `time`, `fitted.values` and `call`.
#'
#' Properties are accessed with `@`. See [CRF-methods] for the methods that
#' work with these objects.
#'
#' @seealso [biSurv()] to create the data object, [CRF-methods] for
#'   `predict()`, `summary()` and other methods, and [spline.control()],
#'   [polynomial.control()], [bernstein.control()], [efs.control()] and
#'   [nleqslv.control()] for the control parameters.
#'
#' @examples
#' # Clayton copula with parameter 2: the true cross-ratio function is
#' # constant and equal to 3
#' set.seed(1)
#' n <- 200
#' u <- runif(n)
#' w <- runif(n)
#' v <- (u^-2 * (w^(-2 / 3) - 1) + 1)^(-1 / 2)
#' t1 <- -log(u)
#' t2 <- -log(v)
#' cens <- rexp(n, rate = 0.3) # Same censoring time for both margins
#' y <- biSurv(
#'   pmin(t1, cens), pmin(t2, cens),
#'   event1 = t1 <= cens, event2 = t2 <= cens
#' )
#'
#' poly <- fit(y, method = "polynomial", progress = FALSE)
#' poly
#'
#' \donttest{
#' spline <- fit(
#'   y, method = "spline", control = list(dim = 6), progress = FALSE
#' )
#' summary(spline)
#'
#' bern <- fit(y, method = "bernstein", progress = FALSE)
#' predict(bern, new_data = data.frame(t1 = 0.5, t2 = 0.5), log = FALSE)
#' }
#'
#' @usage
#' \method{fit}{biSurv}(
#'   object,
#'   method = c("polynomial", "spline", "bernstein"),
#'   control = list(),
#'   nleqslv.control = list(),
#'   fs.control = list(),
#'   ncores = 1,
#'   progress = TRUE,
#'   jackknife = FALSE,
#'   ...
#' )
#'
#' @name fit.biSurv
#' @aliases fit
NULL

# Re-export the generic from the generics package. It is documented, with its
# method for biSurv objects, on the fit.biSurv page.
#' @importFrom generics fit
#' @export fit
NULL

# The method is a named function so that R CMD check can match it with its
# documented usage. S3 dispatch does not find it under this name, because the
# S3 class of biSurv objects is "CRFparallel::biSurv": the S7::method()
# registration at the end of this file is what makes fit() dispatch. The
# S3method(fit, biSurv) directive only satisfies the S3 consistency checks.
#' @exportS3Method generics::fit
fit.biSurv <- function(
  object,
  method = c("polynomial", "spline", "bernstein"),
  control = list(),
  nleqslv.control = list(),
  fs.control = list(),
  ncores = 1,
  progress = TRUE,
  jackknife = FALSE,
  ...
) {
  # Catch misspelled arguments, which would otherwise be swallowed by `...`
  n_unused <- ...length()
  if (n_unused > 0) {
    unused <- ...names()
    unused <- unused[!is.na(unused) & unused != ""]
    cli::cli_abort(c(
      "{.fun fit} received {n_unused} unused argument{?s}.",
      "x" = if (length(unused) > 0) "Unused: {.arg {unused}}."
    ))
  }
  # Store the user's call: inside the S3 method, match.call() names the method
  call <- match.call()
  call[[1]] <- as.name("fit")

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

  if (method == "bernstein" && isFALSE(object@univariate)) {
    cli::cli_abort(
      "Method 'Bernstein' is only available for univariate censored data."
    )
  }

  # Fit model based on specified method
  if (method == "spline") {
    efs.control.new <- do.call(efs.control, fs.control)
    fit <- estimate_spline(
      y = object@data,
      spline.control = control.new,
      efs.control = efs.control.new,
      nleqslv.control = nleqslv.control.new,
      progress = progress,
      ncores = ncores,
      jackknife = jackknife,
      call = call
    )
  } else if (method == "polynomial") {
    fit <- estimate_poly(
      y = object@data,
      nleqslv.control = nleqslv.control.new,
      poly.control = control.new,
      progress = progress,
      ncores = ncores,
      call = call
    )
  } else if (method == "bernstein") {
    fit <- estimate_bernstein(
      data = object@data,
      bernstein.control = control.new,
      progress = progress,
      ncores = ncores,
      call = call
    )
  }

  fit
}

S7::method(fit, biSurv) <- fit.biSurv
