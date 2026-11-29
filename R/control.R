#' Initialize control parameters of the generalized Fellner-Schall method
#'
#' Control parameters for the generalized Fellner-Schall method, which selects
#' the two smoothing parameters of spline fits. Pass them to
#' [fit()][fit.biSurv] as `fs.control`, either as a call to `efs.control()` or
#' as a list of the arguments to change.
#'
#' @param lambda.tol Absolute tolerance for the difference in smoothing parameters between subsequent iterations. Default is `0.1`.
#' @param REML.tol Absolute tolerance for the difference in Restricted Maximum Likelihood between subsequent iterations. Default is `0.01`.
#' @param ll.tol Absolute tolerance for the difference in log-likelihood between subsequent iterations. Default is `0.01`.
#' @param maxiter Maximum number of iterations. Default is `100`.
#' @param lambda.max Maximum value of the smoothing parameters. Updated smoothing parameters are capped at this value. Default is `exp(15)`.
#' @param step.control A logical indicating whether step acceleration in the generalized Fellner-Schall method is used. Default is `FALSE`.
#'
#' @details The iterations stop when, after more than three iterations, the
#'   restricted log-likelihood changed by less than `REML.tol` over the last
#'   four iterations and the smoothing parameters changed by less than
#'   `lambda.tol`, or when the log-likelihood changed by less than `ll.tol`
#'   between two subsequent iterations. The fit has converged when one of these
#'   criteria stopped the iterations before `maxiter` was reached.
#'
#' @returns A named list of control parameters.
#'
#' @seealso [fit()][fit.biSurv], [spline.control()]
#'
#' @examples
#' efs.control(maxiter = 200)
#'
#' @export
efs.control <- function(
  lambda.tol = 0.1,
  REML.tol = 0.01,
  ll.tol = 0.01,
  maxiter = 100L,
  lambda.max = exp(15),
  step.control = FALSE
) {
  for (arg in c("lambda.tol", "REML.tol", "ll.tol", "lambda.max")) {
    value <- get(arg)
    if (!is.numeric(value) || length(value) != 1 || is.na(value) || value <= 0) {
      cli::cli_abort("{.arg {arg}} must be a single positive number.")
    }
  }
  maxiter <- check_integer(maxiter, "maxiter")
  if (!isTRUE(step.control) && !isFALSE(step.control)) {
    cli::cli_abort("{.arg step.control} must be TRUE or FALSE.")
  }

  list(
    lambda.tol = lambda.tol,
    REML.tol = REML.tol,
    ll.tol = ll.tol,
    maxiter = maxiter,
    lambda.max = lambda.max,
    step.control = step.control
  )
}

#' Initialize control parameters for `nleqslv` solvers
#'
#' Control parameters for [nleqslv::nleqslv()], which solves the estimating
#' equations of the polynomial and spline fits. Pass them to
#' [fit()][fit.biSurv] as `nleqslv.control`, either as a call to
#' `nleqslv.control()` or as a list of the arguments to change.
#'
#' @param method A character string specifying the nonlinear equation solver to use. See the `method` argument in [nleqslv::nleqslv()] for details. Default is "Broyden".
#' @param global A character string specifying the global strategy. See the `global` argument in [nleqslv::nleqslv()] for details. Default is "cline".
#' @param ... Any other arguments passed to [nleqslv::nleqslv()]. See the `control` argument in [nleqslv::nleqslv()] for details.
#'
#' @returns A named list of control parameters.
#'
#' @seealso [fit()][fit.biSurv], [nleqslv::nleqslv()]
#'
#' @examples
#' nleqslv.control(method = "Newton", maxit = 500)
#'
#' @export
nleqslv.control <- function(method = "Broyden", global = "cline", ...) {
  if (!(method %in% c("Broyden", "Newton"))) {
    cli::cli_abort("Method should either be Broyden or Newton.")
  }

  if (
    !(global %in%
      c("dbldog", "pwldog", "cline", "qline", "gline", "hook", "none"))
  ) {
    cli::cli_abort(
      "Global should be a global strategy supported by {.fun nleqslv::nleqslv}."
    )
  }
  list(method = method, global = global, ...)
}

#' Initializing spline parameters
#'
#' Control parameters for spline-based estimation, in which the log
#' cross-ratio function is modelled with a tensor product of two B-spline
#' bases with `dim` basis functions each. Pass them to [fit()][fit.biSurv] as
#' `control`, either as a call to `spline.control()` or as a list of the
#' arguments to change.
#'
#' @param type A character string specifying the type of penalty applied to the B-spline basis. Options are `"ps"` for B-splines with second-order difference penalty (P-splines), `"bs"` for B-splines with integrated squared derivative penalty, and `"gps"` for generalized P-splines. Default is `"ps"`.
#' @param degree An integer specifying the degree of the spline basis. Default is 3.
#' @param dim An integer specifying the number of basis functions to use in each dimension. Must be larger than `degree`. Default is 10.
#' @param start An optional numeric vector of length `dim^2` specifying the starting values of the spline coefficients. Default is a vector of 1s.
#' @param lambda.init Numeric vector with the two initial smoothing parameters. Default is `c(1, 1)`.
#' @param scale Logical indicating whether to scale the penalty matrices for numerical stability. Default is `TRUE`.
#' @param quantile Logical indicating whether to use quantile-based knot placement. Default is `FALSE`. Note that quantile-based knots are not supported for spline of type `"ps"`.
#' @param knots An optional list of two numeric vectors, one per margin, each containing all `dim - degree + 1` knots of the B-spline basis in ascending order: the lower boundary knot, the interior knots and the upper boundary knot. All observed times must lie within the boundary knots, and knots must be equidistant for type `"ps"`. If `NULL`, knots are placed automatically based on `dim`, `degree`, `quantile` and `knot.margin`. Default is `NULL`.
#' @param knot.margin Relative margin added to the observed time range for boundary knots. Ignored when `knots` is supplied. Default is `0.001`.
#'
#' @returns A named list of control parameters for spline-based estimation.
#'
#' @seealso [fit()][fit.biSurv], [efs.control()]
#'
#' @examples
#' spline.control(dim = 8, type = "bs")
#'
#' # User-supplied knots: dim - degree + 1 = 5 knots per margin
#' spline.control(dim = 7, knots = list(seq(0, 4, by = 1), seq(0, 2, by = 0.5)))
#'
#' @export
spline.control <- function(
  type = c("ps", "bs", "gps"),
  degree = 3L,
  dim = 10L,
  start = NULL,
  lambda.init = c(1, 1),
  scale = TRUE,
  quantile = FALSE,
  knots = NULL,
  knot.margin = 0.001
) {
  type <- match.arg(type)
  degree <- check_integer(degree, "degree")
  dim <- check_integer(dim, "dim")

  if (dim <= degree) {
    cli::cli_abort(
      "{.arg dim} ({dim}) must be larger than {.arg degree} ({degree})."
    )
  }

  if (is.null(start)) {
    start <- rep(1, dim^2)
  } else if (!is.numeric(start) || length(start) != dim^2) {
    cli::cli_abort(
      "{.arg start} must be a numeric vector of length {.code dim^2} = {dim^2}."
    )
  }

  if (!is.numeric(knot.margin) || length(knot.margin) != 1 || knot.margin < 0) {
    cli::cli_abort("{.arg knot.margin} must be a non-negative number.")
  }

  if (!isTRUE(scale) && !isFALSE(scale)) {
    cli::cli_abort("{.arg scale} must be TRUE or FALSE.")
  }

  if (!isTRUE(quantile) && !isFALSE(quantile)) {
    cli::cli_abort("{.arg quantile} must be TRUE or FALSE.")
  }

  if (!is.numeric(lambda.init) || length(lambda.init) != 2) {
    cli::cli_abort("{.arg lambda.init} must be a numeric vector of length 2.")
  }

  # Equidistant knot placement for "ps"
  if (type == "ps" && quantile) {
    quantile <- FALSE
    cli::cli_warn(
      "Quantile-based knots are not supported for type `ps`. {.arg quantile} set to `FALSE`"
    )
  }

  if (!is.null(knots)) {
    check_knots(knots, type, dim, degree)
  }

  list(
    type = type,
    degree = degree,
    dim = dim,
    start = start,
    lambda.init = lambda.init,
    scale = scale,
    quantile = quantile,
    knots = knots,
    knot.margin = knot.margin
  )
}


#' Initializing polynomial parameters
#'
#' Control parameters for polynomial-based estimation, in which the log
#' cross-ratio function is modelled with a bivariate polynomial. Pass them to
#' [fit()][fit.biSurv] as `control`, either as a call to
#' `polynomial.control()` or as a list of the arguments to change.
#'
#' @param degree An integer specifying the degree of the polynomial in each margin. Default is 3.
#' @param restrict_degree An integer specifying the maximal total degree of the terms \eqn{t_1^a t_2^b} (\eqn{a + b \le} `restrict_degree`) included in the model. Cannot exceed `degree`. Default is 3.
#'
#' @returns A named list of control parameters for polynomial maximum likelihood estimation.
#'
#' @seealso [fit()][fit.biSurv]
#'
#' @examples
#' # Terms t1^a * t2^b with a, b <= 2 and a + b <= 2
#' polynomial.control(degree = 2, restrict_degree = 2)
#'
#' @export
polynomial.control <- function(
  degree = 3L,
  restrict_degree = 3L
) {
  degree <- check_integer(degree, "degree")
  restrict_degree <- check_integer(restrict_degree, "restrict_degree")

  if (restrict_degree > degree) {
    cli::cli_abort(
      "{.arg restrict_degree} ({restrict_degree}) cannot exceed {.arg degree} ({degree})."
    )
  }

  list(
    degree = degree,
    restrict_degree = restrict_degree
  )
}


#' Initializing Bernstein polynomial parameters
#'
#' Control parameters for the nonparametric Bernstein estimator, which is only
#' available for univariately censored data. Pass them to
#' [fit()][fit.biSurv] as `control`, either as a call to `bernstein.control()`
#' or as a list of the arguments to change.
#'
#' @param m An integer specifying the Bernstein order. Default is 10.
#'
#' @returns A named list of control parameters for the Bernstein method.
#'
#' @seealso [fit()][fit.biSurv]
#'
#' @examples
#' bernstein.control(m = 15)
#'
#' @export
bernstein.control <- function(m = 10L) {
  m <- check_integer(m, "m")
  list(m = m) # Currently only fixed order until order selection is implemented
}

# Check that `x` is a single positive whole number and return it as an integer
check_integer <- function(x, arg) {
  if (
    !is.numeric(x) || length(x) != 1 || is.na(x) || x < 1 || x %% 1 != 0
  ) {
    cli::cli_abort("{.arg {arg}} must be a positive integer.")
  }
  as.integer(x)
}
