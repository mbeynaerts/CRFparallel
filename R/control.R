#' Initialize control parameters of the generalized Fellner-Schall method
#'
#' @param lambda.tol Absolute tolerance for the difference in smoothing parameters between subsequent iterations. Default is `0.1`.
#' @param REML.tol Absolute tolerance for the difference in Restricted Maximum Likelihood between subsequent iterations. Default is `0.01`.
#' @param ll.tol Absolute tolerance for the difference in log-likelihood between subsequent iterations. Default is `0.01`.
#' @param maxiter Maximum number of iterations. Default is `100`.
#' @param lambda.max Maximum value of the smoothing parameters. Updated smoothing parameters are capped at this value. Default is `exp(15)`.
#' @param step.control A logical indicating whether step acceleration in the generalized Fellner-Schall method is used. Default is `FALSE`.
#'
#' @returns A named list of control parameters.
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
#' @param method A character string specifying the nonlinear equation solver to use. See the `method` argument in [nleqslv::nleqslv()] for details. Default is "Broyden".
#' @param global A character string specifying the global strategy. See the `global` argument in [nleqslv::nleqslv()] for details. Default is "cline".
#' @param ... Any other arguments passed to [nleqslv::nleqslv()]. See the `control` argument in [nleqslv::nleqslv()] for details.
#'
#' @returns A named list of control parameters.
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
#' @param type A character string specifying the type of penalty applied to the B-spline basis. Options are `"ps"` for B-splines with second-order difference penalty (P-splines), `"bs"` for B-splines with integrated squared derivative penalty, and `"gps"` for generalized P-splines. Default is `"ps"`.
#' @param degree An integer specifying the degree of the spline basis. Default is 3.
#' @param dim An integer specifying the number of basis functions to use in each dimension. Must be larger than `degree`. Default is 10.
#' @param start An optional numeric vector of length `dim^2` specifying the starting values of the spline coefficients. Default is a vector of 1s.
#' @param lambda.init Numeric vector with the two initial smoothing parameters. Default is `c(1, 1)`.
#' @param scale Logical indicating whether to scale the penalty matrices for numerical stability. Default is `TRUE`.
#' @param quantile Logical indicating whether to use quantile-based knot placement. Default is `FALSE`. Note that quantile-based knots are not supported for spline of type `"ps"`.
#' @param observed.region Logical indicating whether knot placement should be based on the observed data only (`TRUE`) or on the entire data including censored observations (`FALSE`). Currently `TRUE` is not supported and defaults to `FALSE`.
#' @param knots An optional list of two numeric vectors, one per margin, each containing all `dim - degree + 1` knots of the B-spline basis in ascending order: the lower boundary knot, the interior knots and the upper boundary knot. All observed times must lie within the boundary knots, and knots must be equidistant for type `"ps"`. If `NULL`, knots are placed automatically based on `dim`, `degree`, `quantile` and `knot.margin`. Default is `NULL`.
#' @param knot.margin Relative margin added to the observed time range for boundary knots. Ignored when `knots` is supplied. Default is `0.001`.
#'
#' @returns A named list of control parameters for spline-based estimation.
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
  observed.region = FALSE, # TRUE not supported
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
    observed.region = FALSE,
    knots = knots,
    knot.margin = knot.margin
  )
}


#' Initializing polynomial parameters
#'
#' @param degree An integer specifying the degree of the polynomial in each margin. Default is 3.
#' @param restrict_degree An integer specifying the maximal total degree of the terms \eqn{t_1^a t_2^b} (\eqn{a + b \le} `restrict_degree`) included in the model. Cannot exceed `degree`. Default is 3.
#'
#' @returns A named list of control parameters for polynomial maximum likelihood estimation.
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
#' @param m An integer specifying the Bernstein order. Default is 10.
#'
#' @returns A named list of control parameters for the Bernstein method.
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
