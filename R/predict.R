predict <- S7::new_external_generic("stats", "predict", "object")

S7::method(predict, CRFpoly) <- function(
  object,
  new_data = NULL,
  se.fit = FALSE,
  interval = c("none", "confidence"),
  level = 0.95,
  log = TRUE,
  ...
) {
  interval <- match.arg(interval)
  idx <- object@model.matrix@idx

  if (is.null(new_data)) {
    X <- object@model.matrix@model.matrix[, idx, drop = FALSE]
    out <- data.frame(.pred = numeric(nrow(X)))
  } else {
    new_data <- check_new_data(new_data)
    d <- object@degree
    X <- row_kron(
      poly_basis(new_data[[2]], d),
      poly_basis(new_data[[1]], d)
    )[, idx, drop = FALSE]
    out <- data.frame(t1 = new_data[[1]], t2 = new_data[[2]])
  }

  predict_output(
    out,
    X = X,
    coefficients = object@coefficients@coefficients,
    vcov = object@vcov,
    se.fit = se.fit,
    interval = interval,
    level = level,
    log = log
  )
}

S7::method(predict, CRFspline) <- function(
  object,
  new_data = NULL,
  se.fit = FALSE,
  interval = c("none", "confidence"),
  level = 0.95,
  log = TRUE,
  vcov = c("independence", "jackknife"),
  ...
) {
  interval <- match.arg(interval)
  vcov <- match.arg(vcov)
  splines2_x <- object@splines2@splines2.x
  splines2_y <- object@splines2@splines2.y

  if (is.null(new_data)) {
    X <- row_kron(splines2_y, splines2_x)
    out <- data.frame(.pred = numeric(nrow(X)))
  } else {
    new_data <- check_new_data(new_data)
    X1 <- splines2::bSpline(
      new_data[[1]],
      degree = attr(splines2_x, "degree"),
      intercept = TRUE,
      knots = attr(splines2_x, "knots"),
      Boundary.knots = attr(splines2_x, "Boundary.knots")
    )
    X2 <- splines2::bSpline(
      new_data[[2]],
      degree = attr(splines2_y, "degree"),
      intercept = TRUE,
      knots = attr(splines2_y, "knots"),
      Boundary.knots = attr(splines2_y, "Boundary.knots")
    )
    X <- row_kron(X2, X1)
    out <- data.frame(t1 = new_data[[1]], t2 = new_data[[2]])
  }

  V <- if (se.fit || interval != "none") spline_vcov(object, vcov)

  predict_output(
    out,
    X = X,
    coefficients = object@coefficients@coefficients,
    vcov = V,
    se.fit = se.fit,
    interval = interval,
    level = level,
    log = log
  )
}

S7::method(predict, CRFbern) <- function(object, new_data = NULL, log = TRUE, ...) {
  if (is.null(new_data)) {
    out <- data.frame(.pred = numeric(nrow(object@time)))
    pred <- object@fitted.values
  } else {
    new_data <- check_new_data(new_data)
    out <- data.frame(t1 = new_data[[1]], t2 = new_data[[2]])
    pred <- bernstein_log_crf(object, new_data[[1]], new_data[[2]])
  }
  out$.pred <- if (log) pred else exp(pred)
  out
}

# Validate the `new_data` argument of the predict() methods
check_new_data <- function(new_data) {
  if (!is.data.frame(new_data)) {
    new_data <- as.data.frame(new_data)
  }
  if (ncol(new_data) != 2) {
    cli::cli_abort(
      "New data must have exactly two columns corresponding to two event times."
    )
  }
  if (!all(vapply(new_data, is.numeric, logical(1)))) {
    cli::cli_abort("All columns in new data must be numeric.")
  }
  new_data
}

# Add predictions, standard errors and confidence intervals of log(CRF) (or
# CRF when `log = FALSE`) to `out`.
predict_output <- function(
  out,
  X,
  coefficients,
  vcov,
  se.fit,
  interval,
  level,
  log
) {
  if (!is.numeric(level) || length(level) != 1 || level <= 0 || level >= 1) {
    cli::cli_abort("{.arg level} must be a single number between 0 and 1.")
  }

  pred <- as.vector(X %*% coefficients)
  out$.pred <- if (log) pred else exp(pred)

  if (se.fit || interval != "none") {
    se <- sqrt(rowSums((X %*% vcov) * X))
  }

  if (se.fit) {
    # Delta method on the CRF scale
    out$.std_error <- if (log) se else exp(pred) * se
  }

  if (interval == "confidence") {
    z <- stats::qnorm(1 - (1 - level) / 2)
    lower <- pred - z * se
    upper <- pred + z * se
    out$.pred_lower <- if (log) lower else exp(lower)
    out$.pred_upper <- if (log) upper else exp(upper)
  }

  out
}

# Covariance matrix of a spline fit: the Hessian-based ("independence")
# covariance in @vcov, or the delete-one jackknife sandwich covariance.
spline_vcov <- function(object, vcov = c("independence", "jackknife")) {
  vcov <- match.arg(vcov)
  if (vcov == "independence") {
    return(object@vcov)
  }
  V <- object@jackknife$vcov
  if (is.null(V)) {
    cli::cli_abort(c(
      "This fit does not contain a jackknife covariance.",
      "i" = "Refit the model with {.code fit(..., jackknife = TRUE)}."
    ))
  }
  V
}
