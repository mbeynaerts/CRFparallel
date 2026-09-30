predict <- S7::new_external_generic("stats", "predict", "object")

S7::method(predict, CRFpoly) <- function(
  object,
  new_data = NULL,
  se.fit = FALSE,
  interval = c("none", "confidence"),
  level = 0.95,
  log = TRUE
) {
  interval <- match.arg(interval)
  d <- object@degree

  if (missing(new_data) || is.null(new_data)) {
    X <- object@model.matrix@model.matrix
    if (!identical(attr(X, "coefficient.order"), "column-major")) {
      # Older fits stored a row-major design with column-major coefficients.
      columns <- as.vector(t(matrix(seq_len((d + 1)^2), d + 1)))
      X <- X[, columns, drop = FALSE]
    }
    X <- X[, object@model.matrix@idx, drop = FALSE]
    pred <- X %*% object@coefficients@coefficients
    out <- data.frame(.pred = as.vector(pred))
  } else {
    if (!is.data.frame(new_data)) {
      new_data <- as.data.frame(new_data)
      # cli::cli_abort("New data must be a data frame.")
    }
    if (ncol(new_data) != 2) {
      cli::cli_abort(
        "New data must have exactly two columns corresponding to two event times."
      )
    }
    if (!all(sapply(new_data, is.numeric))) {
      stop("All columns in new data must be numeric.")
    }
    X1 <- model.matrix(
      ~ poly(new_data[[1]], degree = d, raw = TRUE, simple = TRUE)
    )
    X2 <- model.matrix(
      ~ poly(new_data[[2]], degree = d, raw = TRUE, simple = TRUE)
    )
    X <- row_kron(X2, X1)[, object@model.matrix@idx]
    pred <- X %*% object@coefficients@coefficients
    out <- data.frame(t1 = new_data[[1]], t2 = new_data[[2]])
  }

  if (!log) {
    out$.pred <- as.vector(exp(pred))
  } else {
    out$.pred <- as.vector(pred)
  }

  if (se.fit || interval != "none") {
    se.logtheta <- sqrt(rowSums((X %*% object@vcov) * X))
  }

  if (se.fit) {
    out$.std_error <- as.vector(se.logtheta)
    if (!log) {
      out$.std_error <- as.vector(exp(pred) * se.logtheta)
    }
  }

  if (interval == "confidence") {
    z <- qnorm(1 - (1 - level) / 2)
    lower <- pred - z * se.logtheta
    upper <- pred + z * se.logtheta
    if (!log) {
      out$.pred_lower <- as.vector(exp(lower))
      out$.pred_upper <- as.vector(exp(upper))
    } else {
      out$.pred_lower <- as.vector(lower)
      out$.pred_upper <- as.vector(upper)
    }
  }

  return(out)
}

S7::method(predict, CRFspline) <- function(
  object,
  new_data = NULL,
  se.fit = FALSE,
  interval = c("none", "confidence"),
  level = 0.95,
  log = TRUE
) {
  interval <- match.arg(interval)
  if (missing(new_data) || is.null(new_data)) {
    X <- row_kron(object@splines2@splines2.y, object@splines2@splines2.x)
    pred <- X %*% object@coefficients@coefficients
    out <- data.frame(.pred = as.vector(pred))
  } else {
    if (!is.data.frame(new_data)) {
      new_data <- as.data.frame(new_data)
      # stop("New data must be a data frame.")
    }
    if (ncol(new_data) != 2) {
      cli::cli_abort(
        "New data must have exactly two columns corresponding to two event times."
      )
    }
    if (!all(sapply(new_data, is.numeric))) {
      stop("All columns in new data must be numeric.")
    }

    splines2_x <- object@splines2@splines2.x
    splines2_y <- object@splines2@splines2.y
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
    pred <- X %*% object@coefficients@coefficients
    out <- data.frame(t1 = new_data[[1]], t2 = new_data[[2]])
  }

  if (!log) {
    out$.pred <- as.vector(exp(pred))
  } else {
    out$.pred <- as.vector(pred)
  }

  if (se.fit || interval != "none") {
    covariance <- S7::props(object)$jackknife$vcov
    if (is.null(covariance)) {
      covariance <- object@vcov
    }
    se.logtheta <- sqrt(rowSums((X %*% covariance) * X))
  }

  if (se.fit) {
    out$.std_error <- as.vector(se.logtheta)
    if (!log) {
      out$.std_error <- as.vector(exp(pred) * se.logtheta)
    }
  }

  if (interval == "confidence") {
    z <- qnorm(1 - (1 - level) / 2)
    lower <- pred - z * se.logtheta
    upper <- pred + z * se.logtheta
    if (!log) {
      out$.pred_lower <- as.vector(exp(lower))
      out$.pred_upper <- as.vector(exp(upper))
    } else {
      out$.pred_lower <- as.vector(lower)
      out$.pred_upper <- as.vector(upper)
    }
  }

  return(out)
}
