logLik <- S7::new_external_generic("stats", "logLik", "object")

# For spline fits, `df` is the effective degrees of freedom
# tr((H + S_lambda)^{-1} H), with H the unpenalized and H + S_lambda the
# penalized Hessian (Wood, 2017).
S7::method(logLik, CRFspline) <- function(object, REML = FALSE, ...) {
  loglik <- if (REML) object@reml else object@loglik
  structure(
    loglik,
    df = spline_edf(object),
    nobs = nrow(object@model.matrix@model.matrix),
    class = "logLik"
  )
}

S7::method(logLik, CRFpoly) <- function(object, ...) {
  structure(
    object@loglik,
    df = length(object@coefficients@coefficients),
    nobs = nrow(object@model.matrix@model.matrix),
    class = "logLik"
  )
}

spline_edf <- function(object) {
  H <- object@hessian
  P <- object@penalized.hessian
  if (length(H) == 0 || length(P) == 0) {
    # Hessians are not available: fall back to the number of coefficients
    return(length(object@coefficients@coefficients))
  }
  sum(diag(solve(P, H)))
}
