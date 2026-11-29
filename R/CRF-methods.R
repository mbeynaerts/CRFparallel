#' Methods for fitted cross-ratio models
#'
#' Methods for the objects of class `CRFspline`, `CRFpoly` and `CRFbern`
#' returned by [fit()].
#'
#' @section Prediction:
#' `predict(object, new_data = NULL, se.fit = FALSE, interval = c("none",
#' "confidence"), level = 0.95, log = TRUE, vcov = c("independence",
#' "jackknife"))` returns a data frame with the predicted log cross-ratio
#' function (`.pred`), or the cross-ratio function when `log = FALSE`.
#' Without `new_data`, predictions are made at the observed time pairs.
#' `new_data` is a data frame with two numeric columns of event times; its
#' columns are returned as `t1` and `t2`. When `se.fit = TRUE`, the column
#' `.std_error` contains standard errors (on the CRF scale obtained with the
#' delta method when `log = FALSE`), and `interval = "confidence"` adds Wald
#' confidence limits `.pred_lower` and `.pred_upper` at confidence level
#' `level`. For spline fits, `vcov` selects the covariance matrix: the
#' Hessian-based covariance in `@vcov` (`"independence"`, the default) or the
#' delete-one jackknife covariance in `@jackknife$vcov` (`"jackknife"`, only
#' available when the model was fitted with `jackknife = TRUE`). Bernstein fits
#' only support `new_data` and `log`.
#'
#' @section Other methods:
#' * `fitted(object)` returns the fitted log cross-ratio function at the
#'   observed time pairs.
#' * `coef(object)` returns the estimated coefficients (not for `CRFbern`).
#' * `summary(object, vcov = c("independence", "jackknife"))` returns the
#'   coefficients with standard errors and 95% Wald confidence limits (not for
#'   `CRFbern`; `vcov` only for spline fits, as in `predict()`).
#'   `coef()` of a summary returns this table.
#' * `logLik(object, REML = FALSE)` returns the log-likelihood (not for
#'   `CRFbern`). For spline fits, this is the penalized log-likelihood, or the
#'   restricted log-likelihood when `REML = TRUE`, and its `df` attribute holds
#'   the effective degrees of freedom.
#'
#' @name CRF-methods
NULL
