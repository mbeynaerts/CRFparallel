#' Methods for fitted cross-ratio models
#'
#' Methods for the objects of class `CRFspline`, `CRFpoly` and `CRFbern`
#' returned by [fit()][fit.biSurv].
#'
#' @section Prediction:
#' ```
#' predict(object, new_data = NULL, se.fit = FALSE,
#'         interval = c("none", "confidence"), level = 0.95, log = TRUE,
#'         vcov = c("independence", "jackknife"))
#' ```
#' returns a data frame with the predicted log cross-ratio function
#' (`.pred`), or the cross-ratio function when `log = FALSE`.
#' Without `new_data`, predictions are made at the observed time pairs, in the
#' order of the data.
#' `new_data` is a data frame with two numeric columns of event times; its
#' columns are returned as `t1` and `t2`. When `se.fit = TRUE`, the column
#' `.std_error` contains standard errors (on the CRF scale obtained with the
#' delta method when `log = FALSE`), and `interval = "confidence"` adds Wald
#' confidence limits `.pred_lower` and `.pred_upper` at confidence level
#' `level`. On the CRF scale the limits are the exponentiated limits of the
#' log CRF. The intervals are pointwise, not simultaneous.
#'
#' For spline fits, `vcov` selects the covariance matrix: the Hessian-based
#' covariance in `@vcov` (`"independence"`, the default) or the delete-one
#' jackknife covariance in `@jackknife$vcov` (`"jackknife"`, only available
#' when the model was fitted with `jackknife = TRUE`). Bernstein fits only
#' support `new_data` and `log`.
#'
#' @section Summary:
#' ```
#' summary(object, level = 0.95, vcov = c("independence", "jackknife"))
#' ```
#' returns an object of class `summary.CRF` with the coefficients, their
#' standard errors and Wald confidence limits at confidence level `level`,
#' together with the convergence status of the fit. `vcov` is only available
#' for spline fits, as in `predict()`. `coef()` of a summary returns the
#' coefficient table, with the confidence limits labelled by their
#' probabilities (e.g. `2.5 %` and `97.5 %` when `level = 0.95`). Not
#' available for `CRFbern` objects.
#'
#' @section Other methods:
#' * `print(object)` shows the call, the model, whether estimation converged
#'   and the coefficients.
#' * `fitted(object)` (or `fitted.values(object)`) returns the fitted log
#'   cross-ratio function at the observed time pairs, in the order of the
#'   data.
#' * `coef(object)` returns the estimated coefficients (not for `CRFbern`).
#' * `logLik(object, REML = FALSE)` returns the log-likelihood (not for
#'   `CRFbern`). For spline fits, this is the penalized log-likelihood, or the
#'   restricted log-likelihood when `REML = TRUE`, and its `df` attribute holds
#'   the effective degrees of freedom.
#'
#' @seealso [fit()][fit.biSurv] to fit the models.
#'
#' @examples
#' set.seed(1)
#' n <- 200
#' u <- runif(n)
#' w <- runif(n)
#' v <- (u^-2 * (w^(-2 / 3) - 1) + 1)^(-1 / 2) # Clayton copula, CRF = 3
#' y <- biSurv(-log(u), -log(v))
#' f <- fit(y, method = "polynomial", progress = FALSE)
#'
#' # Cross-ratio function with 90% pointwise confidence intervals
#' grid <- data.frame(t1 = c(0.5, 1, 1.5), t2 = c(0.5, 1, 1.5))
#' predict(f, new_data = grid, interval = "confidence", level = 0.9, log = FALSE)
#'
#' s <- summary(f, level = 0.9)
#' s
#' coef(s)
#'
#' head(fitted(f))
#' logLik(f)
#'
#' @name CRF-methods
NULL
