# crossratio 0.1.0

* The package is renamed from CRFparallel to crossratio.
* `fit()` is now the generic re-exported from the generics package, so it no
  longer masks (or is masked by) `generics::fit()` from tidymodels packages.
  Unknown arguments, such as misspelled argument names, are an error.
* Spline and polynomial fits gain a `@converged` property, shown by `print()`
  and `summary()`. A spline fit has converged when the generalized
  Fellner-Schall method stopped before `maxiter` iterations; a polynomial fit
  when `nleqslv::nleqslv()` reports termination code 1 or 2.
* `summary()` gains a `level` argument for the confidence level of the Wald
  intervals (default 0.95). The columns of `coef()` of a summary are labelled
  by the corresponding probabilities, e.g. `5 %` and `95 %` for `level = 0.9`.
* The `@call` of a fitted model is now the user's `fit()` call instead of the
  internal estimation call.
* `spline.control()` checks that `scale` and `quantile` are `TRUE` or `FALSE`.
* New README and examples for all exported functions.

* `fit()` retains the original column-major coefficient ordering. `predict()`
  and spline tensor penalties now agree with that ordering. Models fitted using
  the temporary row-major fitting convention should be refitted.
* `fit(method = "spline")` retains the final unpenalized and penalized
  Hessians, and with `jackknife = TRUE` also computes a delete-one score
  sandwich covariance stored in `@jackknife$vcov`. `@vcov` keeps its existing
  Hessian-based formula. Knots, penalties and smoothing parameters are held
  fixed for the jackknife. `predict()` and `summary()` use `@vcov` by default
  and gain `vcov = "jackknife"` to use the jackknife covariance instead.

## Breaking changes

* The first argument of `fit()` is renamed from `biSurv` to `object`, as in
  `generics::fit()`.
* The unsupported `observed.region` argument of `spline.control()` is removed.
* Only `biSurv` is exported as a class; the fitted-model classes `CRFspline`,
  `CRFpoly` and `CRFbern` are now internal.
* `biSurv()` errors on tied times within a margin (the models assume no ties)
  and requires numeric event indicators to be coded 0/1.
* `predict()` for spline fits returns a single `.std_error` column, computed
  from the covariance selected with `vcov`. Fits stored in the old row-major
  coefficient layout are no longer supported.
* `spline.control()`: `knots` now holds all `dim - degree + 1` knots per margin
  (boundary knots included) and is used for the spline basis; `start` of the
  wrong length is an error instead of being silently replaced. The unused
  `knot.margin` argument of `efs.control()` is removed.
* `coef()` of a summary returns the coefficient table.

## Bug fixes

* `fit(method = "bernstein")` works again and `CRFbern` objects store the
  copula needed for `fitted()` and the new `predict()` method.
* `fit(method = "polynomial")` respects `degree` and `restrict_degree` from
  `polynomial.control()`, passes extra `nleqslv.control()` options to the
  solver, and `logLik()` returns the log-likelihood at the estimate.
* `print()` and `summary()` methods print properly.
* `biSurv()` checks the lengths of all variables, evaluates `data` with any
  column names, and detects univariate censoring correctly. `is.biSurv()`
  returns `FALSE` for other objects.
* `logLik()` of spline fits reports the effective degrees of freedom.
* `fitted()` and `predict()` without `new_data` return spline and polynomial
  fits in the order of the data.
* A warning is given when the generalized Fellner-Schall method does not
  converge.
* Builds no longer force C++11; the compiler's default C++ standard is used.
