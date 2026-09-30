# CRFparallel 0.1.0

* `fit()` now uses prediction's tensor coefficient ordering in spline and
  polynomial fitting, including gradients and Hessians. Existing models should
  be refitted to use the corrected convention.
* `fit(method = "spline")` additionally stores a delete-one score sandwich in
  `@jackknife$vcov`, and retains the final unpenalized and penalized Hessians.
  `@vcov` keeps its existing Hessian-based formula. Use `jackknife = FALSE` to
  skip the extra calculation. Knots, penalties and smoothing parameters are held
  fixed for the jackknife; prediction and summary still use `@vcov`.
