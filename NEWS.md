# CRFparallel 0.1.0

* `fit()` retains the original column-major coefficient ordering. `predict()`
  and spline tensor penalties now agree with that ordering. Models fitted using
  the temporary row-major fitting convention should be refitted.
* `fit(method = "spline")` additionally stores a delete-one score sandwich in
  `@jackknife$vcov`, and retains the final unpenalized and penalized Hessians.
  `@vcov` keeps its existing Hessian-based formula. Use `jackknife = FALSE` to
  skip the extra calculation. Knots, penalties and smoothing parameters are held
  fixed for the jackknife; prediction and summary still use `@vcov`.
