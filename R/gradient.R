# Gradient of the (penalized) negative log-likelihood of the spline model.
# `ncores` is unused but required, because nleqslv passes the same arguments to
# gradient_spline() and hessian_spline().
gradient_spline <- function(
  coef.vector,
  X1,
  X2,
  datalist,
  Sl = NULL,
  ncores = 1
) {
  gradient <- as.vector(gradient_fast(coef.vector, datalist, X1, X2))

  if (!is.null(Sl)) {
    gradient <- gradient + as.vector(Sl %*% coef.vector)
  }

  gradient
}

# Gradient of the negative log-likelihood of the polynomial model
gradient_poly <- function(beta, X1, X2, datalist, idx) {
  as.vector(gradient_poly_fast(beta, datalist, idx, X1, X2))
}
