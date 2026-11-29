# Hessian of the (penalized) negative log-likelihood of the spline model
hessian_spline <- function(
  coef.vector,
  X1,
  X2,
  Sl = NULL,
  datalist,
  ncores = 1,
  batch_size = 1000
) {
  if (ncores > 1) {
    hessian <- hessian_fast_batched_parallel(
      datalist = datalist,
      x = coef.vector,
      X1 = X1,
      X2 = X2,
      batch_size = batch_size
    )
  } else {
    hessian <- hessian_fast_batched(
      datalist = datalist,
      x = coef.vector,
      X1 = X1,
      X2 = X2,
      batch_size = batch_size
    )
  }

  if (!is.null(Sl)) {
    hessian <- hessian + Sl
  }

  hessian
}

# Hessian of the negative log-likelihood of the polynomial model
hessian_poly <- function(beta, X1, X2, datalist, idx) {
  hessian_poly_batched_parallel(beta, datalist, idx, X1, X2)
}
