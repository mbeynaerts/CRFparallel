estimate_poly <- function(
  y,
  nleqslv.control,
  poly.control,
  progress = TRUE,
  ncores = 1,
  call = match.call()
) {
  RcppParallel::setThreadOptions(numThreads = ncores)
  on.exit(RcppParallel::setThreadOptions(numThreads = 1), add = TRUE)

  degree <- poly.control$degree
  restrict_degree <- poly.control$restrict_degree

  if (progress) {
    cli::cli_h1(
      "Maximum likelihood for polynomial-based estimation"
    )
    cli::cli_alert("Starting now, at {Sys.time()}")
    cli::cli_progress_step("Preparing data")
  }

  datalist <- prepare_data(y, ncores = ncores)

  if (progress) {
    cli::cli_progress_step("Constructing model matrix")
  }

  X1 <- poly_basis(datalist$X[, 1], degree)
  X2 <- poly_basis(datalist$X[, 2], degree)
  model.matrix <- row_kron(X2, X1)

  # Column-major (0-based) indices of the coefficients with total degree
  # <= restrict_degree
  idx <- keep_indices(
    poly_degree = degree,
    restrict_degree = restrict_degree
  )

  if (progress) {
    cli::cli_progress_step("Estimating model parameters")
  }

  beta <- nleqslv::nleqslv(
    x = rep(0, length(idx)),
    fn = gradient_poly,
    jac = hessian_poly,
    method = nleqslv.control$method,
    global = nleqslv.control$global,
    control = nleqslv.control[
      setdiff(names(nleqslv.control), c("method", "global"))
    ],
    idx = idx,
    datalist = datalist,
    X1 = X1,
    X2 = X2
  )
  # nleqslv termination codes 1 and 2 indicate convergence
  converged <- beta$termcd %in% c(1L, 2L)
  if (!converged) {
    cli::cli_warn(c(
      "The polynomial estimating equations may not have been solved.",
      "i" = "{.fun nleqslv::nleqslv}: {beta$message}"
    ))
  }

  if (progress) {
    cli::cli_progress_step("Calculating variance-covariance matrix")
  }

  V <- hessian_poly(beta$x, X1 = X1, X2 = X2, datalist = datalist, idx = idx)

  # Log-likelihood at the estimate (loglikC() returns -loglik and expects the
  # full coefficient vector)
  full <- numeric(ncol(model.matrix))
  full[idx + 1] <- beta$x
  loglik <- -loglikC(full, datalist, X1, X2)

  if (progress) {
    cli::cli_progress_step("Creating output")
  }

  final <- CRFpoly(
    poly.control,
    model.matrix = model.matrix[datalist$row_order, , drop = FALSE],
    idx = idx + 1, # Convert C++ idx to R idx
    vcov = solve(V),
    coefficients = beta$x,
    loglik = loglik,
    converged = converged,
    call = call
  )

  if (progress) {
    cli::cli_alert("Finished at {Sys.time()}")
  }

  final
}

# Raw polynomial basis (1, t, ..., t^degree)
poly_basis <- function(t, degree) {
  outer(t, 0:degree, `^`)
}
