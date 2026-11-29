# EFS based on Simon Wood's code in the mgcv package (see gam.fit4.r file)
# gam.control() details in mgcv.r
estimate_spline <- function(
  y,
  spline.control = list(),
  efs.control = list(),
  nleqslv.control = list(),
  progress = TRUE,
  ncores = 1,
  jackknife = FALSE
) {
  if (!is.logical(jackknife) || length(jackknife) != 1L || is.na(jackknife)) {
    cli::cli_abort("{.arg jackknife} must be TRUE or FALSE.")
  }
  RcppParallel::setThreadOptions(numThreads = ncores)
  on.exit(RcppParallel::setThreadOptions(numThreads = 1), add = TRUE)

  tiny <- .Machine$double.eps^0.5

  if (progress) {
    cli::cli_h1(
      "Generalized Fellner-Schall method for spline-based estimation"
    )
    cli::cli_inform(c("i" = "Starting now, at {format(Sys.time(), '%H:%M')}"))
    cli::cli_progress_step("Preparing data")
  }

  datalist <- prepare_data(y, ncores = ncores)

  if (progress) {
    cli::cli_progress_step("Constructing model and penalty matrices")
  }

  obj1 <- construct_spline(
    t = datalist$X[, 1],
    delta = datalist$delta[, 1],
    knots = spline.control$knots[[1]],
    dim = spline.control$dim,
    degree = spline.control$degree,
    type = spline.control$type,
    quantile = spline.control$quantile,
    scale = spline.control$scale,
    observed.region = spline.control$observed.region,
    knot.margin = spline.control$knot.margin
  )
  obj2 <- construct_spline(
    t = datalist$X[, 2],
    delta = datalist$delta[, 2],
    knots = spline.control$knots[[2]],
    dim = spline.control$dim,
    degree = spline.control$degree,
    type = spline.control$type,
    quantile = spline.control$quantile,
    scale = spline.control$scale,
    observed.region = spline.control$observed.region,
    knot.margin = spline.control$knot.margin
  )

  S <- construct_tensor_penalty(obj1, obj2)
  S1 <- S[[1]]
  S2 <- S[[2]]
  ncoef <- ncol(obj1$X) * ncol(obj2$X)

  lambda.init <- spline.control$lambda.init
  lambda.new <- lambda.init # Initial lambda = 1 in Wood (2017)

  if (progress) {
    cli::cli_progress_step("Fitting model on initial values", spinner = TRUE)
  }

  fit <- efsud_fit(
    start = spline.control$start,
    X1 = obj1$X,
    X2 = obj2$X,
    datalist = datalist,
    Sl = lambda.init[1] * S1 + lambda.init[2] * S2,
    control = nleqslv.control,
    ncores = ncores
  )
  k <- 1
  score <- rep(0, efs.control$maxiter)

  if (progress) {
    cli::cli_progress_bar(
      format = "{cli::pb_spin} Running iteration {cli::pb_current}",
      format_done = "Converged in {iter} iterations",
      format_failed = "Failed after {iter} iterations",
      total = efs.control$maxiter,
      clear = FALSE
    )
  }

  converged <- FALSE
  stop_reason <- NULL
  for (iter in 1:efs.control$maxiter) {
    l0 <- fit$REML

    lambda <- lambda.new

    # Some calculations to update lambda later...
    Sl <- lambda[1] * S1 + lambda[2] * S2
    Sl.inv <- sym_ginv(Sl)

    # Calculate V
    V <- solve(fit$hessian + Sl)

    # Calculate trSSj, trVS and bSb
    trSSj <- trVS <- bSb <- rep(0, length(S))
    for (i in seq_along(S)) {
      trSSj[i] <- sum(diag(Sl.inv %*% S[[i]]))
      trVS[i] <- sum(diag(V %*% S[[i]]))
      bSb[i] <- t(fit$beta) %*% S[[i]] %*% fit$beta
    }

    # Update lambdas
    a <- pmax(tiny, trSSj - trVS)
    update <- a / pmax(tiny, bSb)
    update[a == 0 & bSb == 0] <- 1
    update[!is.finite(update)] <- 1e6
    lambda.new <- pmin(update * lambda, efs.control$lambda.max)

    # Step length of update
    max.step <- max(abs(lambda.new - lambda))

    # Create new S.lambda matrix
    Sl.new <- lambda.new[1] * S1 + lambda.new[2] * S2

    fit <- efsud_fit(
      start = fit$beta,
      X1 = obj1$X,
      X2 = obj2$X,
      datalist = datalist,
      Sl = Sl.new,
      control = nleqslv.control,
      ncores = ncores
    )
    l1 <- fit$REML

    # Start of step control
    if (efs.control$step.control) {
      if (l1 > l0) {
        # Improvement
        if (max.step < 1) {
          # Consider step extension
          lambda2 <- pmin(lambda * update^(k * 2), exp(12))
          fit2 <- efsud_fit(
            start = fit$beta,
            X1 = obj1$X,
            X2 = obj2$X,
            datalist = datalist,
            Sl = lambda2[1] * S1 + lambda2[2] * S2,
            control = nleqslv.control,
            ncores = ncores
          )
          l2 <- fit2$REML
          if (l2 > l1) {
            # Improvement - accept extension
            lambda.new <- lambda2
            l1 <- l2
            fit <- fit2
            k <- k * 2
          }
        }
      } else {
        # No improvement
        lk <- l1
        lambda3 <- lambda.new
        while (lk < l0 && k > 1) {
          # Don't contract too much since the likelihood does not need to increase k > 0.001
          k <- k / 2 ## Contract step
          lambda3 <- pmin(lambda * update^k, efs.control$lambda.max)
          fit <- efsud_fit(
            start = fit$beta,
            X1 = obj1$X,
            X2 = obj2$X,
            datalist = datalist,
            Sl = lambda3[1] * S1 + lambda3[2] * S2,
            control = nleqslv.control,
            ncores = ncores
          )
          lk <- fit$REML
        }
        lambda.new <- lambda3
        l1 <- lk
        max.step <- max(abs(lambda.new - lambda))
        if (k < 1) k <- 1
      }
    } # end of step length control

    # save loglikelihood value
    score[iter] <- l1

    if (progress) {
      cli::cli_progress_update()
    }

    # Break procedure if REML change and step size are too small
    if (
      iter > 3 &&
        max(abs(diff(score[(iter - 3):iter]))) < efs.control$REML.tol &&
        max.step < efs.control$lambda.tol
    ) {
      converged <- TRUE
      break
    }

    # Stop if loglik is not changing
    if (iter == 1) {
      old.ll <- fit$ll
    } else {
      if (abs(old.ll - fit$ll) < efs.control$ll.tol) {
        stop_reason <- "Log-likelihood not changing"
        converged <- TRUE
        break
      }
      old.ll <- fit$ll
    }
  } # End of for loop

  if (progress) {
    cli::cli_progress_done(
      result = if (converged) "done" else "failed"
    )
    if (!is.null(stop_reason)) {
      cli::cli_alert_info(stop_reason)
    }
  }

  if (!converged) {
    cli::cli_warn(c(
      "The generalized Fellner-Schall method did not converge in {efs.control$maxiter} iterations.",
      "i" = "Increase {.code maxiter} in {.fun efs.control} or relax its tolerances."
    ))
  }

  penalized.hessian <- fit$hessian + lambda.new[1] * S1 + lambda.new[2] * S2
  bread <- solve(penalized.hessian)
  jackknife.result <- list()
  if (jackknife) {
    if (progress) {
      cli::cli_progress_step("Calculating delete-one jackknife covariance")
    }
    jackknife.result <- jackknife_spline(
      coef.vector = fit$beta,
      X1 = obj1$X,
      X2 = obj2$X,
      datalist = datalist,
      bread = bread,
      ncores = ncores
    )
  }

  X1 <- stats::predict(obj1$X, newx = y[, "time1"])
  X2 <- stats::predict(obj2$X, newx = y[, "time2"])

  final <- CRFspline(
    model.matrix = row_kron(X2, X1),
    idx = seq_len(ncoef),
    splines2_list = list(X1 = X1, X2 = X2),
    vcov = 2 * bread,
    hessian = fit$hessian,
    penalized.hessian = penalized.hessian,
    jackknife = jackknife.result,
    lambda = lambda.new,
    coefficients = fit$beta,
    loglik = fit$ll,
    reml = fit$REML,
    iterations = iter,
    call = match.call()
  )

  if (progress) {
    cli::cli_inform(c("i" = "Finished at {format(Sys.time(), '%H:%M')}"))
  }

  final
}
