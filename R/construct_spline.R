construct_spline <- function(
  t,
  delta,
  dim,
  degree = 3,
  type = "ps",
  quantile = FALSE,
  scale = TRUE,
  observed.region = FALSE,
  m2 = degree - 1,
  knot.margin = 0.001,
  knots = NULL
) {
  # Create knot sequence for spline ----
  nk <- dim - degree + 1 # Number of knots, including both boundary knots
  user_knots <- !is.null(knots)

  if (!user_knots) {
    # Equidistant knots slightly beyond the observed range
    xl <- min(t)
    xu <- max(t)
    xr <- xu - xl
    xl <- xl - xr * knot.margin # Left boundary knot
    xu <- xu + xr * knot.margin # Right boundary knot
    knots <- seq(from = xl, to = xu, length.out = nk)
  } else if (min(t) < knots[1] || max(t) > knots[nk]) {
    cli::cli_abort("All observed times must lie within the boundary knots.")
  }
  internal_knots <- knots[-c(1, nk)]
  boundary.knots <- knots[c(1, nk)]

  if (quantile && !user_knots) {
    probs <- seq(0, 1, length.out = nk)[-c(1, nk)]
    internal_knots <- if (observed.region) {
      stats::quantile(t[delta == 1], probs = probs, names = FALSE)
    } else {
      stats::quantile(t, probs = probs, names = FALSE)
    }
  }
  X <- splines2::bSpline(
    t,
    degree = degree,
    intercept = TRUE,
    knots = internal_knots,
    Boundary.knots = boundary.knots
  )
  stopifnot(dim == ncol(X))
  df <- ncol(X)

  # Create penalty matrix S = t(D1) %*% D1 if necessary ----
  if (type == "bs") {
    ## Integrated squared derivative penalty ----
    knots_padded <- sort(c(internal_knots, rep(boundary.knots, degree + 1))) # Padded boundary knots from splineDesign logic
    pord <- degree - m2
    k0 <- knots_padded[(degree + 1):(degree + nk)] # uses padded boundary knots like in splineDesign
    h <- diff(k0)
    h1 <- rep(h / pord, each = pord)
    k1 <- cumsum(c(k0[1], h1))

    D <- splines2::bSpline(
      k1,
      degree = degree,
      intercept = TRUE,
      knots = internal_knots,
      Boundary.knots = boundary.knots,
      derivs = m2
    )
    P <- solve(matrix(
      rep(seq(-1, 1, length.out = pord + 1), pord + 1)^rep(
        0:pord,
        each = pord + 1
      ),
      pord + 1,
      pord + 1
    ))
    i1 <- rep(1:(pord + 1), pord + 1) + rep(1:(pord + 1), each = pord + 1) ## i + j
    H <- matrix((1 + (-1)^(i1 - 2)) / (i1 - 1), pord + 1, pord + 1)
    W1 <- t(P) %*% H %*% P
    h <- h / 2 ## map integration interval to [-1,1] for maximum stability
    ## Create the non-zero diagonals of the W matrix...
    D1 <- compute_D1_R(D, W1, h, pord)
    S <- crossprod(D1)
  } else if (type == "ps") {
    ## Discrete penalty ----
    D1 <- diff(diag(df), differences = m2)
    S <- crossprod(D1)
  } else if (type == "gps") {
    M1 <- M2 <- c()
    knots_padded <- sort(c(internal_knots, rep(boundary.knots, degree + 1))) # Padded boundary knots from splineDesign logic

    # W1
    for (i in 1:(dim - 1)) {
      M1[i] <- knots_padded[degree + 1 + i] - knots_padded[i + 1]
    }
    # W2
    for (i in 1:(dim - 2)) {
      M2[i] <- knots_padded[degree + 1 + i] - knots_padded[i + 2]
    }

    W1 <- diag(M1) / (degree + 1 - 1)
    W2 <- diag(M2) / (degree + 1 - 2)

    D1 <- solve(W2) %*% diff(diag(dim - 1)) %*% solve(W1) %*% diff(diag(dim))
    S <- crossprod(D1)
  }

  # Scaling the penalty matrix S ----
  if (scale) {
    maXX <- norm(crossprod(X), type = 'F')
    maS <- norm(S, type = "F") / maXX
    S <- S / maS
    D1 <- D1 / sqrt(maS)
  } else {
    maS <- NULL
  }

  list(
    X = X, # Note that this is a splines2 object
    S = S,
    D = D1,
    S.scale = maS
  )
}

compute_D1_R <- function(D, W1, h, pord) {
  ld0 <- rep(sdiag_cpp(W1), length(h)) * rep(h, each = pord + 1)
  i1 <- c(
    rep(1:pord, length(h)) + rep(0:(length(h) - 1) * (pord + 1), each = pord),
    length(ld0)
  )
  ld <- ld0[i1] # extract elements for leading diagonal
  i0 <- 1:(length(h) - 1) * pord + 1
  i2 <- 1:(length(h) - 1) * (pord + 1)
  ld[i0] <- ld[i0] + ld0[i2] # add on extra parts for overlap
  B <- matrix(0, pord + 1, length(ld))
  B[1, ] <- ld
  for (k in 1:pord) {
    # create the other diagonals...
    diwk <- sdiag_cpp(W1, k) ## kth diagonal of W1
    ind <- 1:(length(ld) - k)
    B[k + 1, ind] <- (rep(h, each = pord) *
      rep(c(diwk, rep(0, k - 1)), length(h)))[ind]
  }
  # B now contains the non-zero diagonals of W
  B <- band_chol_cpp(B) # Banded cholesky factor.
  # Multiply D by the Cholesky factor
  D1 <- B[1, ] * D
  for (k in 1:pord) {
    ind <- 1:(nrow(D) - k)
    D1[ind, ] <- D1[ind, ] + B[k + 1, ind] * D[ind + k, ]
  }
  D1
}
