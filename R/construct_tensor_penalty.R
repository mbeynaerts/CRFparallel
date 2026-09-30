construct_tensor_penalty <- function(object1, object2) {
  # See Reiss et al. (2014) for details on the construction of the penalty matrices
  df1 <- ncol(object1$X)
  df2 <- ncol(object2$X)

  S1 <- diag(df2) %x% object1$S
  S2 <- object2$S %x% diag(df1)

  return(list(S1 = S1, S2 = S2))
}
