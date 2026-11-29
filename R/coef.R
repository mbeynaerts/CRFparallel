coef <- S7::new_external_generic("stats", "coef", "object")

S7::method(coef, CRFspline) <- function(object, ...) {
  stats::setNames(object@coefficients@coefficients, object@coefficients@label)
}

S7::method(coef, CRFpoly) <- function(object, ...) {
  stats::setNames(object@coefficients@coefficients, object@coefficients@label)
}
