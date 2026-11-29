# stats::fitted.values() dispatches on fitted(), so these methods also serve
# fitted.values().
fitted <- S7::new_external_generic("stats", "fitted", "object")

S7::method(fitted, CRFspline) <- function(object, ...) object@fitted.values

S7::method(fitted, CRFpoly) <- function(object, ...) object@fitted.values

S7::method(fitted, CRFbern) <- function(object, ...) object@fitted.values
