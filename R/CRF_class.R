class_coefficients <- S7::new_class(
  "class_coefficients",
  properties = list(
    coefficients = class_vector,
    label = new_property(class_vector, getter = function(self) {
      paste0("beta", seq_along(self@coefficients))
    })
  ),
  constructor = function(coef) {
    new_object(
      S7_object(),
      coefficients = coef
    )
  }
)

class_model.matrix <- S7::new_class(
  "class_model.matrix",
  properties = list(
    model.matrix = class_numeric,
    idx = class_vector
  ),
  constructor = function(model.matrix, idx) {
    new_object(
      S7_object(),
      model.matrix = model.matrix,
      idx = idx
    )
  }
)

BSpline <- new_S3_class("BSpline")

class_splines2list <- S7::new_class(
  "class_splines2list",
  properties = list(
    splines2.x = new_property(BSpline),
    splines2.y = new_property(BSpline)
  ),
  constructor = function(splines2_list) {
    new_object(
      S7_object(),
      splines2.x = splines2_list[[1]],
      splines2.y = splines2_list[[2]]
    )
  }
)

# Fitted spline model returned by fit(method = "spline"). The class is not
# exported: users receive these objects from fit() but never construct them.
CRFspline <- S7::new_class(
  "CRFspline",
  properties = list(
    model.matrix = class_model.matrix,
    splines2 = new_property(
      class_splines2list,
      setter = function(self, value) {
        if (length(self@splines2) != 0) {
          cli::cli_abort("@splines2 is read-only.")
        }
        self@splines2 <- value
        self
      }
    ),
    vcov = class_numeric,
    hessian = new_property(class_numeric, default = matrix(numeric(), 0, 0)),
    penalized.hessian = new_property(
      class_numeric,
      default = matrix(numeric(), 0, 0)
    ),
    jackknife = new_property(class_list, default = list()),
    coefficients = class_coefficients,
    lambda = class_vector,
    fitted.values = new_property(class_vector, getter = function(self) {
      as.vector(
        row_kron(self@splines2@splines2.y, self@splines2@splines2.x) %*%
          self@coefficients@coefficients
      )
    }),
    loglik = class_double,
    reml = class_double,
    iterations = class_integer,
    converged = class_logical,
    call = class_call
  ),
  constructor = function(
    model.matrix,
    idx,
    splines2_list,
    vcov,
    coefficients,
    lambda,
    loglik,
    reml,
    iterations,
    converged,
    call,
    hessian = matrix(numeric(), 0, 0),
    penalized.hessian = matrix(numeric(), 0, 0),
    jackknife = list()
  ) {
    new_object(
      S7_object(),
      model.matrix = class_model.matrix(model.matrix, idx),
      splines2 = class_splines2list(splines2_list),
      vcov = vcov,
      hessian = hessian,
      penalized.hessian = penalized.hessian,
      jackknife = jackknife,
      coefficients = class_coefficients(coefficients),
      lambda = lambda,
      loglik = loglik,
      reml = reml,
      iterations = as.integer(iterations),
      converged = converged,
      call = call
    )
  }
)

# Fitted polynomial model returned by fit(method = "polynomial"). Not exported.
CRFpoly <- S7::new_class(
  "CRFpoly",
  properties = list(
    degree = class_integer,
    restrict_degree = class_integer,
    model.matrix = class_model.matrix,
    vcov = class_numeric,
    coefficients = class_coefficients,
    fitted.values = new_property(class_vector, getter = function(self) {
      X <- self@model.matrix@model.matrix[, self@model.matrix@idx, drop = FALSE]
      as.vector(X %*% self@coefficients@coefficients)
    }),
    loglik = class_double,
    converged = class_logical,
    call = class_call
  ),
  constructor = function(
    method.args,
    model.matrix,
    idx,
    vcov,
    coefficients,
    loglik,
    converged,
    call
  ) {
    new_object(
      S7_object(),
      degree = method.args$degree,
      restrict_degree = method.args$restrict_degree,
      model.matrix = class_model.matrix(model.matrix, idx),
      vcov = vcov,
      coefficients = class_coefficients(coefficients),
      loglik = loglik,
      converged = converged,
      call = call
    )
  }
)

# Fitted Bernstein model returned by fit(method = "bernstein"). Not exported.
CRFbern <- S7::new_class(
  "CRFbern",
  properties = list(
    m = class_integer,
    tau = class_vector,
    marginal_km = new_property(class_list, validator = function(value) {
      if (length(value) != 3L) {
        return("must be a list with exactly 3 survfit objects.")
      }
      if (!all(vapply(value, inherits, logical(1), what = "survfit"))) {
        return("must only contain survfit objects.")
      }
    }),
    copula = class_numeric,
    time = class_numeric,
    fitted.values = new_property(class_vector, getter = function(self) {
      bernstein_log_crf(self, self@time[, 1], self@time[, 2])
    }),
    call = class_call
  ),
  constructor = function(method.args, tau, marginal_km, copula, time, call) {
    new_object(
      S7_object(),
      m = method.args$m,
      tau = tau,
      marginal_km = marginal_km,
      copula = copula,
      time = time,
      call = call
    )
  },
  validator = function(self) {
    if (!identical(dim(self@copula), rep(self@m + 1L, 2L))) {
      return("@copula must be a (m + 1) x (m + 1) matrix.")
    }
    if (!is.matrix(self@time) || ncol(self@time) != 2L) {
      return("@time must be a matrix with two columns.")
    }
  }
)

# log(CRF) of a Bernstein fit at the time points (t1, t2)
bernstein_log_crf <- function(object, t1, t2) {
  as.vector(bernstein_estimator_vec(
    s1 = km_survival(object@marginal_km$km1, t1),
    s2 = km_survival(object@marginal_km$km2, t2),
    m = object@m,
    tau1 = object@tau[1],
    tau2 = object@tau[2],
    copula = object@copula
  ))
}
