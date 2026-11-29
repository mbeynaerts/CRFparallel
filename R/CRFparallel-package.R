#' @details
#' A typical analysis has three steps:
#'
#' 1. Create the data object with [biSurv()].
#' 2. Estimate the cross-ratio function with [fit()][fit.biSurv], using
#'    `method = "polynomial"`, `"spline"` or `"bernstein"`. Each method has its
#'    own control function: [polynomial.control()], [spline.control()] and
#'    [bernstein.control()].
#' 3. Inspect the fit with the methods in [CRF-methods], such as `predict()`,
#'    `summary()` and `fitted()`.
#'
"_PACKAGE"

## usethis namespace: start
#' @import S7
#' @importFrom Rcpp sourceCpp
#' @importFrom RcppParallel RcppParallelLibs
#' @useDynLib CRFparallel, .registration = TRUE
## usethis namespace: end
NULL
