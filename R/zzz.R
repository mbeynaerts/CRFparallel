.onLoad <- function(...) {
  S7::methods_register()

  # `print` and `coef` are S7 external generics in this namespace. They shadow
  # base::print and stats::coef, so the S3method() directives in NAMESPACE
  # only register these methods in this namespace's own S3 table, and
  # summary objects would not dispatch outside the package. Register them
  # with the real generics.
  registerS3method(
    "print",
    "summary.CRF",
    print.summary.CRF,
    envir = asNamespace("base")
  )
  registerS3method(
    "coef",
    "summary.CRF",
    coef.summary.CRF,
    envir = asNamespace("stats")
  )
}
