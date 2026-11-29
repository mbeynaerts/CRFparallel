#' Create a bivariate survival object
#'
#' Combines two, possibly right-censored, event times per subject into the
#' data object used by [fit()][fit.biSurv].
#'
#' @param time1,time2 Numeric (or `difftime`) vectors of observed times for
#'   both margins. Observed times must be unique within each margin, because the
#'   models assume that there are no ties.
#' @param event1,event2 Event indicators for both margins: numeric `0`/`1`,
#'   logical, or a factor with at most two levels (the first level denotes
#'   censoring). If missing, all times are assumed to be observed events.
#' @param data An optional data frame in which `time1`, `time2`, `event1` and
#'   `event2` are evaluated.
#'
#' @returns An object of class `biSurv`. The `@data` property holds a matrix
#'   with columns `time1`, `time2`, `event1` and `event2`. When censoring is
#'   univariate (both margins are censored by the same censoring time), it also
#'   contains the columns `timec` and `eventc`, and `@univariate` is `TRUE`.
#'   Univariate censoring is required for `fit(method = "bernstein")`.
#'   `as.data.frame()` converts the object to a data frame with these columns.
#'
#' @seealso [fit()][fit.biSurv] to estimate the cross-ratio function.
#'
#' @examples
#' d <- data.frame(t1 = c(1.2, 0.4, 2.3), t2 = c(0.8, 1.9, 0.5), d1 = c(1, 0, 1))
#' y <- biSurv(t1, t2, event1 = d1, data = d)
#' y@univariate
#' as.data.frame(y)
#'
#' @export
biSurv <- S7::new_class(
  "biSurv",
  properties = list(
    data = new_property(class_numeric, validator = function(value) {
      if (!inherits(value, "matrix")) "@data must be a matrix."
    }),
    univariate = new_property(class_logical, default = FALSE)
  ),
  constructor = function(time1, time2, event1, event2, data) {
    if (missing(time1) || missing(time2)) {
      cli::cli_abort("Both {.arg time1} and {.arg time2} must be supplied.")
    }

    # Evaluate the arguments in `data` when supplied
    if (!missing(data)) {
      env <- parent.frame()
      time1 <- eval(substitute(time1), data, env)
      time2 <- eval(substitute(time2), data, env)
      if (!missing(event1)) {
        event1 <- eval(substitute(event1), data, env)
      }
      if (!missing(event2)) {
        event2 <- eval(substitute(event2), data, env)
      }
    }

    if (inherits(time1, "difftime")) {
      time1 <- unclass(time1)
    }
    if (inherits(time2, "difftime")) {
      time2 <- unclass(time2)
    }
    if (!is.numeric(time1) || !is.numeric(time2)) {
      cli::cli_abort("At least one time variable is not numeric.")
    }

    # If an event indicator is missing, assume no censoring
    if (missing(event1)) {
      event1 <- rep(1, length(time1))
    }
    if (missing(event2)) {
      event2 <- rep(1, length(time2))
    }

    n <- length(time1)
    if (any(lengths(list(time2, event1, event2)) != n)) {
      cli::cli_abort("Time and event variables must have the same length.")
    }

    if (anyNA(time1) || anyNA(time2) || anyNA(event1) || anyNA(event2)) {
      cli::cli_abort("Time and/or event variables cannot contain NA values.")
    }

    # The likelihood assumes that there are no ties within a margin
    tied <- c("time1", "time2")[
      c(anyDuplicated(time1) > 0, anyDuplicated(time2) > 0)
    ]
    if (length(tied) > 0) {
      cli::cli_abort(c(
        "Observed times must be unique within each margin.",
        "x" = "Found tied values in {.arg {tied}}.",
        "i" = "The models assume that there are no ties."
      ))
    }

    event1 <- as_event(event1, "event1")
    event2 <- as_event(event2, "event2")

    # Check for univariate censoring to allow the Bernstein method
    univariate <- check_univariate(time1, time2, event1, event2)

    if (univariate) {
      ss <- cbind(
        time1,
        time2,
        event1,
        event2,
        pmax(time1, time2),
        1 - event1 * event2
      )
      colnames(ss) <- c("time1", "time2", "event1", "event2", "timec", "eventc")
    } else {
      ss <- cbind(time1, time2, event1, event2)
      colnames(ss) <- c("time1", "time2", "event1", "event2")
    }

    new_object(S7_object(), data = ss, univariate = univariate)
  }
)

# Convert an event indicator to 1 (observed) / 0 (censored)
as_event <- function(event, arg) {
  if (is.logical(event)) {
    return(as.numeric(event))
  }
  if (is.factor(event)) {
    if (nlevels(event) > 2) {
      cli::cli_abort("{.arg {arg}} must have at most 2 levels.")
    }
    return(as.numeric(event) - 1)
  }
  if (is.numeric(event)) {
    if (!all(event %in% c(0, 1))) {
      cli::cli_abort("Numeric {.arg {arg}} must be coded as 0 (censored) or 1 (event).")
    }
    return(as.numeric(event))
  }
  cli::cli_abort("{.arg {arg}} must be numeric, logical or a factor.")
}

#' Test whether an object is a `biSurv` object
#'
#' @param x An object.
#'
#' @returns `TRUE` if `x` is a [biSurv()] object, `FALSE` otherwise.
#'
#' @examples
#' is.biSurv(biSurv(c(1, 2), c(2, 1)))
#' is.biSurv(data.frame(t1 = 1, t2 = 2))
#'
#' @export
is.biSurv <- function(x) {
  S7::S7_inherits(x, biSurv)
}

as.data.frame <- S7::new_external_generic("base", "as.data.frame", "x")
S7::method(as.data.frame, biSurv) <- function(
  x,
  row.names = NULL,
  optional = FALSE,
  ...
) {
  base::as.data.frame(x@data, row.names = row.names, optional = optional, ...)
}
