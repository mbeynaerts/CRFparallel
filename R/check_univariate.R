# Check whether the data are consistent with univariate censoring, i.e. both
# margins censored by the same censoring time C (required for the Bernstein
# method). Under univariate censoring:
# - a subject censored in both margins has time1 == time2 == C;
# - a subject censored in one margin only has its observed event time before C.
# The input is validated in the biSurv constructor.
check_univariate <- function(time1, time2, event1, event2) {
  both <- event1 == 0 & event2 == 0
  only1 <- event1 == 0 & event2 == 1
  only2 <- event1 == 1 & event2 == 0

  all(time1[both] == time2[both]) &&
    all(time2[only1] < time1[only1]) &&
    all(time1[only2] < time2[only2])
}
