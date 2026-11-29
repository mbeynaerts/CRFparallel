# Marginal Kaplan-Meier estimates of both event times and of the censoring time
get_km <- function(object) {
  t1 <- object[, "time1"]
  t2 <- object[, "time2"]
  tc <- object[, "timec"]
  event1 <- object[, "event1"]
  event2 <- object[, "event2"]
  event_c <- object[, "eventc"]

  km1 <- survival::survfit(survival::Surv(t1, event1) ~ 1)
  km2 <- survival::survfit(survival::Surv(t2, event2) ~ 1)
  kmc <- survival::survfit(survival::Surv(tc, event_c) ~ 1)

  list(km1 = km1, km2 = km2, kmc = kmc)
}

# Kaplan-Meier estimate S(t) = P(T > t), a right-continuous step function
km_survival <- function(km, t) {
  stats::stepfun(km$time, c(1, km$surv))(t)
}
