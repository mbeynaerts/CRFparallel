// Bernstein estimator of the cross-ratio function for univariately censored
// data (see R/estimate_bernstein.R).
//
// 1. estimate_copula() estimates the (survival) copula on the grid
//    {tau + (1 - tau) * k / m : k = 0, ..., m} for both margins.
// 2. bernstein_estimator_vec() smooths that copula with a Bernstein
//    polynomial of order m and returns log(CRF) at given survival values.

#include <RcppArmadillo.h>
#include <RcppParallel.h>

#include <algorithm>
#include <functional>

// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::depends(RcppParallel)]]

namespace {

// ---------------------------------------------------------------------------
// Empirical copula
// ---------------------------------------------------------------------------

// Computes row k of the copula grid for k in [begin, end):
//   copula(k, l) = #{X > t1_k, Y > t2_l} / (n * G(max(t1_k, t2_l))),
// where G is the Kaplan-Meier estimate of the censoring survival function.
struct CopulaWorker : public RcppParallel::Worker {
  // Input
  const arma::vec &Xtilde;    // observed times of the first margin
  const arma::vec &Ytilde;    // observed times of the second margin
  const arma::vec &inv1_vec;  // inverse of S1 at the grid points
  const arma::vec &inv2_vec;  // inverse of S2 at the grid points
  const arma::vec &kmc_times; // KM censoring times (sorted ascending)
  const arma::vec &kmc_survs; // KM censoring survival probabilities

  // Constants
  double max_c;
  int n; // Number of observations
  int m; // Bernstein order (grid has m + 1 points)

  // Output
  arma::mat &copula;

  CopulaWorker(const arma::vec &X, const arma::vec &Y, const arma::vec &i1,
               const arma::vec &i2, const arma::vec &kct, const arma::vec &kcs,
               double max_c, arma::mat &out, int m_grid)
      : Xtilde(X), Ytilde(Y), inv1_vec(i1), inv2_vec(i2), kmc_times(kct),
        kmc_survs(kcs), max_c(max_c), n(X.n_elem), m(m_grid), copula(out) {}

  // Kaplan-Meier survival of the censoring distribution at time t.
  double get_km_surv(double t) const {
    if (t > max_c)
      return 0.0;
    if (kmc_times.is_empty() || t < kmc_times[0])
      return 1.0;

    // Survival value at the last censoring time at or before t
    auto it = std::upper_bound(kmc_times.begin(), kmc_times.end(), t);
    int idx = std::distance(kmc_times.begin(), it) - 1;
    return kmc_survs[idx];
  }

  void operator()(std::size_t begin, std::size_t end) {
    for (std::size_t k = begin; k < end; ++k) {
      double t1 = inv1_vec[k];

      for (int l = 0; l <= m; ++l) {
        double t2 = inv2_vec[l];
        double t_max = std::max(t1, t2);

        int num = arma::accu((Xtilde > t1) && (Ytilde > t2));
        double denum = get_km_surv(t_max);

        // Guard against a vanishing censoring survival
        if (denum > 1e-10) {
          copula(k, l) = (double)num / (double(n) * denum);
        } else {
          copula(k, l) = 0.0;
        }
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Bernstein estimator
// ---------------------------------------------------------------------------

// log(choose(m, k)) for k = 0, ..., m. Computed once, outside the parallel
// region, so that the workers never call into R.
arma::vec log_choose(int m) {
  arma::vec out(m + 1);
  for (int k = 0; k <= m; ++k) {
    out(k) = R::lchoose(m, k);
  }
  return out;
}

// log(CRF) of the Bernstein-smoothed copula at survival values (s1, s2).
// p1, p2, p1_acc and p2_acc are workspace vectors of length m + 1.
double bernstein_log_crf(double s1, double s2, int m, double tau1, double tau2,
                         const arma::mat &copula, const arma::vec &lchoose_m,
                         arma::vec &p1, arma::vec &p2, arma::vec &p1_acc,
                         arma::vec &p2_acc) {
  // Clamp the weights to avoid log(0) in the Bernstein basis.
  const double eps = 1e-10;
  double w1 = std::min(std::max((s1 - tau1) / (1.0 - tau1), eps), 1.0 - eps);
  double w2 = std::min(std::max((s2 - tau2) / (1.0 - tau2), eps), 1.0 - eps);

  double inv_w1 = 1.0 / (w1 * (1.0 - w1));
  double inv_w2 = 1.0 / (w2 * (1.0 - w2));

  for (int k = 0; k <= m; ++k) {
    // Bernstein basis: dbinom(k, m, w)
    double b1 = std::exp(lchoose_m(k) + k * std::log(w1) +
                         (m - k) * std::log(1.0 - w1));
    double b2 = std::exp(lchoose_m(k) + k * std::log(w2) +
                         (m - k) * std::log(1.0 - w2));

    p1(k) = b1;
    p2(k) = b2;

    // Derivatives of the Bernstein basis
    p1_acc(k) = b1 * (k - m * w1) * inv_w1;
    p2_acc(k) = b2 * (k - m * w2) * inv_w2;
  }

  // sum1 = p1' C p2, sum2 = p1_acc' C p2, sum3 = p1' C p2_acc,
  // sum4 = p1_acc' C p2_acc. Pre-computing C p2 and C p2_acc reduces every
  // quadratic form to an O(m) inner product.
  arma::vec cop_p2 = copula * p2;
  arma::vec cop_p2_acc = copula * p2_acc;

  double sum1 = arma::dot(p1, cop_p2);
  double sum2 = arma::dot(p1_acc, cop_p2);
  double sum3 = arma::dot(p1, cop_p2_acc);
  double sum4 = arma::dot(p1_acc, cop_p2_acc);

  // log(sum1 * sum4 / (sum2 * sum3))
  return std::log(sum1) + std::log(sum4) - std::log(sum2) - std::log(sum3);
}

struct BernsteinWorker : public RcppParallel::Worker {
  // Input
  const arma::vec &s1_vec;
  const arma::vec &s2_vec;
  const arma::mat &copula;
  const arma::vec &lchoose_m;
  const int m;
  const double tau1;
  const double tau2;

  // Output
  arma::vec &results;

  BernsteinWorker(const arma::vec &s1, const arma::vec &s2,
                  const arma::mat &cop, const arma::vec &lchoose_m, int m_val,
                  double t1, double t2, arma::vec &res)
      : s1_vec(s1), s2_vec(s2), copula(cop), lchoose_m(lchoose_m), m(m_val),
        tau1(t1), tau2(t2), results(res) {}

  void operator()(std::size_t begin, std::size_t end) {
    arma::vec p1(m + 1);
    arma::vec p2(m + 1);
    arma::vec p1_acc(m + 1);
    arma::vec p2_acc(m + 1);

    for (std::size_t i = begin; i < end; ++i) {
      results[i] = bernstein_log_crf(s1_vec[i], s2_vec[i], m, tau1, tau2,
                                     copula, lchoose_m, p1, p2, p1_acc, p2_acc);
    }
  }
};

} // namespace

/*
 * estimate_copula
 * Estimates the copula on the (m + 1) x (m + 1) Bernstein grid.
 * @param t1, t2  Observed event times of both margins
 * @param max_c   Largest censoring time
 * @param km1     KM-estimator S(t1) (survfit object with `time` and `surv`)
 * @param km2     KM-estimator S(t2) (survfit object with `time` and `surv`)
 * @param kmc     KM-estimator of the censoring distribution (survfit object)
 * @param m       Bernstein order
 * @param tau1    min(S(t1))
 * @param tau2    min(S(t2))
 */
// [[Rcpp::export]]
arma::mat estimate_copula(arma::vec &t1, arma::vec &t2, double max_c,
                          Rcpp::List &km1, Rcpp::List &km2, Rcpp::List &kmc,
                          int m, double tau1, double tau2) {
  arma::vec k1t = km1["time"], k1s = km1["surv"];
  arma::vec k2t = km2["time"], k2s = km2["surv"];
  arma::vec kct = kmc["time"], kcs = kmc["surv"];

  // Smallest observed times at which S(t1) <= fk and S(t2) <= fl, for the
  // grid points fk and fl.
  arma::vec inv1(m + 1);
  arma::vec inv2(m + 1);

  for (int i = 0; i <= m; ++i) {
    double fk = tau1 + (1.0 - tau1) * (double(i) / m);
    double fl = tau2 + (1.0 - tau2) * (double(i) / m);

    // S is decreasing, hence std::greater
    auto it1 =
        std::lower_bound(k1s.begin(), k1s.end(), fk, std::greater<double>());
    inv1[i] =
        (it1 == k1s.end()) ? k1t.max() : k1t[std::distance(k1s.begin(), it1)];

    auto it2 =
        std::lower_bound(k2s.begin(), k2s.end(), fl, std::greater<double>());
    inv2[i] =
        (it2 == k2s.end()) ? k2t.max() : k2t[std::distance(k2s.begin(), it2)];
  }

  arma::mat copula(m + 1, m + 1);
  CopulaWorker worker(t1, t2, inv1, inv2, kct, kcs, max_c, copula, m);
  RcppParallel::parallelFor(0, m + 1, worker);

  return copula;
}

/*
 * bernstein_estimator_vec
 * log(CRF) of the Bernstein estimator at the survival values (s1[i], s2[i]).
 * @param s1, s2  Marginal survival probabilities (same length)
 * @param m       Bernstein order
 * @param tau1    min(S(t1))
 * @param tau2    min(S(t2))
 * @param copula  (m + 1) x (m + 1) copula grid from estimate_copula()
 */
// [[Rcpp::export]]
arma::vec bernstein_estimator_vec(const arma::vec &s1, const arma::vec &s2,
                                  int m, double tau1, double tau2,
                                  const arma::mat &copula) {
  if (s1.n_elem != s2.n_elem) {
    Rcpp::stop("`s1` and `s2` must have the same length.");
  }
  if (copula.n_rows != static_cast<arma::uword>(m + 1) ||
      copula.n_cols != static_cast<arma::uword>(m + 1)) {
    Rcpp::stop("`copula` must be a (m + 1) x (m + 1) matrix.");
  }

  int n = s1.n_elem;
  arma::vec results(n);
  arma::vec lchoose_m = log_choose(m);

  BernsteinWorker worker(s1, s2, copula, lchoose_m, m, tau1, tau2, results);
  RcppParallel::parallelFor(0, n, worker);

  return results;
}
