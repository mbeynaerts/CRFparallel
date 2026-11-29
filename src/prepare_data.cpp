// Risk sets, indicator matrices and event products used by prepare_data()
// (R/prepare_data.R) to set up the pseudo-likelihood.
//
// All (n x n) matrices are indexed as (j, i), matching the R code.

#include <RcppArmadillo.h>
#include <RcppParallel.h>

#include <algorithm>
#include <numeric>
#include <vector>

// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::depends(RcppParallel)]]

namespace {

// Fenwick (binary indexed) tree counting inserted ranks.
struct Fenwick {
  std::vector<int> tree;
  explicit Fenwick(std::size_t n) : tree(n + 1, 0) {}

  // Insert rank i (0-based).
  void add(std::size_t i) {
    for (++i; i < tree.size(); i += i & -i)
      tree[i]++;
  }

  // Number of inserted ranks <= i (0-based).
  int sum(std::size_t i) const {
    int s = 0;
    for (++i; i > 0; i -= i & -i)
      s += tree[i];
    return s;
  }
};

// Fills the rows N(j, .) for the subjects x_ord[begin], ..., x_ord[end - 1].
// Subjects are visited in descending order of x, inserting the y-rank of
// every subject with x >= x[j] before counting those with a large enough y.
struct RisksetWorker : public RcppParallel::Worker {
  const arma::vec &x;
  const std::vector<std::size_t> &y_rank;
  const std::vector<std::size_t> &x_ord;
  arma::Mat<int> &N;
  std::size_t n;

  RisksetWorker(const arma::vec &x, const std::vector<std::size_t> &y_rank,
                const std::vector<std::size_t> &x_ord, arma::Mat<int> &N)
      : x(x), y_rank(y_rank), x_ord(x_ord), N(N), n(x.n_elem) {}

  void operator()(std::size_t begin, std::size_t end) {
    Fenwick fw(n);
    std::size_t k = 0;

    for (std::size_t jj = begin; jj < end; jj++) {
      std::size_t j = x_ord[jj];

      while (k < n && x[x_ord[k]] >= x[j]) {
        fw.add(y_rank[x_ord[k]]);
        k++;
      }

      for (std::size_t i = 0; i < n; i++) {
        N(j, i) = fw.sum(n - 1) - fw.sum(y_rank[i] - 1);
      }
    }
  }
};

} // namespace

// Risk set N(j, i) = #{k : x[k] >= x[j] and y[k] >= y[i]}.
// [[Rcpp::export]]
arma::Mat<int> riskset_fast(arma::vec x, arma::vec y) {
  std::size_t n = x.n_elem;
  arma::Mat<int> N(n, n);

  // y ranks
  std::vector<std::size_t> y_ord(n);
  std::iota(y_ord.begin(), y_ord.end(), 0);
  std::sort(y_ord.begin(), y_ord.end(),
            [&](std::size_t a, std::size_t b) { return y[a] < y[b]; });

  std::vector<std::size_t> y_rank(n);
  for (std::size_t i = 0; i < n; i++)
    y_rank[y_ord[i]] = i;

  // x order descending
  std::vector<std::size_t> x_ord(n);
  std::iota(x_ord.begin(), x_ord.end(), 0);
  std::sort(x_ord.begin(), x_ord.end(),
            [&](std::size_t a, std::size_t b) { return x[a] > x[b]; });

  RisksetWorker worker(x, y_rank, x_ord, N);
  RcppParallel::parallelFor(0, n, worker);

  return N;
}

// I(x[j] >= x[i])
// [[Rcpp::export]]
Rcpp::IntegerMatrix indgreater(Rcpp::NumericVector x) {
  int n = x.size();
  Rcpp::IntegerMatrix elem(n);
  for (int j = 0; j < n; j++) {
    for (int i = 0; i < n; i++) {
      elem(j, i) = (x[j] >= x[i]) ? 1 : 0;
    }
  }
  return elem;
}

// I(x[j] <= x[i])
// [[Rcpp::export]]
Rcpp::IntegerMatrix indless(Rcpp::NumericVector x) {
  int n = x.size();
  Rcpp::IntegerMatrix elem(n);
  for (int j = 0; j < n; j++) {
    for (int i = 0; i < n; i++) {
      elem(j, i) = (x[j] <= x[i]) ? 1 : 0;
    }
  }
  return elem;
}

// I(x[j] == x[i])
// [[Rcpp::export]]
Rcpp::IntegerMatrix indequal(Rcpp::NumericVector x) {
  int n = x.size();
  Rcpp::IntegerMatrix elem(n);
  for (int j = 0; j < n; j++) {
    for (int i = 0; i < n; i++) {
      elem(j, i) = (x[j] == x[i]) ? 1 : 0;
    }
  }
  return elem;
}

// Outer product of the event indicators: delta(j, i) = x[j] * y[i].
// [[Rcpp::export]]
Rcpp::IntegerMatrix delta(Rcpp::NumericVector x, Rcpp::NumericVector y) {
  int n = x.size();
  Rcpp::IntegerMatrix out(n);
  for (int j = 0; j < n; j++) {
    for (int i = 0; i < n; i++) {
      out(j, i) = x[j] * y[i];
    }
  }
  return out;
}
