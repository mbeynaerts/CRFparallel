// Matrix helpers used to construct model and penalty matrices.
//
// - row_kron(): row-wise Kronecker product (tensor-product design matrices).
// - sdiag_cpp(), band_chol_cpp(): ports of mgcv::sdiag() and mgcv::bandchol(),
//   used by compute_D1_R() (R/construct_spline.R) for the integrated squared
//   derivative penalty.

#include <RcppArmadillo.h>

// [[Rcpp::depends(RcppArmadillo)]]

// Row-wise Kronecker product: row i of the result is kron(X.row(i), Y.row(i)).
// [[Rcpp::export]]
arma::mat row_kron(const arma::mat &X, const arma::mat &Y) {
  int m = X.n_rows;
  int n = X.n_cols;
  int p = Y.n_cols;
  arma::mat Z(m, n * p);

  for (int i = 0; i < m; ++i) {
    Z.row(i) = arma::kron(X.row(i), Y.row(i));
  }
  return Z;
}

// k-th diagonal of A (k > 0: super-diagonal, k < 0: sub-diagonal), equivalent
// to mgcv::sdiag(). Returns an empty vector when k is out of bounds.
// [[Rcpp::export]]
arma::vec sdiag_cpp(const arma::mat &A, int k = 0) {
  if (k >= static_cast<int>(A.n_cols) || k <= -static_cast<int>(A.n_rows)) {
    return arma::vec();
  }
  return A.diag(k);
}

// Cholesky factor of a banded symmetric matrix in compact storage (row d holds
// the d-th super-diagonal), equivalent to mgcv::bandchol().
// [[Rcpp::export]]
arma::mat band_chol_cpp(arma::mat B) {
  int k = B.n_rows;
  int n = B.n_cols;
  arma::mat R(k, n, arma::fill::zeros);

  for (int j = 0; j < n; ++j) {
    double ss = 0.0;
    int m0 = std::max(0, j - k + 1);
    for (int m = m0; m < j; ++m) {
      int dj = j - m;
      ss += R(dj, m) * R(dj, m);
    }

    double rjj2 = B(0, j) - ss;
    if (rjj2 <= 0.0) {
      Rcpp::stop("not positive definite");
    }
    R(0, j) = std::sqrt(rjj2);

    int max_d = std::min(k - 1, n - j - 1);
    for (int d = 1; d <= max_d; ++d) {
      int l = j + d;
      ss = 0.0;
      for (int m = m0; m < j; ++m) {
        int dj = j - m;
        int dl = l - m;
        if (dl < k) {
          ss += R(dj, m) * R(dl, m);
        }
      }
      R(d, j) = (B(d, j) - ss) / R(0, j);
    }
  }

  return R;
}
