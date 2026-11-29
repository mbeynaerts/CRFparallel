// Pseudo-likelihood, gradient and Hessian of the tensor-product CRF model.
//
// The log cross-ratio function is modelled as
//
//   logtheta(t1_i, t2_j) = X1.row(i) * B * X2.row(j).t(),
//
// where B is the (dim1 x dim2) coefficient matrix, stored column-major in the
// coefficient vector (the first margin varies fastest). The spline and the
// polynomial model share this structure: the polynomial model only keeps the
// (0-based, column-major) coefficients listed in `keep_idx`.
//
// The likelihood consists of two parts. Part 1 is evaluated on the elements of
// vectorise(logtheta.t()) listed in `idxN1`; part 2 on the elements of
// vectorise(logtheta) listed in `idxN2` (see R/prepare_data.R). All functions
// below return the derivatives of the *negative* log-likelihood.

#include <RcppArmadillo.h>
#include <RcppParallel.h>

// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::depends(RcppParallel)]]

namespace {

// ---------------------------------------------------------------------------
// Shared building blocks
// ---------------------------------------------------------------------------

// Data created by prepare_data() in R, restricted to non-empty risk sets.
struct DataInput {
  const arma::colvec riskset1;
  const arma::colvec riskset2;
  const arma::colvec delta1;
  const arma::colvec delta2;
  const arma::colvec I1;
  const arma::colvec I2;
  const arma::colvec I3;
  const arma::colvec I4;
  const arma::colvec I5;
  const arma::colvec I6;
  const arma::uvec idxN1;
  const arma::uvec idxN2;

  explicit DataInput(const Rcpp::List &lst)
      : riskset1(Rcpp::as<arma::colvec>(lst["riskset1"])),
        riskset2(Rcpp::as<arma::colvec>(lst["riskset2"])),
        delta1(Rcpp::as<arma::colvec>(lst["delta1"])),
        delta2(Rcpp::as<arma::colvec>(lst["delta2"])),
        I1(Rcpp::as<arma::colvec>(lst["I1"])),
        I2(Rcpp::as<arma::colvec>(lst["I2"])),
        I3(Rcpp::as<arma::colvec>(lst["I3"])),
        I4(Rcpp::as<arma::colvec>(lst["I4"])),
        I5(Rcpp::as<arma::colvec>(lst["I5"])),
        I6(Rcpp::as<arma::colvec>(lst["I6"])),
        idxN1(Rcpp::as<arma::uvec>(lst["idxN1"])),
        idxN2(Rcpp::as<arma::uvec>(lst["idxN2"])) {}
};

// logtheta evaluated on the non-empty risk sets of both likelihood parts.
struct RiskSetEta {
  arma::colvec eta1; // vectorise(logtheta.t()).elem(idxN1)
  arma::colvec eta2; // vectorise(logtheta).elem(idxN2)
};

RiskSetEta eta_at_risk(const arma::mat &logtheta, const DataInput &in) {
  RiskSetEta eta;
  eta.eta1 = arma::vectorise(logtheta.t()).eval().elem(in.idxN1);
  eta.eta2 = arma::vectorise(logtheta).eval().elem(in.idxN2);
  return eta;
}

// Coefficient matrix of the spline model (all dim1 * dim2 coefficients).
// `x` cannot be const: the matrix is a non-copying view on its memory.
arma::mat spline_coefficients(arma::colvec &x, const arma::mat &X1,
                              const arma::mat &X2) {
  return arma::mat(x.memptr(), X1.n_cols, X2.n_cols, false, true);
}

// Coefficient matrix of the polynomial model: coefficients outside `keep_idx`
// are fixed at zero.
arma::mat polynomial_coefficients(const arma::colvec &beta,
                                  const arma::uvec &keep_idx,
                                  const arma::mat &X1, const arma::mat &X2) {
  if (beta.n_elem != keep_idx.n_elem) {
    Rcpp::stop("Length of the coefficient vector does not match `keep_idx`.");
  }
  arma::mat coefmat(X1.n_cols, X2.n_cols, arma::fill::zeros);
  coefmat.elem(keep_idx) = beta;
  return coefmat;
}

// Negative log-likelihood.
double negative_loglik(const arma::mat &logtheta, const DataInput &in) {
  const RiskSetEta eta = eta_at_risk(logtheta, in);

  double sum1 = arma::accu(
      in.delta1 % in.I1 %
      (eta.eta1 % in.I5 -
       arma::log(in.riskset1 + in.I2 % arma::exp(eta.eta1) - in.I2)));
  double sum2 = arma::accu(
      in.delta2 % in.I3 %
      (eta.eta2 % in.I6 -
       arma::log(in.riskset2 + in.I4 % arma::exp(eta.eta2) - in.I4)));

  return -sum1 - sum2;
}

// Gradient of the negative log-likelihood with respect to the full
// coefficient matrix (dim1 x dim2).
arma::mat gradient_matrix(const arma::mat &logtheta, const DataInput &in,
                          const arma::mat &X1, const arma::mat &X2) {
  const RiskSetEta eta = eta_at_risk(logtheta, in);

  arma::vec w1 = in.delta1 % in.I1 %
                 (in.I5 - in.I2 / ((in.riskset1 - in.I2) %
                                       arma::exp(-eta.eta1) +
                                   in.I2));
  arma::vec w2 = in.delta2 % in.I3 %
                 (in.I6 - in.I4 / ((in.riskset2 - in.I4) %
                                       arma::exp(-eta.eta2) +
                                   in.I4));

  // Scatter the weights back on the (subject x subject) grid, so that the sum
  // over all pairs reduces to two matrix products.
  arma::mat W1 = arma::zeros<arma::mat>(X2.n_rows, X1.n_rows);
  arma::mat W2 = arma::zeros<arma::mat>(X1.n_rows, X2.n_rows);
  W1.elem(in.idxN1) = w1;
  W2.elem(in.idxN2) = w2;

  return -(X1.t() * W1.t() * X2) - (X1.t() * W2 * X2);
}

// Weights of the Hessian of the negative log-likelihood: the Hessian equals
// -sum_k w_k d_k d_k^T, with d_k the derivative of logtheta at risk set k.
struct HessianWeights {
  arma::colvec w1;
  arma::colvec w2;
};

HessianWeights hessian_weights(const arma::mat &logtheta, const DataInput &in) {
  const RiskSetEta eta = eta_at_risk(logtheta, in);

  arma::colvec exp_neg1 = arma::exp(-eta.eta1);
  arma::colvec exp_neg2 = arma::exp(-eta.eta2);

  arma::colvec denom1 = arma::square((in.riskset1 - in.I2) % exp_neg1 + in.I2);
  arma::colvec denom2 = arma::square((in.riskset2 - in.I4) % exp_neg2 + in.I4);

  const double eps = 1e-12;
  denom1.transform([&](double v) { return std::max(v, eps); });
  denom2.transform([&](double v) { return std::max(v, eps); });

  HessianWeights w;
  w.w1 = -in.delta1 % in.I1 % in.I2 % (in.riskset1 - in.I2) % exp_neg1 / denom1;
  w.w2 = -in.delta2 % in.I3 % in.I4 % (in.riskset2 - in.I4) % exp_neg2 / denom2;
  return w;
}

// H -= sum_k w_k d_k d_k^T over the risk sets [begin, end), processed in
// batches of `batch_size` rows to bound memory use. `row_major` selects how a
// linear risk-set index maps to a pair of subjects: row-major for part 1
// (indices into vectorise(logtheta.t())), column-major for part 2.
void accumulate_hessian(arma::mat &H, const arma::uvec &indices,
                        const arma::colvec &weights, const arma::mat &X1,
                        const arma::mat &X2, bool row_major, int batch_size,
                        std::size_t begin, std::size_t end) {
  const arma::uword n1 = X1.n_rows;
  const arma::uword n2 = X2.n_rows;
  const arma::uword totalparam = X1.n_cols * X2.n_cols;

  for (std::size_t b = begin; b < end; b += batch_size) {
    int current_batch = std::min(batch_size, static_cast<int>(end - b));
    arma::mat D_sub(current_batch, totalparam);

    for (int k = 0; k < current_batch; ++k) {
      arma::uword idx = indices(b + k);
      arma::uword row_i = row_major ? idx / n2 : idx % n1;
      arma::uword row_j = row_major ? idx % n2 : idx / n1;

      // Column-major vectorisation of the outer product of both rows, which
      // matches the ordering of the coefficient vector.
      D_sub.row(k) = arma::vectorise(X1.row(row_i).t() * X2.row(row_j)).t();
    }

    arma::colvec w_sub = weights.subvec(b, b + current_batch - 1);
    H -= (D_sub.each_col() % w_sub).t() * D_sub;
  }
}

// Parallel reduction of accumulate_hessian(): every thread accumulates its
// own local Hessian, which are summed in join().
struct HessianWorker : public RcppParallel::Worker {
  const arma::uvec &indices;
  const arma::colvec &weights;
  const arma::mat &X1;
  const arma::mat &X2;
  bool row_major;
  int batch_size;

  arma::mat local_H;

  HessianWorker(const arma::uvec &indices, const arma::colvec &weights,
                const arma::mat &X1, const arma::mat &X2, bool row_major,
                int batch_size)
      : indices(indices), weights(weights), X1(X1), X2(X2),
        row_major(row_major), batch_size(batch_size) {
    local_H.zeros(X1.n_cols * X2.n_cols, X1.n_cols * X2.n_cols);
  }

  HessianWorker(const HessianWorker &other, RcppParallel::Split)
      : indices(other.indices), weights(other.weights), X1(other.X1),
        X2(other.X2), row_major(other.row_major),
        batch_size(other.batch_size) {
    local_H.zeros(X1.n_cols * X2.n_cols, X1.n_cols * X2.n_cols);
  }

  void operator()(std::size_t begin, std::size_t end) {
    accumulate_hessian(local_H, indices, weights, X1, X2, row_major,
                       batch_size, begin, end);
  }

  void join(const HessianWorker &other) { local_H += other.local_H; }
};

void check_batch_size(int batch_size) {
  if (batch_size < 1) {
    Rcpp::stop("`batch_size` must be a positive integer.");
  }
}

// Hessian of the negative log-likelihood (full dim1*dim2 parametrisation).
arma::mat hessian_serial(const arma::mat &logtheta, const DataInput &in,
                         const arma::mat &X1, const arma::mat &X2,
                         int batch_size) {
  check_batch_size(batch_size);
  const HessianWeights w = hessian_weights(logtheta, in);
  const arma::uword totalparam = X1.n_cols * X2.n_cols;

  arma::mat H = arma::zeros<arma::mat>(totalparam, totalparam);
  accumulate_hessian(H, in.idxN1, w.w1, X1, X2, true, batch_size, 0,
                     in.idxN1.n_elem);
  accumulate_hessian(H, in.idxN2, w.w2, X1, X2, false, batch_size, 0,
                     in.idxN2.n_elem);
  return H;
}

arma::mat hessian_parallel(const arma::mat &logtheta, const DataInput &in,
                           const arma::mat &X1, const arma::mat &X2,
                           int batch_size) {
  check_batch_size(batch_size);
  const HessianWeights w = hessian_weights(logtheta, in);

  HessianWorker worker1(in.idxN1, w.w1, X1, X2, true, batch_size);
  RcppParallel::parallelReduce(0, in.idxN1.n_elem, worker1);

  HessianWorker worker2(in.idxN2, w.w2, X1, X2, false, batch_size);
  RcppParallel::parallelReduce(0, in.idxN2.n_elem, worker2);

  return worker1.local_H + worker2.local_H;
}

} // namespace

// ---------------------------------------------------------------------------
// Spline model (all coefficients free)
// ---------------------------------------------------------------------------

// [[Rcpp::export]]
double loglikC(arma::colvec &x, const Rcpp::List &datalist,
               const arma::mat &X1, const arma::mat &X2) {
  DataInput in(datalist);
  arma::mat logtheta = X1 * spline_coefficients(x, X1, X2) * X2.t();
  return negative_loglik(logtheta, in);
}

// [[Rcpp::export]]
arma::vec gradient_fast(arma::colvec &x, const Rcpp::List &datalist,
                        const arma::mat &X1, const arma::mat &X2) {
  DataInput in(datalist);
  arma::mat logtheta = X1 * spline_coefficients(x, X1, X2) * X2.t();
  return arma::vectorise(gradient_matrix(logtheta, in, X1, X2));
}

// [[Rcpp::export]]
arma::mat hessian_fast_batched(arma::colvec &x, const Rcpp::List &datalist,
                               const arma::mat &X1, const arma::mat &X2,
                               int batch_size = 1000) {
  DataInput in(datalist);
  arma::mat logtheta = X1 * spline_coefficients(x, X1, X2) * X2.t();
  return hessian_serial(logtheta, in, X1, X2, batch_size);
}

// [[Rcpp::export]]
arma::mat hessian_fast_batched_parallel(arma::colvec &x,
                                        const Rcpp::List &datalist,
                                        const arma::mat &X1,
                                        const arma::mat &X2,
                                        int batch_size = 1000) {
  DataInput in(datalist);
  arma::mat logtheta = X1 * spline_coefficients(x, X1, X2) * X2.t();
  return hessian_parallel(logtheta, in, X1, X2, batch_size);
}

// ---------------------------------------------------------------------------
// Polynomial model (only the coefficients in `keep_idx` are free)
// ---------------------------------------------------------------------------

// [[Rcpp::export]]
arma::vec gradient_poly_fast(arma::colvec &x, const Rcpp::List &datalist,
                             const arma::uvec &keep_idx, const arma::mat &X1,
                             const arma::mat &X2) {
  DataInput in(datalist);
  arma::mat logtheta =
      X1 * polynomial_coefficients(x, keep_idx, X1, X2) * X2.t();
  return gradient_matrix(logtheta, in, X1, X2).elem(keep_idx);
}

// [[Rcpp::export]]
arma::mat hessian_poly_batched_parallel(arma::colvec &x,
                                        const Rcpp::List &datalist,
                                        const arma::uvec &keep_idx,
                                        const arma::mat &X1,
                                        const arma::mat &X2,
                                        int batch_size = 1000) {
  DataInput in(datalist);
  arma::mat logtheta =
      X1 * polynomial_coefficients(x, keep_idx, X1, X2) * X2.t();
  return hessian_parallel(logtheta, in, X1, X2, batch_size)
      .submat(keep_idx, keep_idx);
}
