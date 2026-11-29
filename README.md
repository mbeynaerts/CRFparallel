
<!-- README.md is generated from README.Rmd. Please edit that file -->

# CRFparallel

CRFparallel estimates the **cross-ratio function** (CRF) of bivariate,
possibly right-censored, survival times. The CRF describes how the
dependence between two event times changes over time:

$$\theta(t_1, t_2) = \frac{\lambda_1(t_1 \mid T_2 = t_2)}{\lambda_1(t_1 \mid T_2 > t_2)},$$

the ratio of the hazard of the first event given that the second event
happened at $t_2$ to the hazard given that it happened later. A CRF of 1
means no local dependence, values above 1 mean positive dependence and
values below 1 mean negative dependence.

Three estimators are available:

| Method | `method =` | Model for $\log\theta(t_1, t_2)$ | Censoring |
|----|----|----|----|
| Polynomial | `"polynomial"` | Bivariate polynomial, pseudo-likelihood | Any right censoring |
| Penalized spline | `"spline"` | Tensor-product B-splines with smoothing parameters selected by the generalized Fellner-Schall method | Any right censoring |
| Bernstein | `"bernstein"` | Nonparametric, Bernstein smoothed copula | Univariate censoring only |

The likelihood computations are written in C++ and can use multiple
threads.

## Installation

Install the development version from GitHub with:

``` r
# install.packages("pak")
pak::pak("mbeynaerts/CRFparallel")
```

## Example

We simulate data from a Clayton copula with parameter 2, for which the
true cross-ratio function is constant and equal to 3. Both event times
are censored by the same censoring time (univariate censoring), so all
three estimators can be used.

``` r
library(CRFparallel)

set.seed(2024)
n <- 300
u <- runif(n)
w <- runif(n)
v <- (u^-2 * (w^(-2 / 3) - 1) + 1)^(-1 / 2) # Clayton copula
t1 <- -log(u)
t2 <- -log(v)
cens <- rexp(n, rate = 0.3)

dat <- data.frame(
  time1 = pmin(t1, cens),
  time2 = pmin(t2, cens),
  status1 = as.numeric(t1 <= cens),
  status2 = as.numeric(t2 <= cens)
)
```

### Create the data object

`biSurv()` combines the two times and event indicators. It also checks
whether censoring is univariate, which the Bernstein estimator needs.

``` r
y <- biSurv(time1, time2, event1 = status1, event2 = status2, data = dat)
y@univariate
#> [1] TRUE
```

The models assume that there are no tied times within a margin, so
`biSurv()` gives an error when it finds ties.

### Fit the models

`fit()` estimates the cross-ratio function. Control parameters for each
method are set with `polynomial.control()`, `spline.control()` and
`bernstein.control()`, or passed as a list.

``` r
poly <- fit(y, method = "polynomial", progress = FALSE)
poly
#> Call:
#> fit(object = y, method = "polynomial", progress = FALSE)
#> 
#> Polynomial of degree 3 (terms up to total degree 3)
#> Converged: yes
#> 
#> Coefficients:
#>    beta1    beta2    beta3    beta4    beta5    beta6    beta7    beta8 
#>  1.14246  0.96890 -0.78946  0.35640 -0.41043  0.11849 -0.45304  0.17093 
#>    beta9   beta10 
#>  0.25082 -0.07009
```

``` r
spline <- fit(y, method = "spline", control = list(dim = 6), progress = FALSE)
spline@converged
#> [1] TRUE
spline@lambda
#> [1] 15.56738 43.77698
```

``` r
bern <- fit(y, method = "bernstein", progress = FALSE)
```

All fits record whether estimation converged (`@converged`), and a
warning is given when it did not. `summary()` adds standard errors and
Wald confidence intervals at the level of your choice:

``` r
summary(poly, level = 0.9)
#> Call:
#> fit(object = y, method = "polynomial", progress = FALSE)
#> 
#> Polynomial of degree 3 (terms up to total degree 3)
#> Converged: yes
#> 
#> Coefficients:
#>        Estimate Std. Error      5 %     95 %
#> beta1   1.14246     0.1376  0.91617  1.36875
#> beta2   0.96890     0.4163  0.28407  1.65373
#> beta3  -0.78946     0.4422 -1.51689 -0.06203
#> beta4   0.35640     0.1874  0.04816  0.66464
#> beta5  -0.41043     0.3945 -1.05928  0.23842
#> beta6   0.11849     0.5559 -0.79589  1.03288
#> beta7  -0.45304     0.3738 -1.06784  0.16177
#> beta8   0.17093     0.4268 -0.53105  0.87291
#> beta9   0.25082     0.3789 -0.37240  0.87404
#> beta10 -0.07009     0.1736 -0.35557  0.21539
```

### Predict the cross-ratio function

`predict()` returns the log CRF, or the CRF with `log = FALSE`, at new
time pairs, with optional standard errors and pointwise confidence
intervals. Here the true value is 3 everywhere.

``` r
grid <- data.frame(t1 = c(0.25, 0.5, 1), t2 = c(0.25, 0.5, 1))

predict(poly, new_data = grid, interval = "confidence", log = FALSE)
#>     t1   t2    .pred .pred_lower .pred_upper
#> 1 0.25 0.25 3.497811    3.051108    4.009914
#> 2 0.50 0.50 3.695782    3.182826    4.291409
#> 3 1.00 1.00 3.614553    2.951817    4.426085
predict(spline, new_data = grid, interval = "confidence", log = FALSE)
#>     t1   t2    .pred .pred_lower .pred_upper
#> 1 0.25 0.25 3.473455    2.884695    4.182380
#> 2 0.50 0.50 3.582283    3.083041    4.162368
#> 3 1.00 1.00 3.529135    2.896113    4.300521
predict(bern, new_data = grid, log = FALSE)
#>     t1   t2    .pred
#> 1 0.25 0.25 2.742681
#> 2 0.50 0.50 2.464755
#> 3 1.00 1.00 2.022244
```

Other methods for fitted models are `fitted()`, `coef()` and `logLik()`.
See `?"CRF-methods"` for details.

## Computational notes

- Set `ncores` in `fit()` to run the likelihood computations on multiple
  threads.
- Estimation works with all pairs of observations, so memory use and
  computing time grow quadratically with the number of subjects.
- For spline fits, `fit(..., jackknife = TRUE)` also computes a
  delete-one score-based sandwich covariance, which `predict()` and
  `summary()` use with `vcov = "jackknife"`.
