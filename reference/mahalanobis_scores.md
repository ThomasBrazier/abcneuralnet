# Mahalanobis conformal scores

Joint conformal score `sqrt(r' V^-1 r)` (Eq. 9 of Baragatti et al.,
2024) for each observation, where `r = truth - prediction` and `V` is
the heuristic covariance of the prediction. A small ridge
`ridge * mean(diag(V))` is added to the diagonal when `V` is not
positive definite. Scores that cannot be computed are `Inf` (ranked last
by the conformal quantile).

## Usage

``` r
mahalanobis_scores(resid, cov, ridge = 1e-08)
```

## Arguments

- resid:

  numeric matrix `[n_obs, d]` of residuals.

- cov:

  numeric array `[n_obs, d, d]` of covariance matrices.

- ridge:

  relative ridge used for (near-)singular matrices.

## Value

numeric vector of length `n_obs`.
