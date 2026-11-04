# Diagonal covariance array from per-parameter variances

Diagonal covariance array from per-parameter variances

## Usage

``` r
diag_covariance(variance)
```

## Arguments

- variance:

  numeric matrix `[n_obs, d]` of variances.

## Value

numeric array `[n_obs, d, d]` with `variance` on the diagonals.
