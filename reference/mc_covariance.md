# Epistemic covariance matrices from Monte Carlo draws of the mean

Epistemic covariance matrices from Monte Carlo draws of the mean

## Usage

``` r
mc_covariance(means)
```

## Arguments

- means:

  numeric array `[draws, n_obs, d]` of predicted means (MC dropout
  draws, or one slice per ensemble member).

## Value

numeric array `[n_obs, d, d]`, the sample covariance across draws for
each observation.
