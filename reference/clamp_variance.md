# Clamp a variance computed as \\E(X^2) - E(X)^2\\ to be non-negative

`E(X^2) - E(X)^2` is analytically always non-negative, but computing it
this way subtracts two independently-rounded floating point values, so
the result can undershoot zero by a tiny negative amount exactly when
the true variance is very small (e.g. when Deep Ensemble's members
closely agree).
[`torch_sqrt()`](https://torch.mlverse.org/docs/reference/torch_sqrt.html)
of that negative value is `NaN`. Variance can never be negative, so
clamp before taking the square root.

## Usage

``` r
clamp_variance(x)
```

## Arguments

- x:

  a tensor, a variance computed via the `E(X^2) - E(X)^2` identity

## Value

`x` clamped elementwise to be `>= 0`
