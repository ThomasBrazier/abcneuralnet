# Clip credible interval endpoints to the empirical prior support

Intersecting a credible interval with the parameter's prior support
never reduces its coverage: if `theta` lies almost surely in `[a, b]`,
any set already contains `theta` with the same probability whether or
not it is first intersected with `[a, b]`. This clips endpoints on the
original parameter scale to `[prior_lower, prior_upper]`, looked up per
element by `parameter`.

## Usage

``` r
clip_to_prior_support(x, parameter, prior_lower, prior_upper)
```

## Arguments

- x:

  a numeric vector of interval endpoints

- parameter:

  a character vector, same length as `x`, naming the parameter of each
  endpoint

- prior_lower:

  named numeric vector of lower prior bounds, one per parameter

- prior_upper:

  named numeric vector of upper prior bounds, one per parameter

## Value

`x` clipped elementwise to
`[prior_lower[parameter], prior_upper[parameter]]`
