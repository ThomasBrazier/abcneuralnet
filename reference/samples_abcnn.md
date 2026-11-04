# Return a data frame with sample sizes of an `abcnn` object

The function returns all the sample sizes of training, testing,
evaluation, conformal prediction and observed for an `abcnn` object.

## Usage

``` r
samples_abcnn(object)
```

## Arguments

- object:

  an `abcnn` R6 class object

## Value

a `data.frame` with one row per sample set, an integer `Size` column and
a `Proportion` column that is `NA` for the sets which are not defined as
a proportion of the simulations

## Details

The sizes are the ones the
[`dataloader()`](https://torch.mlverse.org/docs/reference/dataloader.html)
method builds: the evaluation and testing sets are proportions of all
the simulations, and the training set is whatever is left once they and
the conformal calibration set are taken out.
