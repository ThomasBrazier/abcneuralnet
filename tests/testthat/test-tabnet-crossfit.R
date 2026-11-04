test_that("tabnet-abc cross-fits reference-table summaries", {
  skip_if_not_installed("tabnet")
  set.seed(1)
  n <- 300
  theta <- data.frame(a = runif(n), b = runif(n))
  sumstat <- data.frame(s1 = theta$a + rnorm(n, sd = .1),
                        s2 = theta$b + rnorm(n, sd = .1),
                        s3 = theta$a * theta$b + rnorm(n, sd = .1))
  obs <- sumstat[1:3, ]

  m <- abcnn$new(theta, sumstat, obs, method = "tabnet-abc",
                 epochs = 2, tabnet_folds = 3, batch_size = 32,
                 num_conformal = 0, verbose = FALSE)
  m$fit()

  expect_length(m$fitted_folds, 3)
  expect_equal(dim(m$tabnet_oof), c(n, 2))  # cross-fit over all simulations
  expect_false(anyNA(m$tabnet_oof))

  m$predict()
  expect_true(all(is.finite(m$predictions()$predictive_mean)))
})

test_that("tabnet_folds = 1 warns about in-sample summaries", {
  skip_if_not_installed("tabnet")
  set.seed(1)
  n <- 200
  theta <- data.frame(a = runif(n))
  sumstat <- data.frame(s1 = theta$a + rnorm(n, sd = .1), s2 = rnorm(n))
  m <- abcnn$new(theta, sumstat, sumstat[1:2, ], method = "tabnet-abc",
                 epochs = 1, tabnet_folds = 1, batch_size = 32,
                 num_conformal = 0, verbose = FALSE)
  expect_warning(m$fit(), "in-sample")
})
