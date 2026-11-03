# Joint (Mahalanobis) conformal region
#
# The per-parameter conformal intervals are only marginal: with d parameters the
# probability that all of them are covered can be as low as 1 - d * alpha. The
# joint region uses the Mahalanobis score of Eq. (9) of Baragatti et al. (2024)
# with a single scalar quantile, so the whole parameter vector is covered with
# the nominal probability.


test_that("mahalanobis_scores reduces to |r| / sd in one dimension", {
  resid = matrix(c(1, -2, 0.5), ncol = 1)
  cov = array(c(4, 1, 0.25), dim = c(3, 1, 1))

  expect_equal(mahalanobis_scores(resid, cov), abs(resid[, 1]) / sqrt(c(4, 1, 0.25)))
})


test_that("mahalanobis_scores matches the closed form for diagonal and correlated V", {
  resid = rbind(c(1, 2), c(-1, 0.5))

  diag_cov = diag_covariance(rbind(c(1, 4), c(0.25, 1)))
  expect_equal(mahalanobis_scores(resid, diag_cov),
               sqrt(rowSums(resid^2 / rbind(c(1, 4), c(0.25, 1)))))

  V = matrix(c(2, 0.8, 0.8, 1), 2)
  cov = array(0, dim = c(2, 2, 2))
  cov[1, , ] = V
  cov[2, , ] = V
  expected = sqrt(apply(resid, 1, function(r) drop(t(r) %*% solve(V) %*% r)))
  expect_equal(mahalanobis_scores(resid, cov), expected)
})


test_that("mahalanobis_scores copes with singular and missing covariances", {
  resid = rbind(c(1, 1), c(1, 1), c(1, 1))
  cov = array(0, dim = c(3, 2, 2))
  cov[1, , ] = matrix(1, 2, 2)               # rank one: ridge makes it usable
  cov[2, , ] = matrix(0, 2, 2)               # zero spread: cannot be scored
  cov[3, , ] = matrix(c(1, NA, NA, 1), 2, 2) # missing

  scores = mahalanobis_scores(resid, cov)

  expect_true(is.finite(scores[1]))
  expect_equal(scores[2:3], c(Inf, Inf))
})


test_that("mc_covariance is the covariance across draws, per observation", {
  set.seed(1)
  means = array(rnorm(50 * 4 * 3), dim = c(50, 4, 3))
  cov = mc_covariance(means)

  expect_equal(dim(cov), c(4, 3, 3))
  expect_equal(cov[2, , ], cov(means[, 2, ]))
})


test_that("the joint region covers the whole parameter vector at the nominal rate", {
  skip_on_cran()
  set.seed(20240904)

  nominal = 0.9

  make_simulations = function(n) {
    theta = data.frame(param1 = runif(n, 0, 1),
                       param2 = runif(n, 2, 4))
    sumstat = data.frame(stat1 = theta$param1 + rnorm(n, 0, 0.05),
                         stat2 = theta$param2 + rnorm(n, 0, 0.05),
                         stat3 = theta$param1 * theta$param2 + rnorm(n, 0, 0.1))
    list(theta = theta, sumstat = sumstat)
  }

  training = make_simulations(2000)
  evaluation = make_simulations(500)

  abc = abcnn$new(training$theta,
                  training$sumstat,
                  evaluation$sumstat,
                  method = "concrete dropout",
                  scale_input = "minmax",
                  scale_target = "minmax",
                  num_hidden_layers = 2,
                  num_hidden_dim = 64,
                  batch_size = 64,
                  epochs = 20,
                  num_conformal = 500,
                  num_posterior_samples = 200,
                  credible_interval_p = nominal,
                  validation_split = 0.1,
                  test_split = 0.1,
                  verbose = FALSE)
  abc$fit()
  abc$predict()

  expect_length(abc$joint_overall_conformal_quantile, 1)
  expect_true(is.finite(abc$joint_overall_conformal_quantile))
  expect_equal(dim(abc$overall_covariance), c(500, 2, 2))

  joint = abc$joint_predictions("overall", theta_true = evaluation$theta)

  expect_equal(nrow(joint), 500)
  expect_true(all(joint$param1_box_lower < joint$param1_box_upper))

  # Same loose band as test-conformal-coverage.R: the network is trained
  # briefly, so the bias dominates the Monte Carlo noise
  expect_gt(mean(joint$covered), nominal - 0.12)
  expect_lt(mean(joint$covered), 0.99)
})


test_that("joint_predictions fails clearly when no joint region exists", {
  skip_on_cran()
  set.seed(1)
  theta = data.frame(a = runif(200), b = runif(200))
  sumstat = data.frame(s1 = theta$a + rnorm(200, 0, 0.1), s2 = theta$b + rnorm(200, 0, 0.1))

  abc = abcnn$new(theta, sumstat, sumstat[1:3, ],
                  method = "concrete dropout", epochs = 1, num_conformal = 50,
                  num_posterior_samples = 10, verbose = FALSE)

  expect_error(abc$joint_predictions(), "No joint conformal region")
})


test_that("joint_box_long is parameter-major and clips to the prior", {
  joint = data.frame(sample = 1:2,
                     a_box_lower = c(-1, 0.2), a_box_upper = c(0.5, 2),
                     b_box_lower = c(1, 2), b_box_upper = c(3, 4))

  out = joint_box_long(joint, c("a", "b"), c(a = 0, b = 0), c(a = 1, b = 10))

  expect_equal(out$parameter, c("a", "a", "b", "b"))
  expect_equal(out$sample, c(1, 2, 1, 2))
  expect_equal(out$lower, c(0, 0.2, 1, 2))
  expect_equal(out$upper, c(0.5, 1, 3, 4))

  unclipped = joint_box_long(joint, c("a", "b"), clip = FALSE)
  expect_equal(unclipped$lower[1], -1)
})
