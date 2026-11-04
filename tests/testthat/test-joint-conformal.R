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

  preds = abc$predictions()
  joint_cols = c("epistemic_joint_lower", "epistemic_joint_upper",
                 "overall_joint_lower", "overall_joint_upper")
  expect_true(all(c(joint_cols, paste0(joint_cols, "_raw")) %in% colnames(preds)))
  expect_equal(nrow(preds), 500 * 2)
  expect_true(all(preds$overall_joint_lower < preds$overall_joint_upper))

  # Ellipsoid coverage in the scaled space, where it was calibrated
  truth = scaler(as.data.frame(evaluation$theta)[, colnames(abc$theta)], abc$target_summary,
                 method = abc$scale_target, type = "forward")
  resid = as.matrix(truth) - as.matrix(abc$predictive_mean)
  covered = mahalanobis_scores(resid, abc$overall_covariance) <= abc$joint_overall_conformal_quantile

  # Same loose band as test-conformal-coverage.R: the network is trained
  # briefly, so the bias dominates the Monte Carlo noise
  expect_gt(mean(covered), nominal - 0.12)
  expect_lt(mean(covered), 0.99)

  # The box contains the ellipsoid, so it covers at least as often
  truth_long = unlist(evaluation$theta[, unique(preds$parameter)])
  in_box = truth_long >= preds$overall_joint_lower_raw & truth_long <= preds$overall_joint_upper_raw
  box_all = tapply(in_box, preds$sample, all)
  expect_gte(mean(box_all), mean(covered) - 1e-8)
})


test_that("joint columns are NA, not an error, when no joint region exists", {
  skip_on_cran()
  set.seed(1)
  theta = data.frame(a = runif(200), b = runif(200))
  sumstat = data.frame(s1 = theta$a + rnorm(200, 0, 0.1), s2 = theta$b + rnorm(200, 0, 0.1))

  abc = abcnn$new(theta, sumstat, sumstat[1:3, ],
                  method = "concrete dropout", epochs = 1, num_conformal = 0, batch_size = 16,
                  num_posterior_samples = 10, verbose = FALSE)
  abc$fit()
  abc$predict()

  preds = abc$predictions()
  expect_true(all(is.na(preds$overall_joint_lower)))
  expect_true(all(is.na(preds$epistemic_joint_upper)))
  expect_error(abc$plot_prediction(uncertainty_type = "joint conformal"),
               "No joint conformal region")
})


test_that("joint_box_bounds returns NULL without a joint quantile", {
  fake = list(joint_overall_conformal_quantile = NA, overall_covariance = NA)
  expect_null(joint_box_bounds(fake, "overall"))
})
