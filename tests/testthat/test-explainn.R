# Test file for explainn methods and functions
# This file tests the explainn R6 class and its methods for feature attribution

# Helper function to create test data for explainn testing
# make_test_data_explainn = function(n_samples = 100, n_features = 5, n_targets = 2) {
#   set.seed(123)
#   
#   # Generate synthetic data with known structure
#   X = matrix(rnorm(n_samples * n_features), n_samples, n_features)
#   colnames(X) = paste0("feature_", 1:n_features)
#   
#   # Create targets with known relationship to features
#   Y = matrix(0, n_samples, n_targets)
#   colnames(Y) = paste0("target_", 1:n_targets)
#   
#   # Target 1 depends on features 1, 2, 3
#   Y[, 1] = 2 * X[, 1] - 1.5 * X[, 2] + 0.5 * X[, 3] + 0.1 * rnorm(n_samples)
#   
#   # Target 2 depends on features 3, 4, 5
#   Y[, 2] = X[, 3] + 1.2 * X[, 4] - 0.8 * X[, 5] + 0.1 * rnorm(n_samples)
#   
#   # Create test data
#   X_test = matrix(rnorm(50 * n_features), 50, n_features)
#   colnames(X_test) = paste0("feature_", 1:n_features)
#   
#   list(
#     theta = as.data.frame(Y),
#     sumstats = as.data.frame(X),
#     observed = as.data.frame(X_test)
#   )
# }

# # Test explainn object initialization
# test_that("explainn object initializes correctly", {
#   skip_if_not_installed("innsight")
#   
#   # Create test data
#   data = make_test_data_explainn()
#   
#   # Train a simple concrete dropout model for testing
#   abc = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "concrete dropout",
#     epochs = 5,  # Small number for quick testing
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   # Fit the model
#   abc$fit()
#   
#   # Test explainn initialization with default method
#   exp = explainn$new(abc)
#   expect_s4_class(exp, "R6ClassGenerator")
#   expect_equal(exp$model_method, "concrete dropout")
#   expect_equal(exp$method, "cw")
#   expect_equal(exp$ensemble_num_model, 1)
#   expect_null(exp$result)
#   expect_s4_class(exp$converter, "Converter")
#   
#   # Test with custom method
#   exp2 = explainn$new(abc, method = "grad")
#   expect_equal(exp2$method, "grad")
#   
#   # Test with custom ensemble model number
#   exp3 = explainn$new(abc, ensemble_num_model = 2)
#   expect_equal(exp3$ensemble_num_model, 2)
# })
# 
# # Test explainn with different abcnn methods
# test_that("explainn works with different abcnn methods", {
#   skip_if_not_installed("innsight")
#   
#   data = make_test_data_explainn()
#   
#   # Test with Monte Carlo dropout
#   abc_mc = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "monte carlo dropout",
#     epochs = 3,
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   abc_mc$fit()
#   exp_mc = explainn$new(abc_mc, method = "grad")
#   expect_equal(exp_mc$model_method, "monte carlo dropout")
#   expect_s4_class(exp_mc$converter, "Converter")
# })
# 
# # Test explainn with TabNet-ABC
# test_that("explainn handles TabNet-ABC correctly", {
#   skip_if_not_installed("tabnet")
#   
#   data = make_test_data_explainn()
#   
#   # Train TabNet model
#   abc_tabnet = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "tabnet-abc",
#     epochs = 5,
#     batch_size = 16
#   )
#   
#   abc_tabnet$fit()
#   
#   # TabNet should not create a converter
#   exp_tabnet = explainn$new(abc_tabnet)
#   expect_equal(exp_tabnet$model_method, "tabnet-abc")
#   expect_null(exp_tabnet$converter)
#   
#   # Test printing method (should give warning)
#   expect_warning(exp_tabnet$print(), "No converter")
# })
# 
# # Test explainn run methods with different techniques
# test_that("explainn run methods work correctly", {
#   skip_if_not_installed("innsight")
#   
#   data = make_test_data_explainn()
#   
#   # Train model
#   abc = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "concrete dropout",
#     epochs = 3,
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   abc$fit()
#   
#   # Test CW method (no data required)
#   exp_cw = explainn$new(abc, method = "cw")
#   exp_cw$run()
#   expect_s4_class(exp_cw$result, "InnsightResult")
#   
#   # Test gradient-based methods with data
#   test_data = data$observed[1:10, ]
#   
#   methods_to_test = c("grad", "smoothgrad", "intgrad", "lrp", "deeplift")
#   
#   for (method in methods_to_test) {
#     exp = explainn$new(abc, method = method)
#     exp$run(data = test_data)
#     expect_s4_class(exp$result, "InnsightResult")
#     expect_equal(exp$method, method)
#   }
# })
# 
# # Test explainn methods requiring reference data
# test_that("explainn methods with reference data work correctly", {
#   skip_if_not_installed("innsight")
#   
#   data = make_test_data_explainn()
#   
#   # Train model
#   abc = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "concrete dropout",
#     epochs = 3,
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   abc$fit()
#   
#   test_data = data$observed[1:10, ]
#   ref_data = data$sumstats[1:20, ]
#   
#   # Test methods requiring reference data
#   methods_to_test = c("shap", "lime")
#   
#   for (method in methods_to_test) {
#     exp = explainn$new(abc, method = method)
#     exp$run(data = test_data, data_ref = ref_data)
#     expect_s4_class(exp$result, "InnsightResult")
#     expect_equal(exp$method, method)
#   }
# })
# 
# # Test TabNet-ABC explainn run method
# test_that("TabNet-ABC explainn run method works correctly", {
#   skip_if_not_installed("tabnet")
#   
#   data = make_test_data_explainn()
#   
#   # Train TabNet model
#   abc_tabnet = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "tabnet-abc",
#     epochs = 3,
#     batch_size = 16
#   )
#   
#   abc_tabnet$fit()
#   
#   exp_tabnet = explainn$new(abc_tabnet)
#   test_data = data$observed[1:10, ]
#   
#   # Run TabNet explanation
#   exp_tabnet$run(data = test_data)
#   expect_s4_class(exp_tabnet$result, "tabnet_fit")
# })
# 
# # Test explainn get_result method
# test_that("explainn get_result method works correctly", {
#   skip_if_not_installed("innsight")
#   
#   data = make_test_data_explainn()
#   
#   # Test with regular neural network
#   abc = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "concrete dropout",
#     epochs = 3,
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   abc$fit()
#   
#   exp = explainn$new(abc, method = "grad")
#   exp$run(data = data$observed[1:5, ])
#   
#   # Test different return types
#   result_array = exp$get_result(type = "array")
#   expect_type(result_array, "double")
#   expect_true(is.array(result_array))
#   
#   result_df = exp$get_result(type = "data.frame")
#   expect_s3_class(result_df, "data.frame")
#   
#   result_tensor = exp$get_result(type = "torch_tensor")
#   expect_s3_class(result_tensor, "torch_tensor")
#   
#   # Test with TabNet
#   if (requireNamespace("tabnet", quietly = TRUE)) {
#     abc_tabnet = abcnn$new(
#       data$theta,
#       data$sumstats,
#       data$observed,
#       method = "tabnet-abc",
#       epochs = 3,
#       batch_size = 16
#     )
#     
#     abc_tabnet$fit()
#     exp_tabnet = explainn$new(abc_tabnet)
#     exp_tabnet$run(data = data$observed[1:5, ])
#     
#     tabnet_result = exp_tabnet$get_result()
#     expect_type(tabnet_result, "double")
#   }
# })
# 
# # Test explainn plotting methods
# test_that("explainn plotting methods work correctly", {
#   skip_if_not_installed("innsight")
#   
#   data = make_test_data_explainn()
#   
#   # Train model
#   abc = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "concrete dropout",
#     epochs = 3,
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   abc$fit()
#   
#   exp = explainn$new(abc, method = "grad")
#   exp$run(data = data$observed[1:5, ])
#   
#   # Test basic plot
#   p1 = exp$plot()
#   expect_s3_class(p1, "ggplot")
#   
#   # Test plotly
#   p2 = exp$plot(as_plotly = TRUE)
#   expect_s3_class(p2, "plotly")
#   
#   # Test with specific output labels
#   p3 = exp$plot(output_label = "target_1")
#   expect_s3_class(p3, "ggplot")
#   
#   # Test global plot
#   p4 = exp$plot_global()
#   expect_s3_class(p4, "ggplot")
#   
#   # Test boxplot
#   p5 = exp$boxplot()
#   expect_s3_class(p5, "ggplot")
# })
# 
# # Test TabNet plotting methods
# test_that("TabNet-ABC plotting methods work correctly", {
#   skip_if_not_installed("tabnet")
#   
#   data = make_test_data_explainn()
#   
#   abc_tabnet = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "tabnet-abc",
#     epochs = 3,
#     batch_size = 16
#   )
#   
#   abc_tabnet$fit()
#   
#   exp_tabnet = explainn$new(abc_tabnet)
#   exp_tabnet$run(data = data$observed[1:5, ])
#   
#   # Test TabNet plot with mask_agg type
#   p1 = exp_tabnet$plot(type = "mask_agg")
#   expect_s3_class(p1, "ggplot")
#   
#   # Test TabNet plot with steps type
#   p2 = exp_tabnet$plot(type = "steps")
#   expect_s3_class(p2, "ggplot")
#   
#   # Test warnings for methods not applicable to TabNet
#   expect_warning(exp_tabnet$plot_global(), "'plot_global' not applicable")
#   expect_warning(exp_tabnet$boxplot(), "'boxplot' not applicable")
# })
# 
# # Test error handling in explainn
# test_that("explainn handles errors correctly", {
#   skip_if_not_installed("innsight")
#   
#   data = make_test_data_explainn()
#   
#   # Test with unfitted model
#   abc_unfitted = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "concrete dropout"
#   )
#   
#   expect_error(
#     explainn$new(abc_unfitted),
#     "Model must be fitted before creating explainn object"
#   )
#   
#   # Test with invalid method
#   abc = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "concrete dropout",
#     epochs = 3,
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   abc$fit()
#   
#   expect_warning(
#     explainn$new(abc, method = "invalid_method"),
#     "Unknown attribution method"
#   )
# })
# 
# # Test explainn with deep ensemble models
# test_that("explainn works with deep ensemble models", {
#   skip_if_not_installed("innsight")
#   
#   data = make_test_data_explainn()
#   
#   # Train deep ensemble
#   abc_ensemble = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "deep ensemble",
#     num_networks = 3,
#     epochs = 2,  # Small number for quick testing
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   abc_ensemble$fit()
#   
#   # Test with different ensemble model indices
#   for (model_idx in 1:3) {
#     exp = explainn$new(abc_ensemble, ensemble_num_model = model_idx)
#     expect_equal(exp$ensemble_num_model, model_idx)
#     
#     exp$run(data = data$observed[1:5, ])
#     expect_s4_class(exp$result, "InnsightResult")
#   }
# })
# 
# # Test explainn data scaling
# test_that("explainn handles data scaling correctly", {
#   skip_if_not_installed("innsight")
#   
#   data = make_test_data_explainn()
#   
#   # Train model with input scaling
#   abc = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "concrete dropout",
#     scale_input = "minmax",
#     epochs = 3,
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   abc$fit()
#   
#   exp = explainn$new(abc, method = "grad")
#   
#   # Test that data is properly scaled when running explanation
#   test_data = data$observed[1:5, ]
#   exp$run(data = test_data)
#   
#   # Should not error and should produce valid results
#   expect_s4_class(exp$result, "InnsightResult")
#   
#   # Test with reference data scaling
#   ref_data = data$sumstats[1:10, ]
#   exp_shap = explainn$new(abc, method = "shap")
#   exp_shap$run(data = test_data, data_ref = ref_data)
#   expect_s4_class(exp_shap$result, "InnsightResult")
# })
# 
# # Test explainn attribute consistency
# test_that("explainn attributes are consistent", {
#   skip_if_not_installed("innsight")
#   
#   data = make_test_data_explainn()
#   
#   abc = abcnn$new(
#     data$theta,
#     data$sumstats,
#     data$observed,
#     method = "concrete dropout",
#     epochs = 3,
#     num_hidden_layers = 2,
#     num_hidden_dim = 32,
#     batch_size = 16
#   )
#   
#   abc$fit()
#   
#   exp = explainn$new(abc, method = "grad")
#   
#   # Check that variables and parameters are correctly extracted
#   expect_equal(length(exp$variables), ncol(data$sumstats))
#   expect_equal(length(exp$parameters), ncol(data$theta))
#   expect_true(all(exp$variables %in% paste0("feature_", 1:ncol(data$sumstats))))
#   expect_true(all(exp$parameters %in% paste0("target_", 1:ncol(data$theta))))
#   
#   # Check scaling attributes
#   expect_equal(exp$scale_input, "none")
#   expect_null(exp$input_summary)
# })
# 
# # Integration test: complete explainn workflow
# test_that("explainn complete workflow works end-to-end", {
#   skip_if_not_installed("innsight")
#   
#   # Create data with known feature importance
#   set.seed(456)
#   n = 200
#   X = matrix(rnorm(n * 4), n, 4)
#   colnames(X) = c("important1", "important2", "noise1", "noise2")
#   
#   # Target depends only on first two features
#   Y = 3 * X[, 1] - 2 * X[, 2] + 0.1 * rnorm(n)
#   
#   theta = data.frame(target = Y)
#   sumstats = as.data.frame(X)
#   observed = as.data.frame(matrix(rnorm(20 * 4), 20, 4))
#   colnames(observed) = colnames(sumstats)
#   
#   # Train model
#   abc = abcnn$new(
#     theta, sumstats, observed,
#     method = "concrete dropout",
#     epochs = 5,
#     num_hidden_layers = 2,
#     num_hidden_dim = 64,
#     batch_size = 32
#   )
#   
#   abc$fit()
#   
#   # Run explanation
#   exp = explainn$new(abc, method = "grad")
#   exp$run(data = observed)
#   
#   # Get results
#   results = exp$get_result(type = "data.frame")
#   
#   # Important features should have higher absolute attribution values
#   mean_attributions = abs(colMeans(results[, -1], na.rm = TRUE))
#   names(mean_attributions) = colnames(sumstats)
#   
#   # Check that important features have higher attribution on average
#   # (This is a probabilistic test, not guaranteed every time)
#   expect_type(mean_attributions, "double")
#   expect_equal(length(mean_attributions), 4)
#   
#   # Test plotting
#   p = exp$plot()
#   expect_s3_class(p, "ggplot")
#
#   # Test global plot
#   p_global = exp$plot_global()
#   expect_s3_class(p_global, "ggplot")

# Regression tests: the converted model must preserve the trained network's
# non-linearities. `explainn$new()` rebuilds a plain `nn_sequential` by hand
# from the pieces of the fitted network before handing it to
# `innsight::convert()`. If it ever forgets an activation function again, a
# stack of linear layers alone collapses to a single affine map and every
# attribution method degenerates to a constant weight vector.
#
# `nn_mc_dropout` (R/mc_dropout.R) and `nn_concrete_dropout`
# (R/concrete_dropout.R) both apply stochastic dropout unconditionally
# (neither checks `self$training`), so calling the trained model directly
# (`abc$fitted$model(x)`) is non-deterministic and can never be used as the
# reference value. Instead, each test below independently recomputes the
# expected dropout-free forward pass by hand (bypassing `explainn.R`'s own
# assembly code) and compares it to the converted surrogate.

make_explainn_test_data = function(n_samples = 2000) {
  theta_training = data.frame(param1 = runif(n_samples, 0, 1))
  sumstats_training = data.frame(
    stat1 = theta_training$param1 + rnorm(n_samples, 0, 0.05),
    stat2 = theta_training$param1^2 + rnorm(n_samples, 0, 0.1)
  )
  sumstats_observed = data.frame(stat1 = 0.4, stat2 = 0.2)
  list(theta = theta_training, sumstats = sumstats_training, observed = sumstats_observed)
}

test_that("explainn's converted model preserves non-linearities for monte carlo dropout", {
  skip_if_not_installed("innsight")

  set.seed(123)
  data = make_explainn_test_data()

  abc = abcnn$new(data$theta,
                  data$sumstats,
                  data$observed,
                  method = "monte carlo dropout",
                  num_hidden_layers = 2,
                  num_hidden_dim = 16,
                  epochs = 2,
                  batch_size = 128,
                  num_conformal = 0,
                  verbose = FALSE)
  abc$fit()

  exp = explainn$new(abc)

  x = torch::torch_tensor(as.matrix(abc$sumstat_adj[1:10, , drop = FALSE]),
                          dtype = torch::torch_float())

  model_mc = abc$fitted$model$mc_dropout
  ref = torch::nnf_leaky_relu(model_mc[[1]](x))
  for (i in seq_len(abc$num_hidden_layers - 1) + 1) {
    ref = torch::nnf_leaky_relu(model_mc[[(i - 1) * 3 + 1]](ref))
  }
  ref = model_mc$output(ref)

  converted = as.array(exp$converter$model(x)[[1]])
  expect_equal(as.numeric(converted), as.numeric(as.array(ref)), tolerance = 1e-5)
})

test_that("explainn's converted model preserves non-linearities for gaussian monte carlo dropout", {
  skip_if_not_installed("innsight")

  set.seed(123)
  data = make_explainn_test_data()

  abc = abcnn$new(data$theta,
                  data$sumstats,
                  data$observed,
                  method = "gaussian monte carlo dropout",
                  num_hidden_layers = 2,
                  num_hidden_dim = 16,
                  epochs = 2,
                  batch_size = 128,
                  num_conformal = 0,
                  verbose = FALSE)
  abc$fit()

  exp = explainn$new(abc)

  x = torch::torch_tensor(as.matrix(abc$sumstat_adj[1:10, , drop = FALSE]),
                          dtype = torch::torch_float())

  model_gaussian_mc = abc$fitted$model$modules[[1]]$gaussian_mc_dropout
  ref = torch::nnf_leaky_relu(model_gaussian_mc["0"][[1]](x))
  for (i in seq_len(abc$num_hidden_layers - 1) + 1) {
    linear_mod = model_gaussian_mc[paste0("linear_", i)][[1]]
    ref = torch::nnf_leaky_relu(linear_mod(ref))
  }
  ref = abc$fitted$model$linear_mu(ref)

  converted = as.array(exp$converter$model(x)[[1]])
  expect_equal(as.numeric(converted), as.numeric(as.array(ref)), tolerance = 1e-5)
})

test_that("explainn's converted model preserves non-linearities for concrete dropout", {
  skip_if_not_installed("innsight")

  set.seed(123)
  data = make_explainn_test_data()

  abc = abcnn$new(data$theta,
                  data$sumstats,
                  data$observed,
                  method = "concrete dropout",
                  num_hidden_layers = 2,
                  num_hidden_dim = 16,
                  epochs = 2,
                  batch_size = 128,
                  num_conformal = 0,
                  verbose = FALSE)
  abc$fit()

  exp = explainn$new(abc)

  x = torch::torch_tensor(as.matrix(abc$sumstat_adj[1:10, , drop = FALSE]),
                          dtype = torch::torch_float())

  model_concrete = abc$fitted$model$modules[[1]]$concrete_dropout
  ref = torch::nnf_leaky_relu(model_concrete[[1]]$linear(x))
  for (i in seq_len(abc$num_hidden_layers - 1) + 1) {
    ref = torch::nnf_leaky_relu(model_concrete[[i]]$linear(ref))
  }
  ref = abc$fitted$model$linear_mu(ref)

  converted = as.array(exp$converter$model(x)[[1]])
  expect_equal(as.numeric(converted), as.numeric(as.array(ref)), tolerance = 1e-5)
})

test_that("explainn's converted model matches deep ensemble and does not corrupt the trained network", {
  skip_if_not_installed("innsight")

  set.seed(123)
  data = make_explainn_test_data()

  abc = abcnn$new(data$theta,
                  data$sumstats,
                  data$observed,
                  method = "deep ensemble",
                  num_hidden_layers = 2,
                  num_hidden_dim = 16,
                  num_networks = 2,
                  epochs = 2,
                  batch_size = 128,
                  num_conformal = 0,
                  verbose = FALSE)
  abc$fit()

  exp = explainn$new(abc)

  x = torch::torch_tensor(as.matrix(abc$sumstat_adj[1:10, , drop = FALSE]),
                          dtype = torch::torch_float())

  single_model = abc$fitted$model$model_list[[exp$ensemble_num_model]]

  # `single_model$forward()` has no dropout, so it is deterministic and the
  # converted surrogate should reproduce its mu output exactly.
  ref = single_model(x)[1,,]

  converted = as.array(exp$converter$model(x)[[1]])
  expect_equal(as.numeric(converted), as.numeric(as.array(ref)), tolerance = 1e-5)

  # Building the `explainn` object must not corrupt the live trained model. A
  # naive rebuild that calls `add_module()` directly on `single_model$mlp`
  # would splice the mu head into the backbone and break every later call.
  expect_no_error(abc$predict())
})
# })
# ---- ensemble_num_model = 0: average over all deep ensemble members ----
make_ensemble_abc = function(num_networks = 3) {
  set.seed(1)
  torch::torch_manual_seed(1)
  n = 500
  theta = data.frame(a = runif(n, 0, 1), b = runif(n, 100, 500))
  sumstat = data.frame(s1 = theta$a + rnorm(n, 0, 0.05),
                       s2 = theta$b / 100 + rnorm(n, 0, 0.05),
                       s3 = rnorm(n))
  abc = abcnn$new(theta, sumstat, sumstat[1:10, ],
                  method = "deep ensemble", num_networks = num_networks,
                  scale_input = "minmax", scale_target = "minmax",
                  num_hidden_layers = 2, num_hidden_dim = 8, epochs = 2,
                  num_conformal = 0, verbose = FALSE)
  abc$fit()
  list(abc = abc, data = sumstat[1:10, ])
}

test_that("ensemble_num_model = 0 averages attributions over members", {
  skip_if_not_installed("innsight")
  m = make_ensemble_abc(3)
  for (method in c("grad", "cw")) {
    singles = lapply(1:3, function(k) {
      e = explainn$new(m$abc, method = method, ensemble_num_model = k)
      e$run(m$data)
      e$get_result()
    })
    avg = explainn$new(m$abc, method = method, ensemble_num_model = 0)
    avg$run(m$data)
    expect_equal(dim(avg$get_result()), dim(singles[[1]]))
    expect_equal(avg$get_result(), Reduce(`+`, singles) / 3, tolerance = 1e-5)
  }
})

test_that("ensemble_num_model = 0 supports relative scaling and does not alter the model", {
  skip_if_not_installed("innsight")
  m = make_ensemble_abc(2)
  before = m$abc$fitted$model$model_list[[1]]$forward(
    torch::torch_tensor(as.matrix(scaler(m$data, m$abc$input_summary, method = "minmax", type = "forward")),
                        dtype = torch::torch_float()))
  e = explainn$new(m$abc, method = "grad", ensemble_num_model = 0)
  e$run(m$data, output_scale = "relative")
  expect_true(all(is.finite(e$get_result())))
  after = m$abc$fitted$model$model_list[[1]]$forward(
    torch::torch_tensor(as.matrix(scaler(m$data, m$abc$input_summary, method = "minmax", type = "forward")),
                        dtype = torch::torch_float()))
  expect_equal(torch::as_array(before), torch::as_array(after))
})

test_that("invalid ensemble_num_model errors", {
  skip_if_not_installed("innsight")
  m = make_ensemble_abc(2)
  expect_error(explainn$new(m$abc, ensemble_num_model = 3), "ensemble_num_model")
  expect_error(explainn$new(m$abc, ensemble_num_model = -1), "ensemble_num_model")
})
