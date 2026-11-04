#' Save the `abcnn` object and the serialized luz fitted model
#'
#' The function will save a `_luz.Rds`, a `_model.Rds` and a `_abcnn.Rds`,
#' which will contain the `luz` fitted model, the original `torch` model
#' and the `abcnn` model. The `abcnn` model will be reconstructed with `load_abcnn()`.
#'
#' @param object an `abcnn` object with a `luz` fitted model
#' @param prefix character, the prefix with path of the saved .Rds object
#'
#' @import bundle
#' @import torch
#' @import luz
#'
#' @export
#'
save_abcnn = function(object, prefix = "") {

  saveRDS(object, paste0(prefix, "_abcnn.Rds"))

  if (object$method == "tabnet-abc") {
    # See https://github.com/mlverse/tabnet/issues/34
    # Serialization
    torch::torch_save(object$fitted$fit$network, paste0(prefix, "_model"))
    # Cross-fitting fold models
    for (k in seq_along(object$fitted_folds)) {
      torch::torch_save(object$fitted_folds[[k]]$fit$network, paste0(prefix, "_model_fold", k))
    }
  } else {
    # Save the luz fitted object
    luz::luz_save(object$fitted, paste0(prefix, "_luz.Rds"))
    # mod = bundle::bundle(object$model)
  }
}


#' Load an `abcnn` object and the serialized luz fitted model
#'
#' The function reconstructs an `abcnn` object from the `_luz.Rds`, `_model.Rds` and `_abcnn.Rds` files.
#'
#' @param prefix character, the prefix with path of the saved .Rds object
#'
#' @import bundle
#' @import torch
#' @import luz
#'
#' @export
#'
#' @return an `abcnn` object
#'
load_abcnn = function(prefix = "") {

  object = readRDS(paste0(prefix, "_abcnn.Rds"))

  if (object$method == "tabnet-abc") {
    # Loading
    tabnet_network = torch::torch_load(paste0(prefix, "_model"))
    object$fitted$fit$network = tabnet_network
    for (k in seq_along(object$fitted_folds)) {
      object$fitted_folds[[k]]$fit$network = torch::torch_load(paste0(prefix, "_model_fold", k))
    }
    if (length(object$fitted_folds) > 0) object$fitted = object$fitted_folds[[1]]
  } else {
    object$fitted = luz::luz_load(paste0(prefix, "_luz.Rds"))
    # mod = readRDS(paste0(prefix, "_model.Rds"))
    # object$model = bundle::unbundle(mod)
  }

  dev = ifelse(torch::cuda_is_available(), "cuda", "cpu")
  object$device = torch::torch_device(dev)
  if (object$method == "tabnet-abc") {
    object$fitted$fit$network$to(device = dev)
    object$fitted$fit$config$device = dev
    for (k in seq_along(object$fitted_folds)) {
      object$fitted_folds[[k]]$fit$network$to(device = dev)
      object$fitted_folds[[k]]$fit$config$device = dev
    }
  } else {
    object$fitted$model$to(device = dev)
  }
  

  return(object)
}


#' Compute the log1pexp trick
#'
#' @param x a tensor
#' @param threshold the threshold value under which the trick is applied to avoid `Inf` values
#'
#' @description
#' This is a more stable version of log(1 + exp(x)). Note that log(1 + exp(x)) is approximately equal to x when x is large enough.
#' See https://stackoverflow.com/questions/60903821/how-to-prevent-inf-while-working-with-exponential for details
#'
#' Delegates to `torch::nnf_softplus()`, a single fused primitive with its own analytic
#' backward pass. A `torch_where(x < threshold, log1p(exp(x)), x)` composition looks
#' equivalent but is not: `torch_where` evaluates both branches, so for `x >> threshold`,
#' `exp(x)` overflows to `Inf`, and even though the forward value is correctly discarded,
#' the backward pass still multiplies that branch's `NaN` gradient by a zero mask
#' (`0 * NaN = NaN`), silently poisoning every parameter gradient. `nnf_softplus()` has no
#' such branch-and-select composition, so this can't happen regardless of how large `x` gets.
#'
#' @return a tensor with values corrected with the log1pexp trick
#'
log1pexp = function(x, threshold = 10) {
  torch::nnf_softplus(x, threshold = threshold) + 1e-6
}



# A numerical method to avoid Inf when qlogis(0)
squeeze = function(p, n) (p * (n - 1) + 0.5) / n
unsqueeze = function(p, n) (p * n - 0.5) / (n - 1)

# A logit transformation
#' @param z a vector of numerical values to transform
#' @param a the min value of the training set
#' @param b the max value of the training set
#' @param n the number of samples in the training set
logit = function(y, a, b, n) {
  p = (y - a) / (b - a)
  # Trick to avoid Inf for qlogis(0)
  p = squeeze(p, n)
  return(qlogis(p))
}

#' The backward logit transform
#' @param z a vector of numerical values to transform
#' @param a the min value of the training set
#' @param b the max value of the training set
#' @param n the number of samples in the training set
inv_logit = function(z, a, b, n) {
  p = plogis(z)
  p = unsqueeze(p, n)
  # `unsqueeze()` undoes the `squeeze()` applied on the forward pass, but it
  # overshoots [0, 1] by up to 0.5/(n - 1) once `plogis(z)` saturates. The
  # overshoot is intentionally left in `p` here; diagnostics still need the
  # raw value. Interval endpoints are clipped to the prior support once,
  # uniformly across every `scale_target` method (not just `logit`), in
  # `abcnn$predictions(clip_to_prior = TRUE)`.
  # p = pmin(pmax(p, 0), 1)
  a + (b - a) * p
}

#' The derivative of the backward logit transform
#'
#' @description
#' The derivative of `inv_logit()` with respect to `z`. As `unsqueeze()` is
#' affine in `p` with slope `n / (n - 1)`, and `d plogis(z) / dz = p * (1 - p)`,
#' the chain rule gives `(b - a) * n / (n - 1) * p * (1 - p)`.
#'
#' @param z a vector of numerical values
#' @param a the min value of the training set
#' @param b the max value of the training set
#' @param n the number of samples in the training set
inv_logit_grad = function(z, a, b, n) {
  p = plogis(z)
  (b - a) * (n / (n - 1)) * p * (1 - p)
}



#' A scaling function for targets and inputs
#'
#' @description
#'
#' The function allows to back-transform the numerical values to their original scale.
#' For this, it requires a list of summary statistics learned on the training set.
#'
#' @param x a data frame to scale, each column is scaled separately
#' @param sum_stats list, summary statistics learned on the data to back-transform
#' @param method the scaling method, either `minmax`, `robustscaler`, `normalization`, `log`, `logit` or `none`. Can be a single character (same transformation applied to all columns) or a vector of characters with one transformation per column.
#' @param type is `forward` when scaling inputs or targets and `backward` when back-transforming targets at prediction time
#'
#' @return a data frame with scaled values
#'
#' @importFrom stats plogis
#' @importFrom stats qlogis
#'
#' @export
#'
scaler = function(x, sum_stats, method = "minmax", type = "forward") {

  x = as.data.frame(x)

  # Raise an error if the method is not provided
  l = lapply(method, function(x) (x %in% c("none", "minmax", "robustscaler", "log", "logit", "normalization")))
  if (!all(unlist(l))) {
    stop("The scaling method must be provided.")
  }
  
  method = if(length(method) == 1) {rep(method, ncol(x))} else {method}
  
  # Process each column one by one
  for (i in 1:ncol(x)) {
    if (method[i] == "none") {
      # Do nothing
    }
    else {
      if (type == "forward") {
        if (method[i] == "minmax") {
          x[,i] = (x[,i] - sum_stats$min[i]) / (sum_stats$max[i] - sum_stats$min[i])
        }
        if (method[i] == "normalization") {
          x[,i] = (x[,i] - sum_stats$mean[i]) / (sum_stats$sd[i])
        }
        if (method[i] == "robustscaler") {
          x[,i] = (x[,i] - sum_stats$quantile_25[i]) / (sum_stats$quantile_75[i] - sum_stats$quantile_25[i])
        }
        if (method[i] == "log") {
          x[,i] = log(x[,i])
        }
        if (method[i] == "logit") {
          # x[,i] = logit(x[,i], sum_stats$min[i], sum_stats$max[i], sum_stats$n_training[i])
          x[,i] = logit(x[,i], sum_stats$min[i], sum_stats$max[i], 100000)
        }
      }
      if (type == "backward") {
        if (method[i] == "minmax") {
          x[,i] = (x[,i] * (sum_stats$max[i] - sum_stats$min[i])) + sum_stats$min[i]
        }
        if (method[i] == "robustscaler") {
          x[,i] = (x[,i] * (sum_stats$quantile_75[i] - sum_stats$quantile_25[i])) + sum_stats$quantile_25[i]
        }
        if (method[i] == "normalization") {
          x[,i] = (x[,i] * (sum_stats$sd[i])) + sum_stats$mean[i]
        }
        if (method[i] == "log") {
          x[,i] = exp(x[,i])
        }
        if (method[i] == "logit") {
          # x[,i] = inv_logit(x[,i], sum_stats$min[i], sum_stats$max[i], sum_stats$n_training[i])
          x[,i] = inv_logit(x[,i], sum_stats$min[i], sum_stats$max[i], 100000)
        }
      }
    }
  }
  
  return(x)
  # if (method == "none") {
  #   # Do nothing
  #   return(x)
  # }
  # else {
  #   if (type == "forward") {
  #     if (method == "minmax") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {(x[,i,drop=F] - sum_stats$min[i]) / (sum_stats$max[i] - sum_stats$min[i])}))
  #       return(x_scaled)
  #     }
  #     if (method == "normalization") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {(x[,i,drop=F] - sum_stats$mean[i]) / (sum_stats$sd[i])}))
  #       return(x_scaled)
  #     }
  #     if (method == "robustscaler") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {(x[,i,drop=F] - sum_stats$quantile_25[i]) / (sum_stats$quantile_75[i] - sum_stats$quantile_25[i])}))
  #       return(x_scaled)
  #     }
  #     if (method == "log") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {log(x[,i,drop=F])}))
  #       return(x_scaled)
  #     }
  #     if (method == "logit") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {logit(x[,i,drop=F], sum_stats$min[i], sum_stats$max[i])}))
  #       return(x_scaled)
  #     }
  #   }
  #   if (type == "backward") {
  #     if (method == "minmax") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {(x[,i,drop=F] * (sum_stats$max[i] - sum_stats$min[i])) + sum_stats$min[i]}))
  #       return(x_scaled)
  #     }
  #     if (method == "robustscaler") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {(x[,i,drop=F] * (sum_stats$quantile_75[i] - sum_stats$quantile_25[i])) + sum_stats$quantile_25[i]}))
  #       return(x_scaled)
  #     }
  #     if (method == "normalization") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {(x[,i,drop=F] * (sum_stats$sd[i])) + sum_stats$mean[i]}))
  #       return(x_scaled)
  #     }
  #     if (method == "log") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {exp(x[,i,drop=F])}))
  #       return(x_scaled)
  #     }
  #     if (method == "logit") {
  #       x_scaled = data.frame(lapply(1:ncol(x), function(i) {inv_logit(x[,i,drop=F], sum_stats$min[i], sum_stats$max[i])}))
  #       return(x_scaled)
  #     }
  #   }
  # }
}


#' The gradient of the backward scaling transform
#'
#' @description
#'
#' Returns `|g'(z)|`, the absolute derivative of the backward transform applied
#' by `scaler(type = "backward")`, evaluated at the scaled values `z`.
#'
#' This is the Jacobian factor used to carry a standard deviation from the
#' scaled space, where the neural network is trained, to the original parameter
#' scale with the delta method: `sd_original ~ |g'(z)| * sd_scaled`.
#'
#' The factor is a constant, and the delta method therefore exact, for the
#' affine methods (`none`, `minmax`, `robustscaler` and `normalization`).
#' For `log` and `logit` the backward transform is non-linear, so the result is
#' only a local linearisation around `z` and the resulting symmetric interval
#' may fall outside the support of the parameter. Prefer the conformal or
#' posterior-quantile intervals returned by `abcnn$predictions()`, which are
#' built by transforming interval endpoints and are exact under any monotone
#' scaling.
#'
#' @param z a data frame of scaled values at which to evaluate the gradient,
#' typically the scaled predictive mean. Each column is treated separately.
#' @param sum_stats list, summary statistics learned on the training data. See `scaler()`.
#' @param method the scaling method, either `minmax`, `robustscaler`, `normalization`, `log`, `logit` or `none`.
#' Can be a single character (same transformation applied to all columns) or a vector of characters with one transformation per column.
#'
#' @return a data frame of gradients with the same dimensions as `z`
#'
scaler_grad = function(z, sum_stats, method = "minmax") {

  z = as.data.frame(z)

  # Raise an error if the method is not provided
  l = lapply(method, function(x) (x %in% c("none", "minmax", "robustscaler", "log", "logit", "normalization")))
  if (!all(unlist(l))) {
    stop("The scaling method must be provided.")
  }

  method = if(length(method) == 1) {rep(method, ncol(z))} else {method}

  grad = z

  # Process each column one by one, as in scaler()
  for (i in 1:ncol(z)) {
    if (method[i] == "none") {
      grad[,i] = 1
    }
    if (method[i] == "minmax") {
      grad[,i] = sum_stats$max[i] - sum_stats$min[i]
    }
    if (method[i] == "robustscaler") {
      grad[,i] = sum_stats$quantile_75[i] - sum_stats$quantile_25[i]
    }
    if (method[i] == "normalization") {
      grad[,i] = sum_stats$sd[i]
    }
    if (method[i] == "log") {
      grad[,i] = exp(z[,i])
    }
    if (method[i] == "logit") {
      # Same hardcoded n as the logit branch of scaler()
      grad[,i] = inv_logit_grad(z[,i], sum_stats$min[i], sum_stats$max[i], 100000)
    }
  }

  return(abs(grad))
}


#' Clip credible interval endpoints to the empirical prior support
#'
#' @description
#' Intersecting a credible interval with the parameter's prior support never
#' reduces its coverage: if `theta` lies almost surely in `[a, b]`, any set
#' already contains `theta` with the same probability whether or not it is
#' first intersected with `[a, b]`. This clips endpoints on the original
#' parameter scale to `[prior_lower, prior_upper]`, looked up per element by
#' `parameter`.
#'
#' @param x a numeric vector of interval endpoints
#' @param parameter a character vector, same length as `x`, naming the
#' parameter of each endpoint
#' @param prior_lower named numeric vector of lower prior bounds, one per parameter
#' @param prior_upper named numeric vector of upper prior bounds, one per parameter
#'
#' @return `x` clipped elementwise to `[prior_lower[parameter], prior_upper[parameter]]`
#'
clip_to_prior_support = function(x, parameter, prior_lower, prior_upper) {
  pmin(pmax(x, prior_lower[parameter]), prior_upper[parameter])
}


#' Clamp a variance computed as \eqn{E(X^2) - E(X)^2} to be non-negative
#'
#' @description
#' `E(X^2) - E(X)^2` is analytically always non-negative, but computing it this
#' way subtracts two independently-rounded floating point values, so the
#' result can undershoot zero by a tiny negative amount exactly when the true
#' variance is very small (e.g. when Deep Ensemble's members closely agree).
#' `torch_sqrt()` of that negative value is `NaN`. Variance can never be
#' negative, so clamp before taking the square root.
#'
#' @param x a tensor, a variance computed via the `E(X^2) - E(X)^2` identity
#'
#' @return `x` clamped elementwise to be `>= 0`
#'
clamp_variance = function(x) {
  torch::torch_clamp(x, min = 0)
}


#' Epistemic covariance matrices from Monte Carlo draws of the mean
#'
#' @param means numeric array `[draws, n_obs, d]` of predicted means (MC dropout
#' draws, or one slice per ensemble member).
#'
#' @return numeric array `[n_obs, d, d]`, the sample covariance across draws for each observation.
#' @importFrom stats cov
#'
mc_covariance = function(means) {
  d = dim(means)[3]
  n_obs = dim(means)[2]
  out = array(0, dim = c(n_obs, d, d))
  for (i in seq_len(n_obs)) {
    out[i, , ] = stats::cov(matrix(means[, i, ], ncol = d))
  }
  out
}


#' Diagonal covariance array from per-parameter variances
#'
#' @param variance numeric matrix `[n_obs, d]` of variances.
#'
#' @return numeric array `[n_obs, d, d]` with `variance` on the diagonals.
#'
diag_covariance = function(variance) {
  variance = as.matrix(variance)
  d = ncol(variance)
  out = array(0, dim = c(nrow(variance), d, d))
  for (j in seq_len(d)) out[, j, j] = variance[, j]
  out
}


#' Joint conformal box bounds
#'
#' @description
#' Per-parameter bounding box of the joint (Mahalanobis) conformal ellipsoid
#' `{theta : (theta - mu)' V(x)^-1 (theta - mu) <= q^2}`, built in the scaled
#' space where `q` was calibrated, then back-transformed endpoint-wise.
#' Returns `NULL` when no joint region is available (e.g. `tabnet-abc` or
#' `num_conformal = 0`).
#'
#' @param object an `abcnn` object after `predict()`
#' @param type `"overall"` or `"epistemic"`
#'
#' @return `NULL`, or a list with data frames `lower` and `upper` (samples x parameters, original scale)
#'
joint_box_bounds = function(object, type = c("overall", "epistemic")) {
  type = match.arg(type)
  q = if (type == "overall") object$joint_overall_conformal_quantile else object$joint_epistemic_conformal_quantile
  cov = if (type == "overall") object$overall_covariance else object$epistemic_covariance
  if (is.null(dim(cov)) || length(q) != 1 || is.na(q)) return(NULL)

  mu = as.matrix(object$predictive_mean)
  n_obs = nrow(mu)
  d = ncol(mu)
  sd_box = q * sqrt(t(vapply(seq_len(n_obs), function(i) diag(matrix(cov[i, , ], ncol = d)), numeric(d))))
  sd_box = matrix(sd_box, nrow = n_obs, ncol = d)
  lower = as.data.frame(mu - sd_box)
  upper = as.data.frame(mu + sd_box)
  colnames(lower) = colnames(object$theta)
  colnames(upper) = colnames(object$theta)
  list(lower = scaler(lower, object$target_summary, method = object$scale_target, type = "backward"),
       upper = scaler(upper, object$target_summary, method = object$scale_target, type = "backward"))
}


#' Mahalanobis conformal scores
#'
#' @description
#' Joint conformal score `sqrt(r' V^-1 r)` (Eq. 9 of Baragatti et al., 2024) for each
#' observation, where `r = truth - prediction` and `V` is the heuristic
#' covariance of the prediction. A small ridge `ridge * mean(diag(V))` is added to the
#' diagonal when `V` is not positive definite. Scores that cannot be
#' computed are `Inf` (ranked last by the conformal quantile).
#'
#' @param resid numeric matrix `[n_obs, d]` of residuals.
#' @param cov numeric array `[n_obs, d, d]` of covariance matrices.
#' @param ridge relative ridge used for (near-)singular matrices.
#'
#' @return numeric vector of length `n_obs`.
#'
mahalanobis_scores = function(resid, cov, ridge = 1e-8) {
  resid = as.matrix(resid)
  vapply(seq_len(nrow(resid)), function(i) {
    V = matrix(cov[i, , ], ncol = ncol(resid))
    V = (V + t(V)) / 2 # remove floating point asymmetry
    r = resid[i, ]
    if (anyNA(V) || anyNA(r)) return(Inf)
    ch = tryCatch(chol(V), error = function(e) NULL)
    if (is.null(ch)) {
      scale = mean(diag(V))
      if (!is.finite(scale) || scale <= 0) return(Inf)
      ch = tryCatch(chol(V + diag(ridge * scale, nrow(V))),
                    error = function(e) NULL)
      if (is.null(ch)) return(Inf)
    }
    sqrt(sum(backsolve(ch, r, transpose = TRUE)^2))
  }, numeric(1))
}


#' Cross-validation metrics between ground truth and predictions
#'
#' @description
#'
#' The function computes cross-validation metrics between ground truth and predictions
#'
#' @param cross_validation_param a tidy data frame with ground truth simulated parameters
#' @param cross_validation_predictions a tidy  data frame with predictions
#' 
#' @importFrom stats cor
#' @importFrom stats cov
#'
#' @return a data frame with cross-validation metrics
#'
cross_val = function(cross_validation_param,
                     cross_validation_predictions) {

  cross_validation_predictions$true_value = cross_validation_param$true_value

  res = cross_validation_predictions %>%
    dplyr::group_by(.data$parameter) %>%
    dplyr::summarise(n = n(),
              mae = rminer::mmetric(.data$predictive_mean, .data$true_value, metric = "MAE"),
              mse = rminer::mmetric(.data$predictive_mean, .data$true_value, metric = "MSE"),
              rmse = rminer::mmetric(.data$predictive_mean, .data$true_value, metric = "RMSE"),
              nmae = rminer::mmetric(.data$predictive_mean, .data$true_value, metric = "NMAE"),
              cor = stats::cor(.data$predictive_mean, .data$true_value, method = "spearman"),
              cov = stats::cov(.data$predictive_mean, .data$true_value),
              mean_epistemic_interval = mean(.data$epistemic_conformal_upper - .data$epistemic_conformal_lower),
              mean_overall_interval = mean(.data$overall_conformal_upper - .data$overall_conformal_lower))

  return(res)
}


# TODO Sample table

#' Return a data frame with sample sizes of an `abcnn` object
#'
#' The function returns all the sample sizes of training, testing, evaluation, conformal prediction and observed for an `abcnn` object.
#'
#' The sizes are the ones the `dataloader()` method builds: the evaluation and
#' testing sets are proportions of all the simulations, and the training set is
#' whatever is left once they and the conformal calibration set are taken out.
#'
#' @param object an `abcnn` R6 class object
#'
#' @import torch
#'
#' @export
#'
#' @return a `data.frame` with one row per sample set, an integer `Size` column
#' and a `Proportion` column that is `NA` for the sets which are not defined as
#' a proportion of the simulations
#'
samples_abcnn = function(object) {

  # The same arithmetic as `abcnn$dataloader()`: the evaluation and testing
  # sets are proportions of all the simulations, and the training set is what
  # is left once they and the conformal calibration set have been taken out.
  n_total = nrow(object$sumstat)
  n_evaluation = round(n_total * object$validation_split, digits = 0)
  n_testing = round(n_total * object$test_split, digits = 0)
  n_training = n_total - n_evaluation - n_testing - object$num_conformal

  # Sizes and proportions are kept in separate columns. Mixing counts and
  # proportions in a single numeric column coerces the counts to a common type,
  # so they print with a decimal part.
  samples = data.frame(Sample = c("Simulations",
                                  "Training",
                                  "Testing",
                                  "Evaluation",
                                  "Conformal",
                                  "Observed"),
                       Size = as.integer(c(n_total,
                                           n_training,
                                           n_testing,
                                           n_evaluation,
                                           object$num_conformal,
                                           nrow(object$observed))),
                       Proportion = c(NA,
                                      NA,
                                      object$test_split,
                                      object$validation_split,
                                      NA,
                                      NA))

  return(samples)
}




# TODO Hyperparam table

#' Return a data frame with hyperparameters of an `abcnn` object
#'
#' The function returns all the hyperparameters of the neural network in an `abcnn` object.
#'
#' @param object an `abcnn` R6 class object
#'
#' @import torch
#'
#' @export
#'
#' @return a `data.frame` with hyperparameters
#'
hyperparams_abcnn = function(object) {

  hyperparams = data.frame(Hyperparameter = c("Method",
                                      "Scaling for inputs (summary statistics)",
                                      "Scaling for targets (theta)",
                                      "Number hidden layers",
                                      "Number hidden dimensions",
                                      "Batch size",
                                      "Epochs",
                                      "Early stopping callback",
                                      "Patience for early stopping",
                                      "Learning rate",
                                      "L2 weight decay",
                                      "Method for ABC",
                                      "Tolerance rate (ABC)",
                                      "Number of posterior samples (mc dropout and concrete dropout)",
                                      "Dropout rate",
                                      "Number of networks (deep ensemble)"),
                       Value = c(object$method,
                                 paste(object$scale_input, collapse = ", "),
                                 paste(object$scale_target, collapse = ", "),
                                 object$num_hidden_layers,
                                 object$num_hidden_dim,
                                 object$batch_size,
                                 object$epochs,
                                 as.character(object$early_stopping),
                                 object$patience,
                                 object$learning_rate,
                                 object$l2_weight_decay,
                                 object$abc_method,
                                 ifelse(is.null(object$tol), "NULL", object$tol),
                                 object$num_posterior_samples,
                                 object$dropout,
                                 object$num_networks))

  return(hyperparams)
}




