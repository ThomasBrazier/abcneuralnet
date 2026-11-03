#' An `abcnn` R6 class object for parameter inference with Bayesian Neural Networks and Approximate Bayesian Computation
#'
#' @param observed a vector of summary statistics computed on the data
#' @param theta a vector, matrix or data frame of the simulated theta_parameter values
#' @param sumstat a vector, matrix or data frame of the simulated summary statistics
#' @param method either `monte carlo dropout`, `gaussian monte carlo dropout`, `concrete dropout`, `tabnet-abc` or `deep ensemble`, See `details`
#' @param scale_input the method to scale summary statistics before training (`none` (default), `minmax` or `robustscaler`)
#' @param scale_target the method to scale the parameter to estimate before training (`none` (default), `minmax` or `robustscaler`)
#' @param num_hidden_layers the number of hidden layers in the Neural Network (default = 3), excluding the input and output layers
#' @param num_hidden_dim the dimension of layers (i.e. number of neurons) in each layer of the Neural Network (default=128)
#' @param validation_split the proportion of samples retained for validation in `luz`
#' @param test_split the proportion of samples retained for evaluation in `luz`
#' @param dropout the dropout rate for `monte carlo dropout` and `gaussian monte carlo dropout`, i.e. the proportion of neurons dropped in each layer (must be between 0.1 and 0.5)
#' @param batch_size the mini-batch size
#' @param learning_rate the learning rate
#' @param epochs the number of epochs
#' @param early_stopping logical, whether to use early stopping or not (not implemented yet for the `deep ensemble` method)
#' @param patience the patience (number of iterations) before early stopping
#' @param optimizer a "torch_optimizer_generator", the optimizer to use in `luz` (default=optim_adam)
#' @param loss a custom loss function passed to the `monte carlo dropout` method (default=nn_mse_loss())
#' @param l2_weight_decay the L2 weigth decay value for L2 regularization
#' @param tol the tolerance rate in `abc` for the `tabnet-abc` method (`tolerance`). The required proportion of points accepted nearest the target values.
#' @param abc_method a character string indicating the type of ABC algorithm to be applied. Possible values are "rejection", "loclinear", "neuralnet" and "ridge".
#' @param abc_keep_original_sumstats (logical or numeric) Whether to merge the new set of summary statistics with the original ones (TRUE), or just keep the new ones (FALSE, default value).
#' @param tabnet_folds (integer) Number of folds used to cross-fit the `tabnet-abc` summary statistics (default 5). With `1`, TabNet is trained on all simulations and in-sample predictions are used (not recommended: overconfident posteriors).
#' @param num_posterior_samples the number of posterior samples to predict with the `concrete dropout` and `monte carlo dropout` methods
#' @param credible_interval_p the alpha value for the quantile credible interval (default=0.95, with alpha/2 and 1 - alpha/2 quantiles)
#' @param num_conformal the number of training samples retained for Conformal Prediction (default=1,000).
#' Forced to `0` for `tabnet-abc`, which does not support conformal prediction.
#' @param kernel the kernel function, either `rbf` or `epanechnikov`
#' @param sampling the ABC sampling function, either `rejection` or `importance`
#' @param length_scale the length scale parameter of the `rbf` kernel
#' @param bandwidth the bandwidth hyperparameter for the kernel smoothing function, either a numeric value or set to "max" if the bandwidth must be estimated as the maximum distance value
#' @param prior_length_scale the prior length scale hyperparameter for the `concrete dropout` method
#' @param num_net the number of iterations in the `regression adjustment` approach
#' @param epsilon_adversarial the multiplying factor for perturbed inputs in adversarial training in the `deep ensemble` method (EXPERIMENTAL). The perturbation is a random noise in the range `[-beta, beta]`, with beta = epsilon_adversarial * variance. Set NULL to disable adversarial training (default). Otherwise 0.01 is a good value to start with.
#' @param variance_clamping clamp all elements in the network weigths in the range `[min, max]`. See `torch_clamp()`.
#' @param verbose logical, whether to print messages and progress bars
#' @param ncores integer, the number of cores in parallel operations
#'
#'
#' @description
#'
#' `abcnn` constructs a `R6` class object for parameter inference with ABC and neural networks.
#' It implements four different methods mixing ABC and neural networks implemented in R `torch`.
#'
#'
#' The `initialize` function (`abcnn$new()`) takes as arguments three data frames of training summary statistics,
#' training theta values and observed summary statistics. Public slots can be accessed and modified.
#' A new `abcnn` object is created with `abcnn$new()`.
#'
#'
#'
#' @details
#'
#' Four methods are available for parameter inference. The two core methods are `concrete dropout`,
#' an implementation of Gal et al. (2017), and `deep ensemble`, an implementation
#' of Lakshminarayanan et al. (2017), that allow to estimate both the aleatoric and epistemic uncertainty
#' for each sample. `monte carlo dropout` is an implementation of Gal and Ghahramani (2016),
#' that provides a simpler model that is easier to train, despite its limitations (the dropout rate must be arbitrary chosen).
#' The `gaussian monte carlo dropout` is a version of `monte carlo dropout` where the loss function is the same as in `concrete dropout`
#' allowing to estimate both aleatoric and epistemic uncertainty.
#'
#'
#' A fourth method is `tabnet-abc`. This is a new method, combining regular ABC inference with the `abc` R package,
#' and a Tabnet neural network, as in Arik et al. (2021) and implemented in the `tabnet` R package.
#' This is the same idea than in Åkesson et al. (2021) or Jiang et al. (2017), except than te MLP/CNN used to estimate summary statistics
#' is replaced by a `tabnet` model specifically designed to handle tabular data and feature selection through
#' an attention map on features. The `tabnet` neural network is trained to predict summary statistics from the observed summary statistics.
#' Then these predictions are used as a supplementary set of summary statistics and regular ABC inference is performed on it.
#' To avoid comparing noisy out-of-sample predictions (observed data) with over-fitted in-sample predictions (reference table),
#' the summaries are cross-fitted (Fearnhead & Prangle 2012; Jiang et al. 2017): the simulations are split in `tabnet_folds` folds,
#' one `tabnet` is trained on all but one fold and predicts the held-out fold, so every reference-table summary is out-of-fold.
#' Observed summaries are the average of the predictions of the fold models (slightly less variable than a single out-of-fold prediction).
#' Explain methods are specific the `tabnet-abc` model.
#'
#'
#' In addition, the credible interval is calibrated with conformal prediction, as in Baragatti et al. (2024).
#' As it requires a proxy of uncertainty, conformal prediction is only available for `concrete dropout`,
#' `deep ensemble`, `gaussian monte carlo dropout` and `monte carlo dropout` (only for the epistemic uncertainty for this last method).
#'
#'
#' The neural networks are implemented with the `torch` R package and support CUDA devices for training.
#' The `luz` package is used as a higher level API for training and predictions with `torch`.
#' The device (`CUDA` or `cpu`) is automatically detected by `luz`.
#'
#'
#' The `abcnn` object has public methods to perform each inference step and visualizations.
#'
#' * `new()` to create a new `abcnn` object
#' * `fit()` to fit a neural network
#' * `predict()` to compute conformal predictions from the fitted model
#' * `summary()` to print a summary of the `abcnn` object
#' * `predictions()` to print predictions
#' * `plot_training()` to plot the training curves
#' * `plot_prediction()` to plot all predictions with their credible intervals
#' * `plot_posterior()` to plot the prior and posterior distributions, with the mean and credible intervals, of a single sample
#' * `draw_from_posterior()` to draw `n` samples from the posterior distribution (e.g. for posterior predictive check)
#' * `cross_validation()` to compute cross-validation metrics by comparing ground truth and predictions on unseen pseudo-observed data (i.e. simulations)
#' * `plot_cross_validation()` to plot the cross-validation scatter plot
#'
#'
#' The hyperparameters of the neural network can be configured in the `new()` method
#' or modified directly in the corresponding public `slot`.
#'
#' @references
#' \insertRef{baragatti2024approximate}{abcneuralnet}
#' \insertRef{gal2016}{abcneuralnet}
#' \insertRef{gal2017concrete}{abcneuralnet}
#' \insertRef{lakshminarayanan2017simple}{abcneuralnet}
#' \insertRef{arik2021tabnet}{abcneuralnet}
#' \insertRef{tabnet}{abcneuralnet}
#' \insertRef{aakesson2021convolutional}{abcneuralnet}
#' \insertRef{jiang2017learning}{abcneuralnet}
#'
#' @examples
#' \dontrun{
#' # Load test data
#' df = readRDS("inst/extdata/test_data.Rds")
#'
#' theta = df$train_y
#' sumstats = df$train_x
#' observed = df$observed_y
#'
#' # Create an `abcnn` object
#' abc = abcnn$new(theta,
#'                 sumstats,
#'                 observed,
#'                 method = "concrete dropout",
#'                 scale_input = "none",
#'                 scale_target = "none",
#'                 num_hidden_layers = 1,
#'                 num_hidden_dim = 128,
#'                 epochs = 30,
#'                 batch_size = 32)
#'  abc$fit()
#'
#'  abc$predict()
#'  }
#'
#'
#'
#' @slot theta parameters of the pseudo-observed samples (i.e. simulations)
#' @slot sumstat summary statistics of the pseudo-observed samples (i.e. simulations)
#' @slot observed summary statistics of the observed samples
#' @slot model the `luz` model
#' @slot method the ABCNN method used, either "monte carlo dropout", "gaussian monte carlo dropout", "concrete dropout", "deep ensemble" or "tabnet-abc"
#' @slot scale_input the scaling method for summary statistics
#' @slot scale_target the scaling method for targets (i.e. theta)
#' @slot num_hidden_layers number of hidden layers in the neural network
#' @slot num_hidden_dim number of dimensions (neurons) in each layer
#' @slot validation_split proportion of samples retained for validation at the end of training
#' @slot num_conformal number of samples retained for conformal prediction
#' @slot credible_interval_p significance level for the credible interval, between 0 and 1
#' @slot test_split proportion of samples retained for test at each training iteration
#' @slot dropout dropout rate
#' @slot batch_size  batch size
#' @slot epochs number of epochs for training
#' @slot early_stopping whether to do early stopping
#' @slot patience patience hyperparameter for early stopping. See `luz::luz_callback_early_stopping()`
#' @slot callbacks custom callbacks in `luz` (in development)
#' @slot verbose whether to print messages
#' @slot optimizer `torch` optimizer nn module
#' @slot learning_rate learning rate
#' @slot l2_weight_decay L2 weigth decay (regularization)
#' @slot variance_clamping `c(min, max)` values for variance clamping during training
#' @slot loss `torch` nn loss function
#' @slot tol tolerance rate for `abc` functions (only for `tabnet-abc`)
#' @slot abc_method ABC sampling method in `abc` function (only for `tabnet-abc`)
#' @slot num_posterior_samples number of samples to generate for the posterior distribution
#' @slot prior_length_scale prior length scale hyperparameter value
#' @slot weight_regularizer `concrete dropout` regularization term for weights
#' @slot dropout_regularizer `concrete dropout` regularization term for dropout
#' @slot num_networks number of networks in `deep ensemble`
#' @slot epsilon_adversarial the amount of perturbation for adversarial training in `deep ensemble`
#' @slot device `luz`/`torch` device for tensors
#' @slot input_dim number of input dimensions of the neural network
#' @slot output_dim number of output dimensions of the neural network
#' @slot n_train number of training samples
#' @slot sumstat_names names of summary statistics
#' @slot output_names output names
#' @slot theta_names names of theta to estimate
#' @slot n_obs number of observed samples
#' @slot prior_lower lower boundary of priors (for figures)
#' @slot prior_upper upper boundary of priors (for figures)
#' @slot fitted the fitted `luz` model
#' @slot evaluation the evaluation metric
#' @slot eval_metrics `torch` nn metrics for evaluation
#' @slot posterior_samples array of posterior samples
#' @slot quantile_posterior quantiles computed on the posterior samples, given the `credible_interval_p`
#' @slot predictive_mean values predicted by the model for each observed sample
#' @slot aleatoric_uncertainty aleatoric uncertainty (standard deviation, in the scaled space) for each observed sample
#' @slot epistemic_uncertainty epistemic uncertainty (standard deviation, in the scaled space) for each observed sample
#' @slot overall_uncertainty overall uncertainty for each observed sample, `sqrt(var_epistemic + var_aleatoric)`
#' @slot epistemic_conformal_quantile the quantile factor to get the conformalized credible interval for epistemic uncertainty
#' @slot overall_conformal_quantile the quantile factor to get the conformalized credible interval for overall uncertainty
#' @slot dropout_rates the dropout rate hyperparameter estimated by concrete dropout
#' @slot input_summary statistics computed on input data (for scaling)
#' @slot target_summary statistics computed on target data (for scaling)
#' @slot sumstat_adj adjusted training summary statistics after scaling
#' @slot observed_adj adjusted observed summary statistics after scaling
#' @slot theta_adj adjusted training theta after scaling
#' @slot calibration_theta adjusted theta for conformal prediction after scaling (calibration set)
#' @slot calibration_sumstat adjusted summary statistics for conformal prediction after scaling (calibration set)
#' @slot ncores number of cores for parallelized steps
#' @slot call the call to the new() initialisation function
#'
#'
#' @return A `R6::abcnn` object
#'
#' @import torch
#' @import luz
#' @import ggplot2
#' @import tidyr
#' @import dplyr
#' @import tibble
#' @import R6
#' @import RColorBrewer
#' @importFrom tabnet tabnet_config
#' @importFrom tabnet tabnet_fit
#' @import abc
#'
#' @importFrom Rdpack reprompt
#' @importFrom cli cli_progress_along
#' @importFrom knitr kable
#' @importFrom stats median
#' @importFrom stats quantile
#' @importFrom stats rnorm
#' @importFrom stats runif
#' @importFrom stats sd
#' @importFrom stats var
#'
#' @return an `abcnn` object that can be used to fit(), predict() and plot predictions
#'
#' @seealso [R6::R6()]
#'
#' @export
#'
abcnn = R6::R6Class("abcnn",
  public = list(
    #' @field theta parameters of the pseudo-observed samples (i.e. simulations)
    theta = NULL,
    #' @field sumstat summary statistics of the pseudo-observed samples (i.e. simulations)
    sumstat = NULL,
    #' @field observed summary statistics of the observed samples
    observed = NULL,
    #' @field model the `luz` model
    model=NULL,
    #' @field method the ABC-NN method used, whether `tabnet-abc`, `monte carlo dropout`, `gaussian monte carlo dropout`, `concrete dropout` or `deep ensemble`
    method='concrete dropout',
    #' @field scale_input the scaling method for summary statistics
    scale_input=NULL,
    #' @field scale_target the scaling method for targets (i.e. theta)
    scale_target=NULL,
    #' @field num_hidden_layers number of hidden layers in the neural network
    num_hidden_layers=NA,
    #' @field num_hidden_dim number of hidden dimensions (neurons) in each hidden layer
    num_hidden_dim=NA,
    #' @field validation_split proportion of training samples to retain for validation at the end of training
    validation_split=NA,
    #' @field num_conformal number of training samples to retain for conformal prediction (not used during training)
    num_conformal=NA,
    #' @field credible_interval_p proportion, the level of significance for credible intervals
    credible_interval_p = NA,
    #' @field test_split proportion of training samples to retain for testing (at each training iteration)
    test_split=NA,
    #' @field dropout dropout rate to apply in `monte carlo dropout` and `gaussian monte carlo dropout`
    dropout=NA,
    #' @field batch_size batch size in `luz`
    batch_size=NA,
    #' @field epochs number of epochs for training
    epochs=NA,
    #' @field early_stopping logical, whether to do early stopping in `luz` (not implemented yet for the `deep ensemble` method)
    early_stopping=FALSE,
    #' @field callbacks list of `luz` callbacks  (not implemented for the method 'deep ensemble')
    callbacks=NULL,
    #' @field verbose logical, whether to print messages and progress bars for the user
    verbose=NULL,
    #' @field patience patience hyperparameter for `luz` `early stopping`, the number of epochs without improving until stoping training
    patience=4,
    #' @field optimizer `torch` custom optimizer
    optimizer=NULL,
    #' @field learning_rate learningrate in `luz`
    learning_rate=0.001,
    #' @field l2_weight_decay L2 weight decay for regularization in the `torch::optimizer`
    l2_weight_decay=1e-5,
    #' @field variance_clamping `c(min, max)` values for variance clamping during training
    variance_clamping=TRUE,
    #' @field loss custom `torch` loss function (nn module)
    loss=NULL,
    #' @field tol tolerance rate in `abc` for the `tabnet-abc` method
    tol=NULL,
    #' @field abc_method `abc` method for `tabnet-abc`
    abc_method=NULL,
    #' @field num_posterior_samples number of posterior samples to generate in `monte carlo dropout`, `gaussian monte carlo dropout` and `concrete dropout`
    num_posterior_samples=1000,
    #' @field abc_keep_original_sumstats (logical or numeric) Whether to merge the new set of summary statistics with the original ones (TRUE), or just keep the new ones (FALSE, default value).
    #' If a proportion p (> 0 and < 1) is given, then the original summary statistics with a relative importance > p are kept.
    #' If an integer n >= 1 is given,  then the n most important original summary statistics are kept.
    #' The variable importances are the one computed with `tabnet`.
    abc_keep_original_sumstats=FALSE,
    #' @field prior_length_scale hyperparameter for `concrete dropout`
    prior_length_scale=1e-4,
    #' @field weight_regularizer hyperparameter for `concrete dropout`
    weight_regularizer=NA,
    #' @field dropout_regularizer hyperparameter for `concrete dropout`
    dropout_regularizer=NA,
    #' @field num_networks number of neural networks in `deep ensemble`
    num_networks=5,
    #' @field epsilon_adversarial the factor by which perturbating training samples for adversarial training in `deep ensemble`
    epsilon_adversarial=0,
    #' @field device device used in `luz` and `torch`, whether 'cpu' or 'cuda' (GPU)
    device="cpu",
    #' @field input_dim number of input dimensions (columns in summary statistics)
    input_dim = NA,
    #' @field output_dim number of output dimensions (columns in theta, the number of variables to predict)
    output_dim = NA,
    #' @field n_train number of samples for training
    n_train = NA,
    #' @field sumstat_names names of the summary statistics
    sumstat_names = NA,
    #' @field output_names neural network output names (mean and variance)
    output_names = NA,
    #' @field theta_names theta names (variables to predict)
    theta_names = NA,
    #' @field n_obs number of observations (rows in 'observed')
    n_obs = NA,
    #' @field prior_lower lower boundaries of priors (for plotting)
    prior_lower = NA,
    #' @field prior_upper upper boundaries of priors (for plotting)
    prior_upper = NA,
    #' @field fitted a model fitted with `luz` (for `tabnet-abc`: the first cross-fitting model)
    fitted = NULL,
    #' @field tabnet_folds number of cross-fitting folds for `tabnet-abc`
    tabnet_folds = 5,
    #' @field fitted_folds list of the `tabnet` models fitted on each cross-fitting fold
    fitted_folds = NULL,
    #' @field tabnet_oof out-of-fold `tabnet` predictions of the simulated parameters (ABC reference table summaries)
    tabnet_oof = NULL,
    #' @field tabnet_importances feature importances averaged over folds
    tabnet_importances = NULL,
    #' @field evaluation numerical value of the evaluation metric
    evaluation=NULL,
    #' @field eval_metrics list of custom metrics to use at evaluation (not implemented yet)
    eval_metrics=NA,
    #' @field posterior_samples array of all posterior samples predicted in `monte carlo dropout`, `gaussian monte carlo dropout` and `concrete dropout`
    posterior_samples = NA,
    #' @field quantile_posterior quantiles of the posterior distributions, given the credible interval significance required
    quantile_posterior = NA,
    #' @field predictive_mean mean predicted value
    predictive_mean = NA,
    #' @field aleatoric_uncertainty aleatoric uncertainty, as a standard deviation in the scaled space
    aleatoric_uncertainty = NA,
    #' @field epistemic_uncertainty epistemic uncertainty, as a standard deviation in the scaled space
    epistemic_uncertainty = NA,
    #' @field overall_uncertainty overall uncertainty `sqrt(var_epistemic + var_aleatoric)`, in the scaled space.
    #' Use `predictions()` to obtain uncertainties and credible intervals on the original parameter scale.
    overall_uncertainty = NA,
    #' @field epistemic_covariance array `[n_obs, d, d]` of epistemic covariance matrices (scaled space)
    epistemic_covariance = NA,
    #' @field aleatoric_covariance array `[n_obs, d, d]` of aleatoric covariance matrices (diagonal, scaled space)
    aleatoric_covariance = NA,
    #' @field overall_covariance array `[n_obs, d, d]`, sum of the epistemic and aleatoric covariances
    overall_covariance = NA,
    #' @field joint_epistemic_conformal_quantile scalar conformal quantile of the joint (Mahalanobis) score based on the epistemic covariance
    joint_epistemic_conformal_quantile = NA,
    #' @field joint_overall_conformal_quantile scalar conformal quantile of the joint (Mahalanobis) score based on the overall covariance
    joint_overall_conformal_quantile = NA,
    #' @field epistemic_conformal_quantile conformal quantile of epistemic uncertainty calibrated with conformal prediction
    epistemic_conformal_quantile = NA,
    #' @field overall_conformal_quantile conformal quantile of overall uncertainty calibrated with conformal prediction
    overall_conformal_quantile = NA,
    #' @field dropout_rates dropout rates inferred by `concrete dropout` (not implemented yet)
    dropout_rates = NA,
    #' @field input_summary summary statistics of input data for scaling
    input_summary = NA,
    #' @field target_summary summary statistics of target data (theta) for scaling
    target_summary = NA,
    #' @field sumstat_adj scaled training summary statistics
    sumstat_adj = NA,
    #' @field observed_adj scaled observed summary statistics
    observed_adj = NA,
    #' @field theta_adj scaled training target
    theta_adj = NA,
    #' @field calibration_theta theta saved for calibration with conformal prediction
    calibration_theta = NA,
    #' @field calibration_sumstat summary statistics saved for calibration with conformal prediction
    calibration_sumstat = NA,
    #' @field ncores number of cores for parallel procedures
    ncores = NA,
    #' @field seed a random seed when initializing the network
    seed = NA,
    #' @field cross_validation_data the unseen dataset for cross-validation
    cross_validation_data = list(param = NA, sumstats = NA),
    #' @field cross_validation_predictions predictions for the cross-validation dataset
    cross_validation_predictions = NA,
    #' @field call the call to the new() initialisation function
    call = NULL,

    #' @description
    #' Create a new `abcnn` object
    #'
    #' @param theta parameters of the pseudo-observed samples (i.e. simulations)
    #' @param sumstat summary statistics of the pseudo-observed samples (i.e. simulations)
    #' @param observed summary statistics of the observed samples
    #' @param model a `luz` model
    #' @param method the ABC-NN method used, either "monte carlo dropout", "gaussian monte carlo dropout", "concrete dropout", "deep ensemble" or "tabnet-abc"
    #' @param scale_input the scaling method for summary statistics, whether `minmax`, `robustscaler`, `normalization`, `log`, `logit` or `none`
    #' @param scale_target the scaling method for targets (i.e. theta), whether `minmax`, `robustscaler`, `normalization`, `log`, `logit` or `none`
    #' @param num_hidden_layers number of hidden layers in the neural network
    #' @param num_hidden_dim number of hidden dimensions (neurons) in each hidden layer
    #' @param validation_split proportion of samples retained for validation at the end of training
    #' @param num_conformal number of samples retained for conformal prediction.
    #' Forced to `0` with a warning for `tabnet-abc`, whose calibration set is
    #' held out neither of the TabNet fit nor of the ABC reference table.
    #' @param credible_interval_p significance level for the credible interval, between 0 and 1
    #' @param test_split proportion of samples retained for test at each training iteration
    #' @param dropout dropout rate
    #' @param batch_size  batch size
    #' @param epochs number of epochs for training
    #' @param early_stopping whether to do early stopping (not implemented for the method 'deep ensemble')
    #' @param patience patience hyperparameter for early stopping. See `luz::luz_callback_early_stopping()` (not implemented yet for `deep ensemble`)
    #' @param callbacks custom callbacks
    #' @param verbose whether to print messages
    #' @param optimizer `torch` optimizer nn module
    #' @param learning_rate learning rate
    #' @param l2_weight_decay L2 weigth decay (regularization)
    #' @param variance_clamping `c(min, max)` values for variance clamping during training
    #' @param loss `torch` nn loss function
    #' @param abc_method ABC sampling method in `abc` function (only for `tabnet-abc`)
    #' @param tol tolerance rate for `abc` functions (only for `tabnet-abc`)
    #' @param abc_keep_original_sumstats (logical or numeric) Whether to merge the new set of summary statistics with the original ones (TRUE), or just keep the new ones (FALSE, default value).
    #' @param tabnet_folds (integer) Number of folds used to cross-fit the `tabnet-abc` summary statistics (default 5). With `1`, in-sample predictions are used (not recommended).
    #' If a proportion p (> 0 and < 1) is given, then the original summary statistics with a relative importance > p are kept.
    #' If an integer n >= 1 is given,  then the n most important original summary statistics are kept.
    #' The variable importances are the one computed with `tabnet`.
    #' @param num_posterior_samples number of samples to generate for the posterior distribution
    #' @param prior_length_scale prior length scale hyperparameter value
    #' @param weight_regularizer `concrete dropout` a numerical value, regularization term for weights in Concrete Dropout, set to "auto" if you want it to be computed at fit time
    #' @param dropout_regularizer `concrete dropout` a numerical value, regularization term for dropout in Concrete Dropout, set to "auto" if you want it to be computed at fit time
    #' @param num_networks number of networks in `deep ensemble`
    #' @param epsilon_adversarial the amount of perturbation for adversarial training in `deep ensemble` (experimental)
    #' @param ncores number of cores for parallelized steps
    #' @param seed a random seed
    #'
    initialize = function(theta,
                          sumstat,
                          observed,
                          model=NULL,
                          method='concrete dropout',
                          scale_input="none",
                          scale_target="none",
                          num_hidden_layers=3,
                          num_hidden_dim=128,
                          validation_split=0.1,
                          num_conformal=1000,
                          credible_interval_p = 0.95,
                          test_split=0.1,
                          dropout=0.5,
                          batch_size=128,
                          epochs=30,
                          early_stopping=FALSE,
                          verbose=TRUE,
                          patience=4,
                          optimizer=torch::optim_adam,
                          learning_rate=0.001,
                          l2_weight_decay=1e-5,
                          variance_clamping=c(-1e15, 1e15),
                          loss=torch::nn_mse_loss(),
                          abc_method="ridge",
                          tol=0.1,
                          abc_keep_original_sumstats = FALSE,
                          tabnet_folds = 5,
                          num_posterior_samples=1000,
                          prior_length_scale=1e-4,
                          weight_regularizer = 1e-6,
                          dropout_regularizer = 1e-5,
                          num_networks=5,
                          epsilon_adversarial=0,
                          ncores = 1,
                          seed = round(runif(1, 0, 1e4), digits = 0)) {
      #-----------------------------------#
      # CHECK INPUTS
      #-----------------------------------#
      self$call = match.call()

      # Input data validation
      if(missing(observed)) stop("'observed' is missing")
      if(missing(theta)) stop("'theta' is missing")
      if(missing(sumstat)) stop("'sumstat' is missing")
      # Check input type
      if(!is.data.frame(theta)) stop("'theta' has to be a data.frame with column names.")
      if(!is.data.frame(sumstat)) stop("'sumstat' has to be a data.frame with column names.")
      if(!is.data.frame(observed)) stop("'observed' has to be a data.frame with column names.")
      # Check if numeric data
      if(sum(apply(theta, 2, is.numeric)) != ncol(theta)) stop("'theta' must be numeric.")
      if(sum(apply(sumstat, 2, is.numeric)) != ncol(sumstat)) stop("'sumstat' must be numeric.")
      if(sum(apply(observed, 2, is.numeric)) != ncol(observed)) stop("'observed' must be numeric.")

      # Check empty data frames
      if(nrow(theta) < 1) stop("'theta' is empty.")
      if(nrow(sumstat) < 1) stop("'sumstat' is empty.")
      if(nrow(observed) < 1) stop("'observed' is empty.")

      # Check mismatched row counts
      if(nrow(theta) != nrow(sumstat)) stop("Mismatch row count between training theta and summary statistics.")

      if(dropout < 0.1 | dropout > 0.5) stop("The 'dropout' rate must be between 0.1 and 0.5.")

      # Check method name
      methods = c("monte carlo dropout",
                  "gaussian monte carlo dropout",
                  "concrete dropout",
                  "deep ensemble",
                  "tabnet-abc")
      if(!(method %in% methods)) stop( paste("Method must be one of:", paste(methods, collapse = ",")))

      # Device. Use CUDA if available
      self$device = torch::torch_device(if (torch::cuda_is_available()) {"cuda"} else {"cpu"})
      # "When fitting, luz will use the fastest possible accelerator;
      # if a CUDA-capable GPU is available it will be used, otherwise we fall back to the CPU.
      # It also automatically moves data, optimizers,
      # and models to the selected device so you don’t need to handle it manually."

      # TODO Check input dim and type
      # Coerce to data frame
      self$observed = as.data.frame(observed)
      self$theta = as.data.frame(theta)
      self$sumstat = as.data.frame(sumstat)

      # TODO Message to user: num params, num observation, training/test/validation sizes
      # TODO Print dimensions and model

      #-----------------------------------#
      # INIT ATTRIBUTES
      #-----------------------------------#
      self$method=method
      self$scale_input=scale_input
      self$scale_target=scale_target
      self$num_hidden_layers=num_hidden_layers
      self$num_hidden_dim=num_hidden_dim
      self$validation_split=validation_split
      self$test_split=test_split
      self$dropout=dropout
      self$batch_size=batch_size
      self$learning_rate=learning_rate
      self$epochs=epochs
      self$early_stopping=early_stopping
      self$patience=patience
      self$optimizer=optimizer
      self$loss=loss
      self$tol=tol
      self$abc_keep_original_sumstats=abc_keep_original_sumstats
      self$tabnet_folds=as.integer(tabnet_folds)
      self$abc_method=abc_method
      self$num_posterior_samples=num_posterior_samples
      self$l2_weight_decay = l2_weight_decay
      self$num_networks = num_networks
      self$prior_length_scale = prior_length_scale
      self$weight_regularizer = weight_regularizer
      self$dropout_regularizer = dropout_regularizer
      self$epsilon_adversarial = epsilon_adversarial
      # Normalize once so every downstream use (model construction here and in
      # `fit()`) can rely on a plain numeric instead of re-deriving NULL/NA
      # handling in multiple places.
      if (is.null(self$epsilon_adversarial) || is.na(self$epsilon_adversarial)) {
        self$epsilon_adversarial = 0
      }
      self$credible_interval_p = credible_interval_p
      self$variance_clamping = variance_clamping
      self$num_conformal = num_conformal
      self$verbose = verbose
      self$ncores = ncores
      self$seed = seed

      # Split conformal prediction needs the calibration set held out of
      # everything used to build the predictor. `tabnet-abc` fails that twice:
      # `dataloader()` hands `tabnet_fit()` all the simulations rather than
      # `train_idx`, and the ABC reference table at prediction time is the full
      # simulation set, so each calibration point is matched against itself at
      # distance 0. Both shrink the calibration scores relative to a real
      # observation, so the quantile is too small and the interval under-covers.
      # Use the posterior quantile intervals instead.
      if (self$method == "tabnet-abc" && num_conformal > 0) {
        warning("Conformal prediction is not available for 'tabnet-abc': the ",
                "calibration set is not held out of the TabNet fit nor of the ",
                "ABC reference table. Setting 'num_conformal' to 0. Use the ",
                "'posterior quantile' intervals instead.")
        self$num_conformal = 0
      }

      # Init default value for clamping the variance estimate, or let the user set it
      # if (variance_clamping & !is.numeric(variance_clamping)) {
      #   if (method == "concrete dropout") {
      #     self$variance_clamping = c(-10, 10)
      #   }
      #   if (method == "deep ensemble") {
      #     self$variance_clamping = c(1e-6, 1e6)
      #   }
      # } else {
      #   self$variance_clamping = variance_clamping
      # }
      self$input_dim = ncol(self$sumstat)
      self$output_dim = ncol(self$theta)

      # self$n_train = nrow(self$theta)
      self$sumstat_names = colnames(self$observed)
      colnames(self$sumstat) = self$sumstat_names
      self$n_obs = nrow(self$observed)
      self$output_names = NA
      self$theta_names = colnames(self$theta)


      # Fill output slots with NA
      # Init output slots
      self$fitted = NULL
      self$posterior_samples = NA # Raw posterior samples predicted by the NN
      # The mean predicted from MC samples (MC dropout) or pointwise estimate by concrete dropout
      self$predictive_mean = as.data.frame(array(NA, dim = c(nrow(self$observed), self$output_dim)))
      colnames(self$predictive_mean) = colnames(self$theta)
      # Raw epistemic uncertainty, expressed as sd
      self$epistemic_uncertainty = as.data.frame(array(NA, dim = c(nrow(self$observed), self$output_dim)))
      colnames(self$epistemic_uncertainty) = colnames(self$theta)
      # Raw aleatoric uncertainty, expressed as sd
      self$aleatoric_uncertainty = as.data.frame(array(NA, dim = c(nrow(self$observed), self$output_dim)))
      colnames(self$aleatoric_uncertainty) = colnames(self$theta)
      # Overall uncertainty
      self$overall_uncertainty = as.data.frame(array(NA, dim = c(nrow(self$observed), self$output_dim)))
      colnames(self$overall_uncertainty) = colnames(self$theta)

      quantile_posterior = as.data.frame(array(NA, dim = c(nrow(self$observed), self$output_dim)))
      colnames(quantile_posterior) = colnames(self$theta)

      self$quantile_posterior = list(mean = quantile_posterior,
                                     median = quantile_posterior,
                                     posterior_lower_ci = quantile_posterior,
                                     posterior_upper_ci = quantile_posterior)


      epistemic_conformal_quantile = as.data.frame(array(NA, dim = c(1, self$output_dim)))
      colnames(epistemic_conformal_quantile) = colnames(self$theta)

      overall_conformal_quantile = as.data.frame(array(NA, dim = c(1, self$output_dim)))
      colnames(overall_conformal_quantile) = colnames(self$theta)

      self$epistemic_conformal_quantile = epistemic_conformal_quantile
      self$overall_conformal_quantile = overall_conformal_quantile


      self$dropout_rates = NA # The dropout rates hyperparameter estimated by concrete dropout

      #-----------------------------------#
      # CALLBACKS
      #-----------------------------------#
      self$patience = patience
      if (early_stopping) {
        early_stopping_callback = luz::luz_callback_early_stopping(patience = self$patience)
        self$callbacks = list(early_stopping_callback)
      } else {
        self$callbacks = list()
      }

      #-----------------------------------#
      # PRE-PROCESSING
      #-----------------------------------#
      # Set 64-bit default dtype for torch_exp computation
      # torch_set_default_dtype(torch_float64())

      # Keep metadata of prior boundaries for plotting
      # One boundary per parameter, so `MARGIN = 2`. Over the rows it would
      # return the range of each simulation across parameters instead.
      self$prior_lower = apply(as.matrix(self$theta), 2, function(x) min(x, na.rm = TRUE))
      self$prior_upper = apply(as.matrix(self$theta), 2, function(x) max(x, na.rm = TRUE))

      #-----------------------------------#
      # INIT MODELS
      #-----------------------------------#
      torch::torch_manual_seed(self$seed)
      set.seed(as.integer(self$seed))

      if (is.null(model)) {
        if (self$method == "monte carlo dropout") {
          self$model = mc_dropout_model %>%
            luz::setup(optimizer = self$optimizer,
                       loss = self$loss) %>%
            luz::set_hparams(num_input_dim = self$input_dim,
                        num_hidden_dim = self$num_hidden_dim,
                        num_output_dim = self$output_dim,
                        num_hidden_layers = self$num_hidden_layers,
                        dropout_hidden = self$dropout) %>%
            luz::set_opt_hparams(lr = self$learning_rate,
                                 weight_decay = self$l2_weight_decay)
        }
        if (self$method == "gaussian monte carlo dropout") {
          self$model = gaussian_mc_model %>%
            luz::setup(optimizer = self$optimizer) %>%
            luz::set_hparams(num_input_dim = self$input_dim,
                             num_hidden_dim = self$num_hidden_dim,
                             num_output_dim = self$output_dim,
                             num_hidden_layers = self$num_hidden_layers,
                             dropout_hidden = self$dropout,
                             clamp = self$variance_clamping) %>%
            luz::set_opt_hparams(lr = self$learning_rate,
                                 weight_decay = self$l2_weight_decay)
        }
        if (self$method == "concrete dropout") {
          self$model = concrete_model %>%
            luz::setup(optimizer = self$optimizer) %>%
            luz::set_hparams(num_input_dim = self$input_dim,
                        num_hidden_dim = self$num_hidden_dim,
                        num_output_dim = self$output_dim,
                        num_hidden_layers = self$num_hidden_layers,
                        weight_regularizer = self$weight_regularizer,
                        dropout_regularizer = self$dropout_regularizer,
                        clamp = self$variance_clamping) %>%
            luz::set_opt_hparams(lr = self$learning_rate,
                                 weight_decay = self$l2_weight_decay)
        }
        if (self$method == "deep ensemble") {

          self$model = nn_ensemble %>%
            luz::setup() %>%
            luz::set_hparams (model = single_model,
                         learning_rate = self$learning_rate,
                         weight_decay = self$l2_weight_decay,
                         num_models = self$num_networks,
                         num_input_dim = self$input_dim,
                         num_output_dim = self$output_dim,
                         num_hidden_layers = self$num_hidden_layers,
                         num_hidden_dim = self$num_hidden_dim,
                         epsilon = self$epsilon_adversarial,
                         clamp = self$variance_clamping)
        }
      } else {
        self$model = model
      }

      # END ON INIT
    },

    #' @description
    #' Train the neural network
    #'
    #' The neural network is trained with `luz` and `torch`
    #'
    fit = function() {

      if (self$verbose) {self$summary()}

      # Load data
      dl = self$dataloader()

      if (self$method == "tabnet-abc") {
        theta = dl$theta_adj
        sumstat = dl$sumstat_adj

        config = tabnet::tabnet_config(optimizer = "adam",
                               batch_size = self$batch_size,
                               verbose = self$verbose,
                               drop_last = TRUE,
                               early_stopping_patience = self$patience,
                               decision_width = 32,
                               attention_width = 32)

        fit_one = function(x, y) {
          tabnet::tabnet_fit(x, y,
                             epochs = self$epochs,
                             valid_split = self$validation_split,
                             learn_rate = self$learning_rate,
                             config = config)
        }

        K = self$tabnet_folds
        if (is.na(K) || K < 1) stop("`tabnet_folds` must be a positive integer.")
        n = nrow(sumstat)

        if (K == 1) {
          warning("tabnet_folds = 1: TabNet summaries are in-sample for the reference table, which may give overconfident posteriors.")
          self$fitted = fit_one(sumstat, theta)
          self$fitted_folds = list(self$fitted)
          oof = as.matrix(predict(self$fitted, sumstat))
          self$tabnet_importances = self$fitted$fit$importances
        } else {
          if (K > n) stop("`tabnet_folds` cannot exceed the number of simulations.")
          set.seed(self$seed)
          fold_id = sample(rep_len(seq_len(K), n))
          oof = matrix(NA_real_, nrow = n, ncol = ncol(theta))
          models = vector("list", K)
          for (k in seq_len(K)) {
            held = which(fold_id == k)
            models[[k]] = fit_one(sumstat[-held, , drop = FALSE], theta[-held, , drop = FALSE])
            oof[held, ] = as.matrix(predict(models[[k]], sumstat[held, , drop = FALSE]))
          }
          self$fitted_folds = models
          self$fitted = models[[1]]
          imps = lapply(models, function(m) m$fit$importances)
          avg = imps[[1]]
          avg$importance = rowMeans(sapply(imps, function(d) d$importance[match(avg$variables, d$variables)]))
          self$tabnet_importances = avg
        }
        self$tabnet_oof = oof
      }

      if (self$method == 'monte carlo dropout') {
        # Load data
        # dl = self$dataloader()

        # Fit
        self$fitted = self$model %>%
          luz::fit(dl$train,
              epochs = self$epochs,
              valid_data = dl$valid,
              callbacks = self$callbacks)
        # self$model = self$fitted$model

      }

      if (self$method == 'gaussian monte carlo dropout') {
        # Load data
        # dl = self$dataloader()

        # Fit
        self$fitted = self$model %>%
          luz::fit(dl$train,
                   epochs = self$epochs,
                   valid_data = dl$valid,
                   callbacks = self$callbacks)
      }

      if (self$method == 'concrete dropout') {
        # Load data
        # dl = self$dataloader()
        
        # Compute weight regularizer and dropout regularizer at fit time if specified as "auto"
        # `dataloader()` has just set `n_train`, which is not known in `new()`
        N = self$n_train
        if (is.character(self$weight_regularizer) && self$weight_regularizer == "auto") {
          self$weight_regularizer = self$prior_length_scale^2 / N
        }
        if (is.character(self$dropout_regularizer) && self$dropout_regularizer == "auto") {
          self$dropout_regularizer = 2 / N
        }

        # Fit
        # `set_hparams()` replaces the hyperparameters rather than merging them,
        # so the architecture has to be repeated here alongside the regularizers
        # that were just derived. Passing the regularizers alone would silently
        # drop the layer sizes and fall back to the `concrete_model` defaults.
        self$fitted = self$model %>%
          luz::set_hparams(num_input_dim = self$input_dim,
                           num_hidden_dim = self$num_hidden_dim,
                           num_output_dim = self$output_dim,
                           num_hidden_layers = self$num_hidden_layers,
                           weight_regularizer = self$weight_regularizer,
                           dropout_regularizer = self$dropout_regularizer,
                           clamp = self$variance_clamping) %>%
          luz::fit(dl$train,
              epochs = self$epochs,
              valid_data = dl$valid,
              callbacks = self$callbacks)

        # self$model = self$fitted$model

        self$dropout_rates = self$fitted$model$p
      }

      if (self$method == 'deep ensemble') {
        # Load data
        # dl = self$dataloader()

        # Fit
        # Redefine model with epsilon based on training data
        # `self$epsilon_adversarial` was already normalized to a plain numeric
        # (0 if NULL/NA) in `initialize()`.
        self$fitted = nn_ensemble %>%
          luz::setup() %>%
          luz::set_hparams (model = single_model,
                       learning_rate = self$learning_rate,
                       weight_decay = self$l2_weight_decay,
                       num_models = self$num_networks,
                       num_input_dim = self$input_dim,
                       num_output_dim = self$output_dim,
                       num_hidden_layers = self$num_hidden_layers,
                       num_hidden_dim = self$num_hidden_dim,
                       epsilon = self$epsilon_adversarial,
                       clamp = self$variance_clamping) %>%
          luz::fit(dl$train,
                   epochs = self$epochs,
                   valid_data = dl$valid,
                   callbacks = self$callbacks)
        # self$model = self$fitted$model
      }
      # self$model = self$fitted$model

      # Evaluation
      # Plot training
      # plot(self$fitted)

      # Monitor loss and metrics
      # metrics = get_metrics(self$fitted)
      # print(metrics)

      # TODO luz::evaluate currently not working with Deep Ensemble
      # fitted returns n values named value.x instead of a single value
      if (self$method == "monte carlo dropout" | self$method == "gaussian monte carlo dropout" | self$method == "concrete dropout") {
        print("Evaluation")
        self$evaluation = self$fitted %>% luz::evaluate(data = dl$test)
        self$eval_metrics = luz::get_metrics(self$evaluation)
        print(self$eval_metrics)
        print(self$evaluation)
      }
    },

    #' @description
    #' Predict parameters from a vector/array of observed summary statistics
    #'
    #' Predict theta for the observed summary statistics.
    #' Conformal prediction is also performed at this step on an independent calibration set.
    #'
    #' @param data a new set of data to predict
    #'
    predict = function(data = NULL) {

      if (!is.null(data)) {
        # Replace data with the new set
        self$observed = data
        self$observed_adj = scaler(self$observed,
                                   self$input_summary,
                                   method = self$scale_input,
                                   type = "forward")
        self$n_obs = nrow(data)
      }

      # if (self$method == "tabnet-abc") {
      #   # Keep unscaled input sum stats for tabnet? They are not used in Tabnet-ABC.
      #   observed = torch::torch_tensor(as.matrix(self$observed), device = self$device)
      # } else {
      #   observed = torch::torch_tensor(as.matrix(self$observed_adj), device = self$device)
      # }

      observed = torch::torch_tensor(as.matrix(self$observed_adj), device = self$device)

      if (self$verbose) {print(paste0("Predictions with ", nrow(observed), " samples."))}

      # Reset the joint region so that stale covariances/quantiles from a
      # previous call are never combined with new ones
      self$epistemic_covariance = NA
      self$aleatoric_covariance = NA
      self$overall_covariance = NA
      self$joint_epistemic_conformal_quantile = NA
      self$joint_overall_conformal_quantile = NA

      if (is.null(self$fitted)) {
        warning("The model has not been fitted. NAs returned.")
      } else {

        if (self$method == "tabnet-abc") {
          # Predict theta with Tabnet and use it as summary statistics
          # Reference table: out-of-fold (cross-fitted) predictions
          # Observed data: average of the fold models' predictions
          tabnet_train = as.data.frame(self$tabnet_oof)
          obs_preds = lapply(self$fitted_folds, function(m) as.matrix(predict(m, self$observed_adj)))
          tabnet_observed = as.data.frame(Reduce(`+`, obs_preds) / length(obs_preds))
          names(tabnet_train) = names(tabnet_observed)

          # Sort variables by importance
          importances = self$tabnet_importances
          importances = importances[order(importances$importance, decreasing = TRUE),]
          importances$relative_importance = importances$importance / max(importances$importance)

          # Sample the n most important (or relative importance > x if a proportion is given)
          # where relative importance is importance / max(importance)
          # if TRUE, keep all sumstats
          # if FALSE, keep only the posterior means as new sumstats
          if (isTRUE(self$abc_keep_original_sumstats)) {
            new_sumstats_train = cbind(tabnet_train, self$sumstat_adj)
            new_sumstats_observed = cbind(tabnet_observed, self$observed_adj)
          } else {
            if (self$abc_keep_original_sumstats >= 1) {
              varnames = importances$variables[1:self$abc_keep_original_sumstats]

              new_sumstats_train = cbind(tabnet_train, self$sumstat_adj[,varnames, drop = F])
              new_sumstats_observed = cbind(tabnet_observed, self$observed_adj[,varnames, drop = F])

            } else {
              if (self$abc_keep_original_sumstats > 0 & self$abc_keep_original_sumstats < 1) {
                varnames = importances$variables[which(importances$relative_importance >= self$abc_keep_original_sumstats)]

                new_sumstats_train = cbind(tabnet_train, self$sumstat_adj[,varnames, drop = F])
                new_sumstats_observed = cbind(tabnet_observed, self$observed_adj[,varnames, drop = F])
              } else {
                new_sumstats_train = as.data.frame(tabnet_train)
                new_sumstats_observed = as.data.frame(tabnet_observed)
              }
            }
          }

          self$num_posterior_samples = nrow(new_sumstats_train) * self$tol
          nsamples = nrow(self$observed_adj)
          ndim = ncol(self$theta_adj)
          mc_samples = array(0, dim = c(self$num_posterior_samples, nsamples, ndim))

          # pb = txtProgressBar(min = 0, max = nrow(self$observed_adj), style = 3)
          # pb = progress_estimated(nrow(self$observed_adj))
          for (i in cli::cli_progress_along(1:nrow(self$observed_adj))) {
            # setTxtProgressBar(pb, i)
            # pb$tick()$print()

            suppressWarnings({abc_res = abc::abc(new_sumstats_observed[i,],
                               self$theta_adj,
                               new_sumstats_train,
                               tol = self$tol,
                               method = self$abc_method)})

            if (self$abc_method == "rejection") {
              mc_samples[,i,] = abc_res$unadj.values
            } else {
              mc_samples[,i,] = abc_res$adj.values
            }

          }
          # close(pb)

          self$posterior_samples = mc_samples

          # average over the MC samples
          # If more than one parameter to estimate
          # TODO Generalize to any number of output dim
          means = mc_samples[, , 1:self$output_dim, drop = F]

          if (self$output_dim > 1) {
            # Lines are observations
            # Columns are parameters
            predictive_mean = apply(means, 3, function(x) apply(x, 2, mean))

            posterior_median = apply(means, 3, function(x) apply(x, 2, median))
            posterior_lower_ci = apply(means, 3, function(x) apply(x, 2, function(x) quantile(x, (1 - self$credible_interval_p)/2)))
            posterior_upper_ci = apply(means, 3, function(x) apply(x, 2, function(x) quantile(x, (self$credible_interval_p + (1 - self$credible_interval_p)/2))))

            epistemic_uncertainty = apply(means, 3, function(x) apply(x, 2, var))
          } else {
            predictive_mean = apply(means, 2, mean)

            posterior_median = apply(means, 2, median)
            posterior_lower_ci = apply(means, 2, function(x) quantile(x, (1 - self$credible_interval_p)/2))
            posterior_upper_ci = apply(means, 2, function(x) quantile(x, (self$credible_interval_p + (1 - self$credible_interval_p)/2)))

            epistemic_uncertainty = apply(means, 2, var)
          }

          predictive_mean = as.data.frame(array(predictive_mean, dim = c(nsamples, ndim)))
          colnames(predictive_mean) = colnames(self$theta)
          self$predictive_mean = predictive_mean

          epistemic_uncertainty = as.data.frame(array(epistemic_uncertainty, dim = c(nsamples, ndim)))
          colnames(epistemic_uncertainty) = colnames(self$theta)
          # `epistemic_uncertainty` is a variance at this point. Store it as a
          # standard deviation, consistently with the other methods.
          self$epistemic_uncertainty = sqrt(epistemic_uncertainty)

          aleatoric_uncertainty = as.data.frame(array(NA, dim = c(nsamples, ndim)))
          colnames(aleatoric_uncertainty) = colnames(self$theta)
          self$aleatoric_uncertainty = aleatoric_uncertainty

          # No aleatoric estimate for this method, so the overall uncertainty
          # sqrt(var_aleatoric + var_epistemic) reduces to the epistemic sd
          self$overall_uncertainty = self$epistemic_uncertainty

          posterior_median = as.data.frame(array(posterior_median, dim = c(nsamples, ndim)))
          colnames(posterior_median) = colnames(self$theta)

          posterior_lower_ci = as.data.frame(array(posterior_lower_ci, dim = c(nsamples, ndim)))
          colnames(posterior_lower_ci) = colnames(self$theta)

          posterior_upper_ci = as.data.frame(array(posterior_upper_ci, dim = c(nsamples, ndim)))
          colnames(posterior_upper_ci) = colnames(self$theta)

          self$quantile_posterior = list(mean = predictive_mean,
                                         median = posterior_median,
                                         posterior_lower_ci = posterior_lower_ci,
                                         posterior_upper_ci = posterior_upper_ci)

        }

        if (self$method == 'monte carlo dropout') {

          # Set model to evaluation mode
          # TODO Implement this directly in the torch module
          self$fitted$model$eval()

          # MC dropout predictions
          # Approximate posterior samples in lines (axis 1)
          # Each observation is a column (axis 2)
          # Mean prediction on axis 3, multiplied by the number of parameters to estimate
          # pb = txtProgressBar(min = 1, max = self$num_posterior_samples, style = 3)
          # pb = progress_estimated(self$num_posterior_samples)

          mc_samples = array(0, dim = c(self$num_posterior_samples, observed$shape[1], self$output_dim))
          for (k in cli::cli_progress_along(1:self$num_posterior_samples)) {
            # pb$tick()$print()
            preds = self$fitted$model(observed)
            mc_samples[k, , 1:self$output_dim] = as.array(preds)
            # setTxtProgressBar(pb, k)
          }
          # close(pb)

          self$posterior_samples = mc_samples

          means = mc_samples[, , 1:self$output_dim, drop = F]

          # average over the MC samples
          # If more than one parameter to estimate
          # TODO Generalize to any number of output dim
          if (self$output_dim > 1) {
            # Lines are observations
            # Columns are parameters
            predictive_mean = apply(means, 3, function(x) apply(x, 2, mean))

            posterior_median = apply(means, 3, function(x) apply(x, 2, median))
            posterior_lower_ci = apply(means, 3, function(x) apply(x, 2, function(x) quantile(x, (1 - self$credible_interval_p)/2)))
            posterior_upper_ci = apply(means, 3, function(x) apply(x, 2, function(x) quantile(x, (self$credible_interval_p + (1 - self$credible_interval_p)/2))))

            epistemic_uncertainty = apply(means, 3, function(x) apply(x, 2, var))
          } else {
            predictive_mean = apply(means, 2, mean)

            posterior_median = apply(means, 2, median)
            posterior_lower_ci = apply(means, 2, function(x) quantile(x, (1 - self$credible_interval_p)/2))
            posterior_upper_ci = apply(means, 2, function(x) quantile(x, (self$credible_interval_p + (1 - self$credible_interval_p)/2)))

            epistemic_uncertainty = apply(means, 2, var)
          }

          predictive_mean = as.data.frame(array(predictive_mean, dim = c(observed$shape[1], self$output_dim)))
          colnames(predictive_mean) = colnames(self$theta)
          self$predictive_mean = predictive_mean

          epistemic_uncertainty = as.data.frame(array(epistemic_uncertainty, dim = c(observed$shape[1], self$output_dim)))
          colnames(epistemic_uncertainty) = colnames(self$theta)
          # `epistemic_uncertainty` is a variance at this point. Store it as a
          # standard deviation, consistently with the other methods.
          self$epistemic_uncertainty = sqrt(epistemic_uncertainty)

          aleatoric_uncertainty = as.data.frame(array(NA, dim = c(observed$shape[1], self$output_dim)))
          colnames(aleatoric_uncertainty) = colnames(self$theta)
          self$aleatoric_uncertainty = aleatoric_uncertainty

          # No aleatoric estimate for this method, so the overall uncertainty
          # sqrt(var_aleatoric + var_epistemic) reduces to the epistemic sd
          self$overall_uncertainty = self$epistemic_uncertainty

          # Joint (full) epistemic covariance, no aleatoric part
          self$epistemic_covariance = mc_covariance(means)
          self$aleatoric_covariance = diag_covariance(array(0, dim = c(observed$shape[1], self$output_dim)))
          self$overall_covariance = self$epistemic_covariance

          posterior_median = as.data.frame(array(posterior_median, dim = c(observed$shape[1], self$output_dim)))
          colnames(posterior_median) = colnames(self$theta)

          posterior_lower_ci = as.data.frame(array(posterior_lower_ci, dim = c(observed$shape[1], self$output_dim)))
          colnames(posterior_lower_ci) = colnames(self$theta)

          posterior_upper_ci = as.data.frame(array(posterior_upper_ci, dim = c(observed$shape[1], self$output_dim)))
          colnames(posterior_upper_ci) = colnames(self$theta)

          self$quantile_posterior = list(mean = predictive_mean,
                                         median = posterior_median,
                                         posterior_lower_ci = posterior_lower_ci,
                                         posterior_upper_ci = posterior_upper_ci)
        }

        if (self$method == 'gaussian monte carlo dropout') {

          self$fitted$model$eval()

          mc_samples = array(0, dim = c(self$num_posterior_samples, observed$shape[1], 2 * self$output_dim))
          for (k in cli::cli_progress_along(1:self$num_posterior_samples)) {
            preds = self$fitted$model(observed)
            mc_samples[k, , ] = cbind(as.matrix(preds[1]), as.matrix(preds[2]))
          }

          # the means are in the first output column
          means = mc_samples[, , 1:self$output_dim, drop = F]
          logvar = mc_samples[, , (self$output_dim + 1):(self$output_dim * 2), drop = F]

          self$posterior_samples = mc_samples
          self$output_names = unlist(lapply(c("mu", "sigma"), function(x) paste(colnames(self$theta), x, sep = "_")))

          # average over the MC samples
          # If more than one parameter to estimate
          # TODO Generalize to any number of output dim
          if (self$output_dim > 1) {
            # Lines are observations
            # Columns are parameters
            predictive_mean = apply(means, 3, function(x) apply(x, 2, mean))
            epistemic_uncertainty = apply(means, 3, function(x) apply(x, 2, var))
            aleatoric_uncertainty = apply(logvar, 3, function(x) exp(colMeans(x)))

            posterior_median = apply(means, 3, function(x) apply(x, 2, median))
            posterior_lower_ci = apply(means, 3, function(x) apply(x, 2, function(x) quantile(x, (1 - self$credible_interval_p)/2)))
            posterior_upper_ci = apply(means, 3, function(x) apply(x, 2, function(x) quantile(x, (self$credible_interval_p + (1 - self$credible_interval_p)/2))))

          } else {
            predictive_mean = apply(means, 2, mean)
            epistemic_uncertainty = apply(means, 2, var)
            # aleatoric_uncertainty = exp(colMeans(logvar))
            aleatoric_uncertainty = colMeans(exp(logvar)) # Fix arithmetic mean

            posterior_median = apply(means, 2, median)
            posterior_lower_ci = apply(means, 2, function(x) quantile(x, (1 - self$credible_interval_p)/2))
            posterior_upper_ci = apply(means, 2, function(x) quantile(x, (self$credible_interval_p + (1 - self$credible_interval_p)/2)))
          }


          predictive_mean = as.data.frame(array(predictive_mean, dim = c(observed$shape[1], self$output_dim)))
          colnames(predictive_mean) = colnames(self$theta)
          self$predictive_mean = predictive_mean

          epistemic_uncertainty = as.data.frame(array(epistemic_uncertainty, dim = c(observed$shape[1], self$output_dim)))
          colnames(epistemic_uncertainty) = colnames(self$theta)
          self$epistemic_uncertainty = sqrt(epistemic_uncertainty)

          aleatoric_uncertainty = as.data.frame(array(aleatoric_uncertainty, dim = c(observed$shape[1], self$output_dim)))
          colnames(aleatoric_uncertainty) = colnames(self$theta)
          self$aleatoric_uncertainty = sqrt(aleatoric_uncertainty)

          posterior_median = as.data.frame(array(posterior_median, dim = c(observed$shape[1], self$output_dim)))
          colnames(posterior_median) = colnames(self$theta)

          posterior_lower_ci = as.data.frame(array(posterior_lower_ci, dim = c(observed$shape[1], self$output_dim)))
          colnames(posterior_lower_ci) = colnames(self$theta)

          posterior_upper_ci = as.data.frame(array(posterior_upper_ci, dim = c(observed$shape[1], self$output_dim)))
          colnames(posterior_upper_ci) = colnames(self$theta)

          self$quantile_posterior = list(mean = predictive_mean,
                                         median = posterior_median,
                                         posterior_lower_ci = posterior_lower_ci,
                                         posterior_upper_ci = posterior_upper_ci)

          # Both locals still hold variances here, so this is sqrt(var_a + var_e).
          # Summing the two standard deviations instead would overstate the spread.
          self$overall_uncertainty = sqrt(aleatoric_uncertainty + epistemic_uncertainty)

          # Joint covariances: full epistemic covariance across MC draws, and
          # diagonal aleatoric covariance (mean of exp(logvar) over draws).
          self$epistemic_covariance = mc_covariance(means)
          self$aleatoric_covariance = diag_covariance(apply(exp(logvar), c(2, 3), mean))
          self$overall_covariance = self$epistemic_covariance + self$aleatoric_covariance
        }

        if (self$method == 'concrete dropout') {
          # pb = txtProgressBar(min = 1, max = self$num_posterior_samples, style = 3)
          # pb = progress_estimated(self$num_posterior_samples)

          mc_samples = array(0, dim = c(self$num_posterior_samples, observed$shape[1], 2 * self$output_dim))
          for (k in cli::cli_progress_along(1:self$num_posterior_samples)) {
            # pb$tick()$print()
            preds = self$fitted$model(observed)
            mc_samples[k, , ] = cbind(as.matrix(preds[1]), as.matrix(preds[2]))
            # setTxtProgressBar(pb, k)
          }
          # close(pb)

          # the means are in the first output column
          means = mc_samples[, , 1:self$output_dim, drop = F]
          logvar = mc_samples[, , (self$output_dim + 1):(self$output_dim * 2), drop = F]

          self$posterior_samples = mc_samples
          self$output_names = unlist(lapply(c("mu", "sigma"), function(x) paste(colnames(self$theta), x, sep = "_")))

          # average over the MC samples
          # If more than one parameter to estimate
          # TODO Generalize to any number of output dim
          if (self$output_dim > 1) {
            # Lines are observations
            # Columns are parameters
            predictive_mean = apply(means, 3, function(x) apply(x, 2, mean))
            epistemic_uncertainty = apply(means, 3, function(x) apply(x, 2, var))
            aleatoric_uncertainty = apply(logvar, 3, function(x) exp(colMeans(x)))

            posterior_median = apply(means, 3, function(x) apply(x, 2, median))
            posterior_lower_ci = apply(means, 3, function(x) apply(x, 2, function(x) quantile(x, (1 - self$credible_interval_p)/2)))
            posterior_upper_ci = apply(means, 3, function(x) apply(x, 2, function(x) quantile(x, (self$credible_interval_p + (1 - self$credible_interval_p)/2))))

          } else {
            predictive_mean = apply(means, 2, mean)
            epistemic_uncertainty = apply(means, 2, var)
            # aleatoric_uncertainty = exp(colMeans(logvar))
            aleatoric_uncertainty = colMeans(exp(logvar)) # Fix arithmetic mean
            
            posterior_median = apply(means, 2, median)
            posterior_lower_ci = apply(means, 2, function(x) quantile(x, (1 - self$credible_interval_p)/2))
            posterior_upper_ci = apply(means, 2, function(x) quantile(x, (self$credible_interval_p + (1 - self$credible_interval_p)/2)))
          }


          predictive_mean = as.data.frame(array(predictive_mean, dim = c(observed$shape[1], self$output_dim)))
          colnames(predictive_mean) = colnames(self$theta)
          self$predictive_mean = predictive_mean

          epistemic_uncertainty = as.data.frame(array(epistemic_uncertainty, dim = c(observed$shape[1], self$output_dim)))
          colnames(epistemic_uncertainty) = colnames(self$theta)
          self$epistemic_uncertainty = sqrt(epistemic_uncertainty)

          aleatoric_uncertainty = as.data.frame(array(aleatoric_uncertainty, dim = c(observed$shape[1], self$output_dim)))
          colnames(aleatoric_uncertainty) = colnames(self$theta)
          self$aleatoric_uncertainty = sqrt(aleatoric_uncertainty)

          posterior_median = as.data.frame(array(posterior_median, dim = c(observed$shape[1], self$output_dim)))
          colnames(posterior_median) = colnames(self$theta)

          posterior_lower_ci = as.data.frame(array(posterior_lower_ci, dim = c(observed$shape[1], self$output_dim)))
          colnames(posterior_lower_ci) = colnames(self$theta)

          posterior_upper_ci = as.data.frame(array(posterior_upper_ci, dim = c(observed$shape[1], self$output_dim)))
          colnames(posterior_upper_ci) = colnames(self$theta)

          self$quantile_posterior = list(mean = predictive_mean,
                                         median = posterior_median,
                                         posterior_lower_ci = posterior_lower_ci,
                                         posterior_upper_ci = posterior_upper_ci)

          # Both locals still hold variances here, so this is sqrt(var_a + var_e).
          # Summing the two standard deviations instead would overstate the spread.
          self$overall_uncertainty = sqrt(aleatoric_uncertainty + epistemic_uncertainty)

          # Joint covariances: full epistemic covariance across MC draws, and
          # diagonal aleatoric covariance (mean of exp(logvar) over draws).
          self$epistemic_covariance = mc_covariance(means)
          self$aleatoric_covariance = diag_covariance(apply(exp(logvar), c(2, 3), mean))
          self$overall_covariance = self$epistemic_covariance + self$aleatoric_covariance

          # Store dropout rates inferred
          params = self$fitted$model$named_parameters()
          p_logit = params[grepl("p_logit", names(params))]
          p = lapply(p_logit, function(x) torch::torch_sigmoid(x))
          p = unlist(lapply(p, function(x) as.numeric(x)))
          self$dropout_rates = p
        }

        if (self$method == 'deep ensemble') {
          # Use forward to get mean prediction + variance

          # Infer epistemic + aleatoric uncertainty
          # output for ensemble network
          n_obs = nrow(self$observed_adj)
          out_mu_sample  = torch::torch_zeros(c(n_obs, self$output_dim, self$num_networks))
          out_sig_sample = torch::torch_zeros(c(n_obs, self$output_dim, self$num_networks))

          # pb = txtProgressBar(min = 1, max = self$num_networks, style = 3)
          # pb = progress_estimated(self$num_networks)

          for (i in cli::cli_progress_along(1:self$num_networks)) {
            # pb$tick()$print()
            # print(paste("Network", i))

            preds = self$fitted$model$model_list[[i]](observed)

            # print(preds)
            mu_sample = preds[1,,]
            # print(mu_sample)

            sig_sample = preds[2,,]
            # sig_sample = torch_logsumexp(sig_sample, 1, keepdim = TRUE) + 1e-6
            sig_sample = log1pexp(sig_sample) # Numerically stable approximation
            # print(sig_sample)

            out_mu_sample[,,i]  = mu_sample
            out_sig_sample[,,i] = sig_sample

            # setTxtProgressBar(pb, i)
          }
          # close(pb)

          # print("Compute predictive mean")

          # Mean prediction across networks
          out_mu_sample_final  = torch::torch_mean(out_mu_sample, dim = 3)
          predictive_mean = as.data.frame(array(as.numeric(out_mu_sample_final), dim = c(observed$shape[1], self$output_dim)))
          colnames(predictive_mean) = colnames(self$theta)

          # `clamp_variance()` guards against the E[X^2] - E[X]^2 identity
          # undershooting zero in float32 when the ensemble members closely
          # agree, which would otherwise make `torch_sqrt()` return NaN. The
          # epistemic-only term below is the most exposed to this, since it
          # has no `+ mean(out_sig_sample)` term to absorb the rounding noise.
          out_sig_sample_final = torch::torch_sqrt(clamp_variance(torch::torch_mean(out_sig_sample, dim = 3) +
                                                     torch::torch_mean(torch_square(out_mu_sample), dim = 3) -
                                                     torch::torch_square(out_mu_sample_final)))

          out_sig_sample_aleatoric = torch::torch_sqrt(torch::torch_mean(out_sig_sample, dim = 3))
          out_sig_sample_epistemic = torch::torch_sqrt(clamp_variance(torch::torch_mean(torch::torch_square(out_mu_sample), dim = 3) -
                                                         torch::torch_square(out_mu_sample_final)))

          epistemic_uncertainty = as.data.frame(array(as.numeric(out_sig_sample_epistemic), dim = c(observed$shape[1], self$output_dim)))
          colnames(epistemic_uncertainty) = colnames(self$theta)

          aleatoric_uncertainty = as.data.frame(array(as.numeric(out_sig_sample_aleatoric), dim = c(observed$shape[1], self$output_dim)))
          colnames(aleatoric_uncertainty) = colnames(self$theta)

          # Mean prediction across networks
          self$predictive_mean  = predictive_mean

          self$aleatoric_uncertainty = aleatoric_uncertainty
          self$epistemic_uncertainty = epistemic_uncertainty

          # `out_sig_sample_final` is already sqrt(var_aleatoric + var_epistemic).
          # Summing the two standard deviations instead would overstate the spread.
          overall_uncertainty = as.data.frame(array(as.numeric(out_sig_sample_final), dim = c(observed$shape[1], self$output_dim)))
          colnames(overall_uncertainty) = colnames(self$theta)
          self$overall_uncertainty = overall_uncertainty

          # Joint covariances: covariance of the member means across the
          # ensemble, and diagonal aleatoric covariance (mean member variance).
          mu_arr = aperm(as.array(out_mu_sample), c(3, 1, 2)) # [networks, n_obs, d]
          if (self$num_networks <= self$output_dim) {
            warning("The ensemble epistemic covariance has rank at most num_networks - 1, so it is singular ",
                    "when num_networks <= number of parameters. Use more networks for the joint region.")
          }
          # Population covariance (divide by M), as for the per-parameter
          # epistemic variance E[mu^2] - E[mu]^2 above
          self$epistemic_covariance = mc_covariance(mu_arr) * (self$num_networks - 1) / self$num_networks
          self$aleatoric_covariance = diag_covariance(as.array(torch::torch_mean(out_sig_sample, dim = 3)))
          self$overall_covariance = self$epistemic_covariance + self$aleatoric_covariance
        }

        # Conformal prediction
        if (self$num_conformal > 0) {
          self$conformal_prediction()
        }
      }

    },

    #' @description
    #' Prepare the torch dataloader from sumstat/theta (input/target)
    #'
    #' Build and return a dataloader object
    #'
    dataloader = function() {
      #-----------------------------------#
      # SAMPLING
      #-----------------------------------#
      # ABC sampling before the neural network
      # ABC sampling before scaling
      # if (!is.null(self$tol)) {
      #   abc = self$abc_sampling()
      #   theta = as.matrix(abc$theta)
      #   sumstat = as.matrix(abc$sumstat)
      # } else {
      #   theta = as.matrix(self$theta)
      #   sumstat = as.matrix(self$sumstat)
      # }
      theta = as.matrix(self$theta)
      sumstat = as.matrix(self$sumstat)

      n_total = nrow(sumstat)

      # Randomly sample indexes
      n_val = round(n_total * self$validation_split, digits=0)
      n_test = round(n_total * self$test_split, digits=0)
      n_train = n_total - n_val - n_test - self$num_conformal
      num_conformal = self$num_conformal

      self$n_train = n_train

      random_idx = sample(1:nrow(theta), replace = FALSE)
      train_idx = random_idx[1:n_train]
      valid_idx = random_idx[(n_train + 1):(n_train + n_val)]
      test_idx = random_idx[(n_train + n_val + 1):(n_train + n_val + n_test)]

      #-----------------------------------#
      # PRE-PROCESSING DATA
      #-----------------------------------#
      # Scale summary statistics (optional)
      # Scale on training set just before training (hence scaling will be adjusted to each training pass)
      # De-scale only in self$predictions() method (all computations are done in the scaled space)
      # scaler = preProcess(train, method = "range")
      # predict(scaler, train)
      # predict(scaler, test)

      input_n = apply(self$sumstat[train_idx,,drop = F], 2, function(x) length(x))
      input_min = apply(self$sumstat[train_idx,,drop = F], 2, function(x) min(x, na.rm = TRUE))
      input_max = apply(self$sumstat[train_idx,,drop = F], 2, function(x) max(x, na.rm = TRUE))
      input_mean = apply(self$sumstat[train_idx,,drop = F], 2, function(x) mean(x, na.rm = TRUE))
      input_sd = apply(self$sumstat[train_idx,,drop = F], 2, function(x) sd(x, na.rm = TRUE))
      quantile_25 = apply(self$sumstat[train_idx,,drop = F], 2, function(x) quantile(x, 0.25, na.rm = TRUE))
      quantile_75 = apply(self$sumstat[train_idx,,drop = F], 2, function(x) quantile(x, 0.75, na.rm = TRUE))

      self$input_summary = list(min = input_min,
                                max = input_max,
                                mean = input_mean,
                                sd = input_sd,
                                quantile_25 = quantile_25,
                                quantile_75 = quantile_75,
                                n_training = input_n)

      target_n = apply(self$sumstat[train_idx,,drop = F], 2, function(x) length(x))
      # The target min and max are the boundaries of the prior, not statistics
      # estimated from the training set, so they are taken over all the
      # simulations. Restricting them to the training and validation splits left
      # the extreme values of the test and conformal splits outside `[min, max]`,
      # which makes `logit` return NaN for those samples (`qlogis()` of a value
      # outside `[0, 1]`) and pushes `minmax` outside `[0, 1]`.
      target_min = apply(self$theta, 2, function(x) min(x, na.rm = TRUE))
      target_max = apply(self$theta, 2, function(x) max(x, na.rm = TRUE))
      target_mean = apply(self$theta[train_idx,,drop = F], 2, function(x) mean(x, na.rm = TRUE))
      target_sd = apply(self$theta[train_idx,,drop = F], 2, function(x) sd(x, na.rm = TRUE))
      quantile_25 = apply(self$theta[train_idx,,drop = F], 2, function(x) quantile(x, 0.25, na.rm = TRUE))
      quantile_75 = apply(self$theta[train_idx,,drop = F], 2, function(x) quantile(x, 0.75, na.rm = TRUE))

      self$target_summary = list(min = target_min,
                                 max = target_max,
                                 mean = target_mean,
                                 sd = target_sd,
                                 quantile_25 = quantile_25,
                                 quantile_75 = quantile_75,
                                 n_training = target_n)

      # Scale with summary statistics learned on training set only
      scaled_input = scaler(self$sumstat,
                            self$input_summary,
                            method = self$scale_input,
                            type = "forward")

      scaled_observed = scaler(self$observed,
                            self$input_summary,
                            method = self$scale_input,
                            type = "forward")


      scaled_target = scaler(self$theta,
                            self$target_summary,
                            method = self$scale_target,
                            type = "forward")

      self$sumstat_adj = scaled_input
      self$observed_adj = scaled_observed
      self$theta_adj = scaled_target

      if (num_conformal > 0) {
        conformal_idx = random_idx[(n_train + n_val + n_test + 1):(n_train + n_val + n_test + num_conformal)]
        self$calibration_theta = self$theta_adj[conformal_idx,,drop=F]
        self$calibration_sumstat = self$sumstat_adj[conformal_idx,,drop=F]
      }

      #-----------------------------------#
      # MAKE TENSOR DATASET
      #-----------------------------------#
      sumstat_tensor = torch::torch_tensor(as.matrix(self$sumstat_adj), dtype = torch::torch_float())
      theta_tensor = torch::torch_tensor(as.matrix(self$theta_adj), dtype = torch::torch_float())

      ds = torch::tensor_dataset(sumstat_tensor, theta_tensor)

      valid_ds = torch::dataset_subset(ds, valid_idx)
      valid_dl = torch::dataloader(valid_ds, batch_size = self$batch_size, shuffle = TRUE, drop_last = TRUE)

      test_ds = torch::dataset_subset(ds, test_idx)
      test_dl = torch::dataloader(test_ds, batch_size = self$batch_size, shuffle = TRUE, drop_last = TRUE)

      if (self$method == 'tabnet-abc') {
        return(list(sumstat_adj = scaled_input, theta_adj = scaled_target))
      }

      if (self$method == 'monte carlo dropout' | self$method == 'gaussian monte carlo dropout' | self$method == 'concrete dropout') {
        # Data loader (MC dropout and Concrete dropout)
        train_ds = torch::dataset_subset(ds, train_idx)
        train_dl = torch::dataloader(train_ds, batch_size = self$batch_size, shuffle = TRUE, drop_last = TRUE)

        return(list(train = train_dl, valid = valid_dl, test = test_dl))
      }

      if (self$method == 'deep ensemble') {
        # Make Ensemble dataset
        train_x = sumstat_tensor[train_idx,]
        train_y = theta_tensor[train_idx,]
        train_ds_list = ensemble_dataset(train_x, train_y, self$num_networks, randomize = TRUE)
        train_dl_list = train_ds_list %>% torch::dataloader(batch_size = self$batch_size, shuffle = TRUE, drop_last = TRUE)

        return(list(train = train_dl_list, valid = valid_dl, test = test_dl))
      }

    },

    # ABC sampling of the simulations closest to the observed summary statistics
    # abc_sampling = function() {
    #   if (self$verbose) {cat("ABC sampling with kernel", self$kernel, "and tolerance", self$tol,"\n")}
    #   # Apply kernel weighting to subset the simulations closest to observed
    #   # Select the theta values that best match the observed data
    #   # Improved Kernel sampling
    #   x1 = self$sumstat
    #   x2 = self$observed
    #
    #   kernel_values = density_kernel(x1,
    #                                  x2,
    #                                  kernel = self$kernel,
    #                                  bandwidth = self$bandwidth,
    #                                  length_scale = self$length_scale,
    #                                  ncores = self$ncores)
    #
    #   # Normalize the kernel values to form a proper weighting
    #   self$kernel_values = kernel_values/sum(kernel_values)
    #   # Sampling
    #   # Select sumstats and priors (parameters) in the given sampled region
    #   idx = abc_sampling(self$kernel_values,
    #                      method = self$sampling,
    #                      theta = self$theta,
    #                      tol = self$tol)
    #
    #   theta = as.matrix(self$theta[idx,])
    #   sumstat = as.matrix(self$sumstat[idx,])
    #
    #   return(list(theta = theta, sumstat = sumstat))
    # },

    #' @description
    #' Estimate a calibrated credible interval with Conformal Prediction
    #'
    conformal_prediction = function() {
      if (self$verbose) {cat("\n\nPerforming conformal prediction\n\n")}

      # see https://forgemia.inra.fr/mistea/codes_articles/abcdconformal/-/blob/main/R/GaussianFields/Comparaison_ABCD_conv2d_conformal.Rmd?ref_type=heads
      # Monte Carlo Dropout prediction on the calibration set
      # Copy Conformal dataset
      # which has already been adjusted/scaled, same as training and validation sets
      calibration_set = self$calibration_sumstat
      calibration_truth = self$calibration_theta
      n_cal = nrow(calibration_set)

      # Copy the `abcnn` object and make predictions on the calibration set
      abcnn_conformal = self$clone(deep = TRUE)
      abcnn_conformal$num_conformal = 0 # avoid recursivity
      # Replace observed by conformal calibration set
      abcnn_conformal$observed_adj = calibration_set

      # Computation of the conformal quantile on the calibration set
      abcnn_conformal$predict()

      # Compute the calibration score sj using the score function
      # see https://forgemia.inra.fr/mistea/codes_articles/abcdconformal/-/blob/main/R/LoktaVolterra/Lokta_Volterra_last-one.Rmd?ref_type=heads
      # j = seq(1, n_cal)

      # a) Epistemic uncertainty
      scores_epistemic = matrix(nrow = nrow(calibration_truth), ncol = ncol(calibration_truth))

      for (i in 1:n_cal) {
        true = as.matrix(calibration_truth[i,,drop=F])
        pred = as.matrix(abcnn_conformal$predictive_mean[i,,drop=F])
        uncertainty = as.matrix(abcnn_conformal$epistemic_uncertainty[i,,drop=F])
        # uncertainty = uncertainty^2 # Uncertainty is already sqrt transformed
        scores_epistemic[i,] = abs(true - pred) / uncertainty # Simpler calculation, one score per sample and output dim
        # scores_epistemic[i,] = sqrt((true - pred) * uncertainty^(-1) * (true - pred)) # formula (9) of the paper
        # scores_epistemic[i,] = sqrt(t(true - pred) %*% solve(uncertainty) %*% (true-pred))  # formula (9) of the paper
      }

      # b) Overall uncertainty
      scores_overall = matrix(nrow = nrow(calibration_truth), ncol = ncol(calibration_truth))

      for (i in 1:n_cal) {
        true = as.matrix(calibration_truth[i,,drop=F])
        pred = as.matrix(abcnn_conformal$predictive_mean[i,,drop=F])
        uncertainty = as.matrix(abcnn_conformal$overall_uncertainty[i,,drop=F])
        # uncertainty = uncertainty^2 # Uncertainty is already sqrt transformed
        scores_overall[i,] = abs(true - pred)/uncertainty # Simpler calculation, one score per sample and output dim
        # scores_overall[i,] = sqrt((true - pred) * uncertainty^(-1) * (true - pred)) # formula (9) of the paper
        # scores_overall[i,] = sqrt(t(true - pred) %*% solve(uncertainty) %*% (true-pred))  # formula (9) of the paper
      }

      # Compute the conformal quantile
      alpha = 1 - self$credible_interval_p
      level = ((n_cal + 1) * (1 - alpha)) / n_cal

      conformal_quantile = function(scores, label) {
        q = apply(scores, 2, function(x) {
          n_bad = sum(!is.finite(x))
          if (n_bad > 0) {
            warning(sprintf(paste0("%d of %d %s conformal scores are not ",
                                   "finite (the estimated uncertainty is zero ",
                                   "or missing for those calibration samples). ",
                                   "They are ranked as the largest scores, ",
                                   "which widens the interval."),
                            n_bad, length(x), label))
          }
          # A non-finite score is the worst possible one: the model claims no
          # spread, so the point is never covered. Rank it at the top rather
          # than dropping it, which keeps the sample size at `n_cal` and
          # preserves the finite-sample guarantee.
          x[!is.finite(x)] = Inf
          # `type = 1` is the inverse ECDF: the
          # ceiling((n_cal + 1) * (1 - alpha))-th smallest score, which is the
          # split-conformal quantile exactly. The default type 7 interpolates
          # between order statistics, which undershoots it, and interpolating
          # against an `Inf` gives `NaN`.
          quantile(x, level, na.rm = FALSE, names = FALSE, type = 1)
        })

        q = as.data.frame(t(q))
        colnames(q) = self$theta_names
        return(q)
      }

      self$epistemic_conformal_quantile = conformal_quantile(scores_epistemic,
                                                             "epistemic")
      self$overall_conformal_quantile = conformal_quantile(scores_overall,
                                                           "overall")

      # c) Joint (Mahalanobis) scores, formula (9) of the paper Baragatti et al. 2024:
      # s = sqrt((theta - mu)' V^-1 (theta - mu)). One scalar score per
      # calibration sample, hence a single quantile giving a joint region
      # with 1 - alpha marginal coverage (no Bonferroni correction needed).
      resid = as.matrix(calibration_truth) - as.matrix(abcnn_conformal$predictive_mean)
      joint_quantile = function(cov, label) {
        scores = mahalanobis_scores(resid, cov)
        n_bad = sum(!is.finite(scores))
        if (n_bad > 0) {
          warning(sprintf("%d of %d joint %s conformal scores are not finite. They are ranked as the largest scores.",
                          n_bad, length(scores), label))
        }
        scores[!is.finite(scores)] = Inf
        # Too few calibration points for this level: the region is the whole space
        if (level > 1) return(Inf)
        quantile(scores, level, na.rm = FALSE, names = FALSE, type = 1)
      }
      self$joint_epistemic_conformal_quantile = joint_quantile(abcnn_conformal$epistemic_covariance, "epistemic")
      self$joint_overall_conformal_quantile = joint_quantile(abcnn_conformal$overall_covariance, "overall")

      # Clean up deep copies
      # TODO optim
      rm(abcnn_conformal)
    },

    #' @description
    #' Joint conformal region for all the parameters
    #'
    #' @details
    #' The region for observed sample `x` is the ellipsoid
    #' `{theta : (theta - mu)' V(x)^-1 (theta - mu) <= q^2}` in the scaled space,
    #' where `q` is the joint conformal quantile (`joint_overall_conformal_quantile`
    #' or `joint_epistemic_conformal_quantile`). It has marginal coverage
    #' of at least `credible_interval_p` for the whole parameter vector (not
    #' conditional on `x`). `V(x)` combines the full epistemic covariance of the
    #' parameters with a diagonal aleatoric part.
    #'
    #' @param type `"overall"` (default) or `"epistemic"`
    #' @param theta_true optional matrix/data frame (samples x parameters, original scale, same
    #' columns as `theta`) of true values. When given, the column `covered` tells if
    #' each true vector lies in the ellipsoid. Membership is evaluated in the scaled space,
    #' where the region was calibrated.
    #'
    #' @return a `data.frame` with one row per observed sample: `sample`, `mahalanobis`
    #' (score of `theta_true`, if provided), `covered` (if provided), and for each parameter
    #' the `<name>_box_lower` / `<name>_box_upper` bounds of the smallest axis-aligned
    #' box containing the ellipsoid (original scale, not clipped to the prior).
    #'
    joint_predictions = function(type = c("overall", "epistemic"), theta_true = NULL) {
      type = match.arg(type)
      q = if (type == "overall") self$joint_overall_conformal_quantile else self$joint_epistemic_conformal_quantile
      cov = if (type == "overall") self$overall_covariance else self$epistemic_covariance
      if (is.null(dim(cov)) || length(q) != 1 || is.na(q)) {
        stop("No joint conformal region available. Run `predict()` with `num_conformal > 0` ",
             "(not supported for 'tabnet-abc').")
      }

      mu = as.matrix(self$predictive_mean)
      n_obs = nrow(mu)
      d = ncol(mu)
      sd_box = q * sqrt(t(vapply(seq_len(n_obs), function(i) diag(matrix(cov[i, , ], ncol = d)), numeric(d))))
      sd_box = matrix(sd_box, nrow = n_obs, ncol = d)
      lower = as.data.frame(mu - sd_box)
      upper = as.data.frame(mu + sd_box)
      colnames(lower) = colnames(self$theta)
      colnames(upper) = colnames(self$theta)
      lower = scaler(lower, self$target_summary, method = self$scale_target, type = "backward")
      upper = scaler(upper, self$target_summary, method = self$scale_target, type = "backward")
      colnames(lower) = paste0(colnames(self$theta), "_box_lower")
      colnames(upper) = paste0(colnames(self$theta), "_box_upper")

      out = data.frame(sample = seq_len(n_obs))
      if (!is.null(theta_true)) {
        truth = as.data.frame(theta_true)[, colnames(self$theta), drop = FALSE]
        truth_scaled = scaler(truth, self$target_summary, method = self$scale_target, type = "forward")
        out$mahalanobis = mahalanobis_scores(as.matrix(truth_scaled) - mu, cov)
        out$covered = out$mahalanobis <= q
      }
      cbind(out, lower, upper)
    },

    #' @description
    #' Returns a tidy data frame with predictions, uncertainties and credible intervals
    #'
    #' @param clip_to_prior logical (default `TRUE`). Whether the six interval-endpoint
    #' columns (`epistemic_conformal_lower/upper`, `overall_conformal_lower/upper`,
    #' `posterior_lower_ci`/`posterior_upper_ci`) are clipped to `[prior_lower, prior_upper]`
    #' (the empirical min/max of the training simulations, i.e. `self$prior_lower`/
    #' `self$prior_upper`), per parameter. See `Details`.
    #'
    #' @details
    #'
    #' All quantities are returned on the original parameter scale.
    #'
    #' Credible intervals are returned as explicit `lower`/`upper` bounds rather
    #' than as a half-width around the mean. The bounds are built in the scaled
    #' space in which the network was trained, and only then mapped back one
    #' endpoint at a time. Because every scaling method is monotone increasing,
    #' this preserves the conformal coverage guarantee exactly. It also means
    #' that under the non-linear `log` and `logit` scalings the intervals are
    #' asymmetric around `predictive_mean`.
    #'
    #' Since a parameter lies almost surely within its prior support, intersecting
    #' an interval with that support never reduces its coverage, and only removes
    #' impossible values (e.g. a negative lower bound for a `minmax`-scaled rate).
    #' When `clip_to_prior = TRUE` (the default), the six interval-endpoint columns
    #' listed below are clipped this way; the unclipped values are always kept
    #' available under a `_raw` suffix (e.g. `overall_conformal_lower_raw`) for
    #' diagnostics. `predictive_mean` and `posterior_median` are never clipped: the
    #' coverage argument applies to intervals, not point estimates, and a point
    #' estimate that falls outside the prior support is itself a useful signal of
    #' a poorly calibrated model that clipping would otherwise hide. One
    #' consequence: if that happens, a clipped interval may no longer bracket the
    #' (unclipped) point estimate — again, a diagnostic to investigate, not a bug.
    #' Note also that `prior_lower`/`prior_upper` are the *empirical* min/max of
    #' the training simulations, not necessarily the analytically exact prior
    #' bounds, so this is coverage-preserving up to the (typically negligible, for
    #' a realistically sized reference table) chance that a held-out true value
    #' falls outside the observed training range.
    #'
    #' The columns returned are:
    #'
    #' * `sample` index of the observed sample
    #' * `parameter` name of the parameter
    #' * `predictive_mean` the point estimate
    #' * `epistemic_uncertainty`, `aleatoric_uncertainty`, `overall_uncertainty`
    #' standard deviations, carried to the original scale with the delta method
    #' (see `scaler_grad()`). Exact for `none`, `minmax`, `robustscaler` and
    #' `normalization`; a local linearisation for `log` and `logit`.
    #' * `epistemic_conformal_lower`, `epistemic_conformal_upper` the conformalized
    #' credible interval based on the epistemic uncertainty alone
    #' * `overall_conformal_lower`, `overall_conformal_upper` the conformalized
    #' credible interval based on the overall uncertainty
    #' * `posterior_median`, `posterior_lower_ci`, `posterior_upper_ci` quantiles of
    #' the sampled posterior (`NA` for `deep ensemble`, which does not draw posterior samples)
    #' * `epistemic_conformal_lower_raw`, `epistemic_conformal_upper_raw`,
    #' `overall_conformal_lower_raw`, `overall_conformal_upper_raw`,
    #' `posterior_lower_ci_raw`, `posterior_upper_ci_raw` the same six interval
    #' endpoints above, always unclipped, regardless of `clip_to_prior`
    #'
    #' The four conformal columns are `NA` for `tabnet-abc`, which does not
    #' support conformal prediction; use the posterior quantile columns instead.
    #' For `monte carlo dropout` the overall uncertainty reduces to the
    #' epistemic one, so `overall_conformal_*` is identical to
    #' `epistemic_conformal_*`.
    #'
    #' Note that under `log` and `logit` scaling, `predictive_mean` is the
    #' back-transform of the mean computed in the scaled space. By Jensen's
    #' inequality it is a median-like point estimate rather than the posterior
    #' mean on the original scale.
    #'
    #' @return a `data.frame` with one row per observed sample and per parameter
    #'
    predictions = function(clip_to_prior = TRUE) {
      # Back-transform predictions to original scale
      if (self$verbose) {cat("Back-transform scaled parameters with method:", self$scale_target,"\n")}

      predictive_mean = scaler(self$predictive_mean,
                                           self$target_summary,
                                           method = self$scale_target,
                                           type = "backward")

      # Uncertainties are spreads, not locations, so they must not be pushed
      # through the backward transform directly (that would add its offset).
      # Carry them to the original scale with the delta method instead:
      # sd_original ~ |g'(mu)| * sd_scaled
      grad = scaler_grad(self$predictive_mean,
                         self$target_summary,
                         method = self$scale_target)

      delta_method = function(uncertainty) {
        out = as.data.frame(as.matrix(uncertainty) * as.matrix(grad))
        colnames(out) = colnames(self$theta)
        return(out)
      }

      epistemic_uncertainty = delta_method(self$epistemic_uncertainty)
      aleatoric_uncertainty = delta_method(self$aleatoric_uncertainty)
      overall_uncertainty = delta_method(self$overall_uncertainty)

      if (self$method == "monte carlo dropout" | self$method == "gaussian monte carlo dropout" | self$method == "concrete dropout" | self$method == "tabnet-abc") {
        posterior_median = scaler(self$quantile_posterior$median,
                                    self$target_summary,
                                    method = self$scale_target,
                                    type = "backward")
        posterior_lower_ci = scaler(self$quantile_posterior$posterior_lower_ci,
                                    self$target_summary,
                                    method = self$scale_target,
                                    type = "backward")
        posterior_upper_ci = scaler(self$quantile_posterior$posterior_upper_ci,
                                    self$target_summary,
                                    method = self$scale_target,
                                    type = "backward")
      }

      # Conformal prediction intervals.
      # The interval is built in the scaled space, where the conformal quantile
      # was calibrated, and only then mapped back one endpoint at a time. All
      # the scaling methods are monotone increasing, so this carries the
      # coverage guarantee over to the original scale exactly.
      mu_scaled = as.matrix(self$predictive_mean)

      conformal_bounds = function(uncertainty, conformal_quantile) {
        half_width = sweep(as.matrix(uncertainty), 2,
                           as.numeric(conformal_quantile[1,]), `*`)

        lower = as.data.frame(mu_scaled - half_width)
        upper = as.data.frame(mu_scaled + half_width)
        colnames(lower) = colnames(self$theta)
        colnames(upper) = colnames(self$theta)

        return(list(lower = scaler(lower,
                                   self$target_summary,
                                   method = self$scale_target,
                                   type = "backward"),
                    upper = scaler(upper,
                                   self$target_summary,
                                   method = self$scale_target,
                                   type = "backward")))
      }

      epistemic_conformal = conformal_bounds(self$epistemic_uncertainty,
                                             self$epistemic_conformal_quantile)

      overall_conformal = conformal_bounds(self$overall_uncertainty,
                                           self$overall_conformal_quantile)

      # Tidy data
      pred_mean = tidyr::gather(predictive_mean,
                         key = "variable")

      aleatoric_uncertainty = tidyr::gather(aleatoric_uncertainty,
                         key = "variable")

      epistemic_uncertainty = tidyr::gather(epistemic_uncertainty,
                         key = "variable")

      overall_uncertainty = tidyr::gather(overall_uncertainty,
                                     key = "variable")

      epistemic_conformal_lower = tidyr::gather(epistemic_conformal$lower,
                                                key = "variable")

      epistemic_conformal_upper = tidyr::gather(epistemic_conformal$upper,
                                                key = "variable")

      overall_conformal_lower = tidyr::gather(overall_conformal$lower,
                                              key = "variable")

      overall_conformal_upper = tidyr::gather(overall_conformal$upper,
                                              key = "variable")

      sample = data.frame(sample = rep(seq(1, self$n_obs), self$output_dim))

      predictions = cbind(sample,
                          pred_mean,
                          epistemic_uncertainty[,2],
                          aleatoric_uncertainty[,2],
                          overall_uncertainty[,2],
                          epistemic_conformal_lower[,2],
                          epistemic_conformal_upper[,2],
                          overall_conformal_lower[,2],
                          overall_conformal_upper[,2])

      colnames(predictions) = c("sample", "parameter",
                                "predictive_mean",
                                "epistemic_uncertainty",
                                "aleatoric_uncertainty",
                                "overall_uncertainty",
                                "epistemic_conformal_lower",
                                "epistemic_conformal_upper",
                                "overall_conformal_lower",
                                "overall_conformal_upper")

      if (self$method == "monte carlo dropout" | self$method == "gaussian monte carlo dropout" | self$method == "concrete dropout" | self$method == "tabnet-abc") {
        predictions$posterior_median = tidyr::gather(posterior_median,
                                key = "variable")[,2]
        predictions$posterior_lower_ci = tidyr::gather(posterior_lower_ci,
                                                key = "variable")[,2]
        predictions$posterior_upper_ci = tidyr::gather(posterior_upper_ci,
                                                    key = "variable")[,2]
      } else {
        predictions$posterior_median = NA
        predictions$posterior_lower_ci = NA
        predictions$posterior_upper_ci = NA
      }

      # A parameter lies almost surely within its prior support, so
      # intersecting an interval with that support never reduces coverage.
      # Keep the raw (unclipped) endpoints for diagnostics regardless of
      # `clip_to_prior`, and clip the reported columns by default.
      bound_cols = c("epistemic_conformal_lower", "epistemic_conformal_upper",
                    "overall_conformal_lower", "overall_conformal_upper",
                    "posterior_lower_ci", "posterior_upper_ci")

      for (col in bound_cols) {
        predictions[[paste0(col, "_raw")]] = predictions[[col]]
      }

      if (isTRUE(clip_to_prior)) {
        for (col in bound_cols) {
          predictions[[col]] = clip_to_prior_support(predictions[[col]], predictions$parameter,
                                                     self$prior_lower, self$prior_upper)
        }
      }

      return(predictions)
    },

    #' @description
    #' Print a summary of the `abcnn` object
    #'
    summary = function() {
      cat("===================================================\n")
      cat("ABC Neural Net. Bayesian Deep learning and ABC.\n")
      cat("===================================================\n")
      # TODO Print number of samples and basic information on methods
      cat("ABC parameter inference with the method:", self$method, "\n")

      # cat("The number of samples is", nrow(self$theta), "for the training set (simulations) and", nrow(self$observed), "observations for predictions.\n")
      # cat("The validation split during training is", self$validation_split, ", the test split after training is", self$test_split, ", and", self$num_conformal, "simulations retained for conformal prediction.\n")

      print(knitr::kable(samples_abcnn(self)))


      # CUDA is installed?
      cat("\n")
      cat("Is CUDA available? ")
      print(torch::cuda_is_available())
      cat("\n")

      cat("Device is: ")
      print(self$device)
      cat("\n")

      cat("Call: ")
      print(self$call)
      cat("\n")


      knitr::kable(hyperparams_abcnn(self))

    },

    #' @description
    #' Plot the training curves (training/validation)
    #'
    #' @param discard_first Discard the first epoch, as it may have a large loss compared to next ones (for plotting only)
    #'
    plot_training = function(discard_first = FALSE) {
      if (is.null(self$fitted)) {
        warning("The model has not been fitted.")
      } else {

        if (self$method == "tabnet-abc") {
          autoplot(self$fitted)
        } else {
          if (self$method != "deep ensemble") {
            train_metric = as.numeric(unlist(self$fitted$records$metrics$train))
            valid_metric = as.numeric(unlist(self$fitted$records$metrics$valid))
            eval = ifelse(self$method == "monte carlo dropout" | self$method == "gaussian monte carlo dropout" | self$method == "concrete dropout",
                          self$eval_metrics$value,
                          NA)

            if (discard_first) {
              train_metric[1] = NA
            }

            train_eval = data.frame(Epoch = rep(1:length(train_metric), 2),
                                    Metric = c(train_metric, valid_metric),
                                    Mode = c(rep("train", length(train_metric)), rep("validation", length(valid_metric))))

            ggplot2::ggplot(train_eval, aes(x = Epoch, y = Metric, color = Mode, fill = Mode)) +
              geom_point() +
              geom_line() +
              xlab("Epoch") + ylab("Loss") +
              geom_hline(yintercept = eval) +
              theme_bw()
          } else {
            train_metric = as.numeric(unlist(self$fitted$records$metrics$train))
            valid_metric = as.numeric(unlist(self$fitted$records$metrics$valid))

            if (discard_first) {
              train_metric[1] = NA
            }

            train_eval = data.frame(Epoch = rep(rep(1:(length(train_metric)/self$num_networks), each = self$num_networks), 2),
                                    Model = rep(1:self$num_networks, (length(train_metric)/self$num_networks)),
                                    Metric = c(train_metric, valid_metric),
                                    Mode = c(rep("train", length(train_metric)), rep("validation", length(valid_metric))))

            ggplot2::ggplot(train_eval, aes(x = Epoch, y = Metric, color = Mode, fill = Mode)) +
              geom_point() +
              geom_line() +
              xlab("Epoch") + ylab("Loss") +
              facet_wrap(~ Model) +
              theme_bw()
          }
        }

      }


    },

    #' @description
    #' Plot predicted values and their credible intervals
    #'
    #' @param uncertainty_type The type of uncertainty to plot, whether `conformal` credible intervals (default),
    #' the `joint conformal` region (per-parameter bounding box of the joint Mahalanobis ellipsoid, see `joint_predictions()`), the `uncertainty` estimated (square root of the variance) or the `posterior quantile`, that are credible intervals
    #' computed on the distribution of posteriors.
    #' The `conformal` and `posterior quantile` bounds are obtained by transforming the interval endpoints back to the
    #' original scale, so they are exact under any scaling method. The `uncertainty` band is a symmetric `mean +/- sd`
    #' band built from a delta-method approximation of the standard deviation; under the non-linear `log` and `logit`
    #' scalings it is only a local linearisation. With `clip_to_prior = TRUE` (the default), all three bands are
    #' clipped to the parameter's prior support; see `predictions()`.
    #' @param epistemic_uncertainty logical. Whether to plot the epistemic uncertainty in addition to overall uncertainty.
    #' @param plot_type The type of plot, whether a `line` or `errorbar` around points
    #' @param clip_to_prior logical (default `TRUE`). Whether the plotted bounds are clipped to
    #' the prior support (`self$prior_lower`/`self$prior_upper`). See `predictions()`. Applies to
    #' all three `uncertainty_type` values, including `uncertainty`, whose `mean +/- sd` band is
    #' not otherwise guaranteed to stay within that support.
    #'
    plot_prediction = function(uncertainty_type = "conformal",
                               epistemic_uncertainty = TRUE,
                              plot_type = "line",
                              clip_to_prior = TRUE) {

      # `conformal` is the default, so a user who never asked for it would
      # otherwise get an empty plot: the conformal columns are all `NA` for
      # `tabnet-abc`, which does not support conformal prediction.
      if (self$method == "tabnet-abc" && uncertainty_type %in% c("conformal", "joint conformal")) {
        warning("Conformal prediction is not available for 'tabnet-abc'. ",
                "Plotting the 'posterior quantile' credible intervals instead.")
        uncertainty_type = "posterior quantile"
      }

      # if only few samples, force the type of plot = errorbar
      if (self$n_obs < 3) {
        plot_type = "errorbar"
      }

      pal = RColorBrewer::brewer.pal(8, "Dark2")
      cols = c("Epistemic" = pal[3],"Overall" = pal[2])

      if (is.null(self$fitted)) {
        warning("The model has not been fitted.")
      } else {
        # If same number of parameters x and y, infer pairwise relationship between each x and y (i.e. x1 ~ y1, x2 ~ y2...)
        # Otherwise order x axis by index
        df_predicted = self$predictions(clip_to_prior = clip_to_prior)

        # Paired when the input and output dim are the same
        # hence output dim can be plotted as a function of input
        paired = (self$input_dim == self$output_dim)
        if (paired) {
          x_pos = as.numeric(unlist(self$observed))
        } else {
          x_pos = df_predicted$sample
        }

        if (uncertainty_type == "uncertainty") {
          df_predicted$ci_overall_upper = df_predicted$predictive_mean + df_predicted$overall_uncertainty
          df_predicted$ci_overall_lower = df_predicted$predictive_mean - df_predicted$overall_uncertainty

          df_predicted$ci_e_upper = df_predicted$predictive_mean + df_predicted$epistemic_uncertainty
          df_predicted$ci_e_lower = df_predicted$predictive_mean - df_predicted$epistemic_uncertainty

          # This band is a delta-method approximation, not one of `predictions()`'s
          # transformed-endpoint columns, so it needs its own clipping here.
          if (isTRUE(clip_to_prior)) {
            df_predicted$ci_overall_upper = clip_to_prior_support(df_predicted$ci_overall_upper, df_predicted$parameter, self$prior_lower, self$prior_upper)
            df_predicted$ci_overall_lower = clip_to_prior_support(df_predicted$ci_overall_lower, df_predicted$parameter, self$prior_lower, self$prior_upper)
            df_predicted$ci_e_upper = clip_to_prior_support(df_predicted$ci_e_upper, df_predicted$parameter, self$prior_lower, self$prior_upper)
            df_predicted$ci_e_lower = clip_to_prior_support(df_predicted$ci_e_lower, df_predicted$parameter, self$prior_lower, self$prior_upper)
          }

          df_predicted$mean = df_predicted$predictive_mean
        }

        if (uncertainty_type == "conformal") {
          # The bounds are already on the original scale, and are asymmetric
          # around the mean under the `log` and `logit` scalings
          df_predicted$ci_overall_upper = df_predicted$overall_conformal_upper
          df_predicted$ci_overall_lower = df_predicted$overall_conformal_lower

          df_predicted$ci_e_upper = df_predicted$epistemic_conformal_upper
          df_predicted$ci_e_lower = df_predicted$epistemic_conformal_lower

          df_predicted$mean = df_predicted$predictive_mean
        }

        if (uncertainty_type == "joint conformal") {
          # Bounding box of the joint (Mahalanobis) ellipsoid, per parameter
          overall_box = joint_box_long(self$joint_predictions("overall"), self$theta_names,
                                       self$prior_lower, self$prior_upper, clip_to_prior)
          epistemic_box = joint_box_long(self$joint_predictions("epistemic"), self$theta_names,
                                         self$prior_lower, self$prior_upper, clip_to_prior)

          df_predicted$ci_overall_upper = overall_box$upper
          df_predicted$ci_overall_lower = overall_box$lower

          df_predicted$ci_e_upper = epistemic_box$upper
          df_predicted$ci_e_lower = epistemic_box$lower

          df_predicted$mean = df_predicted$predictive_mean
        }

        if (uncertainty_type == "posterior quantile") {
          df_predicted$ci_overall_upper = df_predicted$posterior_upper_ci
          df_predicted$ci_overall_lower = df_predicted$posterior_lower_ci

          df_predicted$ci_e_upper = as.numeric(NA)
          df_predicted$ci_e_lower = as.numeric(NA)

          df_predicted$mean = df_predicted$posterior_median
        }

        df_predicted$x = x_pos

        if (plot_type == "line") {
          p = ggplot2::ggplot(data = df_predicted, aes(x = x)) +
            geom_line(aes(x = x, y = mean), color = "black") +
            facet_wrap(~ parameter, scales = "free") +
            geom_ribbon(aes(x = x, ymin = ci_overall_lower, ymax = ci_overall_upper, fill = "Overall"), alpha = 0.3)

          if (isTRUE(epistemic_uncertainty)) {
            p = p +
              geom_ribbon(aes(x = x, ymin = ci_e_lower, ymax = ci_e_upper, fill = "Epistemic"), alpha = 0.3)
          }

          p = p +
            xlab("Summary statistics") + ylab("Predicted parameters") +
            scale_fill_manual(name = "Uncertainty", values = cols) +
            theme_bw()

          return(p)

        } else {
          if (plot_type == "errorbar") {
            p = ggplot2::ggplot(data = df_predicted, aes(x = x)) +
              facet_wrap(~ parameter, scales = "free") +
              geom_errorbar(aes(x = x, ymin = ci_overall_lower, ymax = ci_overall_upper, colour = "Overall"), alpha = 0.5)

            if (isTRUE(epistemic_uncertainty)) {
              p = p +
                geom_errorbar(aes(x = x, ymin = ci_e_lower, ymax = ci_e_upper, colour = "Epistemic"), alpha = 0.5)
            }

            p = p + geom_point(aes(x = x, y = mean), color = "black") +
              xlab("Summary statistics") + ylab("Predicted parameters") +
              scale_colour_manual(name = "Uncertainty", values = cols) +
              theme_bw()

            return(p)

          }
        }

      }

    },

    #' @description
    #' Plot the distributions of estimates and predictions
    #'
    #' @param sample Index of the sample to plot
    #' @param prior logical, whether to plot the prior underneath the posterior and prediction
    #' @param uncertainty_type The type of uncertainty to plot, whether `conformal` credible intervals (default),
    #' the `joint conformal` region (per-parameter bounding box of the joint Mahalanobis ellipsoid, see `joint_predictions()`), the `uncertainty` estimated (square root of the variance) or the `posterior quantile`, that are credible intervals
    #' computed on the distribution of posteriors.
    #' The `conformal` and `posterior quantile` bounds are obtained by transforming the interval endpoints back to the
    #' original scale, so they are exact under any scaling method. The `uncertainty` band is a symmetric `mean +/- sd`
    #' band built from a delta-method approximation of the standard deviation; under the non-linear `log` and `logit`
    #' scalings it is only a local linearisation. With `clip_to_prior = TRUE` (the default), all three bands are
    #' clipped to the parameter's prior support; see `predictions()`.
    #' @param epistemic_uncertainty logical. Whether to plot the epistemic uncertainty in addition to overall uncertainty.
    #' @param clip_to_prior logical (default `TRUE`). Whether the plotted bounds are clipped to
    #' the prior support (`self$prior_lower`/`self$prior_upper`). See `predictions()`. Applies to
    #' all three `uncertainty_type` values, including `uncertainty`, whose `mean +/- sd` band is
    #' not otherwise guaranteed to stay within that support.
    #'
    plot_posterior = function(sample = 1,
                              prior = TRUE,
                              uncertainty_type = "conformal",
                              epistemic_uncertainty = TRUE,
                              clip_to_prior = TRUE) {
      # Dim 1 is number of MC samples (predictions)
      # Dim 2 is number of observations
      # Dim 3 is parameters (mu + sigma)

      # `conformal` is the default, so a user who never asked for it would
      # otherwise get an empty plot: the conformal columns are all `NA` for
      # `tabnet-abc`, which does not support conformal prediction.
      if (self$method == "tabnet-abc" && uncertainty_type %in% c("conformal", "joint conformal")) {
        warning("Conformal prediction is not available for 'tabnet-abc'. ",
                "Plotting the 'posterior quantile' credible intervals instead.")
        uncertainty_type = "posterior quantile"
      }

      if (is.null(self$fitted)) {
        warning("The model has not been fitted.")
      } else {
        tidy_predictions = self$predictions(clip_to_prior = clip_to_prior)
        pal = RColorBrewer::brewer.pal(8, "Dark2")
        cols = c("Epistemic" = pal[3],"Overall" = pal[2])

        if (uncertainty_type == "uncertainty") {
          tidy_predictions$ci_upper = tidy_predictions$predictive_mean + tidy_predictions$overall_uncertainty
          tidy_predictions$ci_lower = tidy_predictions$predictive_mean - tidy_predictions$overall_uncertainty

          tidy_predictions$ci_e_upper = tidy_predictions$predictive_mean + tidy_predictions$epistemic_uncertainty
          tidy_predictions$ci_e_lower = tidy_predictions$predictive_mean - tidy_predictions$epistemic_uncertainty

          # This band is a delta-method approximation, not one of `predictions()`'s
          # transformed-endpoint columns, so it needs its own clipping here.
          if (isTRUE(clip_to_prior)) {
            tidy_predictions$ci_upper = clip_to_prior_support(tidy_predictions$ci_upper, tidy_predictions$parameter, self$prior_lower, self$prior_upper)
            tidy_predictions$ci_lower = clip_to_prior_support(tidy_predictions$ci_lower, tidy_predictions$parameter, self$prior_lower, self$prior_upper)
            tidy_predictions$ci_e_upper = clip_to_prior_support(tidy_predictions$ci_e_upper, tidy_predictions$parameter, self$prior_lower, self$prior_upper)
            tidy_predictions$ci_e_lower = clip_to_prior_support(tidy_predictions$ci_e_lower, tidy_predictions$parameter, self$prior_lower, self$prior_upper)
          }
        }

        if (uncertainty_type == "conformal") {
          # The bounds are already on the original scale, and are asymmetric
          # around the mean under the `log` and `logit` scalings
          tidy_predictions$ci_upper = tidy_predictions$overall_conformal_upper
          tidy_predictions$ci_lower = tidy_predictions$overall_conformal_lower

          tidy_predictions$ci_e_upper = tidy_predictions$epistemic_conformal_upper
          tidy_predictions$ci_e_lower = tidy_predictions$epistemic_conformal_lower
        }

        if (uncertainty_type == "joint conformal") {
          # Bounding box of the joint (Mahalanobis) ellipsoid, per parameter
          overall_box = joint_box_long(self$joint_predictions("overall"), self$theta_names,
                                       self$prior_lower, self$prior_upper, clip_to_prior)
          epistemic_box = joint_box_long(self$joint_predictions("epistemic"), self$theta_names,
                                         self$prior_lower, self$prior_upper, clip_to_prior)

          tidy_predictions$ci_upper = overall_box$upper
          tidy_predictions$ci_lower = overall_box$lower

          tidy_predictions$ci_e_upper = epistemic_box$upper
          tidy_predictions$ci_e_lower = epistemic_box$lower
        }

        if (uncertainty_type == "posterior quantile") {
          tidy_predictions$ci_upper = tidy_predictions$posterior_upper_ci
          tidy_predictions$ci_lower = tidy_predictions$posterior_lower_ci

          tidy_predictions$ci_e_upper = as.numeric(NA)
          tidy_predictions$ci_e_lower = as.numeric(NA)
        }

        tidy_predictions = tidy_predictions[tidy_predictions$sample == sample,]

        if (prior) {
          tidy_priors = data.frame(param = rep(colnames(self$theta), each = nrow(self$theta)),
                                   prior = as.numeric(unlist(self$theta)))
          colnames(tidy_priors)[1] = "parameter"

          p = ggplot() +
            ggplot2::geom_histogram(data = tidy_priors, aes(x = prior), color = "darkgrey", fill = "grey", alpha = 0.1) +
            facet_wrap(~ parameter)
        } else {
          p = ggplot2::ggplot()
        }

        if (self$method %in% c("tabnet-abc", "gaussian monte carlo dropout", "monte carlo dropout", "concrete dropout")) {
          posteriors = self$posterior_samples[,sample,]
          posteriors = as.data.frame(posteriors)
          posteriors = posteriors[,1:self$output_dim, drop = FALSE]
          colnames(posteriors) = self$theta_names

          # Back-transform predictions to original scale
          cat("Back-transform scaled posteriors with method:", self$scale_target,"\n")
          posteriors = scaler(posteriors,
                              self$target_summary,
                              method = self$scale_target,
                              type = "backward")
          posteriors$mc_sample = as.character(c(1:nrow(posteriors)))

          # output_names = unlist(lapply(c("mu", "sigma"), function(x) paste(colnames(theta), x, sep = "_")))

          tidy_df = posteriors %>% tidyr::gather(param, prediction, any_of(colnames(self$theta)))
          colnames(tidy_df)[2] = "parameter"

          p = p + ggplot2::geom_histogram(data = tidy_df, aes(x = prediction)) +
            facet_wrap(~ parameter)
        }

        p = p +
          geom_rect(data = tidy_predictions, aes(xmin = ci_e_lower, xmax = ci_e_upper, ymin = -Inf, ymax = Inf, colour = "Epistemic", fill = "Epistemic"), alpha = 0.1)

        if (isTRUE(epistemic_uncertainty)) {
          p = p +
            geom_vline(data = tidy_predictions, aes(xintercept = ci_e_lower, colour = "Epistemic")) +
            geom_vline(data = tidy_predictions, aes(xintercept = ci_e_upper, colour = "Epistemic"))
        }

        p = p +
          geom_vline(data = tidy_predictions, aes(xintercept = ci_lower, colour = "Overall")) +
          geom_vline(data = tidy_predictions, aes(xintercept = ci_upper, colour = "Overall")) +
          geom_vline(data = tidy_predictions, aes(xintercept = predictive_mean), colour = "black") +
          # geom_vline(data = tidy_predictions, aes(xintercept = ci_conformal_lower, colour = "Overall conformal")) +
          # geom_vline(data = tidy_predictions, aes(xintercept = ci_conformal_upper, colour = "Overall conformal")) +
          # geom_vline(data = tidy_predictions, aes(xintercept = ci_conformal_e_lower, colour = "Epistemic conformal")) +
          # geom_vline(data = tidy_predictions, aes(xintercept = ci_conformal_e_upper, colour = "Epistemic conformal")) +
          geom_rect(data = tidy_predictions, aes(xmin = ci_lower, xmax = ci_upper, ymin = -Inf, ymax = Inf, colour = "Overall", fill = "Overall"), alpha = 0.1) +
          # geom_rect(data = tidy_predictions, aes(xmin = ci_conformal_lower, xmax = ci_conformal_upper, ymin = -Inf, ymax = Inf, colour = "Overall conformal", fill = "Overall conformal"), alpha = 0.1) +
          # geom_rect(data = tidy_predictions, aes(xmin = ci_conformal_e_lower, xmax = ci_conformal_e_upper, ymin = -Inf, ymax = Inf, colour = "Epistemic conformal", fill = "Epistemic conformal"), alpha = 0.1) +
          facet_wrap(~ parameter, scales = "free") +
          scale_colour_manual(name = "Uncertainty", values = cols) +
          scale_fill_manual(name = "Uncertainty", values = cols) +
          xlab("Value") + ylab("Count") +
          ggtitle(uncertainty_type) +
          theme_bw() +
          theme(legend.position = "right")

        p
      }

    },

    #' @description
    #' Draw random samples from the posterior distribution
    #'
    #' @details
    #'
    #' For every observed sample, `n` values are drawn per parameter from a
    #' normal distribution centred on the predictive mean, with the overall
    #' (aleatoric + epistemic) uncertainty as standard deviation.
    #'
    #' The draws are made in the scaled space the network was trained in, then
    #' transformed back one draw at a time. As the scaling is monotone, the
    #' draws respect the support implied by `scale_target`, in the same way as
    #' the credible intervals returned by `predictions()`.
    #'
    #' @param n the number of samples to draw from posterior
    #' @param seed a custom seed for drawing parameters
    #'
    #' @returns Returns a list with one `data.frame` per observed sample, of `n`
    #' rows and one column per parameter, on the original parameter scale
    #'
    draw_from_posterior = function(n = 1, seed = NA) {
      if(is.na(seed)) {set.seed(self$seed)} else {set.seed(seed)}

      if (is.null(self$fitted)) {
        warning("The model has not been fitted. NULL returned.")
        return(NULL)
      }

      # One row per observed sample and one column per parameter, in the scaled
      # space. `overall_uncertainty` is a standard deviation for every method.
      mu = as.matrix(self$predictive_mean)
      sigma = as.matrix(self$overall_uncertainty)

      samples = lapply(seq_len(self$n_obs), function(i) {
        draws = vapply(seq_len(self$output_dim),
                       function(j) rnorm(n, mean = mu[i, j], sd = sigma[i, j]),
                       numeric(n))
        draws = as.data.frame(matrix(draws, nrow = n, ncol = self$output_dim))
        colnames(draws) = colnames(self$theta)

        scaler(draws,
               self$target_summary,
               method = self$scale_target,
               type = "backward")
      })

      names(samples) = paste0("sample_", seq_len(self$n_obs))

      return(samples)
    },

    #' @description
    #' Compute cross-validation metrics by comparing ground truth
    #' and predictions on unseen pseudo-observed data (i.e. simulations)
    #'
    #' Metrics:
    #' * `n` number of cross-validation samples
    #' * `mae` mean absolute error
    #' * `mse` mean squared error
    #' * `rmse` root mean squared error
    #' * `nmae` normalized mean absolute error
    #' * `cor` Spearman correlation coefficient
    #' * `cov` covariance
    #' * `mean_epistemic_interval` mean epistemic conformal credible interval
    #' * `mean_overall_interval` mean overall conformal credible interval
    #'
    #'
    #' @param cross_validation_param the parameters in unseen simulations on which to compute cross-validation (if `cross_validation_data` is not provided, the function returns the `cross_validation_predictions` already computed)
    #' @param cross_validation_sumstats the summary statistics of unseen simulations on which to compute cross-validation (if `cross_validation_data` is not provided, the function returns the `cross_validation_predictions` already computed)
    #'
    #' @returns Returns metrics computed on the cross-validation dataset
    #'
    cross_validation = function(cross_validation_param = NULL,
                                cross_validation_sumstats = NULL) {
      set.seed(self$seed)

      # If no data is provided, just return results with existing predictions
      if (!is.null(cross_validation_param) & !is.null(cross_validation_sumstats)) {

        self$cross_validation_data$param = as_tibble(cross_validation_param)
        self$cross_validation_data$sumstats = as_tibble(cross_validation_sumstats)

        tmp = self$clone(deep = TRUE)
        tmp$predict(cross_validation_sumstats)
        self$cross_validation_predictions = tmp$predictions()
        rm(tmp)
      }

      tidy_param = self$cross_validation_data$param %>%
        pivot_longer(colnames(self$cross_validation_data$param),
                     names_to = "parameter",
                     values_to = "true_value") %>%
        arrange(.data$parameter)

      metrics = cross_val(tidy_param,
                          self$cross_validation_predictions)

      return(metrics)
    },

    #' @description
    #' Plot the cross-validation scatter plot
    #'
    plot_cross_validation = function() {

      pal = RColorBrewer::brewer.pal(8, "Dark2")
      cols = c("Epistemic" = pal[3],"Overall" = pal[2])

      tidy_param = self$cross_validation_data$param %>%
        pivot_longer(colnames(self$cross_validation_data$param),
                     names_to = "parameter",
                     values_to = "true_value") %>%
        arrange(.data$parameter)

      pred = self$cross_validation_predictions
      pred$true_value = tidy_param$true_value

      # The conformal columns are all `NA` for `tabnet-abc`, which does not
      # support conformal prediction, so fall back to the posterior quantiles
      # rather than drawing empty error bars.
      if (self$method == "tabnet-abc") {
        warning("Conformal prediction is not available for 'tabnet-abc'. ",
                "Plotting the 'posterior quantile' credible intervals instead.")

        pred$ci_overall_upper = pred$posterior_upper_ci
        pred$ci_overall_lower = pred$posterior_lower_ci

        pred$ci_e_upper = pred$posterior_upper_ci
        pred$ci_e_lower = pred$posterior_lower_ci
      } else {
        pred$ci_overall_upper = pred$overall_conformal_upper
        pred$ci_overall_lower = pred$overall_conformal_lower

        pred$ci_e_upper = pred$epistemic_conformal_upper
        pred$ci_e_lower = pred$epistemic_conformal_lower
      }


      # Sort and index observations
      # pred = pred %>%
      #   group_by(.data$param) %>%
      #   arrange(.data$true_value, .by_group = TRUE)
      #
      # pred$idx = 1:nrow(pred)

      ggplot2::ggplot(data = pred, aes(x = true_value)) +
        facet_wrap(~ parameter, scales = "free") +
        geom_errorbar(aes(x = true_value, ymin = ci_overall_lower, ymax = ci_overall_upper, colour = "Overall"), alpha = 0.3) +
        geom_errorbar(aes(x = true_value, ymin = ci_e_lower, ymax = ci_e_upper, colour = "Epistemic"), alpha = 0.3) +
        geom_point(aes(x = true_value, y = predictive_mean), color = "black", alpha = 0.2) +
        xlab("Expected") + ylab("Predicted") +
        scale_colour_manual(name = "Uncertainty", values = cols) +
        theme_bw()

    }
  )
)




