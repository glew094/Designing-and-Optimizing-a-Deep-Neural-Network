# Predicting Cell Growth Rates with a Neural Network

This project designs and optimizes a fully connected neural network that predicts three key quantities of a bioprocess: the specific growth rate (SGR), the specific death rate (SDR) and the specific production rate (SPR). The predictions are based on seven process variables: temperature, pH, glucose, glutamine, lactate, ammonia and viable cell density. The program automatically optimizes the hyperparameters with a two-stage random search using cross-validation, evaluates the final model on an isolated test set, measures the influence of each hyperparameter and compares the network with a polynomial regression.

## Highlights

- Designed a fully connected neural network (PyTorch) with a scikit-learn-style interface for multi-output regression on bioprocess data.
- Optimized the hyperparameters with a two-stage random search (65 combinations evaluated out of 3,200 possible), parallelized across CPU cores and resumable after interruption.
- Evaluated model robustness with 4-fold cross-validation, a 3-fold sensitivity study of every hyperparameter and a test set never used during optimization (mean NRMSE of 0.386 and mean R² of 0.755).
- Compared the neural network with an optimized ridge polynomial regression in terms of accuracy and training time.
- Structured a reproducible workflow that saves every result as CSV/Markdown tables and regenerates the figures without retraining.

## Environment

- Python 3.14.7
- joblib 1.6.0
- matplotlib 3.11.2
- numpy 2.5.3
- pandas 3.0.6
- scikit-learn 1.9.1
- torch 2.13.0

## Code Design

The program is launched with `python main.py`. Three options are available: `--mode` (`dev` or `full`), `--fresh` (deletes previous results) and `--figures-only` (redraws the figures from the saved tables). The adjustable parameters are grouped in `src/constants.py`, the functions in `src/functions.py` and the model in `src/classes.py`.

### Configuration and Reproducibility

`main.py` reads the run mode (`dev` to quickly check that the code works, `full` for the final results) and loads the matching settings: fraction of the data used, number of folds, number of epochs and number of combinations tested. 
The random seeds of `random`, `numpy` and `torch` are fixed. The results of each mode are written to separate folders (`tables/<mode>` and `figures/<mode>`), which prevents a quick test from being mixed with the final results. This stage guarantees that two runs give the same results and that every number in the report is traceable.

### Data Loading and Splitting

`load_initial_conditions()` reads the CSV file, checks that the 10 expected columns are present and removes incomplete rows. 
`prepare_xy()` builds the matrix of the 7 input variables and the matrix of the 3 targets, optionally on a random subset of the data (`dev` mode). `split_train_test()` then sets 20% of the data aside. This test set is used only once, at the end, to measure performance on data the model has never seen. 
The whole hyperparameter search uses the training set only, which prevents information leakage.

### The Neural Network 

The class exposes `fit` and `predict`, like a scikit-learn model. Inside `fit`, the data are first split into a training set and an internal validation set (20%). Two separate `StandardScaler` objects, fitted on the training data only, standardize the inputs and the outputs. 
Standardizing the outputs is essential: the three targets have very different orders of magnitude (from 0.003 to more than 50), and without it the MSE loss would be dominated by the production rate. 
The network is built dynamically (linear layers and a choice of activation function: `relu`, `leakyrelu`, `tanh` or `sigmoid`) with a linear output layer because this is a regression problem. The optimizer is AdamW, which applies weight decay (`weight_decay`) in a decoupled way. 
At each epoch, the training and validation losses are recorded in `history_`; the weights from the epoch with the lowest validation loss are kept and restored at the end. This acts like early stopping and limits overfitting. `predict` standardizes the inputs, computes the output and converts it back to the original scale.

### Evaluation Metrics

The RMSE is computed for each target, in the units of that target. Because the three targets do not share the same units, the NRMSE is also used: the RMSE divided by the interquartile range (P75 − P25) of the measured values. This choice makes errors comparable across targets and less sensitive to extreme values than normalizing by the range. 
The mean of the three NRMSE values is the single criterion used to compare configurations. R² is added for the test set.

### Two-Stage Hyperparameter Search

`sample_configs()` randomly draws combinations, without replacement, from the full grid of 3,200 combinations, which is too large for an exhaustive search. 
In stage 1, 60 combinations are evaluated with 150 epochs and 3 folds. In stage 2, the 5 best are re-evaluated with 400 epochs and 5 folds, for a more reliable estimate of their performance. `run_search()` writes each result to a CSV file as soon as it is computed and skips combinations that were already evaluated, so an interrupted search can resume. 
The folds run in parallel with `joblib`, each process using a single `torch` thread. The best combination of stage 2 is selected.

### Final Model and Test-Set Evaluation

`final_fit_and_evaluate()` trains the model with the optimal hyperparameters on the whole training set (600 epochs), then scores it once on the test set. The metrics (RMSE, NRMSE, R²), the predictions, the learning curve and the selected hyperparameters are saved as tables. 
`predict_new_conditions()` then uses this model to predict the three rates for the conditions listed in `NEW_CONDITIONS`, which is the real-world use of the model.

### Analyses of the Optimal Network

`cv_optimal()` performs a 4-fold cross-validation of the optimal network and saves the mean and standard deviation of the RMSE and NRMSE for each target, together with the loss history of each fold. 
It also checks whether the best epoch falls within the last 10% of training, which would indicate that more epochs are needed. 
`run_sensitivity()` varies one hyperparameter at a time around the optimum (5 values each, 3-fold cross-validation): architectures are ordered by number of trainable parameters, and extended value ladders guarantee neighbors on both sides of the optimum. This study shows which hyperparameters really matter.

### Polynomial Baseline Model

`run_polynomial()` builds a `StandardScaler → PolynomialFeatures → Ridge` pipeline and searches for the best (degree, `alpha`) pair using the same folds as the network, for a fair comparison. 
The model is then evaluated on the same test set. `build_model_comparison()` gathers the errors and training times of both models in a single table. This baseline makes it possible to judge whether the complexity of a neural network is justified.

### Tables and Figures

All intermediate results are saved as CSV (for plotting) and Markdown (for the report). `make_all_figures()` reads only these tables to produce the seven figures of the `figures` folder, so they can be modified without rerunning the computations. Finally, `print_summary()` prints a readable summary of the results to the console.

## Analysis

The dataset contains about 25,600 samples: 20,480 for training and cross-validation, and 5,120 for testing. All the tables cited are in `tables/full/` and all the figures are in `figures/full/`.

### Optimal Hyperparameters and Justification

| Hyperparameter | Optimal value |
|---|---|
| `hidden_layers` | (128, 64, 32) |
| `activation` | sigmoid |
| `learning_rate` | 0.003 |
| `batch_size` | 128 |
| `weight_decay` | 0.01 |

The optimal network has 11,459 trainable parameters. The selection criterion was the lowest mean NRMSE (averaged over the three targets) in the stage-2 cross-validation (5 folds, 400 epochs), where this combination scored 0.3808 ± 0.0043. The justification for each choice is as follows.

The (128, 64, 32) architecture offers the best compromise between expressiveness and parsimony. The smaller networks (64, 64) and (64, 64, 64) give very close NRMSE values (0.3836 and 0.3822), while the larger networks (128, 128, 128) and (256, 256, 256) do no better (0.3838 and 0.3850) despite having 3× to 12× more parameters. The optimum therefore lies around 10,000 parameters; beyond that, the extra capacity is not justified by the data.

The sigmoid activation is the best (0.3832 versus 0.3950 for tanh, 0.3904 for relu and 0.3902 for leakyrelu). This is an interesting result because sigmoid is generally considered suboptimal due to vanishing gradients, but here the network has only three hidden layers, so vanishing gradients are less of a concern.

A learning rate of 0.003 offers the best compromise between convergence and speed. The lower values (0.0003 and 0.001) give a marginally better NRMSE (0.3824 and 0.3814) but with much later best epochs (597 and 477 versus 172), so they are slow to converge: the 0.0003 run had not finished converging within the 600 epochs. The higher values (0.01 and 0.03) degrade performance (0.3881 and 0.3919).

A batch size of 128 offers a good speed/stability compromise. The effect on accuracy is very small (NRMSE between 0.3817 and 0.3846 across the five values tested), but larger batches train faster (32 s and 27 s versus 40 s).

A weight decay of 0.01 is optimal: moderate regularization performs as well as or marginally better than weaker regularization, whereas excessive regularization strongly degrades the model (NRMSE of 0.3954 at 0.1 and 0.5988 at 1.0, which is 56% higher than the optimum).

### Search Space and Distribution of Trials

| Hyperparameter | Levels | Values |
|---|---|---|
| `hidden_layers` | 8 | (16, 16), (32, 32), (64, 64), (32, 16, 8), (64, 32, 16), (128, 64, 32), (64, 64, 64), (128, 128, 128) |
| `activation` | 4 | relu, leakyrelu, tanh, sigmoid |
| `learning_rate` | 5 | 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 |
| `batch_size` | 4 | 16, 32, 64, 128 |
| `weight_decay` | 5 | 0, 1e-4, 1e-3, 1e-2, 1e-1 |

The full grid contains 8 × 4 × 5 × 4 × 5 = 3,200 combinations. An exhaustive search with 3 folds and 150 epochs would have taken about 50 times longer than the computation actually performed. We therefore evaluated **60 randomly drawn combinations in stage 1 (1.9% of the grid)**, then **5 finalists in stage 2, for a total of 65 combinations** (205 networks trained, counting folds; see [`search_space.md`](tables/full/search_space.md)). 
Random sampling explores more distinct values of each hyperparameter than a grid of the same size, which is an advantage when the error depends mainly on a few hyperparameters.

The levels were distributed according to the expected influence of each hyperparameter:

- **`learning_rate` (5 levels, from 1e-4 to 1e-2, in half-decade steps).** It is usually the most sensitive setting and its effect spans several orders of magnitude, hence a fine logarithmic spacing. The bounds cover the usual values with AdamW.
- **`weight_decay` (5 levels, from 0 to 0.1).** The value 0 serves as the unregularized reference; the others are spaced by decades.
- **`hidden_layers` (8 levels).** The architecture sets the capacity of the model, from 451 to about 34,000 parameters. We combined networks with 2 and 3 layers, wide or narrow, with decreasing or constant shapes, so as not to test a single family.
- **`activation` (4 levels).** These are the 4 implemented functions, since their training behaviors are very different (saturating or not).
- **`batch_size` (4 levels, from 16 to 128).** Its effect is generally more modest and mostly tied to computational cost. Small batches slow training considerably (a batch of 16 takes about three times longer than a batch of 128).

The bounds were chosen so that the extreme values would be clearly suboptimal or slow. The results show, however, that the optimal learning rate and batch size are near the center of the range, while the sensitivity study (which goes beyond this range) reveals that smaller or larger values give equivalent results.

### Number of Epochs

The number of epochs depends on the stage: 150 in stage 1, 400 in stage 2, and 600 for the final model, the cross-validation of the optimal network and the sensitivity study. Because the weights from the epoch with the lowest validation loss are restored, training for too long does not degrade the model: it only costs computation time. The sufficiency criterion is therefore that the best epoch is well before the last one and that the validation loss has stopped decreasing.

Figure 1 shows that this criterion is met in all 4 folds of the optimal network's cross-validation. The best epochs are 159, 123, 157 and 263, far from the limit of 600. After that point the training loss keeps decreasing slowly while the validation loss rises slightly: this is the onset of overfitting, which restoring the best epoch neutralizes. The final model shows the same behavior (best epoch: 169; at epoch 600 the training loss is 0.208 versus 0.243 for validation, whereas validation was 0.232 at the best epoch; Figure 2).

![Training and validation loss curves for the 4 folds](figures/full/cv_loss_curves.png)

*Figure 1. Training and validation losses (MSE on standardized targets) per epoch for each fold of the 4-fold cross-validation. The dashed line marks the best epoch.*

![Learning curve of the final model](figures/full/learning_curve.png)

*Figure 2. Learning curve of the final model trained on the whole training set.*

For the optimal network, 400 epochs would have been enough. We kept 600 epochs because other hyperparameter values, compared in the sensitivity study, converge much more slowly: with a learning rate of 3e-4 the mean best epoch is 597, and 477 with 1e-3. A smaller number of epochs would have penalized these values and biased the comparison. Conversely, stage 1 uses only 150 epochs to keep the search fast, which may penalize combinations with a small learning rate (combinations at 1e-4 have the highest mean error of the search, 0.417, partly for this reason). Stage 2, with 400 epochs, partly corrects this bias for the finalists.

### 4-Fold Cross-Validation of the Optimal Network

| Target | RMSE (mean ± std) | NRMSE (mean ± std) |
|---|---|---|
| Specific growth rate [d⁻¹] | 0.02602 ± 0.00022 | 0.390 ± 0.004 |
| Specific death rate [d⁻¹] | 0.003252 ± 0.000025 | 0.290 ± 0.013 |
| Specific production rate [pg cell⁻¹ d⁻¹] | 2.441 ± 0.037 | 0.459 ± 0.008 |
| Mean of targets | — | 0.379 ± 0.006 |

The standard deviations between folds are small (less than 5% of the mean for the NRMSE), so performance does not depend strongly on how the data are split. The death rate is the best-predicted target and the production rate is the worst-predicted. Per-fold details are in [`cv_optimal_summary.md`](tables/full/cv_optimal_summary.md).

### Test-Set Performance

| Target | RMSE | NRMSE | R² |
|---|---|---|---|
| Specific growth rate | 0.02605 | 0.395 | 0.764 |
| Specific death rate | 0.003249 | 0.295 | 0.837 |
| Specific production rate | 2.456 | 0.468 | 0.664 |
| Mean | — | 0.386 | 0.755 |

The test-set values are very close to those of the cross-validation (mean NRMSE of 0.386 versus 0.379), which indicates that the selection procedure did not overfit the training data. The parity plots (Figure 3) confirm that the death rate follows the diagonal well. For the growth rate and especially the production rate, the scatter increases with the value, the model underestimates the highest values (for example, measured production rates of about 40 are predicted around 35) and predicts non-zero positive values where the measurement is close to zero. This behavior suggests substantial, non-uniform noise in the data, which limits the achievable accuracy.

![Parity plots on the test set](figures/full/parity_plots.png)

*Figure 3. Predicted versus measured values on the test set. The black line is the perfect diagonal.*

![Test-set NRMSE by target](figures/full/test_nrmse_by_target.png)

*Figure 4. Test-set NRMSE for each target and on average.*

To illustrate how the model is used, the conditions in `NEW_CONDITIONS` (37 °C, pH 7.1, glucose 20 mM, glutamine 3 mM, lactate 10 mM, ammonia 2 mM, 2 × 10⁶ cells/mL) give a growth rate of 0.189 d⁻¹, a death rate of 0.0281 d⁻¹ and a production rate of 11.9 pg cell⁻¹ d⁻¹.

### Influence of Each Hyperparameter

In this study a single hyperparameter varies at a time while the others stay at their optimal values. Cross-validation uses 3 folds and 600 epochs. The values are mean NRMSE (averaged over the three targets); the standard deviation between folds is 0.002 to 0.004 unless stated otherwise, and details are in [`sensitivity_results.md`](tables/full/sensitivity_results.md). The reference optimum gives 0.3832 ± 0.0020.

![Sensitivity to hyperparameters](figures/full/sensitivity_hyperparameters.png)

*Figure 5. Cross-validation NRMSE (3 folds) as a function of each hyperparameter. The thin lines show the three targets, the black line the mean ± standard deviation, and the dashed line the optimum. The vertical scale is logarithmic.*

**`hidden_layers`.**

| Architecture | Parameters | NRMSE | Best epoch |
|---|---|---|---|
| (64, 64) — less complex | 4,867 | 0.3836 | 232 |
| (64, 64, 64) — less complex | 9,027 | 0.3822 | 275 |
| **(128, 64, 32) — optimal** | 11,459 | **0.3832** | 172 |
| (128, 128, 128) — more complex | 34,435 | 0.3838 | 130 |
| (256, 256, 256) — more complex | 134,403 | 0.3850 | 68 |

The architecture has very little influence: the range of errors (0.382 to 0.385) is comparable to the standard deviation between folds. Multiplying the number of parameters by 30 does not improve the error, which indicates that the limit comes from the data (noise) rather than from the capacity of the model. Larger networks reach their best epoch earlier (68 versus 275) and cost more (75 s versus 32 s of fitting time), so they offer no advantage.

**`activation`.**

| Activation | NRMSE | Best epoch |
|---|---|---|
| **sigmoid — optimal** | **0.3832** | 172 |
| tanh | 0.3950 | 31 |
| relu | 0.3904 | 18 |
| leakyrelu | 0.3902 | 25 |

This is the clearest effect after excessive regularization, with an advantage of 0.007 to 0.012 for `sigmoid`, or roughly two to three standard deviations. A plausible explanation, which we did not test directly, is that `sigmoid` produces smoother functions that are better suited to noisy data, whereas `relu`, `leakyrelu` and `tanh` reach their best epoch after only 18 to 31 epochs and then overfit the noise. The difference is most visible for the production and growth rates.

**`learning_rate`.**

| Learning rate | NRMSE | Best epoch |
|---|---|---|
| 0.0003 — lower | 0.3824 | 597 |
| 0.001 — lower | 0.3814 | 477 |
| **0.003 — optimal** | **0.3832** | 172 |
| 0.01 — greater | 0.3881 | 46 |
| 0.03 — greater | 0.3919 | 106 |

The lower values are slightly better (0.3814 for 0.001), but the difference is comparable to the standard deviation. In contrast, greater values degrade the error, especially for the death rate (from 0.295 to 0.307), and the standard deviation rises to 0.0058 at 0.03 (less stable training). 
With 3e-4, the best epoch (597) touches the limit of 600: this model has probably not finished converging, which suggests that the optimal value lies between 3e-4 and 3e-3 depending on the epoch budget.

**`batch_size`.**

| Batch size | NRMSE | Best epoch | Fit time (s) |
|---|---|---|---|
| 32 — lower | 0.3845 | 64 | 90.8 |
| 64 — lower | 0.3846 | 112 | 55.9 |
| **128 — optimal** | **0.3832** | 172 | 39.9 |
| 256 — greater | 0.3823 | 261 | 32.1 |
| 512 — greater | 0.3817 | 394 | 26.5 |

The error varies by less than 0.003 over the whole range, so batch size has no significant effect on accuracy. It does, however, have a large effect on cost: a batch of 32 takes more than three times as long as a batch of 512, because larger batches make better use of vectorized computation. Larger batches do, however, need more epochs to converge (394 for 512).

**`weight_decay`.**

| Weight decay | NRMSE | Best epoch |
|---|---|---|
| 0.0001 — lower | 0.3839 | 115 |
| 0.001 — lower | 0.3838 | 135 |
| **0.01 — optimal** | **0.3832** | 172 |
| 0.1 — greater | 0.3954 | 436 |
| 1.0 — greater | 0.5988 | 22 |

Between 1e-4 and 1e-2 the error is stable. Beyond that it degrades clearly: 0.1 costs about 0.012 and 1.0 makes performance collapse (NRMSE of 0.599) because the network is then too constrained to fit the data (underfitting). This hyperparameter therefore matters mainly for avoiding values that are too large.

**Summary.** Four of the five hyperparameters (architecture, learning rate in the 3e-4 to 3e-3 range, batch size, and weight decay at or below 0.01) have an effect smaller than or comparable to the standard deviation between folds. Only the choice of activation, excessive weight decay and an excessively high learning rate produce clear differences. For several hyperparameters the differences concern computation time and the number of epochs required rather than accuracy.

### Next Steps With More Computational Power

Because the error is almost insensitive to most hyperparameters (and very different models plateau around an NRMSE of 0.38), further hyperparameter search would probably bring only a small gain. The most promising next steps would be:

1. **Repeat the evaluations with several random seeds.** Many of the observed differences are smaller than the standard deviation; repetitions would separate them and measure the noise due to initialization.
2. **Refine the search around the optimal region.** Explore learning rates from 3e-4 to 3e-3 more finely with more than 600 epochs, batch sizes from 128 to 512 and a weight decay between 1e-3 and 3e-2, with more combinations or Bayesian optimization rather than 60 out of 3,200.
3. **Regularize better.** Add explicit early stopping, dropout, a learning-rate scheduler and an ensemble of several networks, because the overfitting observed after epochs 150 to 260 is the main source of variance.
4. **Improve the data representation.** Viable cell density spans several orders of magnitude, so a logarithmic transformation might help; many growth and production values are close to zero, which suggests modeling separately whether production occurs before predicting its level. Variables derived from the process (for example, ratios between nutrients and cell density) could also help.
5. **Account for uncertainty.** Since the scatter increases with the predicted value (Figure 3), a loss function that accounts for a varying variance would give more reliable predictions at high values.

### Comparison With Polynomial Regression

The baseline is a `StandardScaler → PolynomialFeatures → Ridge` pipeline whose degree (1 to 5) and regularization strength `alpha` (1e-3 to 10) are optimized by 4-fold cross-validation, using the same folds as the network (25 combinations, 100 models trained; see [`poly_search.md`](tables/full/poly_search.md)). The selected values are a degree of 5 and an `alpha` of 10 (792 terms; see [`poly_best.md`](tables/full/poly_best.md)). 
Of the two, only the degree matters: for a given degree, all five values of `alpha` give practically identical errors, because the 20,480-sample training set makes the ridge penalty negligible. 
The degree, however, is at the upper edge of the grid and the error is still decreasing (mean cross-validation NRMSE of 0.602, 0.489, 0.435, 0.401 and 0.391 for degrees 1 to 5), so a higher degree might improve the polynomial model somewhat, although the gain from degree 4 to 5 (0.010) is already small. This slightly favors the neural network in the comparison below.

| Target | Model | CV NRMSE (mean ± std) | Test NRMSE |
|---|---|---|---|
| Growth rate | Neural network | 0.390 ± 0.004 | 0.395 |
| Growth rate | Polynomial (ridge) | 0.399 ± 0.002 | 0.402 |
| Death rate | Neural network | 0.290 ± 0.013 | 0.295 |
| Death rate | Polynomial (ridge) | 0.293 ± 0.012 | 0.299 |
| Production rate | Neural network | 0.459 ± 0.008 | 0.468 |
| Production rate | Polynomial (ridge) | 0.481 ± 0.009 | 0.487 |

![Comparison of the neural network and polynomial regression](figures/full/model_comparison.png)

*Figure 6. NRMSE in 4-fold cross-validation (left) and on the test set (right) for both models.*

**Accuracy.** The neural network is better in all six comparisons (cross-validation and test, for each target), but the advantage is small: 1 to 5% lower error. For the growth and production rates, the cross-validation gap represents about two to three standard deviations, so it is probably real but modest; for the death rate, the gap (0.290 versus 0.293) is far smaller than the standard deviation (0.012) and the two models are equivalent. The degree-5 polynomial is therefore almost as accurate as the network, which is consistent with both models reaching the noise level of the data.

**Training time.**

| Model | Hyperparameter tuning | Models trained | Final fit |
|---|---|---|---|
| Neural network | 1,682 s (≈ 28 min) | 205 | 49 s |
| Polynomial (ridge) | 6.6 s | 100 | 0.27 s |

The neural network takes on the order of a minute for one training run and about half an hour for hyperparameter tuning, whereas the polynomial model takes on the order of a second (roughly 250 times faster for tuning and 180 times faster for the final fit). The network's cross-validation is also parallelized across several cores, whereas the polynomial search runs on a single one.

## Conclusion
The neural network offers a small but consistent accuracy gain, at the price of roughly two orders of magnitude more computation time. For uses where every percent of error matters (for example, predictive process control), it remains preferable. For a first assessment, or for a calculation repeated very often, polynomial regression is an excellent compromise.
