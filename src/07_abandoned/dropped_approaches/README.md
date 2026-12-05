# Dropped approaches

What we tried and did not keep, laid out like `src/`. Nothing here is imported by a step, a script or a test, except
that `src.pipeline` draws the random selection as the yardstick of step 1's comparison. Step 4's changes were
decided on the held-out games against their own reference (`src/04_data_mining/analysis/decide.py`); the
results are in `data/05_evaluation/stratified/decisions.md` (on our server too).

| Step | Approach | File | Why dropped |
| --- | --- | --- | --- |
| 1 | Random selection | `01_selection/random_sampling/` | Test games off the month's blunder rate in 8.6 % of the buckets; the stratified selection in none |
| 2 | PCA | `02_preprocessing/pca/` | Lowered logistic regression at every size; plain naive Bayes stayed below our tuned one |
| 4 | Improved search on the paper's settings | `04_data_mining/tuning/improved_search.py` | No gain (0.0000): the paper's search had converged, its best setting was never beaten |
| 4 | Refit at half the rate, counts checked at refit size | `04_data_mining/tuning/refit_options.py` | No gain (log loss −0.00004 at most): tuned settings carried over to all moves |
| 4 | XGBoost: gamma, leaf-step cap, L1, leaf-wise growth | `04_data_mining/xgboost/wider_settings.py` | No effect (PR-AUC +0.0001, interval across 0): with lambda tuned, nothing left to curb |
| 4 | Monotone constraints, both boosting models | `04_data_mining/boosting/monotone.py` | Worse (PR-AUC −0.003): a direction true on average does not hold in every split |
| 4 | Decision tree: entropy, minimum gain, shrinkage, pruning | `04_data_mining/decision_tree/wider_settings.py` | Worse (PR-AUC −0.016): a leaf cap tuned on 1M moves underfit 16.65M |
| 4 | Averaged ensemble | `04_data_mining/ensemble/mean.py` | Worse than the stack: equal weights for members that are not equally good |
| 4 | Logistic regression: quantile scaling | `04_data_mining/logistic_regression/quantile_scaling.py` | Worse (PR-AUC −0.005): ranks flatten the long tails a linear model reads |
| 4 | Logistic regression: elastic net | `04_data_mining/logistic_regression/elastic_net.py` | No effect: the search chose no L1 at all; 33 features leave nothing to prune |
| 4 | Naive Bayes: binned inputs | `04_data_mining/naive_bayes/discretised.py` | Probabilities pushed to 0 and 1 (log loss +1.07), though it ranked better |
| 4 | Naive Bayes: forward feature selection | `04_data_mining/naive_bayes/forward_selection.py` | Worse (PR-AUC −0.017): the 8 features kept lost more than independence cost |
| 4 | Isotonic calibration for naive Bayes, SVM, forest | `04_data_mining/calibration/isotonic.py` | PR-AUC −0.002 to −0.005: its steps tie moves; for the network it helped only in the stratified run |

Where their runs are (stratified run, on our server too): in
`data/04_data_mining/stratified/dropped/<method>/<name>/` (`*_search`, `*_v2`, `*_mono`, `monotone/`,
`decision_tree/engine_wide`, `ensemble/mean`), one folder deeper than the other runs so that the validation does not
score them, and in the normal run folders (`logistic_regression/engine_elastic`, `engine_quantile` and their
reference `engine_linear`, `naive_bayes/engine_discrete`, `engine_selection`, `engine_calibrated`,
`svm/engine_isotonic`, `random_forest/engine_wide_calibrated`, `xgboost/engine_wide`). The PCA results are in
`02_preprocessing/pca/results/`.
