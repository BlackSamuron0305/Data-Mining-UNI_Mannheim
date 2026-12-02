"""Dropped: isotonic calibration for naive Bayes, SVM and forest. Better log loss, but its ties cost PR-AUC."""
from sklearn.isotonic import IsotonicRegression

# All three reserved 20 % of the fitting games for the calibration (common.calibration_split); the forest took the
# games its refit cap left out instead. The network keeps the same step: common.calibrate.


def isotonic(scores, y):
    """A step function from the model's scores (probabilities, or the SVM's margins) to blunder rates."""
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(scores, y)

# naive_bayes:   fitted = common.calibrate(fitted, train, cal)
# svm:           p = isotonic(margins_cal, y_cal).predict(margins)   instead of the Platt sigmoid
# random_forest: fitted = common.calibrate(fitted, part, cal), cal = games outside the refit's 5M moves
