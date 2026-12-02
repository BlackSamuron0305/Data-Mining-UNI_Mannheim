"""Dropped: the improved search on the paper's settings. No gain: the paper's best setting was never beaten.

The search itself stayed (tune.py --space wide); this is the XGBoost progress report only it used.
"""
REPORT_EVERY = 50     # rounds between two reports to the tuner
PRUNE_WARMUP = 300    # rounds before the tuner may stop a trial: slow learning rates start behind


def reporter(report):
    """An XGBoost callback that tells the tuner the best held-out log loss so far, every REPORT_EVERY rounds."""
    from xgboost.callback import TrainingCallback

    class Report(TrainingCallback):
        def __init__(self):
            super().__init__()
            self.best = None

        def after_iteration(self, model, epoch, evals_log):
            loss = evals_log["validation_0"]["logloss"][-1]
            if self.best is None or loss < self.best:
                self.best = loss
            if (epoch + 1) % REPORT_EVERY == 0:
                report(epoch + 1, self.best)
            return False

    return Report()


# xgboost/train.py passed callbacks=[reporter(report)] to XGBClassifier when the tuner gave a report function, and
# removed it again after the fit (m.set_params(callbacks=None)); tune.py's MedianPruner waited PRUNE_WARMUP rounds.
