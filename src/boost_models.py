"""Squared-error and binary log-loss gradient boosting with NumPy/CART."""
from numbers import Real

import numpy as np

from .tree_models import TreeRegressor, _fit_data, _integer, _matrix


def _sigmoid(logits):
    # Each branch computes exp of a non-positive argument.
    return np.exp(-np.logaddexp(0.0, -logits))


class _Boost:
    _classification = False

    def __init__(self, n_estimators=30, max_depth=2, learning_rate=0.1,
                 min_samples_leaf=3, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _setup_target(self, y):
        return y, float(y.mean()), None

    def _residuals(self, y, raw):
        return y - raw

    def _loss(self, y, raw):
        return float(np.mean((y - raw) ** 2))

    def fit(self, X, y):
        """Fit an additive sum of trees to successive negative gradients."""
        X, y = _fit_data(X, y, self._classification)
        _integer(self.n_estimators, "n_estimators", 1)
        if self.max_depth is not None:
            _integer(self.max_depth, "max_depth", 0)
        _integer(self.min_samples_leaf, "min_samples_leaf", 1)
        rate = self.learning_rate
        if isinstance(rate, bool) or not isinstance(rate, Real) or not np.isfinite(rate) or not 0 < rate <= 1:
            raise ValueError("learning_rate must belong to (0, 1]")
        rng = np.random.default_rng(self.random_state)
        target, initial, classes = self._setup_target(y)
        raw = np.full(len(X), initial, dtype=float)
        scores = [self._loss(target, raw)]
        trees = []
        for _ in range(self.n_estimators):
            tree = TreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(np.iinfo(np.int64).max)),
            ).fit(X, self._residuals(target, raw))
            raw += rate * tree.predict(X)
            scores.append(self._loss(target, raw))
            trees.append(tree)
        self.n_features_in_ = X.shape[1]
        self.init_prediction_ = initial
        self.learning_rate_ = float(rate)
        self.estimators_ = trees
        # Include the intercept-only loss as stage zero.
        self.training_loss_ = np.asarray(scores)
        if classes is not None:
            self.classes_ = classes
        return self

    def _raw_prediction(self, X):
        if not hasattr(self, "estimators_"):
            raise ValueError("fit must be called before predicting")
        X = _matrix(X, self.n_features_in_)
        raw = np.full(len(X), self.init_prediction_, dtype=float)
        for tree in self.estimators_:
            raw += self.learning_rate_ * tree.predict(X)
        return raw


class BoostRegressor(_Boost):
    """Gradient boosting for squared loss, initialized to the target mean."""

    def predict(self, X):
        return self._raw_prediction(X)


class BoostClassifier(_Boost):
    """Binary logistic gradient boosting, initialized to prior log-odds."""

    _classification = True

    def _setup_target(self, y):
        classes, labels = np.unique(y, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("BoostClassifier requires exactly two classes")
        labels = labels.astype(float)
        positive = labels.mean()
        initial = float(np.log(positive) - np.log1p(-positive))
        return labels, initial, classes

    def _residuals(self, y, raw):
        return y - _sigmoid(raw)

    def _loss(self, y, raw):
        # log(1+exp(-s*F)), with binary sign s and a stable softplus.
        return float(np.mean(np.logaddexp(0.0, np.where(y == 1, -raw, raw))))

    def predict_proba(self, X):
        """Probability columns are in the same order as classes_."""
        positive = _sigmoid(self._raw_prediction(X))
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
