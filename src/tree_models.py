"""Small exact numeric CART trees and bootstrap-aggregated forests."""
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class _Node:
    value: object
    feature: int = -1
    threshold: float = 0.0
    left: object = None
    right: object = None


def _matrix(X, expected=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.shape[1] or (expected is not None and X.shape[1] != expected):
        raise ValueError("X must be a 2-D matrix with the expected number of features")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite numeric features")
    return X


def _fit_data(X, y, classification):
    X = _matrix(X)
    y = np.asarray(y, dtype=None if classification else float)
    if not len(X) or y.shape != (len(X),):
        raise ValueError("X and y need equal nonzero lengths and y must be one-dimensional")
    if (not classification or y.dtype.kind in "fc") and not np.isfinite(y).all():
        raise ValueError("y must not contain NaN or infinity")
    return X, y


def _feature_count(spec, p):
    if spec is None:
        return p
    if spec == "sqrt":
        return max(1, int(np.sqrt(p)))
    if spec == "log2":
        return max(1, int(np.log2(p)))
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool) and 1 <= spec <= p:
        return int(spec)
    if isinstance(spec, (float, np.floating)) and 0 < spec <= 1:
        return max(1, int(spec * p))
    raise ValueError("max_features must be None, sqrt, log2, a valid count or fraction")


def _integer(value, name, minimum):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


class _Tree:
    _classification = False

    def __init__(self, max_depth=None, min_samples_leaf=1, random_state=None, max_features=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.max_features = max_features

    def fit(self, X, y):
        X, y = _fit_data(X, y, self._classification)
        if self.max_depth is not None:
            _integer(self.max_depth, "max_depth", 0)
        _integer(self.min_samples_leaf, "min_samples_leaf", 1)
        self.n_features_in_ = X.shape[1]
        nfeatures = _feature_count(self.max_features, self.n_features_in_)
        rng = np.random.default_rng(self.random_state)
        if self._classification:
            self.classes_, y = np.unique(y, return_inverse=True)
            nclasses = len(self.classes_)
            indicator = np.eye(nclasses, dtype=float)[y]

        def split_node(rows, depth):
            target = y[rows]
            n = len(rows)
            if self._classification:
                value = np.bincount(target, minlength=nclasses) / n
            else:
                value = target.mean()
            node = _Node(value)
            if (
                n < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)
                or np.all(target == target[0])
            ):
                return node

            leaf = self.min_samples_leaf
            features = (
                np.arange(self.n_features_in_)
                if nfeatures == self.n_features_in_
                else np.sort(rng.choice(self.n_features_in_, nfeatures, replace=False))
            )
            best = None
            best_gain = -np.inf
            for feature in features:
                order = rows[np.argsort(X[rows, feature], kind="stable")]
                values = X[order, feature]
                cuts = np.flatnonzero(values[1:] > values[:-1]) + 1
                cuts = cuts[(cuts >= leaf) & (cuts <= n - leaf)]
                if not len(cuts):
                    continue
                if self._classification:
                    cumulative = np.cumsum(indicator[order], axis=0)
                    left = cumulative[cuts - 1]
                    right = cumulative[-1] - left
                    # Weighted Gini improvement; terms independent of the cut cancel.
                    gain = np.maximum(0, np.sum(left**2, axis=1) / cuts
                                      + np.sum(right**2, axis=1) / (n - cuts)
                                      - np.sum(cumulative[-1]**2) / n)
                else:
                    # Between-child sum of squares equals the reduction in SSE.
                    sums = np.cumsum(y[order] - value)
                    left_mean = sums[cuts - 1] / cuts
                    right_mean = (sums[-1] - sums[cuts - 1]) / (n - cuts)
                    gain = (cuts * (n - cuts) / n) * (left_mean - right_mean)**2
                i = int(np.argmax(gain))
                # A zero-gain split can reveal an interaction at the next depth.
                if gain[i] > best_gain:
                    best_gain = gain[i]
                    j = cuts[i]
                    lo, hi = values[j - 1], values[j]
                    mid = lo / 2 + hi / 2
                    best = int(feature), float(mid if lo <= mid < hi else lo), order, j
            if best is not None:
                node.feature, node.threshold, order, j = best
                node.left = split_node(order[:j], depth + 1)
                node.right = split_node(order[j:], depth + 1)
            return node

        self.root_ = split_node(np.arange(len(X)), 0)
        return self

    def _values(self, X):
        if not hasattr(self, "root_"):
            raise ValueError("fit must be called before predicting")
        X = _matrix(X, self.n_features_in_)
        shape = (len(X), len(self.classes_)) if self._classification else (len(X),)
        result = np.empty(shape)
        for i, row in enumerate(X):
            node = self.root_
            while node.feature != -1:
                node = node.left if row[node.feature] <= node.threshold else node.right
            result[i] = node.value
        return result

    def predict(self, X):
        return self._values(X)


class TreeRegressor(_Tree):
    """Greedy CART regression tree minimizing squared-error impurity."""


class TreeClassifier(_Tree):
    """Greedy CART classification tree minimizing Gini impurity."""

    _classification = True

    def predict_proba(self, X):
        return self._values(X)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class _Forest:
    _classification = False
    _tree_cls = TreeRegressor

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1,
                 random_state=None, max_features=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.max_features = max_features

    def fit(self, X, y):
        X, y = _fit_data(X, y, self._classification)
        _integer(self.n_estimators, "n_estimators", 1)
        self.n_features_in_ = X.shape[1]
        features = _feature_count(self.max_features, self.n_features_in_)
        if self._classification:
            self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)
        trees = []
        for _ in range(self.n_estimators):
            sample = rng.integers(len(X), size=len(X))
            seed = int(rng.integers(0, np.iinfo(np.int64).max))
            tree = self._tree_cls(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                  random_state=seed, max_features=features)
            trees.append(tree.fit(X[sample], y[sample]))
        self.estimators_ = trees
        return self

    def _matrix_for_predict(self, X):
        if not hasattr(self, "estimators_"):
            raise ValueError("fit must be called before predicting")
        return _matrix(X, self.n_features_in_)

    def predict(self, X):
        X = self._matrix_for_predict(X)
        result = np.zeros(len(X))
        for tree in self.estimators_:
            result += tree.predict(X)
        return result / len(self.estimators_)


class ForestRegressor(_Forest):
    """Random forest regression using means of bootstrapped CART trees."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1,
                 random_state=None, max_features=1.0):
        super().__init__(n_estimators, max_depth, min_samples_leaf, random_state, max_features)


class ForestClassifier(_Forest):
    """Random forest classification using mean leaf probabilities."""

    _classification = True
    _tree_cls = TreeClassifier

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1,
                 random_state=None, max_features="sqrt"):
        super().__init__(n_estimators, max_depth, min_samples_leaf, random_state, max_features)

    def predict_proba(self, X):
        X = self._matrix_for_predict(X)
        result = np.zeros((len(X), len(self.classes_)))
        for tree in self.estimators_:
            # Bootstrap samples can omit a rare class entirely.
            cols = np.searchsorted(self.classes_, tree.classes_)
            result[:, cols] += tree.predict_proba(X)
        return result / len(self.estimators_)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
