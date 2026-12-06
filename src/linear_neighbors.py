"""Small, deterministic NumPy estimators for supervised learning labs."""
from numbers import Integral
import numpy as np


def _features(x, n_features=None):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.shape[1] or (n_features is None and not len(x)):
        raise ValueError("X must be a non-empty two-dimensional training matrix")
    if n_features is not None and x.shape[1] != n_features:
        raise ValueError("X has a different number of features than at fit")
    if not np.all(np.isfinite(x)):
        raise ValueError("X must contain only finite values")
    return x


def _target(y, n, *, numeric=False, multiple=False):
    y = np.asarray(y, dtype=float if numeric else None)
    if y.ndim not in ((1, 2) if multiple else (1,)) or len(y) != n:
        raise ValueError("y must have one label/target row per sample")
    if (numeric or y.dtype.kind in "fc") and not np.all(np.isfinite(y)):
        raise ValueError("y must contain finite targets")
    if y.ndim == 2 and not y.shape[1]:
        raise ValueError("y has no outputs")
    return y


def _l2(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError("l2 must be finite and nonnegative")
    return value


class _Estimator:
    def _checked_x(self, x):
        if not hasattr(self, "n_features_in_"):
            raise ValueError("estimator must be fitted before prediction")
        return _features(x, self.n_features_in_)


class _Neighbors(_Estimator):
    def __init__(self, n_neighbors=5, weights="uniform"):
        if (isinstance(n_neighbors, (bool, np.bool_))
                or not isinstance(n_neighbors, Integral) or n_neighbors < 1):
            raise ValueError("n_neighbors must be a positive integer")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights

    def _fit_features(self, x):
        if self.n_neighbors > len(x):
            raise ValueError("n_neighbors exceeds number of training samples")
        self._x = x.copy()
        self.n_features_in_ = x.shape[1]

    def _neighbors(self, x):
        x = self._checked_x(x)
        for row in x:
            # Direct Euclidean norm avoids subtracting large, nearly equal dot products.
            with np.errstate(over="ignore", invalid="ignore"):
                diff = self._x - row
                dist = np.hypot.reduce(diff, axis=1)
            if not np.all(np.isfinite(dist)):
                raise ValueError("distances overflowed; scale the input features")
            # A stable sort breaks tied distances by training-row order.
            idx = np.argsort(dist, kind="stable")[: self.n_neighbors]
            w = np.ones(len(idx))
            if self.weights == "distance":
                d = dist[idx]
                if d[0] == 0:
                    w = (d == 0).astype(float)
                else:
                    # Inverse-distance up to an irrelevant constant; stays ≤1.
                    w = d[0] / d
            yield idx, w / w.sum()


class KNNClassifier(_Neighbors):
    def fit(self, x, y):
        x = _features(x)
        y = _target(y, len(x))
        classes, encoded = np.unique(y, return_inverse=True)
        self._fit_features(x)
        self.classes_, self._y = classes, encoded
        return self

    def predict_proba(self, x):
        x = self._checked_x(x)
        out = np.zeros((len(x), len(self.classes_)))
        for i, (idx, w) in enumerate(self._neighbors(x)):
            out[i] = np.bincount(self._y[idx], weights=w, minlength=len(self.classes_))
        return out

    def predict(self, x):
        probabilities = self.predict_proba(x)
        return self.classes_[probabilities.argmax(axis=1)]


class KNNRegressor(_Neighbors):
    def fit(self, x, y):
        x = _features(x)
        y = _target(y, len(x), numeric=True, multiple=True)
        self._fit_features(x)
        self._y = y.copy()
        return self

    def predict(self, x):
        x = self._checked_x(x)
        out = np.empty((len(x),) + self._y.shape[1:])
        for i, (idx, w) in enumerate(self._neighbors(x)):
            out[i] = w @ self._y[idx]
        return out


class LinearRegressor(_Estimator):
    """Least squares; optional ridge term on coefficients, not on intercept."""
    def __init__(self, l2=0):
        self.l2 = _l2(l2)

    def fit(self, x, y):
        x = _features(x)
        y = _target(y, len(x), numeric=True, multiple=True)
        x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
        xc, yc = x - x_mean, y - y_mean
        if self.l2:
            # Augmented least squares avoids squaring the condition number.
            xc = np.vstack((xc, np.sqrt(len(x) * self.l2) * np.eye(x.shape[1])))
            yc = np.concatenate((yc, np.zeros((x.shape[1],) + y.shape[1:])))
        w, *_ = np.linalg.lstsq(xc, yc, rcond=None)
        self._w = w
        self.coef_ = w.T.copy()
        self.intercept_ = y_mean - x_mean @ w
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, x):
        return self._checked_x(x) @ self._w + self.intercept_


def _softmax(logits):
    t = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(t)
    return exp / exp.sum(axis=1, keepdims=True)


class LogisticClassifier(_Estimator):
    """Multinomial logistic regression with stable softmax and backtracking."""
    def __init__(self, l2=0.01, learning_rate=0.15, max_iter=600):
        self.l2 = _l2(l2)
        self.learning_rate = float(learning_rate)
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if (not isinstance(max_iter, Integral) or isinstance(max_iter, (bool, np.bool_))
                or max_iter < 1):
            raise ValueError("max_iter must be a positive integer")
        self.max_iter = int(max_iter)

    def fit(self, x, y):
        x = _features(x)
        y = _target(y, len(x))
        classes, enc = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("logistic regression requires at least two classes")
        n, features = x.shape
        row = np.arange(n)
        w = np.zeros((features, len(classes)))
        b = np.zeros(len(classes))

        def objective(weights, bias):
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                z = x @ weights + bias
                t = z - z.max(axis=1, keepdims=True)
                p = np.exp(t)
                normalizer = p.sum(axis=1, keepdims=True)
                loss = (np.log(normalizer[:, 0]) - t[row, enc]).mean()
                if self.l2:
                    loss += 0.5 * self.l2 * np.square(weights).sum()
                return loss, p / normalizer

        loss, probs = objective(w, b)
        self.loss_history_ = [float(loss)]
        step = self.learning_rate
        for _ in range(self.max_iter):
            error = probs.copy()
            error[row, enc] -= 1.0
            grad = (x.T @ error) / n + self.l2 * w
            db = error.mean(axis=0)
            grad_norm = np.sum(grad * grad) + db @ db
            if not np.isfinite(grad_norm):
                raise ValueError("gradient overflowed; scale the input features")
            if grad_norm <= 1e-14:
                break
            for _ in range(60):
                nw, nb = w - step * grad, b - step * db
                candidate_loss, candidate_probs = objective(nw, nb)
                if candidate_loss <= loss - 1e-4 * step * grad_norm:
                    break
                step *= 0.5
            else:
                break
            w, b, probs = nw, nb, candidate_probs
            self.loss_history_.append(float(candidate_loss))
            if loss - candidate_loss <= 1e-11 * max(1.0, abs(loss)):
                break
            loss = candidate_loss
            step = min(self.learning_rate, step * 1.2)
        self.classes_, self._w, self.intercept_ = classes, w, b
        self.coef_, self.n_features_in_ = w.T.copy(), features
        self.n_iter_ = len(self.loss_history_) - 1
        return self

    def predict_proba(self, x):
        logits = self._checked_x(x) @ self._w + self.intercept_
        if not np.all(np.isfinite(logits)):
            raise ValueError("logits overflowed; scale the input features")
        return _softmax(logits)

    def predict(self, x):
        probabilities = self.predict_proba(x)
        return self.classes_[probabilities.argmax(axis=1)]
