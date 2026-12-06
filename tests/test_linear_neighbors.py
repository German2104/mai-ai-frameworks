"""Deterministic independent tests of the native NumPy estimators."""
import unittest
import numpy as np

from src.linear_neighbors import KNNClassifier, KNNRegressor, LinearRegressor, LogisticClassifier


class LearningEstimatorTests(unittest.TestCase):
    def test_knn_vs_independent_brute_force(self):
        rng = np.random.default_rng(407)
        train = rng.normal(size=(50, 4))
        labels = rng.integers(0, 4, len(train))
        targets = rng.normal(size=(len(train), 2))
        query = rng.normal(size=(17, 4))
        plain = KNNClassifier(7).fit(train, labels)
        weighted = KNNRegressor(7, "distance").fit(train, targets)
        for i, row in enumerate(query):
            neighbor = sorted(
                range(len(train)),
                key=lambda j: sum((float(a) - float(b)) ** 2 for a, b in zip(train[j], row)),
            )[:7]
            expected = [sum(labels[j] == c for j in neighbor) / 7 for c in plain.classes_]
            np.testing.assert_allclose(plain.predict_proba([row])[0], expected)
            weights = [1 / sum((float(a) - float(b)) ** 2 for a, b in zip(train[j], row)) ** 0.5
                       for j in neighbor]
            np.testing.assert_allclose(weighted.predict([row])[0],
                                       np.average(targets[neighbor], weights=weights, axis=0))

    def test_knn_zero_and_tie_rules(self):
        x = [[0], [0], [1], [-1]]
        p = KNNClassifier(4, "distance").fit(x, ["B", "C", "A", "A"])
        np.testing.assert_allclose(p.predict_proba([[0]]), [[0, 0.5, 0.5]])
        self.assertEqual(p.predict([[0]]).tolist(), ["B"])
        self.assertEqual(KNNRegressor(1).fit([[1], [-1]], [2, 9]).predict([[0]]).tolist(), [2])
        np.testing.assert_allclose(KNNRegressor(3, "distance").fit(x, [4, 6, 9, 20]).predict([[0]]), [5])

    def test_linear_exact_and_ridge_objective(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(50, 3))
        w = np.array([1.5, -3.0, 5.0])
        y = x @ w + 2
        native = LinearRegressor().fit(x, y)
        np.testing.assert_allclose(native.predict(x), y, atol=1e-11)
        self.assertAlmostEqual(native.intercept_, 2, places=10)
        # Reference ridge solution, independent of production augmented solver.
        xc = x - x.mean(axis=0)
        expected = np.linalg.solve(xc.T @ xc + 2 * len(x) * np.eye(3), xc.T @ (y - y.mean()))
        ridge = LinearRegressor(l2=2).fit(x, y)
        np.testing.assert_allclose(ridge.coef_, expected)
        self.assertAlmostEqual(ridge.predict(x).mean(), y.mean())
        singular = LinearRegressor().fit([[0, 0], [1, 1], [2, 2]], [[1, 2], [2, 4], [3, 6]])
        np.testing.assert_allclose(singular.predict([[4, 4]]), [[5, 10]])

    def test_logistic_multiclass_and_loss(self):
        centers = np.array([[-5, -3], [5, -3], [0, 4]])
        rng = np.random.default_rng(81)
        y = np.repeat(["left", "right", "top"], 20)
        x = np.repeat(centers, 20, axis=0) + rng.normal(0, 0.3, size=(60, 2))
        fit = LogisticClassifier().fit(x, y)
        self.assertEqual(fit.predict(centers).tolist(), ["left", "right", "top"])
        p = fit.predict_proba(x)
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertTrue((np.diff(fit.loss_history_) <= 0).all())
        self.assertLess(fit.loss_history_[-1], fit.loss_history_[0] / 5)

    def test_logistic_binary_large_initial_logits_and_empty_prediction(self):
        x = [[-10000], [-1000], [1000], [10000]]
        y = [0, 0, 1, 1]
        p = LogisticClassifier(learning_rate=50).fit(x, y)
        np.testing.assert_array_equal(p.predict(x), y)
        np.testing.assert_allclose(p.predict_proba(x).sum(axis=1), 1)
        self.assertEqual(p.predict_proba(np.empty((0, 1))).shape, (0, 2))
        self.assertEqual(KNNClassifier(1).fit(x, y).predict(np.empty((0, 1))).shape, (0,))

    def test_validation(self):
        for model in (KNNClassifier(), KNNRegressor(), LinearRegressor(), LogisticClassifier()):
            with self.assertRaises(ValueError):
                model.predict([[1]])
            with self.assertRaises(ValueError):
                model.fit([[np.nan]], [1])
        with self.assertRaises(ValueError):
            KNNClassifier(2).fit([[0]], [0])
        with self.assertRaises(ValueError):
            LogisticClassifier().fit([[0], [1]], [0, 0])
        with self.assertRaises(ValueError):
            LinearRegressor(l2=-1)
        fit = LinearRegressor().fit([[0], [2]], [0, 1])
        with self.assertRaises(ValueError):
            fit.predict([[1, 2]])


if __name__ == "__main__":
    unittest.main()
