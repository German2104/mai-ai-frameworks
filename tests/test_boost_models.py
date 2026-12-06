import unittest

import numpy as np

from src.boost_models import BoostClassifier, BoostRegressor


class GradientBoostingTests(unittest.TestCase):
    def setUp(self):
        self.X = np.linspace(-2.5, 2.5, 120)[:, None]

    def test_regression_improves_training_and_predicts_holdout(self):
        target = np.sin(self.X[:, 0]) + 0.35 * self.X[:, 0]
        model = BoostRegressor()
        self.assertIs(model.fit(self.X[::2], target[::2]), model)
        predicted = model.predict(self.X[1::2])
        naive = np.mean((target[1::2] - target[::2].mean()) ** 2)
        self.assertLess(np.mean((predicted - target[1::2]) ** 2), 0.12 * naive)
        self.assertEqual(len(model.estimators_), 30)
        self.assertEqual(len(model.training_loss_), 31)
        self.assertTrue(np.all(np.diff(model.training_loss_) <= 1e-12))

    def test_classifier_gradient_probas_class_order_and_loss(self):
        labels = np.where(np.abs(self.X[:, 0]) > 0.85, "out", "in")
        model = BoostClassifier(n_estimators=45, learning_rate=0.4).fit(self.X[::2], labels[::2])
        probability = model.predict_proba(self.X[1::2])
        np.testing.assert_array_equal(model.classes_, ["in", "out"])
        np.testing.assert_allclose(probability.sum(axis=1), 1.0)
        self.assertTrue(np.all((0 <= probability) & (probability <= 1)))
        self.assertGreater(np.mean(model.predict(self.X[1::2]) == labels[1::2]), 0.95)
        self.assertLess(model.training_loss_[-1], model.training_loss_[0])
        self.assertTrue(np.all(np.diff(model.training_loss_) <= 1e-12))

    def test_intercept_only_for_constant_feature(self):
        X = np.ones((7, 1))
        y = np.array([0, 0, 0, 0, 1, 1, 1])
        model = BoostClassifier().fit(X, y)
        np.testing.assert_allclose(model.predict_proba(X)[:, 1], 3 / 7)
        np.testing.assert_array_equal(model.predict(X), np.zeros(7))

    def test_rejects_unsupported_labels_and_invalid_inputs(self):
        small = self.X[:6]
        for y in ([1] * 6, [0, 1, 2, 0, 1, 2]):
            with self.assertRaisesRegex(ValueError, "exactly two"):
                BoostClassifier().fit(small, y)
        with self.assertRaisesRegex(ValueError, "fit must"):
            BoostRegressor().predict(small)
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            BoostRegressor(learning_rate=0).fit(small, np.arange(6))
        model = BoostRegressor().fit(small, np.arange(6))
        with self.assertRaisesRegex(ValueError, "expected number"):
            model.predict(np.zeros((3, 2)))
        self.assertEqual(model.predict(np.zeros((0, 1))).shape, (0,))
