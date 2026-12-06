import unittest

import numpy as np

from src.tree_models import ForestClassifier, ForestRegressor, TreeClassifier, TreeRegressor


class TreeModelsTest(unittest.TestCase):
    def test_classifier_stump_ties_and_probabilities(self):
        X = np.arange(6).reshape(-1, 1)
        y = ['apple', 'apple', 'banana', 'banana', 'cherry', 'cherry']
        tree = TreeClassifier(max_depth=1, random_state=42).fit(X, y)
        self.assertEqual(tree.root_.feature, 0)
        self.assertEqual(tree.root_.threshold, 1.5)
        np.testing.assert_allclose(tree.predict_proba([[0], [5]]), [[1, 0, 0], [0, .5, .5]])
        np.testing.assert_array_equal(tree.predict([[0], [5]]), ['apple', 'banana'])

    def test_regression_impurity_and_minimum_leaf(self):
        X = np.array([[0], [1], [2], [3], [4], [5]])
        y = np.array([0, 1, 2, 13, 14, 15]) + 1e12
        tree = TreeRegressor(max_depth=1, min_samples_leaf=3).fit(X, y)
        self.assertEqual(tree.root_.threshold, 2.5)
        np.testing.assert_array_equal(tree.predict(X) - 1e12, [1, 1, 1, 14, 14, 14])
        stump = TreeRegressor(min_samples_leaf=4).fit(X, y)
        np.testing.assert_array_equal(stump.predict(X) - 1e12, np.repeat(7.5, 6))

    def test_zero_gain_split_can_reveal_interactions(self):
        X = [[0, 0], [0, 1], [1, 0], [1, 1]]
        target = [0, 1, 1, 0]
        tree = TreeClassifier(max_depth=2).fit(X, target)
        np.testing.assert_array_equal(tree.predict(X), target)

    def test_adjacent_floats_and_duplicates(self):
        x = float(np.nextafter(1., 2.))
        X = [[1.], [1.], [x], [x]]
        tree = TreeClassifier().fit(X, [0, 0, 1, 1])
        self.assertEqual(tree.root_.threshold, 1.)
        np.testing.assert_array_equal(tree.predict(X), [0, 0, 1, 1])

    def test_forest_bags_class_probabilities_in_global_order(self):
        X = np.arange(50).reshape(-1, 1)
        y = ['common']*49 + ['rare']
        params = dict(n_estimators=17, max_depth=0, random_state=3)
        forest = ForestClassifier(**params).fit(X, y)
        self.assertTrue(any(len(tree.classes_) == 1 for tree in forest.estimators_))
        self.assertTrue(any(len(tree.classes_) == 2 for tree in forest.estimators_))
        probability = forest.predict_proba(X)
        np.testing.assert_allclose(probability.sum(axis=1), 1)
        self.assertGreater(probability[0, 1], 0)
        repeated = ForestClassifier(**params).fit(X, y)
        np.testing.assert_array_equal(probability, repeated.predict_proba(X))
        self.assertEqual(forest.predict(np.empty((0, 1))).shape, (0,))

    def test_forest_per_node_sampling_and_regression(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(300, 7))
        target = 3 * X[:, 0] + X[:, 1]
        params = dict(n_estimators=23, max_depth=8, random_state=4, min_samples_leaf=2)
        restricted = ForestRegressor(max_features=1, **params).fit(X[:235], target[:235])
        def features(node):
            return set() if node.feature < 0 else {node.feature} | features(node.left) | features(node.right)
        self.assertTrue(any(len(features(tree.root_)) > 1 for tree in restricted.estimators_))
        full = ForestRegressor(max_features=1.0, **params).fit(X[:235], target[:235])
        predictions = full.predict(X[235:])
        self.assertLess(np.mean((predictions - target[235:])**2), 1.2)
        self.assertFalse(np.array_equal(predictions, restricted.predict(X[235:])))

    def test_input_guardrails(self):
        for model in (TreeClassifier(), ForestRegressor()):
            with self.assertRaises(ValueError):
                model.predict([[1.]])
            with self.assertRaises(ValueError):
                model.fit([[np.nan]], [0])
            with self.assertRaises(ValueError):
                model.fit([[1.]], [])
        with self.assertRaises(ValueError):
            ForestClassifier(n_estimators=0).fit([[1.]], [0])
        with self.assertRaises(ValueError):
            TreeRegressor(max_depth=-1).fit([[1.]], [0])


if __name__ == '__main__':
    unittest.main()
