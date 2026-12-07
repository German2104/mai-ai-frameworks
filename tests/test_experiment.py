"""Only synthetic tests: no actual student registry or external data needed."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.experiment import LABS, SEED, TASKS, VARIANTS, run_lab, save_results, split_indices


ROOT = Path(__file__).resolve().parents[1]


def synthetic(task):
    random = np.random.default_rng(981)
    X = random.normal(size=(90, 6))
    X[:, 0] *= 30
    X[:, -1] = 1  # exercise zero-variance train-fold scaling
    names = [f"x{i}" for i in range(X.shape[1])]
    if task == "classification":
        groups = np.repeat(np.arange(30), 3)
        return X, ((groups % 3) != 0).astype(int), names, groups
    return X, X[:, 1] * 3 - X[:, 2] * 1.5 + random.normal(size=len(X)) * 0.1, names, None


class ExperimentTests(unittest.TestCase):
    def test_seeded_holdout_and_cv_group_disjointness(self):
        for task in TASKS:
            X, y, _, _ = synthetic(task)
            groups = np.repeat(np.arange(30), 3)
            t, h, folds, _ = split_indices(task, X, y, groups, SEED)
            result = split_indices(task, X, y, groups, SEED)
            np.testing.assert_array_equal(t, result[0])
            np.testing.assert_array_equal(h, result[1])
            self.assertFalse(set(groups[t]) & set(groups[h]))
            validation_seen = []
            for tr, val in folds:
                self.assertFalse(set(groups[t[tr]]) & set(groups[t[val]]))
                self.assertFalse(set(h) & (set(t[tr]) | set(t[val])))
                validation_seen.extend(t[val])
            self.assertEqual(sorted(validation_seen), sorted(t))

    def test_all_labs_execute_both_tasks_keep_the_holdout_and_roundtrip_json(self):
        same_split = {}
        for lab in LABS:
            with self.subTest(lab=lab):
                result = run_lab(lab, data_loader=synthetic)
                self.assertEqual(set(result["tasks"]), set(TASKS))
                for task, stage in result["tasks"].items():
                    split = stage["split"]
                    self.assertEqual(same_split.setdefault(task, split), split)
                    y = synthetic(task)[1][split["test_indices"]]
                    self.assertEqual(set(stage["variants"]), set(VARIANTS))
                    for variant in stage["variants"].values():
                        np.testing.assert_array_equal(y, variant["y_true"])
                        self.assertEqual(len(y), len(variant["y_pred"]))
                        self.assertTrue(all(math.isfinite(x) for x in variant["metrics"].values()))
                        self.assertGreaterEqual(variant["fit_seconds"], 0)
                        self.assertGreaterEqual(variant["predict_seconds"], 0)
                        if task == "classification":
                            self.assertEqual(len(y), len(variant["probabilities"]))
                            self.assertTrue(all(0 <= p <= 1 for p in variant["probabilities"]))
                        else:
                            np.testing.assert_allclose(y - variant["y_pred"], variant["residuals"])
                    for engine in ("sklearn", "original"):
                        diff = stage["hypothesis"][engine]
                        self.assertAlmostEqual(diff["treatment_minus_control"],
                                               np.mean(diff["fold_deltas"]))
                        tuning = stage["variants"][f"{engine}_tuned"]["tuning"]
                        candidate_scores = [row["mean"] for row in tuning["trials"]]
                        optimal = max if task == "classification" else min
                        self.assertEqual(candidate_scores[tuning["best_trial"]], optimal(candidate_scores))
                with tempfile.TemporaryDirectory() as directory:
                    path = save_results(result, Path(directory) / "nested" / "lab.json")
                    self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)

    def test_tuning_and_hypotheses_cannot_see_holdout_features(self):
        clean = run_lab("knn", tasks=("classification",), data_loader=synthetic)["tasks"]["classification"]
        heldout = clean["split"]["test_indices"]

        def poisoned(task):
            X, y, names, groups = synthetic(task)
            X[heldout] += np.arange(1, X.shape[1] + 1) * 1e6
            return X, y, names, groups

        changed = run_lab("knn", tasks=("classification",), data_loader=poisoned)["tasks"]["classification"]
        self.assertEqual(clean["split"], changed["split"])
        self.assertEqual(clean["hypothesis"], changed["hypothesis"])
        for engine in ("sklearn", "original"):
            key = f"{engine}_tuned"
            self.assertEqual(clean["variants"][key]["tuning"], changed["variants"][key]["tuning"])

    def test_module_entrypoint_help(self):
        result = subprocess.run([sys.executable, "-m", "src.experiment", "--help"], cwd=ROOT,
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("knn,linear,tree,forest,boost", result.stdout)


if __name__ == "__main__":
    unittest.main()
