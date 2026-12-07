"""Offline experiments; run from the repository root: python -m src.experiment."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import inspect
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import sklearn
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, StratifiedGroupKFold,
                                     StratifiedKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from .boost_models import BoostClassifier, BoostRegressor
from .linear_neighbors import KNNClassifier, KNNRegressor, LinearRegressor as OwnLinear, LogisticClassifier
from .tree_models import ForestClassifier, ForestRegressor, TreeClassifier, TreeRegressor


LABS = ("knn", "linear", "tree", "forest", "boost")
TASKS = ("classification", "regression")
SEED = 42
VARIANTS = ("sklearn_default", "sklearn_tuned", "original_default", "original_tuned")


class _ScaledOriginal:
    """Minimal train-only population-standardization wrapper for NumPy estimators."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std > 0, std, 1.0)
        self.model.fit(self.transform(X), y)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_

    @property
    def classes_(self):
        return self.model.classes_

    def predict(self, X):
        return self.model.predict(self.transform(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self.transform(X))


@dataclass(frozen=True)
class Configuration:
    family: type
    params: dict
    scale: bool = False

    def create(self):
        model = self.family(**self.params)
        if not self.scale:
            return model
        if hasattr(model, "get_params"):
            return Pipeline([("scale", StandardScaler()), ("model", model)])
        return _ScaledOriginal(model)

    def describe(self):
        model = self.family(**self.params)
        if hasattr(model, "get_params"):
            params = model.get_params(deep=False)
        else:
            params = {name: item.default
                      for name, item in inspect.signature(self.family).parameters.items()
                      if item.default is not inspect.Parameter.empty}
            params.update(self.params)
        return {"estimator": self.family.__name__, "scale": self.scale, "params": params}


@dataclass(frozen=True)
class Plan:
    standard: Configuration
    candidates: tuple[Configuration, ...]
    hypothesis: str
    control: Configuration
    treatment: Configuration


def plan(lab: str, task: str, original: bool, seed: int) -> Plan:
    cl = task == "classification"
    if lab == "knn":
        factory = ((KNNClassifier if cl else KNNRegressor) if original
                   else (KNeighborsClassifier if cl else KNeighborsRegressor))
        standard = Configuration(factory, {}, True)
        grid = tuple(Configuration(factory, {"n_neighbors": k, "weights": w}, True)
                     for k, w in [(3, "uniform"), (5, "uniform"), (9, "distance"), (15, "distance")])
        return Plan(standard, grid, "Стандартизация признаков меняет качество kNN.",
                    Configuration(factory, {}, False), standard)
    if lab == "linear":
        if cl:
            if original:
                factory, base = LogisticClassifier, {}
                options = [{"l2": v} for v in (0.001, 0.01, 0.1)]
                cases = [Configuration(factory, {"l2": v}, True) for v in (0, 0.01)]
            else:
                factory, base = LogisticRegression, {"random_state": seed}
                options = [{**base, "C": v} for v in (0.1, 1.0, 10.0)]
                cases = [Configuration(factory, {**base, "C": v}, True) for v in (1e6, 1.0)]
            standard = Configuration(factory, base, True)
            grid = tuple(Configuration(factory, params, True) for params in options)
        elif original:
            standard = Configuration(OwnLinear, {}, True)
            grid = (standard, *(Configuration(OwnLinear, {"l2": l2}, True) for l2 in (0.01, 0.1, 1.0)))
            cases = [standard, Configuration(OwnLinear, {"l2": 0.1}, True)]
        else:
            standard = Configuration(LinearRegression, {}, True)
            grid = (standard, *(Configuration(Ridge, {"alpha": alpha}, True) for alpha in (0.1, 1.0, 10.0)))
            cases = [standard, Configuration(Ridge, {"alpha": 1.0}, True)]
        label = ("Заметный L2-штраф меняет качество более слабо регуляризованной модели."
                 if cl else "L2-штраф меняет качество относительно обычной линейной регрессии.")
        return Plan(standard, grid, label, *cases)
    if lab == "tree":
        factory = ((TreeClassifier if cl else TreeRegressor) if original
                   else (DecisionTreeClassifier if cl else DecisionTreeRegressor))
        base = {"random_state": seed}
        standard = Configuration(factory, base)
        grid = tuple(Configuration(factory, {**base, "max_depth": d, "min_samples_leaf": n})
                     for d, n in [(2, 2), (4, 2), (6, 4), (None, 1)])
        return Plan(standard, grid, "Ограничение размера листа меняет качество CART.",
                    standard, Configuration(factory, {**base, "min_samples_leaf": 4}))
    if lab == "forest":
        factory = ((ForestClassifier if cl else ForestRegressor) if original
                   else (RandomForestClassifier if cl else RandomForestRegressor))
        base = {"random_state": seed}
        standard = Configuration(factory, base)
        grid = tuple(Configuration(factory, {**base, "n_estimators": n, "max_depth": d,
                                              "min_samples_leaf": leaf, "max_features": m})
                     for n, d, leaf, m in [(16, 4, 2, "sqrt"), (24, 7, 2, "sqrt"), (24, 7, 2, 1.0)])
        # Same seeded tree count and geometry; isolate the randomized feature subset.
        paired = {**base, "n_estimators": 16, "max_depth": 6, "min_samples_leaf": 2}
        return Plan(standard, grid, "Случайное подмножество признаков в узлах меняет качество леса.",
                    Configuration(factory, {**paired, "max_features": 1.0}),
                    Configuration(factory, {**paired, "max_features": "sqrt"}))
    if lab == "boost":
        factory = ((BoostClassifier if cl else BoostRegressor) if original
                   else (GradientBoostingClassifier if cl else GradientBoostingRegressor))
        base = {"random_state": seed}
        standard = Configuration(factory, base)
        grid = tuple(Configuration(factory, {**base, "n_estimators": n, "max_depth": d,
                                              "learning_rate": rate, "min_samples_leaf": 3})
                     for n, d, rate in [(24, 1, 0.15), (32, 2, 0.12), (40, 3, 0.08)])
        paired = {**base, "n_estimators": 24, "max_depth": 2, "min_samples_leaf": 3}
        return Plan(standard, grid, "Темп обучения меняет качество при фиксированном числе деревьев.",
                    Configuration(factory, {**paired, "learning_rate": 0.05}),
                    Configuration(factory, {**paired, "learning_rate": 0.2}))
    raise ValueError(f"unknown lab: {lab}")


def split_indices(task, X, y, groups, seed=SEED):
    indices = np.arange(len(y))
    if task == "classification" and groups is not None:
        holdout = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        train, test = next(holdout.split(X, y, groups))
        train, test = np.sort(train), np.sort(test)
        cv = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
        folds = list(cv.split(X[train], y[train], groups[train]))
        strategy = {"holdout": "StratifiedGroupKFold, first of five folds",
                    "cv": "StratifiedGroupKFold"}
    elif task == "classification":
        train, test = train_test_split(indices, test_size=0.2, random_state=seed, stratify=y)
        train, test = np.sort(train), np.sort(test)
        splitter = StratifiedKFold(3, shuffle=True, random_state=seed)
        folds = list(splitter.split(X[train], y[train]))
        strategy = {"holdout": "Stratified train/test", "cv": "StratifiedKFold"}
    elif groups is not None:
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
                           .split(X, y, groups))
        train, test = np.sort(train), np.sort(test)
        folds = list(GroupKFold(3).split(X[train], y[train], groups[train]))
        strategy = {"holdout": "GroupShuffleSplit", "cv": "GroupKFold"}
    else:
        train, test = train_test_split(indices, test_size=0.2, random_state=seed)
        train, test = np.sort(train), np.sort(test)
        folds = list(KFold(3, shuffle=True, random_state=seed).split(X[train]))
        strategy = {"holdout": "Random train/test; groups not provided", "cv": "KFold"}
    return train, test, folds, strategy


def _fit(config, X, y):
    start = perf_counter()
    model = config.create().fit(X, y)
    return model, perf_counter() - start


def _cv(config, task, X, y, folds):
    values = []
    for train, valid in folds:
        model, _ = _fit(config, X[train], y[train])
        predicted = model.predict(X[valid])
        score = (f1_score(y[valid], predicted, labels=[0, 1], average="macro", zero_division=0)
                 if task == "classification"
                 else mean_absolute_error(y[valid], predicted))
        values.append(float(score))
    return {"mean": float(np.mean(values)), "fold_scores": values}


def _holdout(config, task, X, y, train, test, tuning=None):
    model, fit_s = _fit(config, X[train], y[train])
    start = perf_counter()
    y_pred = np.asarray(model.predict(X[test]))
    probs = None
    if task == "classification":
        prob_values = np.asarray(model.predict_proba(X[test]))
        classes = list(model.classes_)
        probs = prob_values if prob_values.ndim == 1 else prob_values[:, classes.index(1)]
        # Weighted votes can overshoot one by a few floating-point ULPs.
        epsilon = 8 * np.finfo(float).eps
        if (probs.shape != y[test].shape or not np.all(np.isfinite(probs))
                or np.any(probs < -epsilon) or np.any(probs > 1 + epsilon)):
            raise ValueError("estimator returned invalid class-one probabilities")
        probs = np.clip(probs, 0.0, 1.0)
    predict_s = perf_counter() - start
    truth = y[test]
    description = config.describe()
    result = {"configuration": description, "params": description["params"],
              "fit_seconds": fit_s, "predict_seconds": predict_s,
              "y_true": truth.tolist(), "y_pred": y_pred.tolist(), "tuning": tuning}
    if task == "classification":
        result["metrics"] = {
            "accuracy": float(accuracy_score(truth, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, y_pred)),
            "precision": float(precision_score(truth, y_pred, zero_division=0)),
            "recall": float(recall_score(truth, y_pred, zero_division=0)),
            "f1": float(f1_score(truth, y_pred, zero_division=0)),
            "f1_macro": float(f1_score(truth, y_pred, labels=[0, 1], average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(truth, probs)),
            "log_loss": float(log_loss(truth, np.column_stack([1 - probs, probs]), labels=[0, 1])),
        }
        result["probabilities"] = probs.tolist()
    else:
        result["metrics"] = {
            "mae": float(mean_absolute_error(truth, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(truth, y_pred))),
            "r2": float(r2_score(truth, y_pred)),
        }
        result["residuals"] = (truth - y_pred).tolist()
    return result


def _run_task(lab, task, seed, loader):
    X, y, names, groups = loader(task)
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    groups = None if groups is None else np.asarray(groups)
    if X.ndim != 2 or y.shape != (len(X),) or X.shape[1] != len(names):
        raise ValueError("invalid feature/target dimensions")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("non-finite data supplied by loader")
    if task == "classification" and not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("classification needs binary labels 0 and 1")
    if groups is not None and groups.shape != y.shape:
        raise ValueError("groups must have one identifier per row")
    train, test, folds, strategy = split_indices(task, X, y, groups, seed)
    task_data = {
        "features": list(names), "row_count": len(y),
        "split": {**strategy, "train_indices": train.tolist(), "test_indices": test.tolist(),
                  "cv_folds": [{"train_indices": train[i].tolist(), "validation_indices": train[j].tolist()}
                               for i, j in folds]},
        "selection_metric": "f1_macro" if task == "classification" else "mae",
        "higher_is_better": task == "classification",
        "variants": {}, "hypothesis": {},
    }
    if groups is not None:
        task_data["split"].update(train_groups=np.unique(groups[train]).tolist(),
                                  test_groups=np.unique(groups[test]).tolist())
    X_train, y_train = X[train], y[train]
    direction = 1.0 if task == "classification" else -1.0
    for engine in ("sklearn", "original"):
        experiment = plan(lab, task, engine == "original", seed)
        # Reuse identical CV fits within this engine/ablation; timing refers to
        # an independent full-training refit only, not hyperparameter search.
        cv_cache = {}

        def scored(config):
            key = (config.family, config.scale, tuple(sorted(config.params.items())))
            if key not in cv_cache:
                cv_cache[key] = _cv(config, task, X_train, y_train, folds)
            return cv_cache[key]

        trials = [{"configuration": config.describe(), **scored(config)}
                  for config in experiment.candidates]
        best = max(range(len(trials)), key=lambda i: direction * trials[i]["mean"])
        control, treatment = scored(experiment.control), scored(experiment.treatment)
        task_data["hypothesis"][engine] = {
            "statement": experiment.hypothesis, "metric": task_data["selection_metric"],
            "control": {"configuration": experiment.control.describe(), **control},
            "treatment": {"configuration": experiment.treatment.describe(), **treatment},
            "treatment_minus_control": float(treatment["mean"] - control["mean"]),
            "fold_deltas": [b - a for a, b in zip(control["fold_scores"], treatment["fold_scores"])],
            "fit_data": "train-only CV; holdout not used",
        }
        task_data["variants"][f"{engine}_default"] = _holdout(
            experiment.standard, task, X, y, train, test)
        task_data["variants"][f"{engine}_tuned"] = _holdout(
            experiment.candidates[best], task, X, y, train, test,
            {"metric": task_data["selection_metric"], "best_trial": best, "trials": trials})
    return task_data


def run_lab(lab: str, *, seed: int = SEED, tasks=TASKS, data_loader=None) -> dict:
    """Fit and evaluate four variants per task against the same untouched holdout."""
    if lab not in LABS:
        raise ValueError(f"unknown lab: {lab}")
    tasks = tuple(tasks)
    if not tasks or any(task not in TASKS for task in tasks) or len(tasks) != len(set(tasks)):
        raise ValueError("tasks must contain one or both supported distinct task names")
    if data_loader is None:
        from .data import load as data_loader
    with threadpool_limits(limits=1):
        return {
            "schema_version": 1, "lab": lab, "seed": seed,
            "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__},
            "timing_scope": "one full-training fit and one holdout evaluation; preprocessing included; classification times predict and predict_proba together",
            "tasks": {task: _run_task(lab, task, seed, data_loader) for task in tasks},
        }


def save_results(results: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    transient = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
            transient = Path(out.name)
            json.dump(results, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
        os.replace(transient, path)
    finally:
        if transient is not None:
            transient.unlink(missing_ok=True)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", choices=LABS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    options = {"tasks": (args.task,)} if args.task else {}
    result = run_lab(args.lab, seed=args.seed, **options)
    path = save_results(result, args.output or Path("outputs") / f"{args.lab}.json")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
