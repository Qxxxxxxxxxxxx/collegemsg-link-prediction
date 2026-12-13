"""Fit the registered CollegeMsg models with training-window data."""

import argparse
import json
import platform
import warnings
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .features import COLUMNS
from .modeling import StructuralTransform
from .split import require, sha256_file


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hash(path, expected):
    actual = sha256_file(path)
    require(actual == expected, f"Training input hash mismatch: {path}")
    return actual


def load_training(processed):
    feature_root = processed / "features"
    split_root = processed / "split"
    feature_audit = read_json(feature_root / "features_audit.json")
    split_audit = read_json(split_root / "split_audit.json")
    feature_info = feature_audit["windows"]["train"]
    split_info = split_audit["windows"]["train"]
    require(tuple(feature_audit["columns"]) == COLUMNS and feature_audit["dtype"] == "float64",
            "Training feature column order or dtype disagrees with the feature schema.")
    require((feature_info["snapshot"], feature_info["start"]) ==
            (split_info["snapshot"], split_info["start"]), "Training snapshot mismatch.")

    split_hashes = split_audit["artifact_sha256"]
    require(all(feature_info["input_sha256"][name] == split_hashes[f"train/{name}.npy"]
                for name in ("nodes", "edges", "candidates")),
            "Training features do not match the split snapshot or candidate order.")
    features_path = feature_root / feature_info["file"]
    labels_path = split_root / "train" / "labels.npy"
    candidate_path = split_root / "train" / "candidates.npy"
    hashes = {
        "features": check_hash(features_path, feature_info["sha256"]),
        "labels": check_hash(labels_path, split_hashes["train/labels.npy"]),
        "candidates": check_hash(candidate_path, split_hashes["train/candidates.npy"]),
    }
    features = np.load(features_path, allow_pickle=False)
    labels = np.load(labels_path, allow_pickle=False)
    require(features.shape == tuple(feature_info["shape"]) == (len(labels), len(COLUMNS))
            and features.dtype == np.float64 and np.isfinite(features).all()
            and (features >= 0).all(), "Invalid training feature matrix.")
    positive_count = split_info["output_positives"]
    negative_count = split_info["output_negatives"]
    require(labels.shape == (positive_count + negative_count,) and labels.dtype == np.uint8
            and np.count_nonzero(labels == 1) == positive_count
            and np.count_nonzero(labels == 0) == negative_count
            and positive_count > 0 and negative_count > 0, "Invalid training label counts.")
    metadata = {
        "snapshot": split_info["snapshot"],
        "start": split_info["start"],
        "end_exclusive": split_info["end_exclusive"],
        "rows": len(labels),
        "positives": positive_count,
        "negatives": negative_count,
        "positive_rate": positive_count / len(labels),
        "sha256": hashes,
    }
    return features, labels, metadata


def summarize_features(features):
    summary = {}
    for name, column in zip(COLUMNS, features.T):
        stats = {"zero_rate": float(np.mean(column == 0))}
        if name in ("Katz", "PPR"):
            positive = column[column > 0]
            stats["positive_count"] = len(positive)
            percentiles = ("min", "p25", "p50", "p75", "p95", "max")
            values = (np.percentile(positive, [0, 25, 50, 75, 95, 100]).tolist()
                      if len(positive) else [None] * len(percentiles))
            stats["positive_values"] = dict(zip(percentiles, values))
        summary[name] = stats
    return summary


def fit_lr(features, labels, family, dropped, params):
    pipeline = Pipeline([
        ("transform", StructuralTransform(COLUMNS, family, dropped)),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(**params)),
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(features, labels)
    convergence_warnings = [str(item.message) for item in caught
                            if issubclass(item.category, ConvergenceWarning)]
    for item in caught:
        if not issubclass(item.category, ConvergenceWarning):
            warnings.showwarning(item.message, item.category, item.filename, item.lineno)

    transform = pipeline.named_steps["transform"]
    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["classifier"]
    return pipeline, {
        "model_type": "logistic_regression",
        "family": family,
        "dropped_feature": dropped,
        "features_used": list(transform.columns_),
        "transform": transform.rules_,
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "std": np.sqrt(scaler.var_).tolist(),
            "scale": scaler.scale_.tolist(),
        },
        "parameters": classifier.get_params(),
        "iterations": classifier.n_iter_.tolist(),
        "converged": not convergence_warnings,
        "convergence_warnings": convergence_warnings,
        "standardized_coefficients": dict(zip(transform.columns_, classifier.coef_[0].tolist())),
        "intercept": float(classifier.intercept_[0]),
    }


def save_model(stage, name, estimator, info):
    path = stage / f"{name}.joblib"
    joblib.dump(estimator, path)
    return {**info, "file": path.name, "sha256": sha256_file(path)}


def build_models(stage, processed, settings):
    features, labels, data_info = load_training(processed)
    models = {}
    with threadpool_limits(limits=1):
        for family in ("A", "B"):
            for dropped in (None, *COLUMNS):
                name = f"lr_{family}" if dropped is None else f"lr_{family}_without_{dropped.lower()}"
                estimator, info = fit_lr(features, labels, family, dropped, settings["lr"])
                models[name] = save_model(stage, name, estimator, info)
        gbdt = GradientBoostingClassifier(**settings["gbdt"]).fit(features, labels)
        models["gbdt"] = save_model(stage, "gbdt", gbdt, {
            "model_type": "gradient_boosting",
            "features_used": list(COLUMNS),
            "parameters": gbdt.get_params(),
            "trees_fitted": int(gbdt.n_estimators_),
        })
    return {
        "input_columns": list(COLUMNS),
        "positive_class": 1,
        "training_data": data_info,
        "feature_distribution": summarize_features(features),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "models": models,
    }


def train(config_path):
    config_path = config_path.resolve()
    config = read_json(config_path)
    processed = config_path.parent / config["prepare"]["output"]
    settings = config["train"]
    output = config_path.parent / settings["output"]
    output.mkdir(parents=True, exist_ok=True)
    stage = output / f".train-{uuid4().hex}"
    stage.mkdir()
    try:
        audit = build_models(stage, processed, settings)
        manifest = "train_audit.json"
        (stage / manifest).write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for model in audit["models"].values():
            name = model["file"]
            (stage / name).replace(output / name)
        (stage / manifest).replace(output / manifest)
    finally:
        rmtree(stage)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    audit = train(parser.parse_args().config)
    models = audit["models"]
    regressions = [model for model in models.values() if model["model_type"] == "logistic_regression"]
    converged = sum(model["converged"] for model in regressions)
    print(f"Fitted {len(models)} models from {audit['training_data']['rows']:,} training rows. "
          f"Logistic regressions converged: {converged}/{len(regressions)}.")


if __name__ == "__main__":
    main()
