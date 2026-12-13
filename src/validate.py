"""Select the complete LR family on the full validation window and freeze the test protocol."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .features import COLUMNS
from .split import require, sha256_file
from .train import read_json


TIE_TOLERANCE = 1e-12


def select_family(ap_a, ap_b):
    require(all(np.isfinite(value) and 0 <= value <= 1 for value in (ap_a, ap_b)),
            "Validation AP must be finite and between zero and one.")
    difference = ap_b - ap_a
    if abs(difference) <= TIE_TOLERANCE:
        return "A", "within_tolerance"
    return ("B" if difference > 0 else "A"), "higher_ap"


def model_inventory(model_root, train):
    names = ["lr_A", "lr_B", "gbdt"]
    names.extend(f"lr_{family}_without_{column.lower()}"
                 for family in ("A", "B") for column in COLUMNS)
    result = {}
    for name in names:
        info = train["models"][name]
        filename = f"{name}.joblib"
        require(info["file"] == filename and sha256_file(model_root / filename) == info["sha256"],
                f"Model file or fingerprint mismatch: {name}.")
        result[name] = {"file": filename, "sha256": info["sha256"]}
    return result


def verify_file(path, expected):
    require(sha256_file(path) == expected, f"Artifact fingerprint mismatch: {path}")


def compare_validation(processed, model_root, split, features, train, models):
    window = split["windows"]["validation"]
    matrix_info = features["windows"]["validation"]
    fingerprints = split["artifact_sha256"]
    require(tuple(train["input_columns"]) == tuple(features["columns"]) == COLUMNS,
            "Input feature column order mismatch.")
    require(train["training_data"]["end_exclusive"] == window["start"] == matrix_info["start"]
            and matrix_info["snapshot"] == window["snapshot"], "Validation snapshot mismatch.")
    training_hashes = train["training_data"]["sha256"]
    require(training_hashes["features"] == features["windows"]["train"]["sha256"]
            and training_hashes["labels"] == fingerprints["train/labels.npy"]
            and training_hashes["candidates"] == fingerprints["train/candidates.npy"],
            "Training artifacts and the current upstream manifests disagree.")
    inputs = matrix_info["input_sha256"]
    require(all(inputs[name] == fingerprints[f"validation/{name}.npy"]
                for name in ("nodes", "edges", "candidates")), "Validation snapshot or row order mismatch.")

    rows = window["candidates"]
    directory = processed / "split" / "validation"
    verify_file(directory / "candidates.npy", inputs["candidates"])
    require(np.load(directory / "candidates.npy", mmap_mode="r", allow_pickle=False).shape == (rows, 2),
            "Incomplete validation candidate file.")
    features_path = processed / "features" / "validation.npy"
    verify_file(features_path, matrix_info["sha256"])
    matrix = np.load(features_path, mmap_mode="r", allow_pickle=False)
    require(matrix_info["file"] == features_path.name and matrix.dtype == np.float64
            and matrix.shape == tuple(matrix_info["shape"]) == (rows, len(COLUMNS)),
            "Invalid validation feature matrix.")

    scores = {}
    with threadpool_limits(limits=1):
        for name in ("lr_A", "lr_B"):
            info = train["models"][name]
            require(info["family"] == name[-1] and info["dropped_feature"] is None
                    and tuple(info["features_used"]) == COLUMNS, f"Expected complete {name}.")
            pipeline = joblib.load(model_root / models[name]["file"])
            require(np.array_equal(pipeline.classes_, [0, 1]), f"Unexpected class order in {name}.")
            scores[name] = pipeline.predict_proba(matrix)[:, 1].copy()
            require(scores[name].shape == (rows,) and np.isfinite(scores[name]).all(),
                    f"Invalid validation scores from {name}.")

    label_path = directory / "labels.npy"
    verify_file(label_path, fingerprints["validation/labels.npy"])
    labels = np.load(label_path, allow_pickle=False)
    positives = int(np.count_nonzero(labels == 1))
    negatives = int(np.count_nonzero(labels == 0))
    require(labels.shape == (rows,) and positives + negatives == rows
            and positives == window["positives"] > 0 and negatives == window["negatives"] > 0,
            "Invalid full-candidate validation labels.")
    ap = {name: float(average_precision_score(labels, values)) for name, values in scores.items()}
    family, reason = select_family(ap["lr_A"], ap["lr_B"])
    return {
        "snapshot": window["snapshot"], "start": window["start"], "end_exclusive": window["end_exclusive"],
        "candidates": rows, "positives": positives, "negatives": negatives, "prevalence": positives / rows,
        "average_precision": ap, "difference_B_minus_A": ap["lr_B"] - ap["lr_A"],
        "absolute_tie_tolerance": TIE_TOLERANCE, "tie_winner": "A",
        "selected_family": family, "reason": reason,
        "sha256": {"features": matrix_info["sha256"], "candidates": inputs["candidates"],
                   "labels": fingerprints["validation/labels.npy"]},
    }


def validate(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    config = read_json(config_path)
    processed = project / config["prepare"]["output"]
    model_root = project / config["train"]["output"]
    sources = {
        "config": config_path,
        "train_audit": model_root / "train_audit.json",
        "feature_audit": processed / "features" / "features_audit.json",
        "split_audit": processed / "split" / "split_audit.json",
        "transform_code": project / "src" / "modeling.py",
    }
    fingerprints = {name: {"file": path.relative_to(project).as_posix(), "sha256": sha256_file(path)}
                    for name, path in sources.items()}
    train = read_json(sources["train_audit"])
    split = read_json(sources["split_audit"])
    features = read_json(sources["feature_audit"])
    models = model_inventory(model_root, train)
    selection = compare_validation(processed, model_root, split, features, train, models)
    main_model = "lr_" + selection["selected_family"]
    ablations = [f"{main_model}_without_{column.lower()}" for column in COLUMNS]
    manifest = {
        "validation": selection,
        "primary_model": main_model,
        "model_files": models,
        "source_files": fingerprints,
        "library_versions": train["library_versions"],
        "final_test": {
            "window": "test", "population": "full_candidates", "refit": False,
            "single_features": list(COLUMNS), "complete_models": ["lr_A", "lr_B", "gbdt"],
            "ablations": ablations, "model_score": "predict_proba[:, 1]",
            "metrics": ["average_precision", "roc_auc", "macro_precision_at_10", "macro_recall_at_10"],
            "pair_metrics": "Unordered pairs counted once, original score ties preserved.",
            "top_k": 10, "precision_users": "all users with candidates",
            "precision_denominator_per_user": "min(10, candidate_count)",
            "recall_users": "users with at least one eligible positive",
            "recall_denominator_per_user": "eligible positive count",
            "top_k_sort": ["score descending", "pair hash ascending", "other user ID ascending"],
            "pair_hash": {"algorithm": "SHA-256", "encoding": "UTF-8", "payload": "42|{min_id}|{max_id}",
                          "id_format": "decimal integers without padding"},
            "diagnostics": {
                "score_ties": ["zero_score_rate", "rank_10_11_tie_rate_among_users_with_at_least_11_candidates"],
                "ablation_delta": "complete minus ablated model for each metric",
                "cn_katz": "Spearman correlation with average ranks on train sample and full test pool",
                "test_cn_zero": ["counts", "prevalence", "nonzero Katz fraction", "class-specific quantiles",
                                 "Katz and constant CN average precision and ROC-AUC"],
                "error_cases": {"model": main_model, "seed": 42, "per_type": 3,
                                "types": ["recommended_without_contact", "missed_contact"]},
            },
        },
    }
    output = model_root / "freeze_manifest.json"
    temporary = output.with_name(f".freeze-{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    manifest = validate(parser.parse_args().config)
    selection = manifest["validation"]
    print(f"Validation: {selection['candidates']:,} pairs, {selection['positives']:,} positives.")
    print(f"AP: {selection['average_precision']}; selected {manifest['primary_model']}.")


if __name__ == "__main__":
    main()
