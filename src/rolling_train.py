"""Fit the preregistered CollegeMsg models on the three development folds."""

import argparse
from math import ceil
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .evaluate import hash_priorities
from .features import COLUMNS, load_array
from .prepare import write_csv
from .rolling_basic import OUTPUT_DIR, PROTOCOL_FILE, build_protocol, read_json, write_json
from .rolling_features import AUDIT_FILE as FEATURE_AUDIT
from .rolling_split import AUDIT_FILE as SPLIT_AUDIT
from .split import require, sha256_file
from .train import check_hash, fit_lr, save_model


AUDIT_FILE = "train_audit.json"
METHOD_RECIPES = {"LR-U5": "U5", "GBDT-U5": "U5", "LR-U10": "U10", "LR-M5": "M5"}
CN = COLUMNS.index("CN")
PPR = COLUMNS.index("PPR")


def sample_recipes(labels, candidates, ppr, settings, pair_hash_payload):
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    count = len(positives)
    require(settings["generator"] == "PCG64" and settings["uniform_ratios"] == [5, 10]
            and settings["mixed_uniform_ratio"] + settings["mixed_hard_ratio"] == 5
            and 0 < settings["hard_pool_fraction"] <= 1, "Unsupported negative sampling settings.")
    skipped = {}
    recipes = {}
    hard_pool_size = 0
    if not count:
        return positives, recipes, dict.fromkeys(("U5", "U10", "M5"), "No eligible positives."), 0

    rng = np.random.Generator(np.random.PCG64(settings["seed"]))
    sequence = rng.permutation(negatives)
    for ratio in settings["uniform_ratios"]:
        name = f"U{ratio}"
        if len(sequence) >= ratio * count:
            recipes[name] = {"uniform": sequence[:ratio * count]}
        else:
            skipped[name] = f"Fewer than {ratio * count} eligible negatives."

    if "U5" not in recipes:
        skipped["M5"] = skipped["U5"]
        return positives, recipes, skipped, hard_pool_size

    shared = sequence[:settings["mixed_uniform_ratio"] * count]
    hard_target = settings["mixed_hard_ratio"] * count
    remaining = np.setdiff1d(negatives, shared, assume_unique=True)
    priorities = hash_priorities(candidates[remaining], pair_hash_payload)
    order = np.lexsort((remaining, priorities, -ppr[remaining]))
    hard_pool_size = ceil(len(remaining) * settings["hard_pool_fraction"])
    high = remaining[order[:hard_pool_size]]
    hard = rng.choice(high, size=min(hard_target, len(high)), replace=False)
    fallback = remaining[:0]
    if len(hard) < hard_target:
        pool = np.setdiff1d(remaining, hard, assume_unique=True)
        fallback = rng.choice(pool, size=hard_target - len(hard), replace=False)
    recipes["M5"] = {"uniform": shared, "hard": hard, "fallback": fallback}
    return positives, recipes, skipped, hard_pool_size


def distribution(matrix, indices):
    percentiles = (0, 25, 50, 75, 95, 100)
    return {
        "cn_zero_fraction": float(np.mean(matrix[indices, CN] == 0)),
        "ppr_quantiles": dict(zip(
            (f"p{value}" for value in percentiles),
            np.percentile(matrix[indices, PPR], percentiles).tolist(),
        )),
    }


def write_recipe(directory, name, positives, groups, candidates, labels, matrix):
    negatives = np.concatenate(list(groups.values()))
    indices = np.r_[positives, negatives]
    sources = np.repeat(["positive", *groups], [len(positives), *(len(rows) for rows in groups.values())])
    draw_order = np.concatenate([np.arange(1, len(rows) + 1) for rows in (positives, *groups.values())])
    order = np.argsort(indices)
    indices, sources, draw_order = indices[order], sources[order], draw_order[order]
    require(len(np.unique(indices)) == len(indices) and not np.any(labels[negatives])
            and np.array_equal(indices[labels[indices] == 1], positives),
            f"{name}: repeated or mislabeled samples.")
    path = directory / f"{name}_samples.csv"
    write_csv(path, ("candidate_index", "u", "v", "label", "source", "source_order"),
              ((index, *candidates[index], labels[index], source, position)
               for index, source, position in zip(indices, sources, draw_order)))
    return indices, {
        "file": path.name,
        "sha256": sha256_file(path),
        "rows": len(indices),
        "positives": len(positives),
        "negatives": len(negatives),
        "unique_rows": len(indices),
        "negative_sources": {source: len(rows) for source, rows in groups.items()},
        "all_rows_distribution": distribution(matrix, indices),
        "negative_distribution": distribution(matrix, negatives),
    }


def load_training(split_root, feature_root, split, features, fold):
    snapshot = split["folds"][fold]["train_snapshot"]
    split_info = split["snapshots"][snapshot]
    feature_info = features["snapshots"].get(snapshot, {})
    require(feature_info.get("status") == "ready", f"{fold}: training features are unavailable.")
    hashes = split["artifact_sha256"]
    require(feature_info["input_sha256"] ==
            {stem: hashes[f"{snapshot}/{stem}.npy"] for stem in ("nodes", "edges", "candidates")},
            f"{fold}: feature candidate alignment disagrees with the split.")
    candidates = load_array(split_root, snapshot, "candidates", hashes)
    labels = load_array(split_root, snapshot, "labels", hashes)
    matrix_path = feature_root / feature_info["file"]
    check_hash(matrix_path, feature_info["sha256"])
    matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    require(matrix.shape == (len(candidates), len(COLUMNS)) and matrix.dtype == np.float64
            and labels.shape == (len(candidates),) and labels.dtype == np.uint8
            and np.count_nonzero(labels == 1) == split_info["positives"]
            and np.count_nonzero(labels == 0) == split_info["negatives"]
            and split_info["positives"] + split_info["negatives"] == len(labels),
            f"{fold}: invalid training feature or label geometry.")
    metadata = {
        "snapshot": snapshot,
        "start": split_info["start"],
        "end_exclusive": split_info["end_exclusive"],
        "input_sha256": {
            "features": feature_info["sha256"],
            "labels": hashes[f"{snapshot}/labels.npy"],
            "candidates": hashes[f"{snapshot}/candidates.npy"],
        },
    }
    return matrix, labels, candidates, metadata


def fit_development_fold(directory, matrix, labels, candidates, data, settings):
    positives, recipes, skipped, hard_pool_size = sample_recipes(
        labels, candidates, matrix[:, PPR], settings["sampling"], settings["evaluation"]["pair_hash_payload"]
    )
    overlap = {}
    if "U5" in recipes:
        uniform = recipes["U5"]["uniform"]
        if "U10" in recipes:
            require(np.array_equal(uniform, recipes["U10"]["uniform"][:len(uniform)]),
                    "U5 negatives are not the prefix of U10.")
        mixed = recipes["M5"]
        shared = mixed["uniform"]
        require(np.array_equal(shared, uniform[:len(shared)]), "M5 lost the registered shared prefix.")
        overlap = {
            "u5_u10_shared_negatives": len(uniform) if "U10" in recipes else None,
            "u5_m5_shared_uniform_negatives": len(shared),
            "u5_m5_actual_shared_negatives": len(np.intersect1d(uniform, np.concatenate(list(mixed.values())))),
        }

    indices, sampling_audit = {}, {}
    for name, groups in recipes.items():
        indices[name], sampling_audit[name] = write_recipe(
            directory, name, positives, groups, candidates, labels, matrix
        )

    model_settings = settings["models"]
    lr_settings = dict(model_settings["lr"])
    family = lr_settings.pop("family")
    models = {}
    for method, recipe in METHOD_RECIPES.items():
        if recipe in skipped:
            models[method] = {"status": "infeasible", "recipe": recipe, "reason": skipped[recipe]}
            continue
        rows = indices[recipe]
        features, targets = matrix[rows], labels[rows]
        if method == "GBDT-U5":
            estimator = GradientBoostingClassifier(**model_settings["gbdt"]).fit(features, targets)
            info = {
                "model_type": "gradient_boosting", "features_used": list(COLUMNS),
                "parameters": estimator.get_params(), "trees_fitted": int(estimator.n_estimators_),
            }
        else:
            estimator, info = fit_lr(features, targets, family, None, lr_settings)
            scaler = estimator.named_steps["scaler"]
            require(info["converged"] and scaler.n_samples_seen_ == len(rows)
                    and np.allclose(scaler.mean_, features.mean(axis=0)),
                    f"{method}: LR did not converge or scaler inputs disagree with its manifest.")
        models[method] = save_model(directory, method, estimator, {
            **info, "status": "ready", "recipe": recipe, "rows": len(rows),
            "sample_sha256": sampling_audit[recipe]["sha256"],
        })
    return {
        **data, "seed": settings["sampling"]["seed"], "positive_pool": len(positives),
        "negative_pool": len(labels) - len(positives), "hard_pool_size": hard_pool_size,
        "overlap": overlap, "samples": sampling_audit, "infeasible_recipes": skipped, "models": models,
    }


def train(config_path, output=None):
    config_path = config_path.resolve()
    rolling_root = config_path.parent / OUTPUT_DIR
    protocol_path = rolling_root / PROTOCOL_FILE
    protocol = read_json(protocol_path)
    require(protocol == build_protocol(read_json(config_path)), "The rolling protocol does not match the configuration.")
    settings = protocol["settings"]
    development = settings["data"]["development_folds"]
    split_root, feature_root = rolling_root / "split", rolling_root / "features"
    inputs = {"protocol": protocol_path, "split_audit": split_root / SPLIT_AUDIT,
              "features_audit": feature_root / FEATURE_AUDIT}
    fingerprints = {name: sha256_file(path) for name, path in inputs.items()}
    split, features = (read_json(inputs[name]) for name in ("split_audit", "features_audit"))
    require(features["protocol_sha256"] == fingerprints["protocol"]
            and features["split_audit_sha256"] == fingerprints["split_audit"]
            and tuple(features["columns"]) == COLUMNS, "The upstream rolling audits disagree.")
    for fold in development:
        require(split["folds"][fold]["train_snapshot"] == str(protocol["folds"][fold]["train"]["start"])
                and features["folds"][fold]["status"] == "ready", f"{fold}: development fold unavailable.")

    output = output if output is not None else rolling_root / "models"
    if output.exists():
        audit = read_json(output / AUDIT_FILE)
        require(audit["input_sha256"] == fingerprints, "The registered training inputs have changed.")
        for fold in development:
            data = audit["folds"][fold]
            *_, metadata = load_training(split_root, feature_root, split, features, fold)
            require(data["input_sha256"] == metadata["input_sha256"], f"{fold}: stale training manifest.")
            for artifact in (*data["samples"].values(), *data["models"].values()):
                if "file" in artifact:
                    check_hash(output / fold / artifact["file"], artifact["sha256"])
        return audit

    stage = output.with_name(f".rolling-train-{uuid4().hex}")
    stage.mkdir()
    try:
        audit = {
            "input_sha256": fingerprints, "columns": list(COLUMNS),
            "library_versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__,
                                 "joblib": joblib.__version__},
            "folds": {},
        }
        with threadpool_limits(limits=1):
            for fold in development:
                directory = stage / fold
                directory.mkdir()
                training = load_training(split_root, feature_root, split, features, fold)
                audit["folds"][fold] = fit_development_fold(directory, *training, settings)
        write_json(stage / AUDIT_FILE, audit)
        stage.rename(output)
    finally:
        if stage.exists():
            rmtree(stage)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.rolling_basic.json"))
    try:
        audit = train(parser.parse_args().config)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Rolling development training failed: {exc}\n")
    for fold, data in audit["folds"].items():
        print(f"{fold}: " + ", ".join(
            f"{method} {info['status']}" for method, info in data["models"].items()
        ))


if __name__ == "__main__":
    main()
