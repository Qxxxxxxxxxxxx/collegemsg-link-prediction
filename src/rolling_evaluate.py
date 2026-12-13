"""Evaluate the full candidate pools of the three CollegeMsg development folds."""

import argparse
import csv
import warnings
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from .evaluate import hash_priorities, rank_users
from .features import COLUMNS, pair_indices
from .prepare import write_csv
from .rolling_basic import OUTPUT_DIR, PROTOCOL_FILE, build_protocol, read_json, write_json
from .rolling_features import AUDIT_FILE as FEATURE_AUDIT
from .rolling_split import AUDIT_FILE as SPLIT_AUDIT
from .rolling_train import AUDIT_FILE as TRAIN_AUDIT
from .split import require, sha256_file
from .train import check_hash


AUDIT_FILE = "development_audit.json"
SCORES_FILE = "scores.npy"
TOP_FILE = "top10.csv"
COMPARISONS = (("LR-U5", "PPR"), ("GBDT-U5", "LR-U5"), ("LR-U10", "LR-U5"), ("LR-M5", "LR-U5"))
METRICS = (
    "macro_recall_at_10", "macro_precision_at_10", "hits", "average_precision", "roc_auc",
    "rank_10_11_tie_rate",
)


def fold_inputs(root, fold, protocol, split, features, training):
    registered = protocol["folds"][fold]
    snapshot = split["folds"][fold]["validation_snapshot"]
    info = split["snapshots"][snapshot]
    feature = features["snapshots"][snapshot]
    require(snapshot == str(registered["validation"]["start"])
            and info["end_exclusive"] == registered["validation"]["end_exclusive"]
            and training["snapshot"] == str(registered["train"]["start"])
            and training["end_exclusive"] == info["start"]
            and feature["status"] == "ready", f"{fold}: registered fold boundaries or features disagree.")
    hashes = split["artifact_sha256"]
    require(feature["input_sha256"] == {stem: hashes[f"{snapshot}/{stem}.npy"]
                                       for stem in ("nodes", "edges", "candidates")},
            f"{fold}: feature rows and candidate pool disagree.")
    paths = {stem: (root / "split" / snapshot / f"{stem}.npy", hashes[f"{snapshot}/{stem}.npy"])
             for stem in ("nodes", "candidates", "labels")}
    paths["features"] = (root / "features" / feature["file"], feature["sha256"])
    for method, model in training["models"].items():
        if model["status"] == "ready":
            paths[method] = (root / "models" / fold / model["file"], model["sha256"])
    return info, paths


def save_scores(path, matrix, methods, paths):
    require(np.isfinite(matrix).all() and (matrix >= 0).all(), "Invalid validation structure features.")
    scores = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(len(matrix), len(methods)))
    for column, method in enumerate(methods):
        if method in COLUMNS:
            scores[:, column] = matrix[:, COLUMNS.index(method)]
            continue
        model = joblib.load(paths[method][0])
        require(np.array_equal(model.classes_, [0, 1]), f"Unexpected classes for {method}.")
        for start in range(0, len(matrix), 65_536):
            stop = min(start + 65_536, len(matrix))
            values = model.predict_proba(matrix[start:stop])[:, 1]
            require(np.isfinite(values).all() and np.all((0 <= values) & (values <= 1)),
                    f"Invalid validation scores from {method}.")
            scores[start:stop, column] = values
    scores.flush()
    return sha256_file(path)


def ranking_setup(nodes, candidates, labels, payload):
    endpoints = pair_indices(nodes, candidates)
    left, right = endpoints.T
    keys = left * len(nodes) + right
    require(np.all(left < right) and np.all(keys[1:] > keys[:-1]), "Validation candidates are not canonical.")
    flat = endpoints.ravel()
    order = np.argsort(flat, kind="stable")
    boundaries = np.searchsorted(flat[order], np.arange(1, len(nodes)))
    rows = np.split(order, boundaries)
    counts = np.bincount(flat, minlength=len(nodes))
    positive = labels == 1
    true_counts = np.bincount(endpoints[positive].ravel(), minlength=len(nodes))
    priorities = hash_priorities(candidates, payload) if len(candidates) else np.empty(0, np.int32)
    return endpoints, rows, counts, positive, true_counts, priorities


def evaluate_scores(directory, nodes, candidates, labels, methods, settings, info):
    endpoints, rows, counts, positive, true_counts, priorities = ranking_setup(
        nodes, candidates, labels, settings["pair_hash_payload"]
    )
    scores = np.load(directory / SCORES_FILE, mmap_mode="r", allow_pickle=False)
    k = settings["top_k"]
    positives = int(positive.sum())
    negatives = int(np.count_nonzero(labels == 0))
    require(labels.dtype == np.uint8 and labels.shape == (len(candidates),)
            and positives == info["positives"] and negatives == info["negatives"]
            and positives + negatives == len(candidates), "Validation labels disagree with the split.")
    two_classes = positives > 0 and negatives > 0
    precision_users = int(np.count_nonzero(counts))
    recall_users = int(np.count_nonzero(true_counts))
    hits_by_method = {}
    metrics = {}
    rank_files = {}
    with (directory / TOP_FILE).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "user_id", "rank", "other_user_id", "pair_row", "score", "label"))
        for column, method in enumerate(methods):
            values = scores[:, column]
            ranks = np.empty(endpoints.shape, dtype=np.int32)
            with warnings.catch_warnings():
                if not precision_users or not recall_users:
                    warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
                    warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered")
                top = rank_users(values, nodes, endpoints, rows, priorities, labels, true_counts,
                                 k, method, writer, ranks)
            if not precision_users:
                top["macro_precision_at_10"] = None
            if not recall_users:
                top["macro_recall_at_10"] = None
            hits = np.bincount(endpoints[positive][ranks[positive] <= k], minlength=len(nodes))
            require(int(hits.sum()) == top["hits"] and precision_users == top["precision_users"] == info["precision_users"]
                    and recall_users == top["recall_users"] == info["recall_users"]
                    and top["recommendation_slots"] == info["recommendation_slots"]
                    and top["eligible_positive_user_endpoints"] == info["eligible_positive_user_endpoints"],
                    f"{method}: recommendation counts disagree with the split or ranks.")
            hits_by_method[method] = hits
            metrics[method] = {
                **top, "status": "ready",
                "average_precision": float(average_precision_score(labels, values)) if two_classes else None,
                "roc_auc": float(roc_auc_score(labels, values)) if two_classes else None,
                "pair_metric_na_reason": None if two_classes else "Candidate labels have fewer than two classes.",
            }
            name = f"{method}_ranks.npy"
            np.save(directory / name, ranks, allow_pickle=False)
            rank_files[method] = name
    return metrics, hits_by_method, counts, true_counts, rank_files


def delta(left, right):
    return left - right if left is not None and right is not None else None


def compare(hits, true_counts, metrics):
    rows = []
    for method, control in COMPARISONS:
        row = {"method": method, "control": control, "status": "unavailable"}
        if method in hits and control in hits:
            changes = hits[method][true_counts > 0] - hits[control][true_counts > 0]
            row.update(
                status="ready",
                **{f"delta_{key}": delta(metrics[method][key], metrics[control][key]) for key in METRICS},
                recall_users_improved=int(np.count_nonzero(changes > 0)),
                recall_users_tied=int(np.count_nonzero(changes == 0)),
                recall_users_worse=int(np.count_nonzero(changes < 0)),
            )
        rows.append(row)
    return rows


def evaluate_fold(directory, methods, settings, info, paths, training):
    input_hashes = {name: check_hash(path, digest) for name, (path, digest) in paths.items() if name != "labels"}
    nodes, candidates, matrix = (
        np.load(paths[name][0], mmap_mode="r", allow_pickle=False) for name in ("nodes", "candidates", "features")
    )
    require(matrix.shape == (info["candidates"], len(COLUMNS)) and matrix.dtype == np.float64
            and nodes.shape == (info["nodes"],) and candidates.shape == (info["candidates"], 2),
            "Validation array geometry disagrees with the split.")
    available = [method for method in methods if method in COLUMNS or method in paths]
    score_hash = save_scores(directory / SCORES_FILE, matrix, available, paths)
    input_hashes["labels"] = check_hash(*paths["labels"])
    labels = np.load(paths["labels"][0], allow_pickle=False)
    metrics, hits, counts, true_counts, rank_files = evaluate_scores(
        directory, nodes, candidates, labels, available, settings, info
    )
    for method in methods:
        if method not in metrics:
            metrics[method] = {"status": "unavailable", "reason": training["models"][method]["reason"]}
    pairs = compare(hits, true_counts, metrics)
    user_header = ("user_id", "candidates", "positive_count", "recommendation_slots",
                   *(f"{method}_hits" for method in available),
                   *(f"{method}_minus_{control}_hits" for method, control in COMPARISONS
                     if method in hits and control in hits))
    write_csv(directory / "user_hits.csv", user_header, (
        (user, counts[index], true_counts[index], min(settings["top_k"], counts[index]),
         *(hits[method][index] for method in available),
         *(hits[method][index] - hits[control][index] for method, control in COMPARISONS
           if method in hits and control in hits))
        for index, user in enumerate(nodes)
    ))
    files = {name: sha256_file(directory / name) for name in (TOP_FILE, "user_hits.csv", *rank_files.values())}
    return {
        "window": info, "input_sha256": input_hashes, "score_columns": available, "rank_files": rank_files,
        "metrics": metrics, "paired_comparisons": pairs, "artifact_sha256": {SCORES_FILE: score_hash, **files},
    }


def write_tables(directory, folds, methods):
    windows = ("start_utc", "end_utc_exclusive", "duration_days", "candidates", "positives", "negatives", "positive_rate")
    counts = ("precision_users", "recall_users", "recommendation_slots", "eligible_positive_user_endpoints",
              "rank_10_11_tied_users", "rank_10_11_eligible_users")
    write_csv(directory / "development_metrics.csv",
              ("fold", "method", "status", *windows, *METRICS, *counts, "reason"), (
        (fold, method, row["status"], *(result["window"][key] for key in windows),
         *(row.get(key) for key in (*METRICS, *counts)), row.get("reason") or row.get("pair_metric_na_reason"))
        for fold, result in folds.items() for method in methods for row in (result["metrics"][method],)
    ))
    fields = ("method", "control", "status", *(f"delta_{key}" for key in METRICS),
              "recall_users_improved", "recall_users_tied", "recall_users_worse")
    write_csv(directory / "development_comparisons.csv", ("fold", *fields), (
        (fold, *(row.get(key) for key in fields))
        for fold, result in folds.items() for row in result["paired_comparisons"]
    ))


def evaluate_development(config_path):
    config_path = config_path.resolve()
    root = config_path.parent / OUTPUT_DIR
    inputs = {
        "protocol": root / PROTOCOL_FILE, "split_audit": root / "split" / SPLIT_AUDIT,
        "features_audit": root / "features" / FEATURE_AUDIT, "train_audit": root / "models" / TRAIN_AUDIT,
    }
    hashes = {name: sha256_file(path) for name, path in inputs.items()}
    protocol, split, features, train = (read_json(path) for path in inputs.values())
    require(protocol == build_protocol(read_json(config_path))
            and train["input_sha256"] == {name: hashes[name] for name in ("protocol", "split_audit", "features_audit")}
            and tuple(features["columns"]) == tuple(train["columns"]) == COLUMNS,
            "Validation inputs disagree with the registered protocol or training audit.")
    settings = protocol["settings"]
    methods = settings["models"]["development_methods"]
    development = settings["data"]["development_folds"]
    output = root / "development"
    if output.exists():
        audit = read_json(output / AUDIT_FILE)
        require(audit["input_sha256"] == hashes, "The development evaluation inputs have changed.")
        for fold in development:
            _, paths = fold_inputs(root, fold, protocol, split, features, train["folds"][fold])
            expected = {name: check_hash(*item) for name, item in paths.items()}
            data = audit["folds"][fold]
            require(data["input_sha256"] == expected, f"{fold}: evaluation fingerprints have changed.")
            for name, digest in data["artifact_sha256"].items():
                check_hash(output / fold / name, digest)
        for name, digest in audit["artifact_sha256"].items():
            check_hash(output / name, digest)
        return audit

    staging = output.with_name(f".development-{uuid4().hex}")
    staging.mkdir()
    try:
        results = {}
        with threadpool_limits(limits=1):
            for fold in development:
                directory = staging / fold
                directory.mkdir()
                training = train["folds"][fold]
                info, paths = fold_inputs(root, fold, protocol, split, features, training)
                results[fold] = evaluate_fold(directory, methods, settings["evaluation"], info, paths, training)
        write_tables(staging, results, methods)
        audit = {"input_sha256": hashes, "folds": results, "artifact_sha256": {
            name: sha256_file(staging / name) for name in ("development_metrics.csv", "development_comparisons.csv")
        }}
        write_json(staging / AUDIT_FILE, audit)
        staging.rename(output)
    finally:
        if staging.exists():
            rmtree(staging)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.rolling_basic.json"))
    try:
        audit = evaluate_development(parser.parse_args().config)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Rolling development evaluation failed: {exc}\n")
    for fold, result in audit["folds"].items():
        print(f"{fold}: {result['window']['candidates']:,} candidates; "
              f"{len(result['score_columns'])} methods scored.")


if __name__ == "__main__":
    main()
