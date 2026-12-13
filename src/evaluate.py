"""Run the frozen CollegeMsg test and export scores and user rankings."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from .features import COLUMNS, pair_indices
from .split import require, sha256_file
from .train import read_json
from .validate import verify_file


def load_frozen_inputs(config_path):
    project = config_path.parent
    config = read_json(config_path)
    model_root = project / config["train"]["output"]
    processed = project / config["prepare"]["output"]
    manifest_path = model_root / "freeze_manifest.json"
    frozen = read_json(manifest_path)
    inputs = frozen["source_files"]
    expected_paths = {
        "config": config_path,
        "train_audit": model_root / "train_audit.json",
        "split_audit": processed / "split" / "split_audit.json",
        "feature_audit": processed / "features" / "features_audit.json",
        "transform_code": project / "src" / "modeling.py",
    }
    source_sha = {"freeze_manifest": sha256_file(manifest_path)}
    for name, path in expected_paths.items():
        require(project / inputs[name]["file"] == path, f"Unexpected frozen path: {name}.")
        verify_file(path, inputs[name]["sha256"])
        source_sha[name] = inputs[name]["sha256"]
    split = read_json(expected_paths["split_audit"])
    features = read_json(expected_paths["feature_audit"])
    protocol = frozen["final_test"]
    primary = frozen["primary_model"]
    require(protocol["window"] == "test" and protocol["population"] == "full_candidates"
            and protocol["refit"] is False and protocol["model_score"] == "predict_proba[:, 1]"
            and protocol["top_k"] == 10 and primary in ("lr_A", "lr_B")
            and tuple(protocol["single_features"]) == tuple(features["columns"]) == COLUMNS
            and protocol["complete_models"] == ["lr_A", "lr_B", "gbdt"]
            and protocol["ablations"] == [f"{primary}_without_{column.lower()}" for column in COLUMNS],
            "Unsupported frozen evaluation protocol.")
    require(protocol["top_k_sort"] == ["score descending", "pair hash ascending", "other user ID ascending"]
            and protocol["pair_hash"] == {
                "algorithm": "SHA-256", "encoding": "UTF-8", "payload": "42|{min_id}|{max_id}",
                "id_format": "decimal integers without padding",
            }, "Unsupported frozen recommendation order.")

    window = split["windows"]["test"]
    feature_info = features["windows"]["test"]
    require((feature_info["snapshot"], feature_info["start"]) == (window["snapshot"], window["start"])
            and window["start"] == frozen["validation"]["end_exclusive"], "Test snapshot mismatch.")
    hashes = split["artifact_sha256"]
    require(all(feature_info["input_sha256"][stem] == hashes[f"test/{stem}.npy"]
                for stem in ("nodes", "edges", "candidates")), "Test snapshot fingerprints disagree.")
    directory = processed / "split" / "test"
    for stem in ("nodes", "edges", "candidates"):
        verify_file(directory / f"{stem}.npy", hashes[f"test/{stem}.npy"])
    nodes = np.load(directory / "nodes.npy", allow_pickle=False)
    pairs = np.load(directory / "candidates.npy", allow_pickle=False)
    require(nodes.shape == (window["nodes"],) and np.all(nodes[:-1] < nodes[1:])
            and pairs.shape == (window["candidates"], 2), "Invalid test candidate geometry.")
    endpoints = pair_indices(nodes, pairs)
    left, right = endpoints.T
    keys = left * len(nodes) + right
    require(np.all(left < right) and np.all(keys[:-1] < keys[1:]),
            "Test pairs must be canonical, unique and sorted.")

    path = processed / "features" / "test.npy"
    require(feature_info["file"] == path.name, "Unexpected frozen feature file.")
    verify_file(path, feature_info["sha256"])
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    require(matrix.dtype == np.float64 and matrix.shape == tuple(feature_info["shape"])
            == (len(pairs), len(COLUMNS)) and np.isfinite(matrix).all(), "Invalid test features.")
    source_sha.update(features=feature_info["sha256"], candidates=hashes["test/candidates.npy"],
                      nodes=hashes["test/nodes.npy"], edges=hashes["test/edges.npy"])
    return (frozen, model_root, window, matrix, nodes, pairs, endpoints, source_sha,
            directory / "labels.npy", hashes["test/labels.npy"])


def write_scores(path, matrix, model_root, frozen, model_names):
    scores = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64,
                                       shape=(len(matrix), len(COLUMNS) + len(model_names)))
    scores[:, :len(COLUMNS)] = matrix
    with threadpool_limits(limits=1):
        for index, name in enumerate(model_names, start=len(COLUMNS)):
            info = frozen["model_files"][name]
            model_path = model_root / info["file"]
            verify_file(model_path, info["sha256"])
            estimator = joblib.load(model_path)
            require(np.array_equal(estimator.classes_, [0, 1]), f"Unexpected class order in {name}.")
            values = estimator.predict_proba(matrix)[:, 1]
            require(np.all(np.isfinite(values)) and np.all((0 <= values) & (values <= 1)),
                    f"Invalid scores from {name}.")
            scores[:, index] = values
    scores.flush()


def hash_priorities(pairs, payload):
    digests = np.fromiter(
        (sha256(payload.format(min_id=left, max_id=right).encode("UTF-8")).digest()
         for left, right in pairs),
        dtype="V32", count=len(pairs),
    )
    words = digests.view(">u8").reshape(-1, 4)
    order = np.lexsort(tuple(words[:, index] for index in (3, 2, 1, 0)))
    ordered = digests[order]
    priorities = np.empty(len(pairs), dtype=np.int32)
    priorities[order] = np.cumsum(np.r_[False, ordered[1:] != ordered[:-1]], dtype=np.int32)
    return priorities


def rank_users(values, nodes, endpoints, user_rows, priorities, labels, true_counts, top_k,
               name, writer, full_ranks=None):
    flat_endpoints = endpoints.ravel()
    hits = np.zeros(len(nodes), dtype=np.int64)
    counts = np.fromiter((len(rows) for rows in user_rows), dtype=np.int64, count=len(nodes))
    seats = np.minimum(counts, top_k)
    cutoff_ties = 0
    for user, rows in enumerate(user_rows):
        pair_rows = rows // 2
        other = flat_endpoints[rows ^ 1]
        order = np.lexsort((nodes[other], priorities[pair_rows], -values[pair_rows]))
        ranked = pair_rows[order]
        if full_ranks is not None:
            full_ranks.ravel()[rows[order]] = np.arange(1, len(rows) + 1)
        cutoff_ties += int(len(ranked) > top_k and values[ranked[top_k - 1]] == values[ranked[top_k]])
        top = ranked[:top_k]
        hits[user] = labels[top].sum()
        writer.writerows(
            (name, int(nodes[user]), rank, int(nodes[other[position]]), int(row),
             float(values[row]), int(labels[row]))
            for rank, (position, row) in enumerate(zip(order[:top_k], top), start=1)
        )

    precision_pool = seats > 0
    recall_pool = true_counts > 0
    tie_users = int(np.count_nonzero(counts >= top_k + 1))
    return {
        "macro_precision_at_10": float(np.mean(hits[precision_pool] / seats[precision_pool])),
        "macro_recall_at_10": float(np.mean(hits[recall_pool] / true_counts[recall_pool])),
        "precision_users": int(precision_pool.sum()),
        "recall_users": int(recall_pool.sum()),
        "recommendation_slots": int(seats.sum()),
        "eligible_positive_user_endpoints": int(true_counts.sum()),
        "hits": int(hits.sum()),
        "rank_10_11_tied_users": cutoff_ties,
        "rank_10_11_eligible_users": tie_users,
        "rank_10_11_tie_rate": cutoff_ties / tie_users if tie_users else None,
    }


def settle(stage, names, primary, nodes, pairs, endpoints, labels, protocol, window):
    values = np.load(stage / "test_scores.npy", mmap_mode="r", allow_pickle=False)
    priorities = hash_priorities(pairs, protocol["pair_hash"]["payload"])
    flat = endpoints.ravel()
    order = np.argsort(flat, kind="stable")
    boundaries = np.searchsorted(flat[order], np.arange(1, len(nodes)))
    user_rows = np.split(order, boundaries)
    true_counts = np.bincount(endpoints[labels == 1].ravel(), minlength=len(nodes))
    require(np.count_nonzero(true_counts) == window["users_with_positive"],
            "Per-user positive counts disagree with the split audit.")
    primary_ranks = np.empty(endpoints.shape, dtype=np.int32)
    result = {}
    with (stage / "top10.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "user_id", "rank", "other_user_id", "pair_row", "score", "label"))
        for index, name in enumerate(names):
            scores = values[:, index]
            result[name] = {
                "average_precision": float(average_precision_score(labels, scores)),
                "roc_auc": float(roc_auc_score(labels, scores)),
                "zero_score_rate": float(np.mean(scores == 0)),
                **rank_users(scores, nodes, endpoints, user_rows, priorities, labels, true_counts,
                             protocol["top_k"], name, writer, primary_ranks if name == primary else None),
            }
    np.save(stage / "primary_ranks.npy", primary_ranks, allow_pickle=False)
    return result


def evaluate(config_path):
    config_path = config_path.resolve()
    output = config_path.parent / "results" / "evaluation"
    require(not output.exists(), f"A completed test directory already exists at {output}.")
    (frozen, model_root, window, matrix, nodes, pairs, endpoints, inputs, label_path,
     label_digest) = load_frozen_inputs(config_path)
    protocol = frozen["final_test"]
    model_names = protocol["complete_models"] + protocol["ablations"]
    names = [*protocol["single_features"], *model_names]
    stage = output.with_name(f".evaluation-{uuid4().hex}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage.mkdir()
    try:
        write_scores(stage / "test_scores.npy", matrix, model_root, frozen, model_names)
        score_digest = sha256_file(stage / "test_scores.npy")
        verify_file(label_path, label_digest)
        labels = np.load(label_path, allow_pickle=False)
        positives, negatives = (int(np.count_nonzero(labels == value)) for value in (1, 0))
        require(labels.dtype == np.uint8 and labels.shape == (len(pairs),)
                and positives + negatives == len(pairs)
                and positives == window["positives"] > 0 and negatives == window["negatives"] > 0,
                "Invalid full-candidate test labels.")
        metrics = settle(stage, names, frozen["primary_model"], nodes, pairs, endpoints, labels, protocol, window)
        audit = {
            "snapshot": window["snapshot"], "start": window["start"], "end_exclusive": window["end_exclusive"],
            "candidates": len(pairs), "positives": positives, "negatives": negatives,
            "prevalence": positives / len(pairs), "primary_model": frozen["primary_model"],
            "score_columns": names, "input_sha256": {**inputs, "labels": label_digest},
            "metrics": metrics,
            "artifact_sha256": {
                "test_scores.npy": score_digest,
                "top10.csv": sha256_file(stage / "top10.csv"),
                "primary_ranks.npy": sha256_file(stage / "primary_ranks.npy"),
            },
        }
        (stage / "test_metrics.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n",
                                                 encoding="utf-8")
        stage.rename(output)
    finally:
        if stage.exists():
            rmtree(stage)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    audit = evaluate(parser.parse_args().config)
    print(f"Test: {audit['candidates']:,} pairs, {audit['positives']:,} positives.")
    for name, metrics in audit["metrics"].items():
        print(f"{name}: AP={metrics['average_precision']:.8f} ROC-AUC={metrics['roc_auc']:.8f} "
              f"P@10={metrics['macro_precision_at_10']:.8f} R@10={metrics['macro_recall_at_10']:.8f} "
              f"hits={metrics['hits']}")


if __name__ == "__main__":
    main()
