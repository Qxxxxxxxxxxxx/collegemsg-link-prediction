"""Settle the frozen CollegeMsg scores and compare static and temporal protocols."""

import argparse
import csv
import math
import warnings
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .advanced_b_protocol import CONFIG, COUNTS, FINGERPRINTS, METRICS, OUTPUT, PROTOCOL, csv_rows
from .advanced_b_split import MANIFEST, SPLIT_DIR
from .advanced_b_static import AUDIT as STATIC_AUDIT, RECEIPT, STATIC_DIR
from .evaluate import rank_users
from .prepare import write_csv
from .rolling_basic import read_json, write_json
from .rolling_evaluate import ranking_setup
from .split import require, sha256_file


METRICS_FILE = "metrics.csv"
DELTAS_FILE = "paired_deltas.csv"
EVALUATION = "evaluation"
AUDIT = "evaluation_audit.json"
USER_FIELDS = ("user_id", "candidates", "positive_count", "recommendation_slots", "hits")
PAIR_METRICS = ("average_precision", "roc_auc")
UNITS = {metric: "absolute" if metric in PAIR_METRICS else "percentage_points" for metric in METRICS}
ROW_FIELDS = (
    "fold", "protocol", "seed", "status", "reason", "start_utc", "end_utc_exclusive",
    "nodes", "edges", "candidates", "positives", "negatives", "positive_rate",
    "all_target_edges", "out_of_pool_edges", "coverage", *METRICS, *COUNTS,
    "rank_10_11_tie_rate", "rank_10_11_tied_users", "rank_10_11_eligible_users",
    "sampled_training_negatives", "training_negatives_in_score_pool", "training_negative_overlap_rate",
)
DELTA_FIELDS = (
    "fold", "metric", "unit", "status", "static_seed_count", "static_mean", "static_seed_sd",
    "static_min", "static_max", "temporal", "delta", "positive_seeds", "zero_seeds", "negative_seeds",
    "same_direction_seeds", "positive_folds", "zero_folds", "negative_folds",
)


def checked_path(root, relative, expected):
    path = root / relative
    require(sha256_file(path) == expected, f"SHA-256 mismatch: {path}.")
    return path


def arrays(root, paths, hashes, fields):
    return {field: np.load(checked_path(root, paths[field], hashes[paths[field]]),
                           mmap_mode="r", allow_pickle=False) for field in fields}


def settle(directory, graph, scores, column, evaluation, method):
    nodes, edges, candidates, labels = (graph[key] for key in ("nodes", "edges", "candidates", "labels"))
    require(len(candidates) == len(nodes) * (len(nodes) - 1) // 2 - len(edges),
            "Candidate count disagrees with the visible graph.")
    require(labels.dtype == np.uint8 and labels.shape == (len(candidates),) and np.all(labels <= 1),
            "Invalid evaluation labels.")
    require(scores.ndim == 2 and scores.shape[0] == len(candidates)
            and 0 <= column < scores.shape[1] and scores.dtype == np.float64, "Misaligned score matrix.")
    values = scores[:, column]
    require(np.isfinite(values).all() and np.all((0 <= values) & (values <= 1)), "Invalid LR-M5 scores.")
    endpoints, rows, counts, positive, true_counts, priorities = ranking_setup(
        nodes, candidates, labels, evaluation["pair_hash_payload"]
    )
    top_k = evaluation["top_k"]
    ranks = np.empty_like(endpoints, dtype=np.int32)
    with (directory / "top10.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "user_id", "rank", "other_user_id", "pair_row", "score", "label"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            metrics = rank_users(values, nodes, endpoints, rows, priorities, labels, true_counts,
                                 top_k, method, writer, ranks)

    positives = int(positive.sum())
    negatives = len(labels) - positives
    slots = np.minimum(counts, top_k)
    hits = np.bincount(endpoints[positive][ranks[positive] <= top_k], minlength=len(nodes))
    require(np.all(hits <= np.minimum(slots, true_counts)) and int(hits.sum()) == metrics["hits"]
            and int(slots.sum()) == metrics["recommendation_slots"]
            and int(np.count_nonzero(slots)) == metrics["precision_users"]
            and int(np.count_nonzero(true_counts)) == metrics["recall_users"]
            and int(true_counts.sum()) == metrics["eligible_positive_user_endpoints"] == 2 * positives,
            "Recommendation hits, slots or positive endpoints do not reconcile.")
    reasons = []
    if not metrics["precision_users"]:
        metrics["macro_precision_at_10"] = None
        reasons.append("No users with candidates.")
    if not metrics["recall_users"]:
        metrics["macro_recall_at_10"] = None
        reasons.append("No users with positives.")
    if not (positives and negatives):
        reasons.append("Candidate labels have fewer than two classes.")
    metrics.update(
        average_precision=float(average_precision_score(labels, values)) if positives and negatives else None,
        roc_auc=float(roc_auc_score(labels, values)) if positives and negatives else None,
        status="partial" if reasons else "ready", reason=" ".join(reasons),
        nodes=len(nodes), edges=len(edges), candidates=len(candidates), positives=positives, negatives=negatives,
        positive_rate=positives / len(labels) if len(labels) else None,
    )
    users = np.column_stack((nodes, counts, true_counts, slots, hits))
    write_csv(directory / "user_hits.csv", USER_FIELDS, users)
    return metrics, users, ranks


def overlap(path, candidates):
    samples = [(int(row["u"]), int(row["v"])) for row in csv_rows(path) if row["label"] == "0"]
    if not samples:
        return {"sampled_training_negatives": 0, "training_negatives_in_score_pool": 0,
                "training_negative_overlap_rate": None}
    require(len(set(samples)) == len(samples), f"Repeated sampled negative pairs in {path}.")
    sample_pairs = np.asarray(samples, dtype=np.int64)
    base = max(int(sample_pairs.max()), int(candidates.max(initial=0))) + 1
    candidate_keys = candidates[:, 0] * base + candidates[:, 1]
    sample_keys = sample_pairs[:, 0] * base + sample_pairs[:, 1]
    indices = np.searchsorted(candidate_keys, sample_keys)
    valid = indices < len(candidate_keys)
    count = int(np.count_nonzero(candidate_keys[indices[valid]] == sample_keys[valid]))
    return {"sampled_training_negatives": len(samples), "training_negatives_in_score_pool": count,
            "training_negative_overlap_rate": count / len(samples)}


def check_counts(metrics, all_edges, outside):
    require(metrics["positives"] + outside == all_edges, "Target edges do not reconcile with visible positives.")
    return {"all_target_edges": all_edges, "out_of_pool_edges": outside,
            "coverage": metrics["positives"] / all_edges if all_edges else None}


def temporal_result(project, directory, fold, protocol, inventory):
    ref = fold["temporal"]
    paths = ref["files"]
    inputs = arrays(project, paths, inventory, ("nodes", "edges", "candidates", "labels", "scores", "ranks"))
    scores = inputs.pop("scores")
    frozen_ranks = inputs.pop("ranks")
    method = protocol["training"]["model"]
    require(scores.ndim == 2 and scores.shape[1] == len(ref["score_columns"])
            and ref["score_columns"][ref["score_column"]] == method, "Frozen score column is misaligned.")
    metrics, users, ranks = settle(directory, inputs, scores, ref["score_column"], protocol["evaluation"], method)
    require(np.array_equal(ranks, frozen_ranks), "Recomputed temporal ranks differ from frozen ranks.")
    frozen_users = csv_rows(checked_path(project, paths["user_hits"], inventory[paths["user_hits"]]))
    fields = (*USER_FIELDS[:-1], f"{method}_hits")
    require(np.array_equal(users, [[int(row[key]) for key in fields] for row in frozen_users]),
            "Recomputed temporal user counts differ from the frozen table.")
    require(all(math.isclose(metrics[metric], ref["metrics"][metric], rel_tol=1e-12, abs_tol=1e-15)
                for metric in METRICS) and all(metrics[count] == ref["metrics"][count] for count in COUNTS),
            "Recomputed temporal metrics differ from the frozen metrics.")
    window = ref["snapshot"]
    require(all(metrics[key] == window[key] for key in ("nodes", "edges", "candidates", "positives", "negatives")),
            "Recomputed temporal counts differ from the frozen split.")
    sample_path = checked_path(project, paths["m5_samples"], inventory[paths["m5_samples"]])
    return {**metrics, **check_counts(metrics, window["first_contacts"], window["excluded_new_pairs"]),
            **overlap(sample_path, inputs["candidates"])}


def static_result(root, directory, row, protocol, split_hashes, run):
    case = Path(row["fold"]) / str(row["seed"])
    require(run["status"] == "ready", run.get("reason", "Static scores unavailable."))
    output = root / STATIC_DIR
    receipt_path = checked_path(output, run["receipt"], run["receipt_sha256"])
    receipt = read_json(receipt_path)
    require(receipt_path == output / case / RECEIPT and receipt["status"] == "ready"
            and (receipt["inputs"]["fold"], receipt["inputs"]["seed"]) == (row["fold"], row["seed"]),
            "Score receipt has the wrong fold or seed.")
    split_case = case.as_posix()
    paths = {key: f"{split_case}/score/{key}.npy" for key in ("nodes", "edges", "candidates")}
    require(all(receipt["inputs"]["score_sha256"][field] == split_hashes[path]
                for field, path in paths.items()), "Score receipt refers to a different candidate graph or row order.")
    score_path = checked_path(receipt_path.parent, "scores.npy", receipt["artifact_sha256"]["scores.npy"])
    model = receipt["model"]
    checked_path(receipt_path.parent, model["file"], model["sha256"])
    sample = receipt["sampling"]
    sample_path = checked_path(receipt_path.parent, sample["file"], sample["sha256"])
    scores = np.load(score_path, mmap_mode="r", allow_pickle=False)
    method = protocol["training"]["model"]
    require(receipt["score_columns"] == [method] and list(scores.shape) == receipt["score_shape"]
            and scores.shape == (row["score_candidates"], 1), "Static score shape or method is misaligned.")
    paths["labels"] = f"{split_case}/holdout/labels.npy"
    inputs = arrays(root / SPLIT_DIR, paths, split_hashes, ("nodes", "edges", "candidates", "labels"))
    metrics, _, _ = settle(directory, inputs, scores, 0, protocol["evaluation"], method)
    require(all(metrics[field] == row[expected] for field, expected in (
        ("nodes", "score_nodes"), ("edges", "score_edges"), ("candidates", "score_candidates"),
        ("positives", "test_positives"), ("eligible_positive_user_endpoints", "test_positive_user_endpoints"),
        ("recall_users", "test_users_with_positive"),
    )), "Recomputed static counts disagree with the split audit.")
    return {**metrics, **check_counts(metrics, row["holdout_edges"], row["test_excluded_hidden_edges"]),
            **overlap(sample_path, inputs["candidates"])}


def paired_deltas(rows, protocol):
    folds = protocol["folds"]
    target_seeds = protocol["settings"]["static"]["seeds"]
    temporal = {row["fold"]: row for row in rows if row["protocol"] == "temporal"}
    static = {(row["fold"], row["seed"]): row for row in rows if row["protocol"] == "static"}
    comparisons = []
    for metric in METRICS:
        scale = 100 if UNITS[metric] == "percentage_points" else 1
        per_fold = []
        for fold in folds:
            reference = temporal[fold].get(metric)
            values = [static[fold, seed].get(metric) for seed in target_seeds]
            values = [value for value in values if value is not None]
            summary = {"fold": fold, "metric": metric, "unit": UNITS[metric], "status": "incomplete",
                       "static_seed_count": len(values), "temporal": reference}
            if len(values) == len(target_seeds) and reference is not None:
                mean = fmean(values)
                delta = (mean - reference) * scale
                positive = sum(value > reference for value in values)
                negative = sum(value < reference for value in values)
                zero = len(values) - positive - negative
                summary.update(status="ready", static_mean=mean, static_seed_sd=stdev(values),
                               static_min=min(values), static_max=max(values), delta=delta,
                               positive_seeds=positive, zero_seeds=zero, negative_seeds=negative,
                               same_direction_seeds=positive if delta > 0 else negative if delta < 0 else zero)
            per_fold.append(summary)
        comparisons.extend(per_fold)
        overall = {"fold": "overall", "metric": metric, "unit": UNITS[metric], "status": "incomplete",
                   "static_seed_count": sum(item["static_seed_count"] for item in per_fold)}
        if all(item["status"] == "ready" for item in per_fold):
            deltas = [item["delta"] for item in per_fold]
            positive = sum(delta > 0 for delta in deltas)
            negative = sum(delta < 0 for delta in deltas)
            overall.update(status="ready", static_mean=fmean(item["static_mean"] for item in per_fold),
                           temporal=fmean(item["temporal"] for item in per_fold), delta=fmean(deltas),
                           positive_folds=positive, zero_folds=len(folds) - positive - negative,
                           negative_folds=negative)
        comparisons.append(overall)
    return comparisons


def write_table(path, fields, rows):
    write_csv(path, fields, ([row.get(field) for field in fields] for row in rows))


def evaluate(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT
    protocol_path, inventory_path = root / PROTOCOL, root / FINGERPRINTS
    split_path, static_path = root / SPLIT_DIR / MANIFEST, root / STATIC_DIR / STATIC_AUDIT
    protocol, inventory, split, static = (read_json(path) for path in
                                          (protocol_path, inventory_path, split_path, static_path))
    manifest_sha = sha256_file(split_path)
    require(protocol["settings"] == read_json(config_path)
            and static["split_manifest_sha256"] == manifest_sha, "Protocol or upstream split manifest changed.")
    for relative, expected in {**inventory, **split["inputs"]["sha256"]}.items():
        checked_path(project, relative, expected)
    rows = []
    destination = root / EVALUATION
    run_inputs = {
        path.relative_to(project).as_posix(): sha256_file(path) for path in
        (protocol_path, inventory_path, split_path, static_path,
         project / "src/advanced_b_evaluate.py", project / "src/rolling_evaluate.py", project / "src/evaluate.py")
    }
    with TemporaryDirectory(prefix=".advanced-b-evaluation-", dir=root) as scratch:
        stage = Path(scratch)
        cases = stage / EVALUATION
        cases.mkdir()
        folds = protocol["folds"]
        pilot_fold = protocol["settings"]["static"]["pilot"]["fold"]
        for name in [pilot_fold, *(name for name in folds if name != pilot_fold)]:
            fold = folds[name]
            directory = cases / "temporal" / name
            directory.mkdir(parents=True)
            metrics = temporal_result(project, directory, fold, protocol, inventory)
            if name == "W4":
                require((metrics["recommendation_slots"], metrics["hits"], metrics["recall_users"]) ==
                        (16_260, 44, 386), "W4 frozen recommendation denominators did not reproduce.")
            rows.append({"fold": name, "protocol": "temporal", **metrics})
            print(f"{name} temporal: frozen ranks, users and metrics reproduced.", flush=True)
        for row in split["rows"]:
            name, seed = row["fold"], row["seed"]
            directory = cases / "static" / name / str(seed)
            directory.mkdir(parents=True)
            run = static["runs"].get(f"{name}/{seed}", {"status": "missing"})
            try:
                metrics = static_result(root, directory, row, protocol, split["artifact_sha256"], run)
            except (OSError, ValueError, KeyError) as error:
                for path in directory.iterdir():
                    path.unlink()
                metrics = {"status": "unavailable", "reason": str(error)}
            rows.append({"fold": name, "protocol": "static", "seed": seed, **metrics})
            print(f"{name}/{seed} static: {metrics['status']}.", flush=True)

        fold_order = {name: index for index, name in enumerate(folds)}
        rows.sort(key=lambda row: (fold_order[row["fold"]], row.get("seed", 0)))
        for row in rows:
            window = folds[row["fold"]]["validation"]
            row.update(start_utc=window["start_utc"], end_utc_exclusive=window["end_utc_exclusive"])
        deltas = paired_deltas(rows, protocol)
        complete = all(row["status"] == "ready" for row in rows)
        write_table(stage / METRICS_FILE, ROW_FIELDS, rows)
        write_table(stage / DELTAS_FILE, DELTA_FIELDS, deltas)
        output_paths = [stage / METRICS_FILE, stage / DELTAS_FILE, *sorted(cases.rglob("*.csv"))]
        output_hashes = {path.relative_to(stage).as_posix(): sha256_file(path) for path in output_paths}
        write_json(stage / AUDIT, {"complete": complete, "inputs_sha256": run_inputs,
                                   "artifact_sha256": output_hashes})
        destination.mkdir(exist_ok=True)
        for path in output_paths:
            target = root / path.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
        (stage / AUDIT).replace(root / AUDIT)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    try:
        complete = evaluate(parser.parse_args().config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Advanced B evaluation failed: {error}\n")
    if not complete:
        parser.exit(1, f"Some metrics are unavailable. Inspect {OUTPUT / METRICS_FILE}.\n")


if __name__ == "__main__":
    main()
