"""Measure long-window Top-10 sensitivity to uniform cutoff tie breaking."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .evaluate import load_frozen_inputs
from .prepare import write_csv
from .rolling_basic import write_json
from .split import require, sha256_file
from .train import read_json
from .validate import verify_file


METHODS = ("CN", "PPR", "lr_A", "gbdt")


def read_top_lists(path, nodes):
    by_method = {method: {} for method in METHODS}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method not in by_method:
                continue
            user = int(row["user_id"])
            entries = by_method[method].setdefault(user, [])
            require(int(row["rank"]) == len(entries) + 1, f"{method}/{user}: missing Top-10 rank.")
            entries.append((int(row["pair_row"]), float(row["score"]), int(row["label"]),
                            int(row["other_user_id"])))
    require(all(set(lists) <= set(nodes) for lists in by_method.values()), "Unknown recommendation user.")
    return by_method


def boundary_expectation(scores, labels, slots, frozen_hits):
    if len(scores) <= slots:
        require(int(labels.sum()) == frozen_hits, "Full-list hits differ from frozen list.")
        return float(frozen_hits), False
    cutoff = np.partition(scores, len(scores) - slots)[len(scores) - slots]
    above = scores > cutoff
    tied = scores == cutoff
    open_slots = slots - np.count_nonzero(above)
    group_size = np.count_nonzero(tied)
    require(0 < open_slots <= group_size, "Invalid boundary group.")
    certain_hits = int(labels[above].sum())
    boundary_hits = int(labels[tied].sum())
    if open_slots == group_size:
        require(certain_hits + boundary_hits == frozen_hits, "Non-tied user hits differ from frozen list.")
        return float(frozen_hits), False
    return certain_hits + open_slots * boundary_hits / group_size, True


def summarize(method, scores, nodes, pairs, labels, user_rows, top_lists, positives, top_k, metrics):
    actual = np.zeros(len(nodes), dtype=np.int64)
    expected = np.zeros(len(nodes))
    slots = np.minimum(top_k, [len(rows) for rows in user_rows])
    tied_users = tied_with_positive_users = 0
    eligible_users = sum(len(rows) > top_k for rows in user_rows)
    for position, user in enumerate(nodes):
        rows = user_rows[position] // 2
        seats = int(slots[position])
        entries = top_lists.get(user, [])
        require(len(entries) == seats, f"{method}/{user}: unexpected number of slots.")
        if not seats:
            continue
        selected = np.array([entry[0] for entry in entries], dtype=np.int64)
        selected_scores = scores[selected]
        ordered = np.sort(scores[rows])[-seats:][::-1]
        require(len(np.unique(selected)) == seats and np.all(np.isin(selected, rows, assume_unique=True))
                and np.array_equal(selected_scores, ordered), f"{method}/{user}: invalid frozen candidate order.")
        for index, (pair_row, score, label, other) in enumerate(entries):
            require(tuple(pairs[pair_row]) == tuple(sorted((user, other))) and score == selected_scores[index]
                    and label == labels[pair_row], f"{method}/{user}: invalid frozen list record.")
        actual[position] = labels[selected].sum()
        expected[position], ties = boundary_expectation(scores[rows], labels[rows], seats, actual[position])
        tied_users += ties
        tied_with_positive_users += ties and positives[position] > 0

    with_slots, with_positives = slots > 0, positives > 0
    require(np.any(with_slots) and np.any(with_positives), "The frozen test needs both user denominators.")
    result = {
        "method": method,
        "precision_users": int(with_slots.sum()),
        "recall_users": int(with_positives.sum()),
        "recommendation_slots": int(slots.sum()),
        "rank_10_11_eligible_users": int(eligible_users),
        "rank_10_11_tied_users": int(tied_users),
        "tied_users_in_recall_pool": int(tied_with_positive_users),
        "users_without_boundary_tie_checked": int(with_slots.sum()) - int(tied_users),
        "rank_10_11_tie_rate": tied_users / eligible_users if eligible_users else None,
        "hits": int(actual.sum()),
        "uniform_expected_hits": float(expected.sum()),
        "macro_precision_at_10": float(np.mean(actual[with_slots] / slots[with_slots])),
        "uniform_expected_macro_precision_at_10": float(np.mean(expected[with_slots] / slots[with_slots])),
        "macro_recall_at_10": float(np.mean(actual[with_positives] / positives[with_positives])),
        "uniform_expected_macro_recall_at_10": float(np.mean(expected[with_positives] / positives[with_positives])),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }
    for key, value in result.items():
        if key in metrics:
            reference = metrics[key]
            same = value == reference or (isinstance(value, float) and reference is not None
                                          and math.isclose(value, reference, rel_tol=0, abs_tol=1e-12))
            require(same, f"{method}: {key} does not match the frozen evaluation.")
    for key in ("macro_precision_at_10", "macro_recall_at_10"):
        result[f"{key}_delta_pp"] = 100 * (result[f"uniform_expected_{key}"] - result[key])
    return result


def run(config_path, output):
    require(not output.exists(), f"Output directory already exists: {output}")
    project = config_path.resolve().parent
    frozen, _, window, _, nodes, pairs, endpoints, source_hashes, labels_path, labels_hash = (
        load_frozen_inputs(config_path.resolve())
    )
    base = project / "results" / "evaluation"
    audit_path = base / "test_metrics.json"
    audit = read_json(audit_path)
    protocol = frozen["final_test"]
    columns = [*protocol["single_features"], *protocol["complete_models"], *protocol["ablations"]]
    require(audit["input_sha256"] == {**source_hashes, "labels": labels_hash}
            and audit["score_columns"] == columns and audit["primary_model"] == frozen["primary_model"]
            and all(audit[field] == window[field] for field in ("start", "end_exclusive", "candidates", "positives")),
            "Frozen test metadata disagrees with its source manifest.")
    for name in ("test_scores.npy", "top10.csv"):
        verify_file(base / name, audit["artifact_sha256"][name])
    verify_file(labels_path, labels_hash)
    values = np.load(base / "test_scores.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(labels_path, allow_pickle=False)
    require(values.dtype == np.float64 and values.shape == (len(pairs), len(columns))
            and labels.shape == (len(pairs),) and labels.dtype == np.uint8 and np.all(labels <= 1)
            and int(labels.sum()) == audit["positives"], "Invalid frozen scores or labels.")
    flat = endpoints.ravel()
    order = np.argsort(flat, kind="stable")
    user_rows = np.split(order, np.searchsorted(flat[order], np.arange(1, len(nodes))))
    positives = np.bincount(endpoints[labels == 1].ravel(), minlength=len(nodes))
    top_lists = read_top_lists(base / "top10.csv", nodes)
    rows = []
    for method in METHODS:
        scores = values[:, columns.index(method)]
        require(np.isfinite(scores).all(), f"{method}: frozen scores must be finite.")
        rows.append(summarize(method, scores, nodes, pairs, labels, user_rows, top_lists[method],
                              positives, protocol["top_k"], audit["metrics"][method]))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tie-sensitivity-", dir=output.parent) as scratch:
        stage = Path(scratch) / output.name
        stage.mkdir()
        table = stage / "tie_sensitivity.csv"
        write_csv(table, rows[0].keys(), (row.values() for row in rows))
        write_json(stage / "tie_sensitivity_audit.json", {
            "analysis": "uniform_random_cutoff_ties_expected_values",
            "snapshot": audit["snapshot"], "primary_model": audit["primary_model"],
            "start": audit["start"], "end_exclusive": audit["end_exclusive"],
            "candidates": audit["candidates"], "positives": audit["positives"],
            "input_sha256": {**audit["input_sha256"], "test_metrics.json": sha256_file(audit_path),
                             **{name: audit["artifact_sha256"][name] for name in ("test_scores.npy", "top10.csv")}},
            "code_sha256": sha256_file(Path(__file__)),
            "artifact_sha256": {table.name: sha256_file(table)},
        })
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, help="New output directory for the comparison and audit.")
    args = parser.parse_args()
    output = args.output or args.config.resolve().parent / "results" / "tie_sensitivity"
    run(args.config, output)
    print(f"Verified frozen evaluation and wrote {output}")


if __name__ == "__main__":
    main()
