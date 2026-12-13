"""Exercise Advanced B's frozen-score boundary on a synthetic graph."""

import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from .advanced_b_evaluate import static_result
from .advanced_b_protocol import csv_rows
from .advanced_b_split import HOLDOUT, SPLIT_DIR, pair_partition, training_data, write_split
from .advanced_b_static import RECEIPT, STATIC_DIR, run_case
from .features import TOLERANCE
from .rolling_basic import read_json, write_json
from .split import require, sha256_file


FOLD = "fixture"
SEED = 42
CASE = Path(FOLD) / str(SEED)
METHOD = "LR-M5"
BACKGROUND = {
    (1, 2), (1, 3), (1, 4), (1, 6), (1, 7), (1, 9), (1, 10), (1, 11), (1, 13),
    (2, 5), (2, 8), (2, 12), (4, 14), (15, 17), (15, 18), (16, 17), (17, 19),
}
SUPERVISION = {(1, 12), (2, 11), (15, 19)}
HIDDEN = {(1, 5), (4, 15), (6, 20)}
FIXTURE = {
    "edge_targets": {"background": 28, "supervision": 8, "holdout": 8},
    "prefix": {"start": 0, "end_exclusive": 3},
    "train": {"start": 1},
    "validation": {"start": 2},
}


def check_excluded_training_row(assign, candidates, pool):
    blocked = next(index for index, pair in enumerate(candidates) if assign(*map(int, pair)) == HOLDOUT)
    require(blocked not in pool, "Fixture unexpectedly includes the holdout row.")
    injected = np.sort(np.append(pool, blocked))
    with patch("src.advanced_b_split.np.flatnonzero", return_value=injected):
        try:
            training_data(BACKGROUND, SUPERVISION, assign, 8)
        except ValueError as error:
            require(str(error) == "Training candidates and partition counts do not reconcile.",
                    f"Unexpected split failure: {error}")
            return {"candidate": candidates[blocked].tolist(), "assertion": str(error)}
    raise AssertionError("Training split accepted a holdout candidate.")


def run_scoring(root, hashes, protocol, env):
    run = run_case(root / STATIC_DIR, root / SPLIT_DIR, CASE, hashes, protocol, env)
    location = root / STATIC_DIR / CASE
    return run, location, read_json(location / RECEIPT)


def select_permutation(labels, pairs, assign, scores, first_top10):
    appearances = np.bincount([int(row["pair_row"]) for row in first_top10], minlength=len(pairs))
    fixed = next(index for index, pair in enumerate(pairs) if tuple(pair) == (4, 15))
    removed = next(index for index, pair in enumerate(pairs) if tuple(pair) == (1, 5))
    require(labels[fixed] == labels[removed] == 1, "The two fixture positives must be in the score pool.")
    replaced = next((index for index, pair in enumerate(pairs)
                     if labels[index] == 0 and assign(*map(int, pair)) == HOLDOUT
                     and not (set(pair) & set(pairs[fixed]))
                     and appearances[index] != appearances[removed] and scores[index] != scores[removed]), None)
    require(replaced is not None, "Fixture needs a same-size label swap that changes Top-10 hits.")
    permuted = labels.copy()
    permuted[[removed, replaced]] = permuted[[replaced, removed]]
    return permuted, (fixed, removed, replaced), appearances


def verify_model(first, second, name):
    models = [joblib.load(location / name) for location in (first, second)]
    for step, fields in {
        "scaler": ("mean_", "var_", "scale_", "n_samples_seen_"),
        "classifier": ("coef_", "intercept_", "classes_", "n_iter_"),
    }.items():
        for field in fields:
            np.testing.assert_array_equal(*(getattr(model.named_steps[step], field) for model in models))


def check(project, scratch):
    partition = read_json(project / "config.advanced_b.json")["static"]["partition"]
    settings = read_json(project / "config.rolling_basic.json")
    lr = {"model": METHOD, "lr": settings["models"]["lr"], "sampling": settings["sampling"]}
    protocol = {
        "features": {"katz_beta": 0.05, "ppr_alpha": settings["features"]["ppr_alpha"],
                     "block_size": 8, "residual_tolerance": TOLERANCE},
        "training": lr,
        "evaluation": settings["evaluation"],
    }
    env = {"versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                        "joblib": joblib.__version__}}
    assign = pair_partition(FOLD, SEED, FIXTURE["edge_targets"], partition)
    edges = BACKGROUND | SUPERVISION | HIDDEN
    roots = (scratch / "original", scratch / "permuted")
    hashes, splits = [], []
    for root in roots:
        manifest = {}
        splits.append(write_split(root / SPLIT_DIR, FOLD, SEED, FIXTURE, edges, partition, 8, manifest))
        hashes.append(manifest)
    require(hashes[0] == hashes[1] and splits[0] == splits[1], "Fixture splits differ before the label swap.")
    split = splits[0]
    require(split["test_hidden_only_nodes"] == 1 and split["test_excluded_hidden_edges"] == 1
            and split["test_positives"] == 2 and split["train_positives"] == len(SUPERVISION),
            "Fixture must include visible positives and a hidden-only node.")
    require(20 not in np.load(roots[0] / SPLIT_DIR / CASE / "score/nodes.npy"),
            "The hidden-only node became visible.")
    require(split["train_pool"] - split["train_positives"] >= 5 * split["train_positives"],
            "Fixture must support M5.")
    split_case = roots[0] / SPLIT_DIR / CASE
    candidates = np.load(split_case / "score/candidates.npy", allow_pickle=False)
    train = np.load(split_case / "train/candidates.npy", allow_pickle=False)
    pool = np.load(split_case / "train/pool_indices.npy", allow_pickle=False)
    require(all(assign(*map(int, pair)) != HOLDOUT for pair in train[pool]), "Holdout leaked into training.")
    rejection = check_excluded_training_row(assign, train, pool)

    first, first_dir, first_receipt = run_scoring(roots[0], hashes[0], protocol, env)
    structures = np.load(first_dir / "score_structure.npy", allow_pickle=False)
    require(np.any(structures[:, 1]), "Fixture needs cross-component candidates.")
    first_settlement = roots[0] / "settled"
    first_settlement.mkdir()
    before = static_result(roots[0], first_settlement, split, protocol, hashes[0], first)
    top_before = list(csv_rows(first_settlement / "top10.csv"))
    original_scores = np.load(first_dir / "scores.npy", allow_pickle=False)
    label_path = (CASE / "holdout/labels.npy").as_posix()
    original = np.load(roots[0] / SPLIT_DIR / label_path, allow_pickle=False)
    permuted, (fixed, removed, replaced), appearances = select_permutation(
        original, candidates, assign, original_scores[:, 0], top_before)
    require(original.sum() == permuted.sum() == 2 and np.count_nonzero(original != permuted) == 2,
            "The permutation must move exactly one positive.")
    alternate_path = roots[1] / SPLIT_DIR / label_path
    np.save(alternate_path, permuted, allow_pickle=False)
    hashes[1][label_path] = sha256_file(alternate_path)
    require({key for key in hashes[0] if hashes[0][key] != hashes[1][key]} == {label_path},
            "Unexpected fixture input change.")

    second, second_dir, second_receipt = run_scoring(roots[1], hashes[1], protocol, env)
    for field in ("inputs", "score_columns", "score_shape", "sampling", "model", "artifact_sha256"):
        require(first_receipt[field] == second_receipt[field], f"Scoring receipt changed: {field}.")
    require(set(first_receipt["inputs"]["score_sha256"]) == {"nodes", "edges", "candidates"},
            "Unexpected scoring-side inputs.")
    sample = first_receipt["sampling"]["file"]
    require((first_dir / sample).read_bytes() == (second_dir / sample).read_bytes(),
            "The training sample rows changed.")
    sources = [row["source"] for row in csv_rows(first_dir / sample)]
    require(sources.count("uniform") == 12 and sources.count("hard") == 3 and "fallback" not in sources,
            "Fixture must exercise both M5 negative sources.")
    verify_model(first_dir, second_dir, first_receipt["model"]["file"])
    np.testing.assert_array_equal(original_scores, np.load(second_dir / "scores.npy", allow_pickle=False))

    second_settlement = roots[1] / "settled"
    second_settlement.mkdir()
    after = static_result(roots[1], second_settlement, split, protocol, hashes[1], second)
    top_after = list(csv_rows(second_settlement / "top10.csv"))
    for old, new in zip(top_before, top_after, strict=True):
        candidate_row = int(old["pair_row"])
        require({key: value for key, value in old.items() if key != "label"}
                == {key: value for key, value in new.items() if key != "label"},
                "Top-10 order or scores changed.")
        require(int(old["label"]) == original[candidate_row] and int(new["label"]) == permuted[candidate_row],
                "Settlement did not use the corresponding label file.")
    manual_before = int(appearances[fixed] + appearances[removed])
    manual_after = int(appearances[fixed] + appearances[replaced])
    require(before["status"] == after["status"] == "ready" and before["hits"] == manual_before
            and after["hits"] == manual_after and manual_before != manual_after,
            "Manual directional hit counts disagree with settlement.")
    return {
        "status": "passed",
        "environment": env["versions"],
        "seed": SEED,
        "fixture": {key: split[key] for key in ("train_pool", "train_positives", "score_nodes",
                                                "score_candidates", "test_hidden_only_nodes")},
        "cross_component_candidates": int(structures[:, 1].sum()),
        "same_score_inputs": sorted(first_receipt["inputs"]["score_sha256"]),
        "training_sample_sources": {"positive": split["train_positives"], "uniform": 12, "hard": 3},
        "same_artifact_sha256": first_receipt["artifact_sha256"],
        "top10_rows": len(top_before),
        "label_sha256": [entry[label_path] for entry in hashes],
        "positive_pairs": {"fixed": candidates[fixed].tolist(), "removed": candidates[removed].tolist(),
                           "replacement": candidates[replaced].tolist()},
        "top10_appearances": {key: int(appearances[index]) for key, index in
                             (("fixed", fixed), ("removed", removed), ("replacement", replaced))},
        "hits": {"original": manual_before, "permuted": manual_after},
        "ap": {"original": before["average_precision"], "permuted": after["average_precision"]},
        "holdout_injection_rejected": rejection,
    }


def main():
    project = Path(__file__).resolve().parent.parent
    with TemporaryDirectory(prefix="college-msg-b-labels-") as scratch, threadpool_limits(limits=1):
        result = check(project, Path(scratch))
        write_json(Path(scratch) / "verification.json", result)
        print((Path(scratch) / "verification.json").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
