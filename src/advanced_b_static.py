"""Fit LR-M5 and freeze candidate scores for the registered static splits."""

import argparse
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import scipy
import sklearn
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from .advanced_b_protocol import CONFIG, FINGERPRINTS, OUTPUT, PROTOCOL
from .advanced_b_split import MANIFEST as SPLIT_MANIFEST, SPLIT_DIR
from .features import (
    COLUMNS, TOLERANCE, adjacency_for, check_small_graph, compute_features,
    pair_indices, sparse_values, spectral_radius,
)
from .rolling_basic import read_json, write_json
from .rolling_evaluate import save_scores
from .rolling_train import CN, PPR, sample_recipes, write_recipe
from .split import require, sha256_file
from .train import fit_lr, save_model


STATIC_DIR = "static"
RECEIPT = "score_receipt.json"
AUDIT = "static_audit.json"
STRUCTURE_COLUMNS = ("cn_zero", "cross_component")


def load_inputs(split_root, case, section, fields, hashes):
    arrays, fingerprints = {}, {}
    for field in fields:
        relative = (case / section / f"{field}.npy").as_posix()
        path = split_root / relative
        require(sha256_file(path) == hashes[relative], f"Split SHA-256 mismatch: {relative}.")
        arrays[field] = np.load(path, allow_pickle=False)
        fingerprints[field] = hashes[relative]
    return arrays, fingerprints


def extract_features(graph, parameters, name):
    nodes, edges, candidates = (graph[field] for field in ("nodes", "edges", "candidates"))
    adjacency = adjacency_for(nodes, edges)
    pairs = pair_indices(nodes, candidates)
    left, right = pairs.T
    keys = left * len(nodes) + right
    require(len(pairs) == len(nodes) * (len(nodes) - 1) // 2 - len(edges)
            and np.all(left < right) and np.all(keys[1:] > keys[:-1])
            and not np.any(sparse_values(adjacency, left, right)),
            f"{name}: invalid canonical nonedge candidate list.")
    spectrum = spectral_radius(adjacency, name)
    beta = parameters["katz_beta"]
    product = beta * spectrum["spectral_radius"]
    margin = beta * spectrum["absolute_residual"] + 16 * np.finfo(np.float64).eps
    require(product + margin < 1, f"{name}: Katz convergence failed (beta * radius = {product}).")
    matrix, checks = compute_features(adjacency, pairs, beta, parameters["ppr_alpha"], parameters["block_size"])
    tolerance = parameters["residual_tolerance"]
    require(matrix.shape == (len(pairs), len(COLUMNS)) and matrix.dtype == np.float64
            and 0 <= checks["katz"]["max_residual_l1"] < tolerance
            and 0 <= checks["ppr"]["max_residual_l1"] < tolerance
            and 0 <= checks["ppr"]["max_probability_mass_error"] < tolerance,
            f"{name}: feature shape, precision or residual check failed.")
    return matrix, {**spectrum, "beta_times_radius": product,
                    "convergence_margin": float(margin), **checks}


def fit_static(directory, train, matrix, training, evaluation):
    candidates, pool, labels = (train[field] for field in ("candidates", "pool_indices", "labels"))
    require(pool.ndim == 1 and pool.dtype.kind in "iu"
            and labels.shape == pool.shape and labels.dtype == np.uint8 and np.all(labels <= 1)
            and np.all((0 <= pool) & (pool < len(candidates))) and np.all(pool[1:] > pool[:-1]),
            "Training labels and full candidate indices are misaligned.")
    sampling = training["sampling"]
    positives, recipes, skipped, hard_pool_size = sample_recipes(
        labels, candidates[pool], matrix[pool, PPR], sampling, evaluation["pair_hash_payload"]
    )
    require("M5" in recipes, f"M5 is infeasible: {skipped.get('M5')}.")
    mixed = recipes["M5"]
    count = len(positives)
    require(len(mixed["uniform"]) == sampling["mixed_uniform_ratio"] * count
            and len(mixed["hard"]) + len(mixed["fallback"]) == sampling["mixed_hard_ratio"] * count,
            "M5 sample ratios disagree with the registered recipe.")
    full_labels = np.full(len(candidates), 2, dtype=np.uint8)
    full_labels[pool] = labels
    mapped = {source: pool[rows] for source, rows in mixed.items()}
    rows, sample = write_recipe(directory, "M5", pool[positives], mapped, candidates, full_labels, matrix)
    require(np.all(full_labels[rows] <= 1), "M5 includes an excluded candidate.")

    settings = dict(training["lr"])
    family = settings.pop("family")
    model, info = fit_lr(matrix[rows], full_labels[rows], family, None, settings)
    scaler = model.named_steps["scaler"]
    require(info["converged"] and scaler.n_samples_seen_ == len(rows)
            and np.allclose(scaler.mean_, matrix[rows].mean(axis=0)),
            "LR convergence or training-only scaler check failed.")
    saved = save_model(directory, training["model"], model,
                       {**info, "recipe": "M5", "rows": len(rows), "sample_sha256": sample["sha256"]})
    return saved, {**sample, "seed": sampling["seed"], "hard_pool_size": hard_pool_size,
                   "negative_pool": len(pool) - count}


def compute_case(stage, train, score, parameters, training, evaluation, name):
    train_matrix, train_checks = extract_features(train, parameters, f"{name}/train")
    model, sample = fit_static(stage, train, train_matrix, training, evaluation)
    del train_matrix

    score_matrix, score_checks = extract_features(score, parameters, f"{name}/score")
    method = training["model"]
    score_hash = save_scores(stage / "scores.npy", score_matrix, [method],
                             {method: (stage / model["file"],)})
    _, components = connected_components(adjacency_for(score["nodes"], score["edges"]), directed=False)
    left, right = pair_indices(score["nodes"], score["candidates"]).T
    structure = np.column_stack((score_matrix[:, CN] == 0, components[left] != components[right]))
    require(int(structure[:, 1].sum()) == score_checks["cross_component_pairs"],
            f"{name}: cross-component diagnostics disagree with feature extraction.")
    np.save(stage / "score_structure.npy", structure, allow_pickle=False)
    return {
        "training_features": train_checks, "scoring_features": score_checks,
        "sampling": sample, "model": model,
        "score_columns": [method], "score_shape": [len(score_matrix), 1],
        "structure_columns": list(STRUCTURE_COLUMNS),
        "artifact_sha256": {
            model["file"]: model["sha256"], sample["file"]: sample["sha256"], "scores.npy": score_hash,
            "score_structure.npy": sha256_file(stage / "score_structure.npy"),
        },
    }


def run_case(output, split_root, case, hashes, protocol, environment):
    train, train_hashes = load_inputs(
        split_root, case, "train", ("nodes", "edges", "candidates", "pool_indices", "labels"), hashes
    )
    score, score_hashes = load_inputs(split_root, case, "score", ("nodes", "edges", "candidates"), hashes)
    features, training, evaluation = (protocol[field] for field in ("features", "training", "evaluation"))
    key = {"fold": case.parts[0], "seed": int(case.name), "train_sha256": train_hashes,
           "score_sha256": score_hashes, "features": features, "training": training,
           "pair_hash_payload": evaluation["pair_hash_payload"], **environment}
    target = output / case
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with TemporaryDirectory(prefix=".static-", dir=target.parent) as temp:
            stage = Path(temp) / case.name
            stage.mkdir()
            started = perf_counter()
            result = compute_case(stage, train, score, features, training, evaluation, case.as_posix())
            write_json(stage / RECEIPT, {"inputs": key, "status": "ready", **result,
                                          "elapsed_seconds": perf_counter() - started})
            try:
                stage.rename(target)
            except FileExistsError:
                pass
    receipt_path = target / RECEIPT
    receipt = read_json(receipt_path)
    require(receipt["status"] == "ready" and receipt["inputs"] == key, f"{case}: stale score receipt.")
    for filename, digest in receipt["artifact_sha256"].items():
        require(sha256_file(target / filename) == digest, f"{case}: output SHA-256 mismatch for {filename}.")
    return {"status": "ready", "receipt": (case / RECEIPT).as_posix(),
            "receipt_sha256": sha256_file(receipt_path), "score_rows": receipt["score_shape"][0]}


def run(config_path, pilot_only):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT
    protocol_path = root / PROTOCOL
    inventory_path = root / FINGERPRINTS
    protocol = read_json(protocol_path)
    inventory = read_json(inventory_path)
    split_root = root / SPLIT_DIR
    manifest_path = split_root / SPLIT_MANIFEST
    manifest = read_json(manifest_path)
    sources = ("src/advanced_b_static.py", "src/features.py", "src/rolling_train.py", "src/train.py",
               "src/modeling.py", "src/rolling_evaluate.py", "src/evaluate.py", "src/prepare.py", "src/split.py")
    code = {name: sha256_file(project / name) for name in sources}
    upstream = manifest["inputs"]["sha256"]
    require(protocol["settings"] == read_json(config_path)
            and sha256_file(config_path) == inventory[config_path.name]
            and code["src/features.py"] == inventory["src/features.py"]
            and all(sha256_file(project / path) == digest for path, digest in upstream.items()),
            "Configuration, feature implementation or static split inputs changed after registration.")
    features = protocol["features"]
    require(tuple(features["columns"]) == COLUMNS and features["dtype"] == "float64"
            and features["residual_tolerance"] == TOLERANCE and features["katz_beta"] > 0,
            "Invalid registered feature settings.")
    environment = {"code_sha256": code, "versions": {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
    }}
    output = root / STATIC_DIR
    output.mkdir(exist_ok=True)
    static = protocol["settings"]["static"]
    pilot = (static["pilot"]["fold"], static["pilot"]["seed"])
    schedule = [(fold, seed) for fold in protocol["folds"] for seed in static["seeds"]]
    require({(row["fold"], row["seed"]) for row in manifest["rows"]} == set(schedule),
            "The static split manifest does not cover the registered schedule.")
    cases = [pilot] if pilot_only else [pilot, *(item for item in schedule if item != pilot)]
    results = {}
    with threadpool_limits(limits=features["solver_threads"]):
        small_graph = check_small_graph(features["ppr_alpha"])
        for fold, seed in cases:
            case = Path(fold) / str(seed)
            try:
                result = run_case(output, split_root, case, manifest["artifact_sha256"], protocol, environment)
            except (ValueError, RuntimeError, OSError, KeyError) as error:
                result = {"status": "not_comparable", "reason": str(error)}
            results[case.as_posix()] = result
            print(f"{case.as_posix()}: {result['status']} {result.get('reason', result.get('score_rows'))}", flush=True)
            if (fold, seed) == pilot and result["status"] != "ready":
                break
    complete = len(results) == len(schedule) and all(row["status"] == "ready" for row in results.values())
    audit = {"complete": complete, "pilot_only": pilot_only, "small_graph": small_graph,
             "split_manifest_sha256": sha256_file(manifest_path), "runs": results}
    filename = "pilot_audit.json" if pilot_only else AUDIT
    with TemporaryDirectory(prefix=".static-audit-", dir=output) as temp:
        staged_audit = Path(temp) / filename
        write_json(staged_audit, audit)
        staged_audit.replace(output / filename)
    return all(row["status"] == "ready" for row in results.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    try:
        ready = run(args.config, args.pilot)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Advanced B static training failed: {error}\n")
    if not ready:
        parser.exit(1, f"Some static scores are unavailable. Inspect {OUTPUT / STATIC_DIR}.\n")


if __name__ == "__main__":
    main()
