"""Compute and verify the five preregistered rolling feature matrices."""

import argparse
from pathlib import Path
from shutil import rmtree
from time import perf_counter
from uuid import uuid4

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from . import features
from .features import (
    COLUMNS, TOLERANCE, adjacency_for, check_small_graph, compute_features,
    load_array, pair_indices, sparse_values, spectral_radius,
)
from .rolling_basic import OUTPUT_DIR, PROTOCOL_FILE, build_protocol, read_json, write_json
from .rolling_split import AUDIT_FILE as SPLIT_AUDIT
from .split import require, sha256_file


AUDIT_FILE = "features_audit.json"
MATRIX_FILE = "features.npy"
SNAPSHOT_AUDIT = "snapshot_audit.json"
INPUTS = ("nodes", "edges", "candidates")


def load_graph(split_root, snapshot, info, hashes):
    nodes = load_array(split_root, snapshot, "nodes", hashes)
    edges = load_array(split_root, snapshot, "edges", hashes)
    require(len(nodes) == info["nodes"] and len(edges) == info["edges"],
            f"{snapshot}: snapshot size disagrees with the split audit.")
    return nodes, adjacency_for(nodes, edges)


def snapshot_features(output, split_root, snapshot, info, hashes, parameters, graph, spectrum):
    input_hashes = {stem: hashes[f"{snapshot}/{stem}.npy"] for stem in INPUTS}
    key = {"snapshot": snapshot, "parameters": parameters, "input_sha256": input_hashes}
    beta = parameters["katz_beta"]
    product = beta * spectrum["spectral_radius"]
    margin = beta * spectrum["absolute_residual"] + 16 * np.finfo(np.float64).eps
    stats = {
        **spectrum,
        "beta_times_radius": product,
        "convergence_margin": float(margin),
    }
    if product + margin >= 1:
        return {
            **key, **stats, "status": "not_comparable",
            "reason": "The preregistered beta cannot be shown to satisfy beta * spectral_radius < 1.",
        }

    target = output / snapshot
    matrix_path = target / MATRIX_FILE
    require(sha256_file(split_root / snapshot / "candidates.npy") == input_hashes["candidates"],
            f"{snapshot}: candidate file fingerprint disagrees with the split audit.")
    if target.exists():
        result = read_json(target / SNAPSHOT_AUDIT)
        require(all(result[name] == value for name, value in key.items())
                and result["status"] == "ready" and result["sha256"] == sha256_file(matrix_path)
                and result["shape"] == [info["candidates"], len(COLUMNS)]
                and 0 <= result["katz"]["max_residual_l1"] < TOLERANCE
                and 0 <= result["ppr"]["max_residual_l1"] < TOLERANCE
                and 0 <= result["ppr"]["max_probability_mass_error"] < TOLERANCE,
                f"{snapshot}: cached features disagree with the registered inputs or matrix hash.")
        return result

    started = perf_counter()
    nodes, adjacency = graph
    candidates = np.load(split_root / snapshot / "candidates.npy", allow_pickle=False)
    pairs = pair_indices(nodes, candidates)
    left, right = pairs.T
    keys = left * len(nodes) + right
    require(len(pairs) == info["candidates"] and np.all(left < right)
            and np.all(keys[1:] > keys[:-1])
            and not np.any(sparse_values(adjacency, left, right)),
            f"{snapshot}: invalid canonical candidate rows.")
    try:
        matrix, checks = compute_features(
            adjacency, pairs, beta, parameters["ppr_alpha"], parameters["block_size"]
        )
    except (ValueError, RuntimeError) as exc:
        return {**key, **stats, "status": "not_comparable", "reason": str(exc)}

    require(matrix.shape == (len(pairs), len(COLUMNS)) and matrix.dtype == np.float64,
            f"{snapshot}: unexpected feature matrix shape or dtype.")
    stage = target.with_name(f".features-{uuid4().hex}")
    stage.mkdir()
    try:
        np.save(stage / MATRIX_FILE, matrix, allow_pickle=False)
        result = {
            **key, **stats, **checks, "status": "ready",
            "shape": list(matrix.shape),
            "file": f"{snapshot}/{MATRIX_FILE}",
            "sha256": sha256_file(stage / MATRIX_FILE),
            "size_bytes": (stage / MATRIX_FILE).stat().st_size,
            "elapsed_seconds": perf_counter() - started,
        }
        write_json(stage / SNAPSHOT_AUDIT, result)
        stage.rename(target)
    finally:
        if stage.exists():
            rmtree(stage)
    return result


def extract(config_path, pilot=False, output=None):
    config_path = config_path.resolve()
    rolling_root = config_path.parent / OUTPUT_DIR
    protocol_path = rolling_root / PROTOCOL_FILE
    protocol = read_json(protocol_path)
    require(protocol == build_protocol(read_json(config_path)),
            "The configuration differs from the registered rolling protocol.")
    settings = protocol["settings"]["features"]
    alpha = settings["ppr_alpha"]
    multiplier = settings["katz_multiplier"]
    block_size = settings["block_size"]
    require(tuple(settings["columns"]) == COLUMNS and 0 < alpha < 1 and 0 < multiplier < 1
            and type(block_size) is int and block_size > 0,
            "Invalid rolling feature settings.")

    split_root = rolling_root / "split"
    split_path = split_root / SPLIT_AUDIT
    split = read_json(split_path)
    protocol_hash = sha256_file(protocol_path)
    require(split["input_sha256"][f"{OUTPUT_DIR.as_posix()}/{PROTOCOL_FILE}"] == protocol_hash,
            "The split was generated under a different protocol.")
    folds = split["folds"]
    expected_folds = {
        name: {
            "role": fold["role"],
            "train_snapshot": str(fold["train"]["start"]),
            "validation_snapshot": str(fold["validation"]["start"]),
        }
        for name, fold in protocol["folds"].items()
    }
    require(folds == expected_folds, "The split folds differ from the registered windows.")
    snapshots = split["snapshots"]
    hashes = split["artifact_sha256"]
    first = folds["W1"]["train_snapshot"]
    ids = sorted({fold[field] for fold in folds.values()
                  for field in ("train_snapshot", "validation_snapshot")}, key=int)
    if pilot:
        ids = [first, folds["W1"]["validation_snapshot"]]
    output = output if output is not None else rolling_root / "features"
    output.mkdir(parents=True, exist_ok=True)
    reference_graph = load_graph(split_root, first, snapshots[first], hashes)
    reference_spectrum = spectral_radius(reference_graph[1], first)
    beta = multiplier / reference_spectrum["spectral_radius"]
    parameters = {
        "columns": list(COLUMNS),
        "dtype": "float64",
        "ppr_alpha": alpha,
        "katz_multiplier": multiplier,
        "katz_beta": beta,
        "katz_reference_snapshot": first,
        "block_size": block_size,
        "residual_tolerance": TOLERANCE,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "solver_threads": 1,
        "feature_code_sha256": sha256_file(Path(features.__file__)),
    }
    checks = check_small_graph(alpha)
    results = {}
    blocking_snapshot = None
    for snapshot in ids:
        if blocking_snapshot is not None:
            results[snapshot] = {
                "status": "skipped", "reason": f"Five-feature comparisons stopped at {blocking_snapshot}.",
            }
            continue
        info = snapshots[snapshot]
        graph = reference_graph if snapshot == first else load_graph(split_root, snapshot, info, hashes)
        try:
            spectrum = reference_spectrum if snapshot == first else spectral_radius(graph[1], snapshot)
        except ValueError as exc:
            result = {"status": "not_comparable", "reason": str(exc)}
        else:
            result = snapshot_features(output, split_root, snapshot, info, hashes, parameters, graph, spectrum)
        results[snapshot] = result
        if result["status"] != "ready":
            blocking_snapshot = snapshot

    selected_folds = {"W1": folds["W1"]} if pilot else folds
    audit = {
        **parameters,
        "protocol_sha256": protocol_hash,
        "split_audit_sha256": sha256_file(split_path),
        "small_graph": checks,
        "snapshots": results,
        "folds": {
            name: {
                **fold,
                "status": "ready" if all(results[fold[field]]["status"] == "ready"
                                         for field in ("train_snapshot", "validation_snapshot"))
                else "not_comparable",
            }
            for name, fold in selected_folds.items()
        },
        "total_size_bytes": sum(result.get("size_bytes", 0) for result in results.values()),
    }
    path = output / ("pilot_audit.json" if pilot else AUDIT_FILE)
    temporary = path.with_name(f".{path.name}-{uuid4().hex}")
    try:
        write_json(temporary, audit)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.rolling_basic.json"))
    parser.add_argument("--pilot", action="store_true", help="Build and audit the two W1 snapshots.")
    options = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            audit = extract(options.config, options.pilot)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Rolling features failed: {exc}\n")
    print(f"Katz beta: {audit['katz_beta']:.14g}", flush=True)
    for snapshot, stats in audit["snapshots"].items():
        if stats["status"] == "ready":
            print(f"{snapshot}: {stats['shape']}, beta*lambda={stats['beta_times_radius']:.8f}, "
                  f"{stats['elapsed_seconds']:.2f}s to build, {stats['size_bytes']:,} bytes.", flush=True)
        else:
            print(f"{snapshot}: {stats['status']}. {stats['reason']}", flush=True)
    unusable = [name for name, fold in audit["folds"].items() if fold["status"] != "ready"]
    if unusable:
        parser.exit(1, f"Five-feature comparisons unavailable for {', '.join(unusable)}. See the audit.\n")


if __name__ == "__main__":
    main()
