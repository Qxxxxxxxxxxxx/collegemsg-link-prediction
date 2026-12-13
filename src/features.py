"""Compute five structural features from the frozen CollegeMsg snapshots."""

import argparse
import json
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackNoConvergence, eigsh, splu

from .split import require, sha256_file


WINDOWS = ("train", "validation", "test")
COLUMNS = ("CN", "Jaccard", "AA", "Katz", "PPR")
TOLERANCE = 1e-8
NEGATIVE_TOLERANCE = 1e-12


def pair_indices(nodes, pairs):
    require(pairs.ndim == 2 and pairs.shape[1] == 2 and pairs.dtype.kind in "iu",
            "Expected a two-column integer pair array.")
    positions = np.searchsorted(nodes, pairs)
    require(np.all(positions < len(nodes)) and np.array_equal(nodes[positions], pairs),
            "A pair endpoint is missing from the snapshot nodes.")
    return positions


def adjacency_for(nodes, edges):
    require(nodes.ndim == 1 and nodes.dtype.kind in "iu" and len(nodes) > 0
            and np.all(nodes[1:] > nodes[:-1]), "Snapshot nodes must be unique and ascending.")
    left, right = pair_indices(nodes, edges).T
    require(np.all(left < right), "Historical edges must be canonical and loop-free.")
    rows = np.r_[left, right]
    columns = np.r_[right, left]
    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, columns)), shape=(len(nodes), len(nodes))
    )
    require(adjacency.nnz == len(rows), "Historical edges contain duplicates.")
    return adjacency


def source_blocks(sources, node_count, block_size):
    order = np.argsort(sources, kind="stable")
    offsets = np.searchsorted(sources[order], np.arange(0, node_count, block_size))
    return np.split(order, offsets[1:])


def sparse_values(matrix, rows, columns):
    return np.asarray(matrix[rows, columns]).ravel()


def spectral_radius(adjacency, name):
    try:
        values, vectors = eigsh(
            adjacency, k=1, which="LA", v0=np.ones(adjacency.shape[0]), tol=1e-12
        )
    except ArpackNoConvergence as error:
        raise ValueError(f"{name}: sparse eigensolver did not converge.") from error
    radius = float(values[0])
    vector = vectors[:, 0]
    absolute = float(np.linalg.norm(adjacency @ vector - radius * vector) / np.linalg.norm(vector))
    relative = absolute / abs(radius) if radius else float("inf")
    require(radius > 0 and np.isfinite(relative) and relative < TOLERANCE,
            f"{name}: invalid spectral radius or residual ({radius}, {relative}).")
    return {"spectral_radius": radius, "absolute_residual": absolute, "relative_residual": relative}


def choose_beta(spectra, coefficients):
    # Scale beta using the training graph, then check beta * spectral radius < 1 on every snapshot.
    attempts = []
    for coefficient in coefficients:
        beta = coefficient / spectra["train"]["spectral_radius"]
        products = {name: beta * result["spectral_radius"] for name, result in spectra.items()}
        attempts.append({"coefficient": coefficient, "beta": beta, "beta_times_radius": products})
        for name, product in products.items():
            margin = beta * spectra[name]["absolute_residual"] + 16 * np.finfo(np.float64).eps
            require(abs(1 - product) > margin,
                    f"{name}: cannot establish strict Katz convergence at beta*lambda={product}.")
        if all(product < 1 for product in products.values()):
            return beta, attempts
    raise ValueError(f"No Katz coefficient converged. Spectra: {spectra}. Attempts: {attempts}.")


def transition_system(adjacency, degrees, alpha):
    # Give isolated nodes a self-transition so every row still sums to one.
    inverse_degree = np.divide(1, degrees, out=np.zeros_like(degrees), where=degrees > 0)
    transition = sparse.diags(inverse_degree) @ adjacency + sparse.diags((degrees == 0).astype(float))
    return (sparse.eye(adjacency.shape[0], format="csc") - alpha * transition.T).tocsc()


def solve_features(system, node_count, block_size, left, right, left_blocks,
                   right_blocks=None, rhs_scale=1.0):
    # Reuse one sparse factorization and solve for a block of source nodes at a time.
    factor = splu(system)
    scores = np.zeros(len(left), dtype=np.float64)
    max_residual = 0.0
    max_mass_error = 0.0
    for index, start in enumerate(range(0, node_count, block_size)):
        width = min(block_size, node_count - start)
        local = np.arange(width)
        rhs = np.zeros((node_count, width), dtype=np.float64, order="F")
        rhs[start + local, local] = rhs_scale
        solved = factor.solve(rhs)
        require(np.all(np.isfinite(solved)) and solved.min() >= -NEGATIVE_TOLERANCE,
                "Sparse solve produced non-finite or materially negative scores.")
        block_residual = np.abs(system @ solved - rhs).sum(axis=0).max()
        max_residual = max(max_residual, float(block_residual))
        np.maximum(solved, 0, out=solved)
        entries = left_blocks[index]
        scores[entries] += solved[right[entries], left[entries] - start]
        if right_blocks is not None:
            max_mass_error = max(max_mass_error, float(np.abs(solved.sum(axis=0) - 1).max()))
            entries = right_blocks[index]
            scores[entries] += solved[left[entries], right[entries] - start]
    stats = {"max_residual_l1": max_residual}
    require(max_residual < TOLERANCE, f"Sparse solve residual exceeded tolerance: {max_residual}.")
    if right_blocks is not None:
        # Average the two PPR directions to score an unordered pair.
        scores *= 0.5
        require(max_mass_error < TOLERANCE, f"PPR probability mass error: {max_mass_error}.")
        stats["max_probability_mass_error"] = max_mass_error
    return scores, stats


def compute_features(adjacency, pairs, beta, alpha, block_size):
    node_count = adjacency.shape[0]
    left, right = pairs.T
    left_blocks = source_blocks(left, node_count, block_size)
    right_blocks = source_blocks(right, node_count, block_size)
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    weights = np.zeros_like(degrees)
    shared = degrees > 1
    weights[shared] = 1 / np.log(degrees[shared])
    weighted = (sparse.diags(weights) @ adjacency).tocsr()
    features = np.zeros((len(pairs), len(COLUMNS)), dtype=np.float64)

    # Two-step walks count common neighbors. Weighting the intermediate node gives Adamic–Adar.
    for index, start in enumerate(range(0, node_count, block_size)):
        entries = left_blocks[index]
        if not len(entries):
            continue
        local_rows = left[entries] - start
        columns = right[entries]
        adjacency_block = adjacency[start:start + block_size]
        features[entries, 0] = sparse_values(adjacency_block @ adjacency, local_rows, columns)
        features[entries, 2] = sparse_values(adjacency_block @ weighted, local_rows, columns)
    cn = features[:, 0]
    union = degrees[left] + degrees[right] - cn
    np.divide(cn, union, out=features[:, 1], where=union > 0)

    # For distinct endpoints, the Katz score is the corresponding entry of (I - beta A)^(-1).
    katz_system = (sparse.eye(node_count, format="csc") - beta * adjacency).tocsc()
    features[:, 3], katz_stats = solve_features(
        katz_system, node_count, block_size, left, right, left_blocks
    )
    ppr_system = transition_system(adjacency, degrees, alpha)
    features[:, 4], ppr_stats = solve_features(
        ppr_system, node_count, block_size, left, right, left_blocks, right_blocks, 1 - alpha
    )

    _, components = connected_components(adjacency, directed=False)
    cross = components[left] != components[right]
    features[cross] = 0
    require(np.all(np.isfinite(features)) and np.all(features >= 0), "Invalid structural feature.")
    return features, {
        "cross_component_pairs": int(cross.sum()),
        "katz": katz_stats,
        "ppr": ppr_stats,
    }


def check_small_graph(alpha):
    nodes = np.array([1, 2, 3, 10, 11, 12, 13, 20])
    edges = np.array([[1, 2], [2, 3], [10, 11], [11, 12], [12, 13]])
    adjacency = adjacency_for(nodes, edges)
    pair_ids = np.array([[3, 20], [1, 3], [2, 10], [1, 20], [11, 20], [10, 12]])
    pairs = pair_indices(nodes, pair_ids)
    left, right = pairs.T
    beta = 0.25
    dense = adjacency.toarray()
    identity = np.eye(len(nodes))
    degrees = dense.sum(axis=1)
    transition = dense.copy()
    connected = degrees > 0
    transition[connected] /= degrees[connected, None]
    transition[~connected, ~connected] = 1
    katz = np.linalg.solve(identity - beta * dense, identity) - identity
    restart = np.linalg.solve(identity - alpha * transition.T, (1 - alpha) * identity)
    expected = np.zeros((len(pairs), len(COLUMNS)))
    expected[1, :3] = [1, 1, 1 / np.log(2)]
    expected[5, :3] = [1, 0.5, 1 / np.log(2)]
    expected[:, 3] = katz[left, right]
    expected[:, 4] = (restart[left, right] + restart[right, left]) * 0.5

    first, first_stats = compute_features(adjacency, pairs, beta, alpha, 2)
    permutation = np.array([4, 1, 0, 5, 3, 2])
    second, second_stats = compute_features(adjacency, pairs[permutation], beta, alpha, 4)
    reversed_scores, _ = compute_features(adjacency, pairs[:, ::-1], beta, alpha, 4)
    require(np.all(first[1, 3:] > 0) and np.count_nonzero(first[[0, 2, 3, 4]]) == 0,
            "Small-graph chain or cross-component check failed.")
    errors = {
        "dense_reference_max_abs_error": float(np.max(np.abs(first - expected))),
        "block_and_order_max_abs_error": float(np.max(np.abs(first[permutation] - second))),
        "reversed_ppr_max_abs_error": float(np.max(np.abs(first[:, 4] - reversed_scores[:, 4]))),
    }
    require(max(errors.values()) < 1e-12, f"Small-graph verification failed: {errors}.")
    return {"block_sizes": [2, 4], **errors, "block_2": first_stats, "block_4": second_stats}


def load_array(split_root, window, stem, hashes):
    relative = f"{window}/{stem}.npy"
    path = split_root / relative
    require(sha256_file(path) == hashes[relative], f"Split artifact hash mismatch: {relative}.")
    return np.load(path, allow_pickle=False)


def build_features(stage, split_root, settings):
    alpha = settings["ppr_alpha"]
    block_size = settings["block_size"]
    coefficients = settings["katz_coefficients"]
    require(0 < alpha < 1, "PPR alpha must be strictly between 0 and 1.")
    require(type(block_size) is int and block_size > 0, "Feature block size must be positive.")
    require(coefficients and all(0 < value < 1 for value in coefficients),
            "Katz coefficients must be strictly between 0 and 1.")

    small_graph = check_small_graph(alpha)
    split_audit = json.loads((split_root / "split_audit.json").read_text(encoding="utf-8"))
    hashes = split_audit["artifact_sha256"]
    snapshots = {}
    spectra = {}
    for window in WINDOWS:
        info = split_audit["windows"][window]
        nodes = load_array(split_root, window, "nodes", hashes)
        edges = load_array(split_root, window, "edges", hashes)
        require(len(nodes) == info["nodes"] and len(edges) == info["edges"],
                f"{window}: snapshot size mismatch.")
        adjacency = adjacency_for(nodes, edges)
        snapshots[window] = (nodes, adjacency)
        spectra[window] = spectral_radius(adjacency, info["snapshot"])

    beta, attempts = choose_beta(spectra, coefficients)
    audit = {
        "columns": list(COLUMNS),
        "dtype": "float64",
        "block_size": block_size,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "ppr_alpha": alpha,
        "katz_beta": beta,
        "katz_attempts": attempts,
        "katz_uses_later_topology_for_coefficient_selection": len(attempts) > 1,
        "small_graph": small_graph,
        "windows": {},
    }
    for window, (nodes, adjacency) in snapshots.items():
        info = split_audit["windows"][window]
        candidates = load_array(split_root, window, "candidates", hashes)
        pairs = pair_indices(nodes, candidates)
        left, right = pairs.T
        keys = left * len(nodes) + right
        require(np.all(left < right) and np.all(keys[1:] > keys[:-1])
                and not np.any(sparse_values(adjacency, left, right)),
                f"{window}: candidates must be unique, sorted canonical nonedges.")
        require(len(pairs) == info["output_positives"] + info["output_negatives"],
                f"{window}: candidate row count mismatch.")
        try:
            matrix, checks = compute_features(adjacency, pairs, beta, alpha, block_size)
        except (ValueError, RuntimeError) as error:
            raise ValueError(f"{info['snapshot']}: {error}") from error
        name = f"{window}.npy"
        np.save(stage / name, matrix, allow_pickle=False)
        audit["windows"][window] = {
            "snapshot": info["snapshot"],
            "start": info["start"],
            "shape": list(matrix.shape),
            **spectra[window],
            "beta_times_radius": attempts[-1]["beta_times_radius"][window],
            **checks,
            "input_sha256": {stem: hashes[f"{window}/{stem}.npy"]
                             for stem in ("nodes", "edges", "candidates")},
            "file": name,
            "sha256": sha256_file(stage / name),
        }
    return audit


def extract(config_path):
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    processed = config_path.parent / config["prepare"]["output"]
    output = processed / "features"
    output.mkdir(parents=True, exist_ok=True)
    stage = output / f".features-{uuid4().hex}"
    stage.mkdir()
    try:
        audit = build_features(stage, processed / "split", config["features"])
        manifest = "features_audit.json"
        (stage / manifest).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        for result in audit["windows"].values():
            name = result["file"]
            (stage / name).replace(output / name)
        (stage / manifest).replace(output / manifest)
    finally:
        rmtree(stage)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    audit = extract(parser.parse_args().config)
    print(f"Katz beta: {audit['katz_beta']:.14g}")
    for name, result in audit["windows"].items():
        print(f"{name} ({result['snapshot']}): {result['shape']}, "
              f"beta*lambda={result['beta_times_radius']:.8f}, "
              f"PPR residual={result['ppr']['max_residual_l1']:.2e}")


if __name__ == "__main__":
    main()
