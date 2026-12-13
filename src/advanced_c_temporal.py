"""Cache recent activity and decayed common neighbors for registered snapshots."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.sparse import csr_matrix

from .advanced_c import CONFIG, MANIFEST, OUTPUT, PROTOCOL
from .features import adjacency_for, pair_indices, source_blocks, sparse_values
from .rolling_basic import read_json, sha256_file, write_json
from .split import read_triplets, require


OUTPUT_NAME = "temporal"
AUDIT = "temporal_audit.json"
MATRIX = "temporal_features.npy"
BLOCK_SIZE = 64
SNAPSHOT_INPUTS = ("nodes", "edges", "candidates", "features")


def history_at(events, start, lookback):
    timestamps = events[:, 2]
    recent, end = np.searchsorted(timestamps, (start - lookback, start), side="left")
    return events[:end], int(recent)


def weighted_history(events, start, half_life):
    pairs = np.sort(events[:, :2], axis=1)
    edges, inverse = np.unique(pairs, axis=0, return_inverse=True)
    mass = np.bincount(inverse, weights=np.exp2((events[:, 2] - start) / half_life))
    return edges, mass


def activity_for(nodes, recent_events):
    if len(recent_events) == 0:
        return np.zeros(len(nodes), dtype=np.float64)
    endpoints = pair_indices(nodes, recent_events[:, :2])
    return np.log1p(np.bincount(endpoints.ravel(), minlength=len(nodes)))


def temporal_columns(nodes, candidates, events, start, lookback, half_life, output):
    history, recent = history_at(events, start, lookback)
    edges, mass = weighted_history(history, start, half_life)
    activity = activity_for(nodes, history[recent:])
    endpoints = np.sort(pair_indices(nodes, candidates), axis=1)
    left, right = endpoints.T
    edge_left, edge_right = pair_indices(nodes, edges).T
    weights = np.log1p(mass)
    weighted = csr_matrix((np.tile(weights, 2), (np.r_[edge_left, edge_right], np.r_[edge_right, edge_left])),
                          shape=(len(nodes), len(nodes)))
    for block, indices in enumerate(source_blocks(left, len(nodes), BLOCK_SIZE)):
        if not len(indices):
            continue
        offset = block * BLOCK_SIZE
        first, second = activity[left[indices]], activity[right[indices]]
        output[indices, 0] = np.minimum(first, second)
        output[indices, 1] = np.maximum(first, second)
        two_hops = (weighted[offset:offset + BLOCK_SIZE] @ weighted).tocsr()
        output[indices, 2] = sparse_values(two_hops, left[indices] - offset, right[indices])
    return edges, len(history), len(history) - recent


def check_small_graph(lookback, half_life):
    require(lookback == half_life, "The hand-checked fixture uses the registered equal seven-day periods.")
    start = 5 * lookback
    nodes = np.arange(1, 8)
    events = np.array([(5, 6, start - 2 * half_life),
                       (1, 2, start - half_life - 1),
                       (1, 2, start - half_life),
                       (2, 1, start - half_life),
                       (2, 3, start - 1),
                       (3, 4, start - 1),
                       (4, 7, start - 1)])
    future = np.array([(4, 1, start), (2, 3, start), (3, 8, start + 1)])
    pairs = np.array([(1, 3), (3, 1), (1, 4), (1, 5), (5, 7), (4, 6)])
    initial, appended = (np.empty((len(pairs), 3)) for _ in range(2))
    edges, _, recent_count = temporal_columns(nodes, pairs, events, start, lookback, half_life, initial)
    extended = np.vstack((events, future))
    appended_edges, _, appended_count = temporal_columns(nodes, pairs, extended, start, lookback, half_life,
                                                        appended)
    _, q_now = weighted_history(np.array([(1, 2, start - 1)]), start, half_life)
    _, q_earlier = weighted_history(np.array([(1, 2, start - 1 - half_life)]), start, half_life)
    require(np.isclose(q_earlier[0], q_now[0] / 2, rtol=1e-14, atol=0),
            "Small graph: moving a message back one half-life must halve its mass.")
    edge_mass_12 = 1.0 + 2 ** (-1 - 1 / half_life)
    edge_mass_23 = 2 ** (-1 / half_life)
    expected_path = np.log1p(edge_mass_12) * np.log1p(edge_mass_23)
    require(np.allclose(initial[0], (np.log1p(2), np.log1p(2), expected_path), rtol=1e-14, atol=0)
            and initial[2, 2] == 0 and np.all(initial[3:, 2] == 0)
            and initial[3, 0] == 0 and recent_count == 5 and np.array_equal(initial[0], initial[1]),
            "Small graph: activity boundary, reverse messages, path weight, symmetry or zero check failed.")
    degree = np.diff(adjacency_for(nodes, edges).indptr)
    appended_degree = np.diff(adjacency_for(nodes, appended_edges).indptr)
    require(np.array_equal(initial, appended) and np.array_equal(edges, appended_edges)
            and np.array_equal(degree, appended_degree) and recent_count == appended_count,
            "Small graph: a message at or after the prediction start changed features or historical degrees.")
    return {"half_life": "passed", "lookback_boundary_and_both_directions": "passed",
            "two_hop_weight_and_symmetry": "passed", "zero_without_shared_neighbor": "passed",
            "future_append_feature_and_degree_invariance": "passed"}


def load_events(path):
    rows = read_triplets(path, ("sender", "receiver", "timestamp"))
    require(rows and len(set(rows)) == len(rows), "Prepared events must be nonempty and deduplicated.")
    events = np.asarray(rows, dtype=np.int64)
    require(np.all(events[1:, 2] >= events[:-1, 2]) and np.all(events[:, 0] != events[:, 1]),
            "Prepared events must be sorted and loop-free.")
    return events


def build_snapshot(project, directory, snapshot, source, events, lookback, half_life):
    nodes, frozen_edges, candidates, base = (
        np.load(project / source["paths"][name], mmap_mode="r", allow_pickle=False) for name in SNAPSHOT_INPUTS)
    shape = (len(candidates), 3)
    path = directory / snapshot / MATRIX
    path.parent.mkdir()
    matrix = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=shape)
    try:
        edges, history_count, recent_count = temporal_columns(nodes, candidates, events, int(snapshot),
                                                            lookback, half_life, matrix)
        require(np.array_equal(frozen_edges, edges) and np.array_equal(np.unique(edges), nodes),
                f"{snapshot}: event history disagrees with frozen nodes or edges.")
        weighted_cn = matrix[:, 2]
        require(np.isfinite(matrix).all() and np.all(matrix >= 0) and np.all(matrix[:, 0] <= matrix[:, 1])
                and np.array_equal(weighted_cn == 0, base[:, 0] == 0),
                f"{snapshot}: temporal values disagree with the registered activity or CN invariants.")
        nonzero_rows = np.count_nonzero(matrix, axis=0).tolist()
        del weighted_cn
        matrix.flush()
    finally:
        del matrix
    return {"file": (path.relative_to(directory)).as_posix(), "sha256": sha256_file(path), "shape": list(shape),
            "candidate_sha256": source["sha256"]["candidates"], "history_events": history_count,
            "recent_events": recent_count, "nonzero_rows": nonzero_rows}


def run(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT
    protocol = read_json(root / PROTOCOL)
    manifest = read_json(root / MANIFEST)
    require(protocol["config_sha256"] == sha256_file(config_path), "The registered configuration has changed.")
    groups = protocol["settings"]["features"]["groups"]
    lookback, half_life = groups["A"]["lookback_seconds"], groups["T"]["half_life_seconds"]
    require(lookback == half_life == protocol["settings"]["data"]["window_seconds"] == 604800,
            "Temporal periods must match the registered seven-day windows.")
    folds = {name: {part: str(fold[part]["start"]) for part in ("train", "validation")}
             for name, fold in protocol["folds"].items()}
    scope = sorted({snapshot for fold in folds.values() for snapshot in fold.values()}, key=int)
    require(len(scope) == 5 and set(scope) == manifest["snapshots"].keys(),
            "The time-feature scope differs from the five registered snapshots.")
    events_path = protocol["prepared_inputs"]["events"]
    source_paths = {events_path}
    for snapshot in scope:
        source = manifest["snapshots"][snapshot]
        for name in SNAPSHOT_INPUTS:
            path = source["paths"][name]
            require(source["sha256"][name] == manifest["sha256"][path],
                    f"{snapshot}: snapshot and source fingerprints disagree for {name}.")
            source_paths.add(path)
    fingerprints = {}
    for path in sorted(source_paths):
        digest = sha256_file(project / path)
        require(digest == manifest["sha256"][path], f"Registered temporal input changed: {path}.")
        fingerprints[path] = digest
    inputs = {"registration_sha256": {name: sha256_file(root / name) for name in (PROTOCOL, MANIFEST)},
              "code_sha256": sha256_file(Path(__file__)), "source_sha256": fingerprints,
              "columns": [*groups["A"]["columns"], *groups["T"]["columns"]],
              "dtype": "float64", "activity_lookback_seconds": lookback, "edge_half_life_seconds": half_life,
              "fold_snapshots": folds, "small_graph": check_small_graph(lookback, half_life)}
    output = root / OUTPUT_NAME
    if output.exists():
        audit = read_json(output / AUDIT)
        require(audit["inputs"] == inputs and audit["snapshots"].keys() == set(scope),
                "The existing temporal cache has different registered inputs.")
        for snapshot, entry in audit["snapshots"].items():
            path = output / snapshot / MATRIX
            require(entry["file"] == f"{snapshot}/{MATRIX}"
                    and entry["candidate_sha256"] == manifest["snapshots"][snapshot]["sha256"]["candidates"]
                    and sha256_file(path) == entry["sha256"],
                    f"{snapshot}: temporal cache or candidate fingerprint changed.")
        return audit

    events = load_events(project / events_path)
    with TemporaryDirectory(prefix=".temporal-", dir=root) as stage:
        directory = Path(stage)
        results = {}
        for snapshot in scope:
            results[snapshot] = build_snapshot(project, directory, snapshot, manifest["snapshots"][snapshot],
                                               events, lookback, half_life)
        audit = {"inputs": inputs, "numpy_version": np.__version__, "scipy_version": scipy.__version__,
                 "snapshots": results}
        write_json(directory / AUDIT, audit)
        directory.rename(output)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    try:
        audit = run(parser.parse_args().config)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Advanced C temporal features failed: {error}\n")
    for snapshot, entry in audit["snapshots"].items():
        print(f"{snapshot}: {entry['shape'][0]:,} candidate rows, {entry['recent_events']:,} recent messages.")
    print(f"Results: {OUTPUT.as_posix()}/{OUTPUT_NAME}/")


if __name__ == "__main__":
    main()
