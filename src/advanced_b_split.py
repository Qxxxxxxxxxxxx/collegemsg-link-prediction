"""Build the registered CollegeMsg static graph splits and candidate pools."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .advanced_b_protocol import CONFIG, FINGERPRINTS, OUTPUT, PROTOCOL
from .prepare import write_csv
from .rolling_basic import read_json, write_json
from .split import candidates_for, labels_for, read_triplets, require, sha256_file


PARTITIONS = ("background", "supervision", "holdout")
HOLDOUT = PARTITIONS.index("holdout")
SPLIT_DIR = "split"
MANIFEST = "manifest.json"
AUDIT = "split_audit.csv"


def pair_partition(fold, seed, targets, settings):
    """Return the registered partition of any unordered user pair."""
    require(settings["names"] == list(PARTITIONS) and settings["hash"] == "sha256"
            and settings["byte_order"] == "big" and settings["prefix_bytes"] == 8
            and settings["payload"] == "{fold}|{seed}|{min_id}|{max_id}"
            and settings["encoding"] == "utf-8", "Unsupported static partition settings.")
    background, supervision, holdout = (targets[name] for name in PARTITIONS)
    require(min(background, supervision, holdout) > 0, "All three partition targets must be positive.")
    total = background + supervision + holdout
    space = 1 << (8 * settings["prefix_bytes"])
    background_end = (background * space + total - 1) // total
    supervision_end = ((background + supervision) * space + total - 1) // total
    prefix = f"{fold}|{seed}|"

    def assign(left, right):
        if left > right:
            left, right = right, left
        digest = sha256(f"{prefix}{left}|{right}".encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], "big")
        return int(value >= background_end) + int(value >= supervision_end)

    return assign


def graph_arrays(graph, block_size):
    known = {node for pair in graph for node in pair}
    nodes = np.array(sorted(known), dtype=np.int64)
    edges, candidates = candidates_for(nodes, graph, block_size)
    require(len(candidates) == len(nodes) * (len(nodes) - 1) // 2 - len(edges),
            "Full candidate count disagrees with the visible graph.")
    return known, {"nodes": nodes, "edges": edges, "candidates": candidates}


def eligible_pairs(pairs, known):
    return {pair for pair in pairs if pair[0] in known and pair[1] in known}


def training_data(background, supervision, assign, block_size):
    """Build training data from observed edges and the label-independent split rule."""
    require(not background & supervision, "A supervision edge is in the training feature graph.")
    known, arrays = graph_arrays(background, block_size)
    candidates = arrays["candidates"]
    positives = eligible_pairs(supervision, known)
    labels = labels_for(arrays["nodes"], candidates, positives)
    regions = np.fromiter((assign(*pair) for pair in candidates), dtype=np.uint8, count=len(candidates))
    pool_indices = np.flatnonzero(regions != HOLDOUT)
    require(np.all(regions[labels == 1] == PARTITIONS.index("supervision")),
            "A training positive is outside the supervision partition.")
    pool_labels = labels[pool_indices]
    negatives = regions[pool_indices[pool_labels == 0]]
    stats = {
        "train_nodes": len(known), "train_edges": len(background),
        "train_candidates": len(candidates), "train_pool": len(pool_indices),
        "train_positives": int(pool_labels.sum()),
        "train_supervision_excluded": len(supervision) - len(positives),
        "train_holdout_pairs_blocked": int(np.count_nonzero(regions == HOLDOUT)),
        "train_background_negative_pool": int(np.count_nonzero(negatives == 0)),
        "train_supervision_negative_pool": int(np.count_nonzero(negatives == 1)),
    }
    require(stats["train_positives"] == len(positives)
            and stats["train_positives"] + len(negatives) == len(pool_indices)
            and len(pool_indices) + stats["train_holdout_pairs_blocked"] == len(candidates)
            and not np.any(regions[pool_indices] == HOLDOUT),
            "Training candidates and partition counts do not reconcile.")
    arrays.update(pool_indices=pool_indices, labels=pool_labels)
    return known, arrays, stats


def hidden_labels(known, score, hidden):
    positives = eligible_pairs(hidden, known)
    labels = labels_for(score["nodes"], score["candidates"], positives)
    excluded = hidden - positives
    endpoints = score["candidates"][labels == 1].ravel()
    require(int(labels.sum()) == len(positives) and len(endpoints) == 2 * len(positives)
            and len(positives) + len(excluded) == len(hidden),
            "Hidden edges, labels and positive endpoints do not reconcile.")
    return {"labels": labels, "excluded_edges": np.array(sorted(excluded), dtype=np.int64).reshape(-1, 2)}, {
        "test_positives": len(positives), "test_excluded_hidden_edges": len(excluded),
        "test_positive_user_endpoints": len(endpoints),
        "test_users_with_positive": len(np.unique(endpoints)),
        "test_hidden_only_nodes": len({node for pair in excluded for node in pair} - known),
        "test_positive_rate": len(positives) / len(labels) if len(labels) else 0.0,
    }


def write_split(root, fold_name, seed, fold, edges, partition, block_size, fingerprints):
    targets = fold["edge_targets"]
    assign = pair_partition(fold_name, seed, targets, partition)
    groups = [set(), set(), set()]
    for pair in edges:
        groups[assign(*pair)].add(pair)
    background, supervision, hidden = groups
    require(sum(map(len, groups)) == len(edges) and background | supervision | hidden == edges,
            f"{fold_name}/{seed}: edge partitions do not cover the prefix exactly once.")

    train_known, train, train_stats = training_data(background, supervision, assign, block_size)
    score_known, score = graph_arrays(background | supervision, block_size)
    test, test_stats = hidden_labels(score_known, score, hidden)

    directory = root / fold_name / str(seed)
    batches = {
        "train": train,
        "score": score,
        "holdout": {**test, "edges": np.array(sorted(hidden), dtype=np.int64).reshape(-1, 2)},
        "partitions": {"supervision": np.array(sorted(supervision), dtype=np.int64).reshape(-1, 2)},
    }
    for folder, arrays in batches.items():
        (directory / folder).mkdir(parents=True)
        for name, array in arrays.items():
            path = directory / folder / f"{name}.npy"
            np.save(path, array, allow_pickle=False)
            fingerprints[path.relative_to(root).as_posix()] = sha256_file(path)

    row = {
        "fold": fold_name, "seed": seed, "prefix_start": fold["prefix"]["start"],
        "temporal_train_start": fold["train"]["start"], "temporal_score_start": fold["validation"]["start"],
        "prefix_end_exclusive": fold["prefix"]["end_exclusive"], "prefix_edges": len(edges),
    }
    partition_files = ("train/edges.npy", "partitions/supervision.npy", "holdout/edges.npy")
    for name, group, filename in zip(PARTITIONS, groups, partition_files):
        row[f"{name}_target"] = targets[name]
        row[f"{name}_edges"] = len(group)
        row[f"{name}_delta"] = len(group) - targets[name]
        path = directory / filename
        row[f"{name}_sha256"] = fingerprints[path.relative_to(root).as_posix()]
    row.update(train_stats, score_nodes=len(score_known), score_edges=len(score["edges"]),
               score_candidates=len(score["candidates"]),
               score_newly_revealed_nodes=len(score_known - train_known), **test_stats)
    return row


def build_splits(root, protocol, contacts, block_size):
    static = protocol["settings"]["static"]
    folds = protocol["folds"]
    rows, fingerprints = [], {}
    schedule = [(name, seed) for name in folds for seed in static["seeds"]]
    pilot = (static["pilot"]["fold"], static["pilot"]["seed"])
    prefixes = {}
    for name, fold in folds.items():
        prefix = fold["prefix"]
        edges = {(left, right) for left, right, timestamp in contacts
                 if prefix["start"] <= timestamp < prefix["end_exclusive"]}
        require(len(edges) == prefix["first_contacts"] == sum(fold["edge_targets"].values()),
                f"{name}: prefix edge count disagrees with the registered protocol.")
        prefixes[name] = edges
    for name, seed in [pilot, *(item for item in schedule if item != pilot)]:
        row = write_split(root, name, seed, folds[name], prefixes[name], static["partition"],
                          block_size, fingerprints)
        rows.append(row)
        print(f"{name}/{seed}: {row['train_pool']:,} eligible training pairs; "
              f"{row['score_candidates']:,} score candidates; {row['test_positives']:,} hidden positives.",
              flush=True)
    order = {pair: index for index, pair in enumerate(schedule)}
    rows.sort(key=lambda row: order[row["fold"], row["seed"]])
    return {"rows": rows, "artifact_sha256": dict(sorted(fingerprints.items()))}


def split(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    output = project / OUTPUT
    protocol_path = output / PROTOCOL
    inventory_path = output / FINGERPRINTS
    protocol = read_json(protocol_path)
    inventory = read_json(inventory_path)
    require(protocol["settings"] == read_json(config_path)
            and inventory[config_path.relative_to(project).as_posix()] == sha256_file(config_path),
            "The advanced B configuration differs from the registered protocol.")
    rolling_path = "results/rolling_basic/protocol.json"
    dependencies = {
        **{path.relative_to(project).as_posix(): sha256_file(path) for path in (protocol_path, inventory_path)},
        **{path: sha256_file(project / path) for path in
           ("src/advanced_b_split.py", "src/split.py", "src/prepare.py")},
    }
    block_size = read_json(project / rolling_path)["settings"]["data"]["candidate_block_size"]
    require(type(block_size) is int and block_size > 0, "Invalid registered candidate block size.")
    inputs = {"sha256": dependencies, "numpy_version": np.__version__, "candidate_block_size": block_size}

    def verify_sources():
        for path, digest in {**inventory, **dependencies}.items():
            require(sha256_file(project / path) == digest, f"Input SHA-256 mismatch: {path}.")

    verify_sources()
    destination = output / SPLIT_DIR
    with TemporaryDirectory(prefix=".advanced-b-split-", dir=output) as temp:
        stage = Path(temp)
        if not destination.exists():
            contacts = read_triplets(project / protocol["first_contacts"], ("u", "v", "first_timestamp"))
            require(all(left < right for left, right, _ in contacts)
                    and len({(left, right) for left, right, _ in contacts}) == len(contacts),
                    "First contacts contain noncanonical or duplicate pairs.")
            bundle = stage / SPLIT_DIR
            bundle.mkdir()
            manifest = build_splits(bundle, protocol, contacts, block_size)
            verify_sources()
            write_json(bundle / MANIFEST, {"inputs": inputs, **manifest})
            try:
                bundle.rename(destination)
            except FileExistsError:
                pass
        manifest = read_json(destination / MANIFEST)
        require(manifest["inputs"] == inputs, "Existing static splits have different inputs.")
        for path, digest in manifest["artifact_sha256"].items():
            require(sha256_file(destination / path) == digest, f"Static split SHA-256 mismatch: {path}.")
        rows = manifest["rows"]
        audit = stage / AUDIT
        columns = tuple(rows[0])
        write_csv(audit, columns, ([row[key] for key in columns] for row in rows))
        target = output / AUDIT
        if not target.exists():
            audit.replace(target)
        else:
            require(sha256_file(target) == sha256_file(audit), "Existing static split audit differs.")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    try:
        count = split(parser.parse_args().config)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Advanced B static split failed: {error}\n")
    print(f"Verified {count} static splits. Audit: {(OUTPUT / AUDIT).as_posix()}")


if __name__ == "__main__":
    main()
