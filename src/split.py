"""Build chronological CollegeMsg snapshots and link-prediction samples."""

import argparse
import csv
import hashlib
import json
from bisect import bisect_left
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import numpy as np

from .prepare import utc_time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_triplets(path, columns):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(tuple(next(reader, ())) == columns, f"Unexpected header in {path}")
        return [tuple(map(int, row)) for row in reader]


def pair_key(sender, receiver):
    return min(sender, receiver), max(sender, receiver)


def input_tables(directory):
    events_path = directory / "events.csv"
    contacts_path = directory / "first_contacts.csv"
    audit_path = directory / "prepare_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    require(not audit["baseline_differences"], "The prepare audit has baseline differences.")
    events = read_triplets(events_path, ("sender", "receiver", "timestamp"))
    contacts = read_triplets(contacts_path, ("u", "v", "first_timestamp"))

    times = [time for _, _, time in events]
    require(events and len(events) == audit["clean_events"], "Unexpected prepared event count.")
    require(all(a <= b for a, b in zip(times, times[1:])), "Events are out of time order.")
    require((times[0], times[-1]) == (audit["min_timestamp"], audit["max_timestamp"]),
            "Prepared event bounds disagree with the audit.")
    expected_contacts = {}
    for sender, receiver, time in events:
        require(sender != receiver, "Prepared events contain a self-loop.")
        expected_contacts.setdefault(pair_key(sender, receiver), time)
    first_contacts = {(left, right): time for left, right, time in contacts}
    require(len(contacts) == len(first_contacts) == audit["undirected_pairs"]
            and first_contacts == expected_contacts,
            "First contacts disagree with the earliest event for each pair.")
    return events, times, first_contacts, (events_path, contacts_path, audit_path)


def cut_points(first_times, percentages, start, end):
    require(first_times and len(percentages) == 3 and all(type(p) is int for p in percentages),
            "Three integer cut percentages are required.")
    require(0 < percentages[0] < percentages[1] < percentages[2] < 100,
            "Cut percentages must increase strictly between 0 and 100.")
    count = len(first_times)
    seconds = [first_times[(percent * count + 99) // 100 - 1] + 1 for percent in percentages]
    bounds = [start, *seconds, end]
    require(all(a < b for a, b in zip(bounds, bounds[1:])), "Time windows must be nonempty.")
    return bounds


def candidates_for(nodes, edges, block_size):
    """Enumerate upper-triangular nonedges in ascending pair order."""
    node_count = len(nodes)
    edge_rows = np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)
    row_index, col_index = np.searchsorted(nodes, edge_rows).T
    pairs = np.empty((node_count * (node_count - 1) // 2 - len(edges), 2), dtype=np.int64)
    offset = 0
    columns = np.arange(node_count)
    for start in range(0, node_count, block_size):
        end = min(start + block_size, node_count)
        mask = columns[None, :] > columns[start:end, None]
        first, last = np.searchsorted(row_index, [start, end])
        mask[row_index[first:last] - start, col_index[first:last]] = False
        left, right = np.nonzero(mask)
        stop = offset + len(left)
        pairs[offset:stop, 0] = nodes[start + left]
        pairs[offset:stop, 1] = nodes[right]
        offset = stop
    require(offset == len(pairs), "Candidate count disagrees with n(n-1)/2 minus edges.")
    return edge_rows, pairs


def labels_for(nodes, pairs, positives):
    labels = np.zeros(len(pairs), dtype=np.uint8)
    if positives:
        positive_rows = np.array(sorted(positives), dtype=np.int64)
        ranks = np.searchsorted(nodes, pairs)
        key = ranks[:, 0] * len(nodes) + ranks[:, 1]
        ranks = np.searchsorted(nodes, positive_rows)
        positive_key = ranks[:, 0] * len(nodes) + ranks[:, 1]
        positions = np.searchsorted(key, positive_key)
        require(np.all(positions < len(key)) and np.array_equal(key[positions], positive_key),
                "A positive pair is missing from the candidate set.")
        labels[positions] = 1
    return labels


def training_indices(labels, negative_ratio, seed):
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    count = len(positives) * negative_ratio
    require(len(positives) > 0 and count <= len(negatives), "Cannot draw the training sample.")
    rng = np.random.Generator(np.random.PCG64(seed))
    sampled = negatives[rng.choice(len(negatives), size=count, replace=False)]
    require(len(np.unique(sampled)) == count and not np.any(labels[sampled]),
            "Sampled negatives contain a duplicate or positive.")
    return np.sort(np.concatenate((positives, sampled)))


def interval(start, end, first_times):
    return {
        "start": start,
        "end_exclusive": end,
        "start_utc": utc_time(start),
        "end_utc_exclusive": utc_time(end),
        "duration_days": (end - start) / 86400,
        "first_contacts": bisect_left(first_times, end) - bisect_left(first_times, start),
    }


def window_data(events, times, first_contacts, start, end, block_size):
    first = bisect_left(times, start)
    last = bisect_left(times, end)
    require(first > 0 and times[first - 1] < start, "Snapshot contains no usable history.")
    history = {pair_key(sender, receiver) for sender, receiver, _ in events[:first]}
    known = {user for pair in history for user in pair}
    nodes = np.array(sorted(known), dtype=np.int64)
    edges, candidates = candidates_for(nodes, history, block_size)

    new_pairs = {pair for pair, time in first_contacts.items() if start <= time < end}
    positives = {pair for pair in new_pairs if pair[0] in known and pair[1] in known}
    excluded = new_pairs - positives
    observed_new = {
        pair_key(sender, receiver) for sender, receiver, _ in events[first:last]
    } - history
    require(new_pairs == observed_new, "Window first contacts disagree with event edges.")
    require(not positives & history and all(start <= first_contacts[pair] < end for pair in positives),
            "Positive labels overlap history or fall outside the label window.")

    labels = labels_for(nodes, candidates, positives)
    positive_count = int(labels.sum())
    negative_count = int((labels == 0).sum())
    require(positive_count == len(positives) and positive_count + negative_count == len(candidates)
            and positive_count + len(excluded) == len(new_pairs),
            "Candidate, positive or excluded-pair counts disagree.")
    possible = len(nodes) * (len(nodes) - 1) // 2
    stats = {
        "history_max_timestamp": times[first - 1],
        "nodes": len(nodes),
        "edges": len(edges),
        "mean_degree": 2 * len(edges) / len(nodes),
        "density": len(edges) / possible,
        "candidates": len(candidates),
        "positives": positive_count,
        "negatives": negative_count,
        "positive_rate": positive_count / len(candidates) if len(candidates) else 0.0,
        "excluded_new_pairs": len(excluded),
        "users_with_positive": len({user for pair in positives for user in pair}),
    }
    return nodes, edges, candidates, labels, stats, positives, history, new_pairs


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_baseline(audit, expected):
    for key in ("cut_seconds", "interval_first_contacts"):
        require(audit[key] == expected[key], f"{key}: expected {expected[key]}, got {audit[key]}")
    for name, counts in expected["windows"].items():
        for key, value in counts.items():
            actual = audit["windows"][name][key]
            require(actual == value, f"{name}.{key}: expected {value}, got {actual}")


def build_split(stage, settings, input_dir):
    events, times, first_contacts, inputs = input_tables(input_dir)
    first_times = sorted(first_contacts.values())
    percentages = settings["percentages"]
    bounds = cut_points(first_times, percentages, times[0], times[-1] + 1)
    intervals = [interval(start, end, first_times) for start, end in zip(bounds, bounds[1:])]
    ratio, seed = settings["training_negative_ratio"], settings["seed"]
    block_size = settings["candidate_block_size"]
    require(type(ratio) is int and ratio > 0, "Training negative ratio must be a positive integer.")
    require(type(block_size) is int and block_size > 0, "Candidate block size must be a positive integer.")
    audit = {
        "cut_seconds": bounds[1:],
        "cut_percentages": percentages,
        "interval_first_contacts": [part["first_contacts"] for part in intervals],
        "initial_history": intervals[0],
        "windows": {},
        "sampling": {"generator": "numpy.random.PCG64", "seed": seed, "negative_ratio": ratio},
        "numpy_version": np.__version__,
        "input_sha256": {path.name: sha256_file(path) for path in inputs},
        "artifact_sha256": {},
    }
    required_history = set()
    previous_positives = set()
    for name, percentage, part in zip(("train", "validation", "test"), percentages, intervals[1:]):
        nodes, edges, pairs, labels, stats, positives, history, new_pairs = window_data(
            events, times, first_contacts, part["start"], part["end_exclusive"], block_size
        )
        require(required_history <= history,
                f"{name}: snapshot is missing edges from an earlier window.")
        require(not previous_positives & positives, f"{name}: positive pairs overlap earlier windows.")
        required_history = history | new_pairs
        previous_positives.update(positives)

        arrays = {"nodes": nodes, "edges": edges}
        if name == "train":
            indices = training_indices(labels, ratio, seed)
            pairs, labels = pairs[indices], labels[indices]
            arrays["pool_indices"] = indices
        arrays.update(candidates=pairs, labels=labels)
        eligible_positives = int(labels.sum())
        audit["windows"][name] = {
            "snapshot": f"G{percentage}",
            **part,
            **stats,
            "output_positives": eligible_positives,
            "output_negatives": len(labels) - eligible_positives,
        }
        directory = stage / name
        directory.mkdir()
        for stem, array in arrays.items():
            path = directory / f"{stem}.npy"
            np.save(path, array, allow_pickle=False)
            audit["artifact_sha256"][path.relative_to(stage).as_posix()] = sha256_file(path)
    check_baseline(audit, settings["expected"])
    return audit


def split(config_path):
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = config["split"]
    prepared = config_path.parent / config["prepare"]["output"]
    output = prepared / "split"
    output.mkdir(parents=True, exist_ok=True)
    stage = output / f".split-{uuid4().hex}"
    stage.mkdir()
    try:
        audit = build_split(stage, settings, prepared)
        audit_name = "split_audit.json"
        (stage / audit_name).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        for relative in audit["artifact_sha256"]:
            target = output / relative
            target.parent.mkdir(exist_ok=True)
            (stage / relative).replace(target)
        (stage / audit_name).replace(output / audit_name)
    finally:
        rmtree(stage)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    audit = split(parser.parse_args().config)
    for name, stats in audit["windows"].items():
        print(f"{name} ({stats['snapshot']}): {stats['candidates']:,} candidates, "
              f"{stats['output_positives']:,} positive and {stats['output_negatives']:,} negative rows exported.")


if __name__ == "__main__":
    main()
