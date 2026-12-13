"""Build the five preregistered CollegeMsg rolling snapshots."""

import argparse
import csv
from bisect import bisect_left
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import numpy as np

from .rolling_basic import OUTPUT_DIR, PROTOCOL_FILE, build_protocol, read_json, write_json
from .split import interval, pair_key, read_triplets, require, sha256_file, window_data


AUDIT_FILE = "split_audit.json"
TABLE_FILE = "snapshot_summary.csv"
ARRAYS = ("nodes", "edges", "candidates", "labels")


def load_before_cutoff(events_path, contacts_path, cutoff):
    events = [
        row for row in read_triplets(events_path, ("sender", "receiver", "timestamp"))
        if row[2] < cutoff
    ]
    contacts = [
        row for row in read_triplets(contacts_path, ("u", "v", "first_timestamp"))
        if row[2] < cutoff
    ]
    times = [time for _, _, time in events]
    require(times and all(left <= right for left, right in zip(times, times[1:])),
            "The eligible events must be nonempty and sorted by timestamp.")
    expected_contacts = {}
    for sender, receiver, time in events:
        require(sender != receiver, "The eligible events contain a self-loop.")
        expected_contacts.setdefault(pair_key(sender, receiver), time)
    first_contacts = {(left, right): time for left, right, time in contacts}
    require(len(contacts) == len(first_contacts) and first_contacts == expected_contacts,
            "Pre-cutoff first-contact rows disagree with the earliest eligible events.")
    return events, times, first_contacts


def build_split(stage, protocol, events_path, contacts_path, input_sha256):
    settings = protocol["settings"]
    cutoff = settings["data"]["cutoff_exclusive"]
    block_size = settings["data"]["candidate_block_size"]
    top_k = settings["evaluation"]["top_k"]
    require(type(block_size) is int and block_size > 0, "Invalid candidate block size.")
    events, times, first_contacts = load_before_cutoff(events_path, contacts_path, cutoff)
    all_first_times = sorted(first_contacts.values())
    folds = {
        name: {
            "role": fold["role"],
            "train_snapshot": str(fold["train"]["start"]),
            "validation_snapshot": str(fold["validation"]["start"]),
        }
        for name, fold in protocol["folds"].items()
    }
    windows = {
        part["start"]: part["end_exclusive"]
        for fold in protocol["folds"].values()
        for part in (fold["train"], fold["validation"])
    }
    initial_history = interval(times[0], min(windows), all_first_times)
    audit = {
        "cutoff_exclusive": cutoff,
        "window_seconds": settings["data"]["window_seconds"],
        "input_sha256": input_sha256,
        "eligible_events": len(events),
        "eligible_first_contacts": len(first_contacts),
        "latest_eligible_event": times[-1],
        "initial_history": initial_history,
        "folds": folds,
        "snapshots": {},
        "artifact_sha256": {},
        "numpy_version": np.__version__,
    }

    expected_history = {pair for pair, time in first_contacts.items() if time < min(windows)}
    for start, end in sorted(windows.items()):
        snapshot = str(start)
        part = interval(start, end, all_first_times)
        nodes, edges, candidates, labels, stats, _, history, new_pairs = window_data(
            events, times, first_contacts, start, end, block_size
        )
        require(end - start == audit["window_seconds"] and end <= cutoff
                and stats["history_max_timestamp"] < start,
                f"{snapshot}: invalid history or window boundary.")
        require(history == expected_history
                and len(new_pairs) == part["first_contacts"]
                and stats["positives"] + stats["excluded_new_pairs"] == part["first_contacts"],
                f"{snapshot}: history or first-contact accounting does not close.")
        expected_history = history | new_pairs

        degrees = np.bincount(np.searchsorted(nodes, edges).ravel(), minlength=len(nodes))
        candidate_counts = len(nodes) - 1 - degrees
        require(int(candidate_counts.sum()) == 2 * len(candidates),
                f"{snapshot}: per-user candidate counts disagree with the candidate pool.")
        audit["snapshots"][snapshot] = {
            **part,
            **stats,
            "history_events": bisect_left(times, start),
            "precision_users": int(np.count_nonzero(candidate_counts)),
            "recall_users": stats["users_with_positive"],
            "recommendation_slots": int(np.minimum(top_k, candidate_counts).sum()),
            "eligible_positive_user_endpoints": 2 * stats["positives"],
        }
        directory = stage / snapshot
        directory.mkdir()
        for stem, array in zip(ARRAYS, (nodes, edges, candidates, labels)):
            path = directory / f"{stem}.npy"
            np.save(path, array, allow_pickle=False)
            audit["artifact_sha256"][path.relative_to(stage).as_posix()] = sha256_file(path)

    require(expected_history == first_contacts.keys(), "Rolling windows do not cover every eligible contact.")
    return audit


def write_summary(path, snapshots):
    rows = [{"snapshot": snapshot, **stats} for snapshot, stats in snapshots.items()]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def split(config_path, output=None):
    config_path = config_path.resolve()
    project = config_path.parent
    rolling_root = project / OUTPUT_DIR
    protocol_path = rolling_root / PROTOCOL_FILE
    protocol = read_json(protocol_path)
    require(protocol == build_protocol(read_json(config_path)),
            "The configuration differs from the registered rolling protocol.")
    settings = protocol["settings"]["data"]
    events_path = project / settings["events"]
    contacts_path = project / settings["first_contacts"]
    input_sha256 = {
        path.relative_to(project).as_posix(): sha256_file(path)
        for path in (protocol_path, events_path, contacts_path)
    }

    output = output if output is not None else rolling_root / "split"
    if output.exists():
        audit = read_json(output / AUDIT_FILE)
        require(audit["input_sha256"] == input_sha256, "Rolling split inputs have changed.")
        for relative, digest in audit["artifact_sha256"].items():
            require(sha256_file(output / relative) == digest, f"Rolling split artifact changed: {relative}")
        return audit

    stage = output.with_name(f".rolling-split-{uuid4().hex}")
    stage.mkdir()
    try:
        audit = build_split(stage, protocol, events_path, contacts_path, input_sha256)
        write_summary(stage / TABLE_FILE, audit["snapshots"])
        audit["artifact_sha256"][TABLE_FILE] = sha256_file(stage / TABLE_FILE)
        write_json(stage / AUDIT_FILE, audit)
        stage.rename(output)
    finally:
        if stage.exists():
            rmtree(stage)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.rolling_basic.json"))
    try:
        audit = split(parser.parse_args().config)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Rolling split failed: {exc}\n")
    for stats in audit["snapshots"].values():
        print(f"{stats['start_utc']}: {stats['candidates']:,} candidates, "
              f"{stats['positives']:,} positives, {stats['excluded_new_pairs']:,} cold-start exclusions.")


if __name__ == "__main__":
    main()
