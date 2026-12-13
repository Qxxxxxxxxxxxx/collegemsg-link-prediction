"""Clean CollegeMsg messages and derive the first contact of each unordered pair."""

import argparse
import csv
import gzip
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory


def utc_time(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def parse_events(payload):
    """Keep the first occurrence of each directed triple, preserving order on ties."""
    events = []
    seen = set()
    excluded = []
    previous_time = None
    ordered = True
    lines = payload.splitlines()
    for line_number, raw in enumerate(lines, start=1):
        fields = raw.split()
        if len(fields) != 3:
            reason = "wrong_column_count" if fields else "blank_line"
            excluded.append((line_number, reason))
            continue
        try:
            sender, receiver, timestamp = map(int, fields)
        except ValueError:
            excluded.append((line_number, "invalid_integer"))
            continue
        try:
            utc_time(timestamp)
        except (ValueError, OverflowError, OSError):
            excluded.append((line_number, "invalid_timestamp"))
            continue
        if previous_time is not None and timestamp < previous_time:
            ordered = False
        previous_time = timestamp
        event = (sender, receiver, timestamp)
        if sender == receiver:
            excluded.append((line_number, "self_loop"))
        elif event in seen:
            excluded.append((line_number, "duplicate_triple"))
        else:
            seen.add(event)
            events.append(event)
    events.sort(key=itemgetter(2))
    return events, excluded, len(lines), ordered


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def prepare(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))["prepare"]
    project = config_path.resolve().parent
    archive = (project / config["input"]).read_bytes()
    payload = gzip.decompress(archive)
    audit = {
        "source": config["source"],
        "input": config["input"],
        "gzip_sha256": hashlib.sha256(archive).hexdigest(),
        "text_sha256": hashlib.sha256(payload).hexdigest(),
        "python_version": platform.python_version(),
    }
    events, excluded, raw_rows, ordered = parse_events(payload)
    first_contacts = {}
    users = set()
    directed = set()
    for sender, receiver, timestamp in events:
        users.update((sender, receiver))
        directed.add((sender, receiver))
        pair = (min(sender, receiver), max(sender, receiver))
        first_contacts.setdefault(pair, timestamp)

    counts = Counter(reason for _, reason in excluded)
    audit.update(
        raw_rows=raw_rows,
        invalid_rows=len(excluded) - counts["duplicate_triple"] - counts["self_loop"],
        self_loops=counts["self_loop"],
        duplicate_rows=counts["duplicate_triple"],
        clean_events=len(events),
        users=len(users),
        directed_pairs=len(directed),
        undirected_pairs=len(first_contacts),
        raw_times_nondecreasing=ordered,
        min_timestamp=events[0][2] if events else None,
        max_timestamp=events[-1][2] if events else None,
    )
    if events:
        audit.update(start_utc=utc_time(events[0][2]), end_utc=utc_time(events[-1][2]),
                     span_seconds=events[-1][2] - events[0][2])
    differences = {key: {"expected": expected, "actual": audit[key]}
                   for key, expected in config["expected"].items() if audit[key] != expected}
    audit["baseline_differences"] = differences
    output = project / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        write_csv(stage / "events.csv", ("sender", "receiver", "timestamp"), events)
        write_csv(stage / "first_contacts.csv", ("u", "v", "first_timestamp"),
                  ((left, right, time) for (left, right), time in first_contacts.items()))
        write_csv(stage / "excluded_rows.csv", ("line_number", "reason"), excluded)
        (stage / "prepare_audit.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for name in ("events.csv", "first_contacts.csv", "excluded_rows.csv", "prepare_audit.json"):
            (stage / name).replace(output / name)
    if differences:
        raise SystemExit(f"Input differs from the configured baseline. See {output / 'prepare_audit.json'}")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    audit = prepare(parser.parse_args().config)
    print(f"Prepared {audit['clean_events']} events and {audit['undirected_pairs']} first contacts.")


if __name__ == "__main__":
    main()
