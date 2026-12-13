"""Register the CollegeMsg static versus temporal link prediction protocol."""

import argparse
import csv
from bisect import bisect_left
from pathlib import Path
from tempfile import TemporaryDirectory

from .rolling_basic import (
    OUTPUT_DIR as ROLLING,
    build_protocol as build_rolling_protocol,
    read_json,
    sha256_file,
    write_json,
)


CONFIG = Path("config.advanced_b.json")
OUTPUT = Path("results/advanced_b")
ADVANCED_C = Path("results/advanced_c")
PROTOCOL = "protocol.json"
FINGERPRINTS = "source_sha256.json"
METRICS = ("macro_recall_at_10", "average_precision", "macro_precision_at_10", "roc_auc")
COUNTS = ("precision_users", "recall_users", "recommendation_slots",
          "eligible_positive_user_endpoints", "hits")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def first_contact_times(path):
    seen = set()
    timestamps = []
    for row in csv_rows(path):
        pair = (int(row["u"]), int(row["v"]))
        require(pair[0] < pair[1] and pair not in seen,
                f"First contacts contain an invalid or duplicate pair: {pair}.")
        seen.add(pair)
        timestamps.append(int(row["first_timestamp"]))
    return sorted(timestamps)


def edge_targets(name, fold, split, summary, timestamps):
    train, test = fold["train"], fold["validation"]
    start, cutoff, end = train["start"], test["start"], test["end_exclusive"]
    train_key, test_key = str(start), str(cutoff)
    train_row, test_row = split["snapshots"][train_key], split["snapshots"][test_key]
    require(split["folds"][name] == {
        "role": fold["role"], "train_snapshot": train_key, "validation_snapshot": test_key,
    }, f"{name}: snapshot identifiers differ from the rolling protocol.")
    for key, window, row in ((train_key, train, train_row), (test_key, test, test_row)):
        require(all(row[field] == value for field, value in window.items()),
                f"{name}: snapshot {key} has different time boundaries.")
        require(all(int(summary[key][field]) == row[field] for field in
                    ("edges", "first_contacts", "nodes", "candidates", "positives", "excluded_new_pairs")),
                f"{name}: snapshot {key} disagrees with the frozen summary.")
    background, observed, prefix = (bisect_left(timestamps, point) for point in (start, cutoff, end))
    targets = (train_row["edges"], train_row["first_contacts"], test_row["first_contacts"])
    require(targets == (background, observed - background, prefix - observed)
            and observed == test_row["edges"],
            f"{name}: frozen edge targets disagree with the first contact table.")
    return targets, test_row


def frozen_reference(name, baseline, result, window, summary, coverage, manifest, record):
    columns = result["score_columns"]
    require(columns.count(baseline) == 1, f"{name}: expected one {baseline} score column.")
    column = columns.index(baseline)
    require(result["window"] == window and manifest["score_column"] == column
            and manifest["score_columns"] == columns,
            f"{name}: frozen result and advanced C manifest disagree.")
    require((summary["start_utc"], summary["end_utc_exclusive"]) ==
            (window["start_utc"], window["end_utc_exclusive"])
            and all(int(summary[key]) == window[key] for key in ("candidates", "positives", "negatives"))
            and (coverage["start_utc"], coverage["end_exclusive_utc"]) ==
            (window["start_utc"], window["end_utc_exclusive"])
            and all(int(coverage[field]) == window[key] for field, key in (
                ("known_users", "nodes"), ("all_first_contact_pairs", "first_contacts"),
                ("KK_pairs", "positives"), ("out_of_pool_pairs", "excluded_new_pairs"))),
            f"{name}: frozen summary or advanced C coverage disagrees with the split.")
    metrics = result["metrics"][baseline]
    require(metrics["status"] == summary["status"] == "ready"
            and all(float(summary[key]) == metrics[key] for key in METRICS)
            and all(int(summary[key]) == metrics[key] for key in COUNTS),
            f"{name}: {baseline} metrics differ from the frozen summary.")
    directory = ROLLING / ("confirmation" if name == "W4" else f"development/{name}")
    names = {"scores": "scores.npy", "ranks": result["rank_files"][baseline],
             "user_hits": "user_hits.csv"}
    paths = {key: (directory / filename).as_posix() for key, filename in names.items()}
    require(all(manifest[key] == path for key, path in paths.items()),
            f"{name}: frozen result paths disagree with the advanced C manifest.")
    for key, filename in names.items():
        record(paths[key], result["artifact_sha256"][filename])
    return {"score_column": column, "score_columns": columns, "files": paths,
            "metrics": {key: metrics[key] for key in (*METRICS, *COUNTS)}}


def inspect_inputs(project, config_path):
    fingerprints = {}

    def record(relative, expected=None):
        key = Path(relative).as_posix()
        if key not in fingerprints:
            fingerprints[key] = sha256_file(project / relative)
        require(expected is None or fingerprints[key] == expected,
                f"Frozen source SHA-256 mismatch: {key}.")
        return fingerprints[key]

    config = read_json(config_path)
    record(config_path.relative_to(project))
    for path in ("src/advanced_b_protocol.py", "src/rolling_basic.py"):
        record(path)

    def load(path, expected=None):
        record(path, expected)
        return read_json(project / path)

    c_audit = load(ADVANCED_C / "confirmation/confirmation_audit.json")
    registration = c_audit["inputs"]["registration_sha256"]
    c_protocol = load(ADVANCED_C / PROTOCOL, registration[PROTOCOL])
    c_manifest = load(ADVANCED_C / "input_manifest.json", registration["input_manifest.json"])
    c_decision = load(ADVANCED_C / "confirmation/decision.json", c_audit["artifact_sha256"]["decision.json"])
    coverage_path = ADVANCED_C / "confirmation/table1_coverage.csv"
    record(coverage_path, c_audit["artifact_sha256"][coverage_path.name])
    coverage = {row["fold"]: row for row in csv_rows(project / coverage_path)}
    require(c_audit["frozen_preservation_verified"], "Advanced C did not verify frozen inputs.")

    def rolling_input(relative):
        path = ROLLING / relative
        return load(path, c_manifest["sha256"][path.as_posix()])

    rolling = rolling_input(PROTOCOL)
    split = rolling_input("split/split_audit.json")
    features = rolling_input("features/features_audit.json")
    development = rolling_input("development/development_audit.json")
    confirmation = rolling_input("confirmation/confirmation_audit.json")
    data, settings = config["data"], rolling["settings"]
    folds = data["folds"]
    require(rolling == build_rolling_protocol(settings) and list(rolling["folds"]) == folds
            and rolling["folds"] == c_protocol["folds"]
            and set(coverage) == set(folds)
            and all(data[key] == settings["data"][key] == split[key]
                    for key in ("window_seconds", "cutoff_exclusive")),
            "Advanced B, rolling and advanced C schedules disagree.")
    baseline = config["baseline"]
    require(baseline == c_protocol["settings"]["baseline"] == c_decision["retained_method"]
            == confirmation["decisions"]["challenge"]["retained_recipe"] == "LR-M5"
            and c_decision["confirmation_fold"] == confirmation["confirmation_fold"] == folds[-1],
            "Frozen results did not retain LR-M5 on W4.")
    require(config["protocol_version"] == 1 and config["static"]["seeds"] == [42, 43, 44, 45, 46]
            and config["static"]["pilot"] == {"fold": "W4", "seed": 42}
            and config["comparison"] == {
                "primary_metric": METRICS[0], "secondary_metrics": list(METRICS[1:]),
                "delta": "static_mean_minus_temporal", "fold_weighting": "equal",
                "min_same_direction_folds": 3, "require_all_folds_and_seeds": True,
            }, "Advanced B version, seeds, pilot or comparison differs from the experiment plan.")

    feature_keys = ("columns", "ppr_alpha", "katz_multiplier", "block_size")
    require(all(features[key] == settings["features"][key] for key in feature_keys)
            and features["dtype"] == "float64" and settings["evaluation"]["top_k"] == 10,
            "Frozen feature or ranking settings disagree.")
    record("src/features.py", features["feature_code_sha256"])
    training = c_protocol["settings"]["training"]
    sampling = settings["sampling"]
    require(training["sample_recipe"] == "M5" and training["hard_feature"] == "PPR"
            and training["standardizer"] == "StandardScaler"
            and training["sample_weight"] is None and training["lr"] == settings["models"]["lr"]
            and all(training[key] == sampling[key] for key in
                    ("seed", "retain_all_positives", "mixed_uniform_ratio", "mixed_hard_ratio")),
            "Frozen training settings disagree.")

    contacts = settings["data"]["first_contacts"]
    require(contacts == c_protocol["prepared_inputs"]["first_contacts"],
            "Rolling and advanced C use different first contact inputs.")
    record(contacts, split["input_sha256"][contacts])
    record(contacts, c_manifest["sha256"][contacts])
    timestamps = first_contact_times(project / contacts)
    require(timestamps and timestamps[0] == split["initial_history"]["start"]
            and bisect_left(timestamps, data["cutoff_exclusive"]) == split["eligible_first_contacts"],
            "First contact table disagrees with the frozen prefix bounds.")
    summary_path = ROLLING / "split/snapshot_summary.csv"
    record(summary_path, split["artifact_sha256"][summary_path.name])
    snapshots = {row["snapshot"]: row for row in csv_rows(project / summary_path)}
    metrics_path = ROLLING / "confirmation/four_week_metrics.csv"
    record(metrics_path, confirmation["artifact_sha256"][metrics_path.name])
    metrics = {row["fold"]: row for row in csv_rows(project / metrics_path) if row["method"] == baseline}
    require(set(metrics) == set(folds), f"Missing {baseline} frozen metrics for the four folds.")

    registered = {}
    for name, fold in rolling["folds"].items():
        targets, window = edge_targets(name, fold, split, snapshots, timestamps)
        prefix = sum(targets)
        result = confirmation["results"] if name == confirmation["confirmation_fold"] else development["folds"][name]
        manifest = c_manifest["folds"][name]
        reference = frozen_reference(name, baseline, result, window, metrics[name], coverage[name], manifest, record)
        snapshot = str(window["start"])
        paths = {key: (ROLLING / "split" / snapshot / f"{key}.npy").as_posix()
                 for key in ("nodes", "edges", "candidates", "labels")}
        for key, path in paths.items():
            record(path, split["artifact_sha256"][f"{snapshot}/{key}.npy"])
            if key in result["input_sha256"]:
                record(path, result["input_sha256"][key])
        for key in ("model", "m5_samples"):
            path = manifest[key]
            record(path, c_manifest["sha256"][path])
            if key == "model":
                record(path, result["input_sha256"][baseline])
        reference["files"].update(paths, model=manifest["model"], m5_samples=manifest["m5_samples"])
        reference["snapshot"] = window
        partitions = config["static"]["partition"]["names"]
        registered[name] = {
            **fold,
            "prefix": {"start": timestamps[0], "end_exclusive": window["end_exclusive"], "first_contacts": prefix},
            "edge_targets": dict(zip(partitions, targets)),
            "partition_probabilities": dict(zip(partitions, (count / prefix for count in targets))),
            "temporal": reference,
        }

    feature_keys += ("dtype", "katz_beta", "katz_reference_snapshot", "residual_tolerance", "solver_threads")
    protocol = {
        "settings": config, "first_contacts": contacts, "folds": registered,
        "features": {key: features[key] for key in feature_keys},
        "training": {"model": baseline, "lr": settings["models"]["lr"], "sampling": sampling},
        "evaluation": settings["evaluation"],
    }
    return protocol, dict(sorted(fingerprints.items()))


def register(project, config_path, output):
    protocol, fingerprints = inspect_inputs(project, config_path)
    if not output.exists():
        with TemporaryDirectory(prefix=".advanced-b-", dir=output.parent) as temp:
            stage = Path(temp) / OUTPUT.name
            stage.mkdir()
            write_json(stage / PROTOCOL, protocol)
            write_json(stage / FINGERPRINTS, fingerprints)
            try:
                stage.rename(output)
            except FileExistsError:
                pass
    require(read_json(output / PROTOCOL) == protocol, "The registered advanced B protocol differs.")
    require(read_json(output / FINGERPRINTS) == fingerprints, "The registered source SHA-256 inventory differs.")
    return protocol, fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    config_path = parser.parse_args().config.resolve()
    project = config_path.parent
    try:
        protocol, fingerprints = register(project, config_path, project / OUTPUT)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Advanced B registration failed: {error}\n")
    print(f"Advanced B registered in {OUTPUT.as_posix()}: {len(fingerprints)} source files checked.")
    for name, fold in protocol["folds"].items():
        counts = ", ".join(str(count) for count in fold["edge_targets"].values())
        print(f"{name}: edge targets ({counts}); LR-M5 score column {fold['temporal']['score_column']} (zero-based).")


if __name__ == "__main__":
    main()
