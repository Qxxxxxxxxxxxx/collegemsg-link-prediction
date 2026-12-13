"""Register the CollegeMsg rolling protocol and verify the frozen baseline."""

import argparse
import csv
import hashlib
import io
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


CUTOFF = 1087110032
WEEK = 604800
METHODS = ("CN", "PPR", "lr_A", "gbdt")
MODEL_DIR = Path("results/models")
EVALUATION_DIR = Path("results/evaluation")
TEST_DIR = Path("data/processed/split/test")
OUTPUT_DIR = Path("results/rolling_basic")
BASELINE_TABLE = Path("results/tables/table3_metrics.csv")
PROTOCOL_FILE = "protocol.json"
FINGERPRINT_FILE = "baseline_sha256.json"
SUMMARY_FILE = "baseline_summary.csv"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def week(start):
    return {
        "start": start, "end_exclusive": start + WEEK,
        "start_utc": utc(start), "end_utc_exclusive": utc(start + WEEK),
    }


def build_protocol(config):
    data = config["data"]
    if (data["cutoff_exclusive"], data["window_seconds"], data["development_folds"],
        data["confirmation_fold"]) != (CUTOFF, WEEK, ["W1", "W2", "W3"], "W4"):
        raise ValueError("The rolling schedule must end at the frozen test start and use four seven-day folds.")
    starts = [CUTOFF - offset * WEEK for offset in range(5, 0, -1)]
    fold_names = [*data["development_folds"], data["confirmation_fold"]]
    folds = {
        name: {
            "role": "confirmation" if name == data["confirmation_fold"] else "development",
            "train": week(train_start),
            "validation": week(validation_start),
        }
        for name, train_start, validation_start in zip(fold_names, starts, starts[1:])
    }
    return {"settings": config, "folds": folds}


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_baseline(project):
    manifest_path = MODEL_DIR / "freeze_manifest.json"
    metrics_path = EVALUATION_DIR / "test_metrics.json"
    manifest = read_json(project / manifest_path)
    metrics = read_json(project / metrics_path)
    if (manifest["validation"]["end_exclusive"], metrics["start"],
        manifest["primary_model"], metrics["primary_model"]) != (CUTOFF, CUTOFF, "lr_A", "lr_A"):
        raise ValueError("Frozen cutoff or primary model does not match the rolling protocol.")

    inputs = metrics["input_sha256"]
    expected = {
        manifest_path: inputs["freeze_manifest"],
        Path("data/processed/features/test.npy"): inputs["features"],
        **{TEST_DIR / f"{name}.npy": inputs[name] for name in ("nodes", "edges", "candidates", "labels")},
        **{EVALUATION_DIR / name: metrics["artifact_sha256"][name]
           for name in ("test_scores.npy", "top10.csv", "primary_ranks.npy")},
    }
    expected.update({Path(item["file"]): item["sha256"] for item in manifest["source_files"].values()})
    expected.update({MODEL_DIR / item["file"]: item["sha256"] for item in manifest["model_files"].values()})
    fingerprints = {}
    for relative, digest in expected.items():
        actual = sha256_file(project / relative)
        if actual != digest:
            raise ValueError(f"Frozen baseline SHA-256 mismatch for {relative.as_posix()}.")
        fingerprints[relative.as_posix()] = actual
    for relative in (metrics_path, BASELINE_TABLE):
        fingerprints[relative.as_posix()] = sha256_file(project / relative)
    return metrics, dict(sorted(fingerprints.items()))


def baseline_summary(project, audit):
    with (project / BASELINE_TABLE).open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["method"]: row for row in csv.DictReader(stream) if row["phase"] == "test"}
    common = ("candidates", "positives", "negatives", "prevalence")
    per_method = (
        "average_precision", "roc_auc", "macro_precision_at_10", "macro_recall_at_10",
        "precision_users", "recall_users", "recommendation_slots",
        "eligible_positive_user_endpoints", "hits", "rank_10_11_tied_users",
        "rank_10_11_eligible_users", "rank_10_11_tie_rate",
    )
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("method", *common, *per_method))
    for method in METHODS:
        row = rows[method]
        values = [audit[key] for key in common] + [audit["metrics"][method][key] for key in per_method]
        for key, value in zip((*common, *per_method), values):
            matches = (int(row[key]) == value if isinstance(value, int) else
                       math.isclose(float(row[key]), value, rel_tol=1e-12, abs_tol=0))
            if not matches:
                raise ValueError(f"Frozen baseline summary disagrees for {method}.{key}.")
        writer.writerow((method, *values))
    return output.getvalue()


def register(project, config_path, output):
    protocol = build_protocol(read_json(config_path))
    audit, fingerprints = verify_baseline(project)
    summary = baseline_summary(project, audit)
    if output.exists():
        if read_json(output / PROTOCOL_FILE) != protocol:
            raise ValueError("The rolling configuration differs from the registered protocol.")
        if read_json(output / FINGERPRINT_FILE) != fingerprints:
            raise ValueError("The frozen baseline differs from the registered SHA-256 inventory.")
        if (output / SUMMARY_FILE).read_text(encoding="utf-8") != summary:
            raise ValueError("The registered baseline summary differs from the frozen results.")
        return len(fingerprints)

    stage = output.with_name(f".rolling-basic-{uuid4().hex}")
    stage.mkdir()
    try:
        write_json(stage / PROTOCOL_FILE, protocol)
        write_json(stage / FINGERPRINT_FILE, fingerprints)
        (stage / SUMMARY_FILE).write_text(summary, encoding="utf-8", newline="")
        stage.rename(output)
    finally:
        if stage.exists():
            for name in (PROTOCOL_FILE, FINGERPRINT_FILE, SUMMARY_FILE):
                (stage / name).unlink(missing_ok=True)
            stage.rmdir()
    return len(fingerprints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.rolling_basic.json"))
    config_path = parser.parse_args().config.resolve()
    project = config_path.parent
    output = project / OUTPUT_DIR
    try:
        count = register(project, config_path, output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Rolling protocol registration failed: {exc}\n")
    print(f"Rolling protocol ready in {OUTPUT_DIR.as_posix()}. Verified {count} baseline files.")


if __name__ == "__main__":
    main()
