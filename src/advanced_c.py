"""Register the CollegeMsg advanced C protocol and verify frozen inputs."""

import argparse
import csv
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from .rolling_basic import build_protocol, read_json, sha256_file, write_json
from .split import require


CONFIG = Path("config.advanced_c.json")
OUTPUT = Path("results/advanced_c")
PROTOCOL = "protocol.json"
MANIFEST = "input_manifest.json"
GRAPH_ARRAYS = ("nodes", "edges", "candidates", "labels")
COLUMNS = ("CN", "Jaccard", "AA", "Katz", "PPR")


def checked_hash(project, fingerprints, relative, expected=None):
    if relative not in fingerprints:
        fingerprints[relative] = sha256_file(project / relative)
    digest = fingerprints[relative]
    require(expected is None or digest == expected, f"SHA-256 mismatch for {relative}.")
    return digest


def check_hashes(project, fingerprints, base, expected):
    for name, digest in expected.items():
        checked_hash(project, fingerprints, (base / name).as_posix(), digest)


def check_settings(config, rolling):
    data = config["data"]
    baseline = rolling["settings"]
    schedule = ("window_seconds", "development_folds", "confirmation_fold", "cutoff_exclusive", "interval")
    require(build_protocol(baseline) == rolling and
            all(data[key] == baseline["data"][key] for key in schedule),
            "The advanced C and frozen rolling schedules disagree.")
    evaluation = config["evaluation"]
    require(all(evaluation[key] == baseline["evaluation"][key]
                for key in ("top_k", "pair_hash_payload", "sort", "pair_metrics")),
            "The advanced C ranking rules disagree with the frozen protocol.")
    training = config["training"]
    require(config["baseline"] == "LR-M5" and training["sample_recipe"] == "M5"
            and training["hard_feature"] == "PPR"
            and training["lr"] == baseline["models"]["lr"]
            and all(training[key] == baseline["sampling"][key]
                    for key in ("seed", "retain_all_positives", "mixed_uniform_ratio", "mixed_hard_ratio"))
            and tuple(config["features"]["baseline_columns"]) == COLUMNS == tuple(baseline["features"]["columns"]),
            "The advanced C training settings disagree with the frozen LR-M5 protocol.")


def check_snapshot(project, root, snapshot, split, features):
    split_dir = root / "split" / snapshot
    paths = {key: (split_dir / f"{key}.npy").as_posix() for key in GRAPH_ARRAYS}
    hashes = {key: split["artifact_sha256"][f"{snapshot}/{key}.npy"] for key in paths}
    stats = split["snapshots"][snapshot]
    feature = features["snapshots"][snapshot]
    require(feature == read_json(project / root / "features" / snapshot / "snapshot_audit.json")
            and feature["status"] == "ready" and feature["snapshot"] == snapshot
            and feature["input_sha256"] == {key: hashes[key] for key in ("nodes", "edges", "candidates")},
            f"{snapshot}: frozen feature and split audits disagree.")
    paths["features"] = (root / "features" / feature["file"]).as_posix()
    hashes["features"] = feature["sha256"]
    arrays = {key: np.load(project / path, mmap_mode="r", allow_pickle=False)
              for key, path in paths.items()}
    nodes, edges, pairs, labels = (arrays[key] for key in GRAPH_ARRAYS)
    require(nodes.shape == (stats["nodes"],) and nodes.dtype.kind in "iu"
            and np.all(nodes[1:] > nodes[:-1]), f"{snapshot}: invalid node order.")
    require(edges.shape == (stats["edges"], 2) and pairs.shape == (stats["candidates"], 2),
            f"{snapshot}: invalid graph or candidate shape.")
    for kind, array in (("edges", edges), ("candidates", pairs)):
        require(array.dtype.kind in "iu", f"{snapshot}: {kind} must contain integer IDs.")
        positions = np.searchsorted(nodes, array)
        require(np.all(positions < len(nodes)) and np.array_equal(nodes[positions], array),
                f"{snapshot}: {kind} contain an unknown endpoint.")
        left, right = positions.T
        keys = left * len(nodes) + right
        require(np.all(left < right) and np.all(keys[1:] > keys[:-1]),
                f"{snapshot}: {kind} are out of canonical order.")
    require(labels.shape == (len(pairs),) and labels.dtype == np.uint8
            and np.count_nonzero(labels == 1) == stats["positives"]
            and np.count_nonzero(labels == 0) == stats["negatives"]
            and stats["positives"] + stats["negatives"] == len(labels),
            f"{snapshot}: labels disagree with the split.")
    matrix = arrays["features"]
    require(matrix.dtype == np.float64 and matrix.shape == (len(pairs), len(COLUMNS))
            and tuple(feature["shape"]) == matrix.shape,
            f"{snapshot}: frozen feature dimensions disagree with candidate rows.")
    return {"paths": paths, "sha256": hashes}


def check_samples(project, snapshot, sample_path, audit, training):
    pairs, labels = (np.load(project / snapshot["paths"][key], mmap_mode="r", allow_pickle=False)
                     for key in ("candidates", "labels"))
    sources = Counter()
    previous = -1
    with (project / sample_path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            index, left, right, label = (int(row[key]) for key in ("candidate_index", "u", "v", "label"))
            source = row["source"]
            require(previous < index < len(pairs) and label == labels[index]
                    and (left, right) == tuple(pairs[index]) and (source == "positive") == (label == 1),
                    f"{sample_path}: out-of-order or misaligned training row {index}.")
            previous = index
            sources[source] += 1
    positives = int(np.count_nonzero(labels == 1))
    expected = Counter(positive=positives, uniform=training["mixed_uniform_ratio"] * positives,
                       hard=training["mixed_hard_ratio"] * positives)
    require(sources == expected and sum(sources.values()) == audit["rows"] == audit["unique_rows"]
            and audit["positives"] == positives and audit["negatives"] == sources["uniform"] + sources["hard"]
            and Counter(audit["negative_sources"]) == Counter(uniform=sources["uniform"], hard=sources["hard"]),
            f"{sample_path}: training recipe counts disagree.")
    return dict(sources)


def check_fold(project, root, name, fold, split, snapshots, fit, result, config, fingerprints):
    confirm = fold["role"] == "confirmation"
    training_dir = root / ("confirmation" if confirm else f"models/{name}")
    evaluation_dir = root / ("confirmation" if confirm else f"development/{name}")
    train, validation = (str(fold[part]["start"]) for part in ("train", "validation"))
    require(split["folds"][name] == {"role": fold["role"], "train_snapshot": train,
                                    "validation_snapshot": validation}
            and (fit["snapshot"], fit["start"], fit["end_exclusive"], fit["seed"]) ==
                (train, fold["train"]["start"], fold["train"]["end_exclusive"], config["training"]["seed"])
            and result["window"] == split["snapshots"][validation],
            f"{name}: frozen fold boundaries disagree.")
    training_hashes = snapshots[train]["sha256"]
    require(fit["input_sha256"] == {key: training_hashes[key] for key in ("features", "candidates", "labels")},
            f"{name}: frozen training candidate alignment disagrees.")
    baseline = config["baseline"]
    sample, model = fit["samples"]["M5"], fit["models"][baseline]
    sample_path = (training_dir / sample["file"]).as_posix()
    model_path = (training_dir / model["file"]).as_posix()
    require(model["status"] == "ready" and model["recipe"] == "M5" and model["sample_sha256"] == sample["sha256"]
            and tuple(model["features_used"]) == COLUMNS and model["family"] == config["training"]["lr"]["family"],
            f"{name}: the audited model is not the frozen five-column LR-M5.")
    checked_hash(project, fingerprints, sample_path, sample["sha256"])
    checked_hash(project, fingerprints, model_path, model["sha256"])
    sample_counts = check_samples(project, snapshots[train], sample_path, sample, config["training"])

    result_inputs = result["input_sha256"]
    validation_hashes = snapshots[validation]["sha256"]
    require(all(result_inputs[key] == validation_hashes[key] for key in ("nodes", "candidates", "labels", "features"))
            and result_inputs[baseline] == model["sha256"], f"{name}: frozen evaluation rows disagree.")
    check_hashes(project, fingerprints, evaluation_dir, result["artifact_sha256"])
    columns = result["score_columns"]
    require(columns.count(baseline) == 1, f"{name}: expected exactly one frozen LR-M5 score column.")
    names = dict((
        ("scores", "scores.npy"), ("ranks", result["rank_files"][baseline]),
        ("top10", "top10.csv"), ("user_hits", "user_hits.csv")))
    require(all(filename in result["artifact_sha256"] for filename in names.values()),
            f"{name}: some required LR-M5 outputs lack frozen fingerprints.")
    paths = {key: (evaluation_dir / filename).as_posix() for key, filename in names.items()}
    scores = np.load(project / paths["scores"], mmap_mode="r", allow_pickle=False)
    ranks = np.load(project / paths["ranks"], mmap_mode="r", allow_pickle=False)
    count = result["window"]["candidates"]
    column = columns.index(baseline)
    require(scores.shape == (count, len(columns)) and np.all(np.isfinite(scores[:, column]))
            and ranks.shape == (count, 2) and ranks.dtype.kind in "iu" and np.all(ranks >= 1),
            f"{name}: invalid frozen LR-M5 score or rank array.")
    return {"role": fold["role"], "train_snapshot": train, "validation_snapshot": validation,
            "m5_samples": sample_path, "m5_sample_counts": sample_counts, "model": model_path,
            "score_column": column, "score_columns": columns, **paths}


def inspect_inputs(project, config):
    root = Path(config["data"]["rolling_root"])
    files = {"protocol": "protocol.json", "split": "split/split_audit.json",
             "features": "features/features_audit.json", "train": "models/train_audit.json",
             "development": "development/development_audit.json", "selection": "diagnostics/selection.json",
             "confirmation": "confirmation/confirmation_audit.json", "baseline": "baseline_sha256.json"}
    fingerprints = {}
    hashes = {key: checked_hash(project, fingerprints, (root / path).as_posix()) for key, path in files.items()}
    audits = {key: read_json(project / root / path) for key, path in files.items()}
    rolling, split, features, train, development, selection, confirmation, baseline = audits.values()
    check_settings(config, rolling)
    upstream = {"protocol": hashes["protocol"], "split_audit": hashes["split"], "features_audit": hashes["features"]}
    require(features["protocol_sha256"] == hashes["protocol"] and features["split_audit_sha256"] == hashes["split"]
            and train["input_sha256"] == upstream
            and development["input_sha256"] == {**upstream, "train_audit": hashes["train"]}
            and selection["input_sha256"] == {"protocol": hashes["protocol"], "development_audit": hashes["development"]}
            and confirmation["input_sha256"] == {key: hashes[key] for key in
                                                 ("selection", "protocol", "development", "split", "features")}
            and tuple(features["columns"]) == tuple(train["columns"]) == COLUMNS,
            "The frozen rolling audits disagree about their upstream inputs.")
    require(selection["challenger"] == confirmation["decisions"]["challenge"]["retained_recipe"] == config["baseline"]
            and confirmation["confirmation_fold"] == config["data"]["confirmation_fold"],
            "The frozen confirmation did not retain LR-M5 for the configured fold.")
    check_hashes(project, fingerprints, Path(), baseline)
    check_hashes(project, fingerprints, Path(), split["input_sha256"])
    check_hashes(project, fingerprints, root / "split", split["artifact_sha256"])
    check_hashes(project, fingerprints, root / "development", development["artifact_sha256"])
    check_hashes(project, fingerprints, root / "confirmation", confirmation["artifact_sha256"])
    for snapshot, feature in features["snapshots"].items():
        checked_hash(project, fingerprints, (root / "features" / feature["file"]).as_posix(), feature["sha256"])
        checked_hash(project, fingerprints, (root / "features" / snapshot / "snapshot_audit.json").as_posix())
    for name, fit in train["folds"].items():
        for artifact in (*fit["samples"].values(), *fit["models"].values()):
            if "file" in artifact:
                path = root / "models" / name / artifact["file"]
                checked_hash(project, fingerprints, path.as_posix(), artifact["sha256"])

    folds = rolling["folds"]
    windows = {str(fold[part]["start"]): fold[part] for fold in folds.values() for part in ("train", "validation")}
    require(windows.keys() == split["snapshots"].keys() == features["snapshots"].keys(),
            "The frozen snapshot inventory disagrees with the protocol.")
    snapshots = {}
    for snapshot, window in windows.items():
        require(all(split["snapshots"][snapshot][key] == value for key, value in window.items()),
                f"{snapshot}: frozen snapshot window disagrees with the schedule.")
        snapshots[snapshot] = check_snapshot(project, root, snapshot, split, features)

    fold_inputs = {}
    for name, fold in folds.items():
        if fold["role"] == "confirmation":
            fit, result = confirmation["training"], confirmation["results"]
        else:
            fit, result = train["folds"][name], development["folds"][name]
        fold_inputs[name] = check_fold(project, root, name, fold, split, snapshots, fit, result, config, fingerprints)

    return (
        {"settings": config, "folds": folds, "prepared_inputs": {
            key: rolling["settings"]["data"][key] for key in ("events", "first_contacts")}},
        {"snapshots": snapshots, "folds": fold_inputs, "sha256": dict(sorted(fingerprints.items()))},
    )


def register(project, config_path, output):
    protocol, manifest = inspect_inputs(project, read_json(config_path))
    protocol["config_sha256"] = sha256_file(config_path)
    if output.exists():
        registered = read_json(output / PROTOCOL)
        require(registered == {**protocol, "registered_at_utc": registered["registered_at_utc"]},
                "The advanced C configuration differs from the registered protocol.")
        require(read_json(output / MANIFEST) == manifest, "The frozen inputs differ from the registered manifest.")
        return manifest

    protocol["registered_at_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    stage = output.with_name(f".advanced-c-{uuid4().hex}")
    stage.mkdir()
    try:
        write_json(stage / PROTOCOL, protocol)
        write_json(stage / MANIFEST, manifest)
        stage.rename(output)
    finally:
        if stage.exists():
            for name in (PROTOCOL, MANIFEST):
                (stage / name).unlink(missing_ok=True)
            stage.rmdir()
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    config_path = parser.parse_args().config.resolve()
    project = config_path.parent
    try:
        manifest = register(project, config_path, project / OUTPUT)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Advanced C registration failed: {error}\n")
    print(f"Advanced C registered: {len(manifest['snapshots'])} snapshots, {len(manifest['folds'])} folds, "
          f"{len(manifest['sha256'])} verified source files.")
    for name, fold in manifest["folds"].items():
        rows = sum(fold["m5_sample_counts"].values())
        print(f"{name}: {rows} aligned M5 rows; LR-M5 score column {fold['score_column']} (zero-based).")


if __name__ == "__main__":
    main()
