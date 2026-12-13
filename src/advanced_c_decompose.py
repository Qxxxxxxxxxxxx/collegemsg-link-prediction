"""Decompose frozen LR-M5 recall by week and historical degree."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .advanced_c import CONFIG, MANIFEST, OUTPUT, PROTOCOL
from .advanced_c_cohorts import (
    ADDITIVE_FIELDS, NA, analyze_fold, first_seen_times, mean_ratio, migration_rows,
    read_rows, save_rows, user_bands,
)
from .advanced_c_confirm import AUDIT, OUTPUT_NAME, verify_audit
from .rolling_basic import read_json, sha256_file, write_json
from .rolling_split import load_before_cutoff
from .split import require


METHOD = "LR-M5"
COMPONENTS = ("outside_pool", "beyond_capacity", "within_capacity_miss", "hits")
COLORS = ("#ad6c48", "#d2a946", "#78909d", "#176e63")
LABELS = ("Outside pool", "Beyond capacity", "Within-capacity miss", "Hit")
DISPLAY = {"L": "L (1–3)", "degree_4_9": "Degree 4–9", "H": "H (≥10)", "all_known": "All known"}


def verify_rows(actual, expected, keys):
    indexed = {tuple(row[key] for key in keys): row for row in expected}
    require(len(indexed) == len(expected) == len(actual), f"Invalid row counts for {keys}.")
    for row in actual:
        key = tuple(str(row[field]) for field in keys)
        reference = indexed.pop(key)
        for field, value in row.items():
            source = reference[field]
            same = (np.isclose(value, float(source), rtol=0, atol=1e-12)
                    if isinstance(value, float) else str(value) == source)
            require(same, f"{key}: {field} differs from frozen C table.")


def decompose(fold, method, window, baseline, ranks, settings):
    degree, slots, pool, hits = (window[key] for key in ("degrees", "slots", "positives", "hits"))
    total = window["all_positives"]
    ideal = np.minimum(slots, pool)
    counts = np.column_stack((total - pool, pool - ideal, ideal - hits, hits))
    require(np.all(counts >= 0) and np.array_equal(counts.sum(axis=1), total),
            f"{fold}: user decomposition does not close.")
    bands = user_bands(degree, settings["cohorts"])
    groups = {**bands, "L": np.logical_or.reduce([bands[key] for key in settings["cohorts"]["L"]]),
              "all_known": np.ones(len(degree), dtype=bool)}
    positive_owners, positive_ranks = ranks
    rows = []
    for name, mask in groups.items():
        row = dict(baseline[name])
        require(np.count_nonzero(total[mask]) == row["adjusted_recall_users"]
                and int(total[mask].sum()) == row["all_positive_endpoints"],
                f"{fold}/{name}: known endpoints do not match.")
        eligible = mask & (total > 0)
        conditional = mask & (pool > 0)
        denominators = total[eligible]
        shares = [mean_ratio(counts[eligible, index], denominators) for index in range(len(COMPONENTS))]
        require(shares[-1] == row["coverage_adjusted_macro_recall_at_10"]
                and (not np.any(eligible) or np.isclose(sum(shares), 1.0, rtol=0, atol=1e-12)),
                f"{fold}/{name}: macro decomposition does not close.")
        by_rank = positive_ranks[mask[positive_owners]]
        buckets = ((by_rank >= 1) & (by_rank <= 10), (by_rank >= 11) & (by_rank <= 20),
                   (by_rank >= 21) & (by_rank <= 100), by_rank >= 101)
        bucket_counts = [int(np.count_nonzero(bucket)) for bucket in buckets]
        require(sum(bucket_counts) == row["in_pool_positive_endpoints"] and bucket_counts[0] == row["hits"],
                f"{fold}/{name}: rank buckets do not close.")
        rows.append({
            "fold": fold, "cohort": name, "method": method,
            **{key: row[key] for key in ADDITIVE_FIELDS},
            "out_of_pool_only_users": int(np.count_nonzero(mask & (total > 0) & (pool == 0))),
            "capacity_limited_users": int(np.count_nonzero(mask & (pool > slots))),
            "pool_positives_per_recall_user": float(np.mean(pool[conditional])) if conditional.any() else NA,
            "median_pool_positives_per_recall_user": float(np.median(pool[conditional])) if conditional.any() else NA,
            "macro_recall_at_10": row["macro_recall_at_10"],
            "coverage_adjusted_macro_recall_at_10": shares[-1],
            **{f"{key}_endpoints": int(counts[mask, index].sum()) for index, key in enumerate(COMPONENTS[:-1])},
            **{f"macro_{key}_share": share for key, share in zip(COMPONENTS, shares)},
            **dict(zip(("rank_1_10", "rank_11_20", "rank_21_100", "rank_101_plus"), bucket_counts)),
            "rank_101_plus_share": bucket_counts[-1] / len(by_rank) if len(by_rank) else NA,
        })
    for field in (*ADDITIVE_FIELDS, "out_of_pool_only_users", "capacity_limited_users",
                  *(f"{key}_endpoints" for key in COMPONENTS[:-1])):
        indexed = {row["cohort"]: row[field] for row in rows}
        require(sum(indexed[band] for band in bands) == indexed["all_known"]
                and sum(indexed[band] for band in settings["cohorts"]["L"]) == indexed["L"],
                f"{fold}: mutually exclusive degree bands do not close for {field}.")
    return rows


def rank_endpoints(project, snapshot, source, nodes):
    paths = snapshot["paths"]
    labels = np.load(project / paths["labels"], mmap_mode="r", allow_pickle=False)
    candidates = np.load(project / paths["candidates"], mmap_mode="r", allow_pickle=False)
    ranks = np.load(project / source["ranks"], mmap_mode="r", allow_pickle=False)
    positive = labels == 1
    require(ranks.shape == candidates.shape, "Rank rows disagree with the candidate pool.")
    return np.searchsorted(nodes, candidates[positive]).ravel(), ranks[positive].ravel()


def verify_rank_buckets(rows, reference):
    metric_by_bucket = dict(zip(("1-10", "11-20", "21-100", "101+"),
                                ("rank_1_10", "rank_11_20", "rank_21_100", "rank_101_plus")))
    rebuild = [
        {"fold": row["fold"], "cohort": row["cohort"], "method": row["method"], "rank_bucket": bucket,
         "count": row[metric], "positive_endpoints": row["in_pool_positive_endpoints"],
         "share": row[metric] / row["in_pool_positive_endpoints"] if row["in_pool_positive_endpoints"] else NA}
        for row in rows for bucket, metric in metric_by_bucket.items()
    ]
    groups = {row["cohort"] for row in rows}
    verify_rows(rebuild, [row for row in reference if row["cohort"] in groups],
                ("fold", "cohort", "method", "rank_bucket"))


def plot_decomposition(path, rows, folds):
    by_group = {(row["fold"], row["cohort"]): row for row in rows}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.1), sharex=True, facecolor="#f7f8f6")
    for fold, axis in zip(folds, axes.flat):
        axis.set_facecolor("#f7f8f6")
        subset = [by_group[fold, group] for group in DISPLAY]
        left = np.zeros(len(subset))
        for field, color, label in zip(COMPONENTS, COLORS, LABELS):
            width = np.array([100 * float(row[f"macro_{field}_share"]) for row in subset])
            axis.barh(range(len(subset)), width, left=left, color=color, label=label, height=0.63)
            left += width
        axis.set(yticks=range(len(subset)), yticklabels=[
            f"{name}  (n={row['adjusted_recall_users']})" for name, row in zip(DISPLAY.values(), subset)
        ], xlim=(0, 100), xticks=range(0, 101, 20), title=fold)
        axis.invert_yaxis()
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    fig.suptitle("Where new contacts are lost", x=0.06, y=0.965, ha="left", fontsize=19, weight="bold")
    fig.text(0.06, 0.91, "Frozen LR-M5 · Equal weight per known user with at least one true new contact",
             color="#3c5055", fontsize=11)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.028), ncol=4, frameon=False)
    fig.supxlabel("Mean share of each user's true new contacts (%)", y=0.10, fontsize=10)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.84, bottom=0.17, wspace=0.50, hspace=0.31)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(config_path, output):
    require(not output.exists(), f"Output directory already exists: {output}")
    project = config_path.resolve().parent
    root = project / OUTPUT
    final = root / OUTPUT_NAME
    protocol, manifest = (read_json(root / name) for name in (PROTOCOL, MANIFEST))
    require(sha256_file(config_path) == protocol["config_sha256"], "The registered configuration changed.")
    audit, _ = verify_audit(final, AUDIT)
    require(audit["inputs"]["registration_sha256"] == {name: sha256_file(root / name)
                                                      for name in (PROTOCOL, MANIFEST)},
            "The frozen C audit has a different registration.")
    settings = protocol["settings"]
    retained = read_json(final / "decision.json")["retained_method"]
    require(settings["baseline"] == retained == METHOD, "Expected frozen LR-M5.")
    data = settings["data"]
    folds = [*data["development_folds"], data["confirmation_fold"]]
    rolling = Path(data["rolling_root"])
    dev_path = (rolling / "development/development_audit.json").as_posix()
    confirm_path = (rolling / "confirmation/confirmation_audit.json").as_posix()
    paths = protocol["prepared_inputs"]
    sources = {dev_path, confirm_path, *paths.values()}
    for fold in folds:
        source = manifest["folds"][fold]
        snapshot = manifest["snapshots"][source["validation_snapshot"]]
        sources.update(snapshot["paths"][key] for key in ("nodes", "edges", "candidates", "labels"))
        sources.update(source[key] for key in ("top10", "user_hits", "ranks"))
    fingerprints = {path: sha256_file(project / path) for path in sorted(sources)}
    require(all(manifest["sha256"][path] == digest for path, digest in fingerprints.items()),
            "A frozen LR-M5 input changed.")
    stop = protocol["folds"][folds[-1]]["validation"]["end_exclusive"]
    events, _, contacts = load_before_cutoff(project / paths["events"], project / paths["first_contacts"], stop)
    first_seen = first_seen_times(events)
    folds_data = {**read_json(project / dev_path)["folds"],
                  folds[-1]: read_json(project / confirm_path)["results"]}
    cover_rows, baseline_rows, result_rows, windows = [], [], [], {}
    for fold in folds:
        result = folds_data[fold]
        source = manifest["folds"][fold]
        snapshot = manifest["snapshots"][source["validation_snapshot"]]
        coverage, groups, window = analyze_fold(project, fold, source, snapshot, result, first_seen, contacts, settings)
        label_window = result["window"]
        nodes = window["nodes"]
        index = {user: position for position, user in enumerate(nodes)}
        totals = np.zeros(len(nodes), dtype=np.int64)
        for pair, timestamp in contacts.items():
            if label_window["start"] <= timestamp < label_window["end_exclusive"]:
                for user in pair:
                    if user in index:
                        totals[index[user]] += 1
        window["all_positives"] = totals
        windows[fold] = window
        cover_rows.append(coverage)
        baseline_rows.extend(groups)
        baseline = {row["cohort"]: row for row in groups}
        ranks = rank_endpoints(project, snapshot, source, nodes)
        result_rows.extend(decompose(fold, retained, window, baseline, ranks, settings))

    verify_rows(cover_rows, list(read_rows(final / "table1_coverage.csv")), ("fold",))
    verify_rows(baseline_rows, list(read_rows(final / "table2_baseline.csv")), ("fold", "cohort", "method"))
    verify_rank_buckets(result_rows, list(read_rows(final / "table4_rank_buckets.csv")))
    following = dict(zip(folds, folds[1:]))
    migration = [row for fold in settings["cohorts"]["first_seen_followup"]
                 for row in migration_rows(fold, windows[fold], following[fold],
                                           windows[following[fold]], settings["cohorts"])]
    verify_rows(migration, list(read_rows(final / "table1_migration.csv")),
                ("first_seen_fold", "evaluation_fold", "historical_degree", "cohort"))
    last = next(row for row in result_rows if row["fold"] == folds[-1] and row["cohort"] == "all_known")
    require((last["in_pool_positive_endpoints"], last["all_positive_endpoints"], last["hits"]) == (914, 1113, 44)
            and np.isclose(last["coverage_adjusted_macro_recall_at_10"], 0.042535781989563495, rtol=0, atol=1e-12),
            "W4 acceptance totals differ.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".decomposition-", dir=output.parent) as scratch:
        stage = Path(scratch) / output.name
        stage.mkdir()
        summary = save_rows(stage, "recall_decomposition.csv", result_rows)
        figure = stage / "figure_recall_decomposition.png"
        plot_decomposition(figure, result_rows, folds)
        write_json(stage / "recall_decomposition_audit.json", {
            "analysis": "retrospective_frozen_list_diagnostic",
            "method": retained,
            "folds": folds,
            "code_sha256": sha256_file(Path(__file__)),
            "input_sha256": fingerprints,
            "confirmation_audit_sha256": sha256_file(final / AUDIT),
            "reference_tables": ["table1_coverage.csv", "table2_baseline.csv", "table4_rank_buckets.csv",
                                 "table1_migration.csv"],
            "known_user_rows_checked": sum(row["users"] for row in result_rows if row["cohort"] == "all_known"),
            "migration_rows_checked": len(migration),
            "artifact_sha256": {path.name: sha256_file(path) for path in (summary, figure)},
            "w4_all_known": last,
        })
        stage.rename(output)
    return result_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, help="New output directory for tables, figure and audit.")
    args = parser.parse_args()
    output = args.output or args.config.resolve().parent / OUTPUT / "recall_decomposition"
    run(args.config, output)
    print(f"Verified and wrote LR-M5 decomposition: {output}")


if __name__ == "__main__":
    main()
