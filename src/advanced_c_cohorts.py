"""Audit cold-start coverage and frozen LR-M5 by historical user degree."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .advanced_c import CONFIG, MANIFEST, OUTPUT, PROTOCOL
from .features import adjacency_for, pair_indices
from .prepare import write_csv
from .rolling_basic import read_json, sha256_file, write_json
from .rolling_split import load_before_cutoff
from .split import require


OUTPUT_NAME = "cohorts_development"
GRAPH_ARRAYS = ("nodes", "edges", "candidates", "labels")
ADDITIVE_FIELDS = ("users", "precision_users", "recall_users", "adjusted_recall_users",
                   "recommendation_slots", "in_pool_positive_endpoints", "all_positive_endpoints", "hits")
NA = "NA"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def first_seen_times(events):
    first_seen = {}
    for left, right, timestamp in events:
        first_seen.setdefault(left, timestamp)
        first_seen.setdefault(right, timestamp)
    return first_seen


def mean_ratio(numerator, denominator):
    eligible = denominator > 0
    return float(np.mean(numerator[eligible] / denominator[eligible])) if eligible.any() else NA


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else NA


def summarize_users(mask, counts, slots, positives, all_positives, hits):
    counts, slots, positives, all_positives, hits = (
        values[mask] for values in (counts, slots, positives, all_positives, hits))
    reasons = []
    if not np.any(slots):
        reasons.append("No users with candidates.")
    if not np.any(positives):
        reasons.append("No in-pool positive endpoints.")
    if not np.any(all_positives):
        reasons.append("No new-contact endpoints.")
    if not len(counts):
        reasons.append("No users in the group.")
    return {
        "users": len(counts),
        "precision_users": int(np.count_nonzero(slots)),
        "recall_users": int(np.count_nonzero(positives)),
        "adjusted_recall_users": int(np.count_nonzero(all_positives)),
        "recommendation_slots": int(slots.sum()),
        "in_pool_positive_endpoints": int(positives.sum()),
        "all_positive_endpoints": int(all_positives.sum()),
        "hits": int(hits.sum()),
        "macro_precision_at_10": mean_ratio(hits, slots),
        "macro_recall_at_10": mean_ratio(hits, positives),
        "coverage_adjusted_macro_recall_at_10": mean_ratio(hits, all_positives),
        "endpoint_hit_rate": ratio(hits.sum(), positives.sum()),
        "positive_endpoint_coverage": ratio(positives.sum(), all_positives.sum()),
        "median_candidates_per_user": float(np.median(counts)) if len(counts) else NA,
        "median_in_pool_positives_per_user": float(np.median(positives)) if len(positives) else NA,
        "na_reason": " ".join(reasons),
    }


def user_bands(degrees, config):
    bands = {}
    for band in config["bands"]:
        mask = degrees >= band["min_degree"]
        if band["max_degree"] is not None:
            mask &= degrees <= band["max_degree"]
        bands[band["name"]] = mask
    require(np.all(np.sum(list(bands.values()), axis=0) == 1), "Degree bands must partition known users.")
    return bands


def audit_visibility(window, first_seen, first_contacts, nodes, positive_pairs):
    start, end = window["start"], window["end_exclusive"]
    index = {int(user): position for position, user in enumerate(nodes)}
    require(index.keys() == {user for user, seen in first_seen.items() if seen < start},
            "Snapshot nodes disagree with event visibility at the prediction start.")
    new_users = {user for user, seen in first_seen.items() if start <= seen < end}
    pairs = {name: set() for name in ("KK", "KU", "UU")}
    unseen_ids = {name: set() for name in pairs}
    outside = np.zeros(len(nodes), dtype=np.int64)
    for (left, right), timestamp in first_contacts.items():
        if start <= timestamp < end:
            known = [user for user in (left, right) if user in index]
            kind = ("UU", "KU", "KK")[len(known)]
            pairs[kind].add((left, right))
            unseen_ids[kind].update(user for user in (left, right) if user not in index)
            if kind == "KU":
                outside[index[known[0]]] += 1
    require(unseen_ids["KU"] | unseen_ids["UU"] == new_users,
            "Window first-seen users disagree with unseen first-contact endpoints.")
    require(pairs["KK"] == set(map(tuple, positive_pairs.tolist())),
            "Known–known first contacts disagree with positives in the frozen candidate pool.")
    return {key: len(value) for key, value in pairs.items()}, unseen_ids, new_users, outside


def frozen_hits(project, source, method, nodes, pairs, positive, counts, positives, slots):
    index = {int(user): position for position, user in enumerate(nodes)}
    hits = np.zeros(len(nodes), dtype=np.int64)
    seen_ranks = set()
    seen_pairs = set()
    for row in read_rows(project / source["top10"]):
        if row["method"] != method:
            continue
        user, other, rank, pair_row, label = (int(row[key]) for key in
                                             ("user_id", "other_user_id", "rank", "pair_row", "label"))
        position = index[user]
        require(1 <= rank <= slots[position] and (user, rank) not in seen_ranks
                and (user, pair_row) not in seen_pairs and 0 <= pair_row < len(pairs)
                and user != other and tuple(pairs[pair_row]) == tuple(sorted((user, other)))
                and label == positive[pair_row], f"Invalid frozen recommendation for user {user}.")
        seen_ranks.add((user, rank))
        seen_pairs.add((user, pair_row))
        hits[position] += label
    require(len(seen_ranks) == slots.sum(), "The frozen Top-10 list has missing recommendation slots.")

    seen_users = set()
    for row in read_rows(project / source["user_hits"]):
        user = int(row["user_id"])
        position = index[user]
        values = tuple(int(row[key]) for key in
                       ("candidates", "positive_count", "recommendation_slots", f"{method}_hits"))
        require(user not in seen_users and values == (counts[position], positives[position],
                                                     slots[position], hits[position]),
                f"Frozen user hit table disagrees with the Top-10 list or candidate pool for user {user}.")
        seen_users.add(user)
    require(seen_users == index.keys(), "The frozen user hit table does not cover the snapshot nodes.")
    return hits


def check_baseline(aggregate, baseline, bands, groups):
    keys = {"in_pool_positive_endpoints": "eligible_positive_user_endpoints"}
    for field in ("hits", "precision_users", "recall_users", "recommendation_slots", "in_pool_positive_endpoints"):
        require(aggregate[field] == baseline[keys.get(field, field)],
                f"Frozen LR-M5 {field} disagrees with the reconstructed baseline.")
    weighted_metrics = {
        "macro_precision_at_10": "precision_users",
        "macro_recall_at_10": "recall_users",
        "coverage_adjusted_macro_recall_at_10": "adjusted_recall_users",
    }
    for metric, denominator in weighted_metrics.items():
        n_users = aggregate[denominator]
        if n_users:
            weighted = sum(groups[band][metric] * groups[band][denominator]
                           for band in bands if groups[band][denominator]) / n_users
            require(math.isclose(weighted, aggregate[metric], rel_tol=1e-12),
                    f"Weighted degree bands do not reproduce {metric}.")
            if metric in baseline:
                require(math.isclose(aggregate[metric], baseline[metric], rel_tol=1e-12),
                        f"Frozen LR-M5 {metric} disagrees with the reconstructed baseline.")
    for field in ADDITIVE_FIELDS:
        require(sum(groups[band][field] for band in bands) == aggregate[field],
                f"Degree bands do not close for {field}.")


def analyze_fold(project, name, source, snapshot, result, first_seen, first_contacts, settings):
    nodes, edges, pairs, labels = (
        np.load(project / snapshot["paths"][key], mmap_mode="r", allow_pickle=False) for key in GRAPH_ARRAYS)
    positive = labels == 1
    degrees = np.diff(adjacency_for(nodes, edges).indptr)
    endpoints = pair_indices(nodes, pairs)
    counts = np.bincount(endpoints.ravel(), minlength=len(nodes))
    positives = np.bincount(endpoints[positive].ravel(), minlength=len(nodes))
    require(np.array_equal(counts, len(nodes) - 1 - degrees), "Candidate counts disagree with historical degree.")
    slots = np.minimum(settings["evaluation"]["top_k"], counts)
    method = settings["baseline"]
    hits = frozen_hits(project, source, method, nodes, pairs, positive, counts, positives, slots)

    window = result["window"]
    pairs_by_class, unseen, new_users, outside = audit_visibility(window, first_seen, first_contacts,
                                                                 nodes, pairs[positive])
    total = sum(pairs_by_class.values())
    pool = pairs_by_class["KK"]
    require((total, pool, total - pool, int(outside.sum())) ==
            (window["first_contacts"], window["positives"], window["excluded_new_pairs"], pairs_by_class["KU"]),
            f"{name}: cold-start coverage counts disagree with the frozen split.")
    cohorts = settings["cohorts"]
    bands = user_bands(degrees, cohorts)
    coverage = {"fold": name, "start_utc": window["start_utc"], "end_exclusive_utc": window["end_utc_exclusive"],
                "known_users": len(nodes), "all_first_contact_pairs": total,
                **{f"{key}_pairs": value for key, value in pairs_by_class.items()}, "out_of_pool_pairs": total - pool,
                "distinct_first_seen_users": len(new_users),
                **{f"{key}_distinct_new_users": len(value) for key, value in unseen.items()},
                "candidate_coverage": ratio(pool, total),
                **{f"KU_known_{band}_endpoints": int(outside[mask].sum()) for band, mask in bands.items()}}
    require(sum(coverage[f"KU_known_{band}_endpoints"] for band in bands) == coverage["KU_pairs"],
            f"{name}: KU known endpoint degree counts do not close.")

    low = np.logical_or.reduce([bands[band] for band in cohorts["L"]])
    all_positives = positives + outside
    masks = {**bands, "L": low, "all_known": np.ones(len(nodes), bool)}
    groups = {key: summarize_users(mask, counts, slots, positives, all_positives, hits)
              for key, mask in masks.items()}
    baseline = result["metrics"][method]
    check_baseline(groups["all_known"], baseline, bands, groups)
    groups["cold_start"] = {
        **dict.fromkeys(groups["all_known"], NA),
        **dict.fromkeys(ADDITIVE_FIELDS, 0),
        "users": len(new_users),
        "all_positive_endpoints": pairs_by_class["KU"] + 2 * pairs_by_class["UU"],
        "positive_endpoint_coverage": ratio(0, pairs_by_class["KU"] + 2 * pairs_by_class["UU"]),
        "na_reason": "Users were absent at the prediction start and had no eligible recommendation list.",
    }
    pair_metrics = {"candidate_pairs": len(pairs), "positive_pairs": pool, "pair_positive_rate": ratio(pool, len(pairs)),
                    **{key: baseline[key] if baseline[key] is not None else NA
                       for key in settings["evaluation"]["pair_metrics"]}}
    group_rows = []
    for key, stats in groups.items():
        diagnostics = pair_metrics if key == "all_known" else dict.fromkeys(pair_metrics, NA)
        reason = stats["na_reason"]
        if key != "all_known":
            reason = " ".join(filter(None, (reason, "Pair metrics apply to the full pool.")))
        elif baseline["pair_metric_na_reason"]:
            reason = " ".join(filter(None, (reason, baseline["pair_metric_na_reason"])))
        group_rows.append({"fold": name, "cohort": key, "method": method,
                           **stats, **diagnostics, "na_reason": reason})
    return coverage, group_rows, {"nodes": nodes, "degrees": degrees, "counts": counts, "slots": slots,
                                  "positives": positives, "hits": hits, "new_users": new_users}


def migration_rows(origin, first_window, following, next_window, config):
    cohort_positions = np.isin(next_window["nodes"], list(first_window["new_users"]))
    require(int(cohort_positions.sum()) == len(first_window["new_users"]),
            f"{origin}: some first-seen users are absent from the following snapshot.")
    bands = user_bands(next_window["degrees"], config)
    rows = []
    for band, band_mask in bands.items():
        degrees = next_window["degrees"]
        stratum = band_mask & cohort_positions
        for degree in np.unique(degrees[stratum]):
            exact_degree = degrees == degree
            for group, group_mask in (("first_seen", cohort_positions), ("older_known", ~cohort_positions)):
                mask = exact_degree & group_mask
                positives = next_window["positives"][mask]
                slots = next_window["slots"][mask]
                hits = next_window["hits"][mask]
                n_users = int(mask.sum())
                rows.append({
                    "first_seen_fold": origin, "evaluation_fold": following, "degree_band": band,
                    "historical_degree": int(degree), "cohort": group, "users": n_users,
                    "users_with_candidates": int(np.count_nonzero(slots)),
                    "users_with_in_pool_positives": int(np.count_nonzero(positives)),
                    "in_pool_positive_endpoints": int(positives.sum()), "hits": int(hits.sum()),
                    "in_pool_positive_endpoints_per_user": ratio(positives.sum(), n_users),
                    "macro_precision_at_10": mean_ratio(hits, slots), "macro_recall_at_10": mean_ratio(hits, positives),
                    "na_reason": ("No users of the same degree in this cohort." if not n_users else
                                  "No users with candidates." if not np.any(slots) else
                                  "No users with in-pool positives." if not np.any(positives) else ""),
                })
    require(sum(row["users"] for row in rows if row["cohort"] == "first_seen") == len(first_window["new_users"]),
            f"{origin}: migration strata do not account for all first-seen users.")
    return rows


def contrast_rows(group_rows, folds, cohorts):
    grouped = {(row["fold"], row["cohort"]): row for row in group_rows}
    low, high = cohorts["baseline_contrast"]
    rows = []
    for fold in folds:
        left, right = grouped[fold, low], grouped[fold, high]
        recall = "macro_recall_at_10"
        delta = left[recall] - right[recall] if NA not in (left[recall], right[recall]) else NA
        rows.append({"fold": fold, "left_cohort": low, "right_cohort": high, "L_recall_users": left["recall_users"],
                     "H_recall_users": right["recall_users"], "L_macro_recall_at_10": left[recall],
                     "H_macro_recall_at_10": right[recall], "L_minus_H_recall_delta": delta,
                     "L_minus_H_recall_delta_pp": 100 * delta if delta != NA else NA,
                     "na_reason": "A cohort has no in-pool positive users." if delta == NA else ""})
    return rows


def plot_tables(directory, coverage_path, group_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    coverage, groups = list(read_rows(coverage_path)), list(read_rows(group_path))
    folds = [row["fold"] for row in coverage]
    fig, axis = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    bottom = np.zeros(len(folds), dtype=int)
    for key, label, color in (("KK", "Known–known", "#15616d"), ("KU", "Known–new", "#b05a24"),
                              ("UU", "New–new", "#72529b")):
        values = np.array([int(row[f"{key}_pairs"]) for row in coverage])
        bars = axis.bar(folds, values, bottom=bottom, label=label, color=color, width=0.55)
        axis.bar_label(bars, [f"{value:,}" if value else "" for value in values],
                       label_type="center", color="white", fontsize=9)
        bottom += values
    axis.set_ylabel("First-contact pairs")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=False)
    fig.savefig(directory / "figure1_coverage.png", dpi=180, facecolor="white")
    plt.close(fig)

    band_labels = {"degree_1": "1", "degree_2_3": "2–3", "L": "1–3 (L)", "degree_4_9": "4–9",
                   "H": "≥10 (H)", "all_known": "All known"}
    rows = {(row["fold"], row["cohort"]): row for row in groups}
    coords = np.arange(len(band_labels))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    colors = ("#15616d", "#b05a24", "#72529b", "#355c38")
    for axis, (metric, label) in zip(axes, (("macro_recall_at_10", "Macro Recall@10"),
                                            ("macro_precision_at_10", "Macro Precision@10"))):
        for fold, color, offset in zip(folds, colors, np.linspace(-0.19, 0.19, len(folds))):
            values = [float(rows[fold, band][metric]) if rows[fold, band][metric] != NA else np.nan
                      for band in band_labels]
            axis.scatter(coords + offset, values, color=color, s=32, label=fold, zorder=3)
        axis.set_xticks(coords, band_labels.values())
        axis.set_xlabel("Historical degree of list owner")
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.savefig(directory / "figure2_baseline.png", dpi=180, facecolor="white")
    plt.close(fig)


def save_rows(directory, filename, rows):
    path = directory / filename
    write_csv(path, rows[0].keys(), (row.values() for row in rows))
    return path


def run(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT
    protocol = read_json(root / PROTOCOL)
    manifest = read_json(root / MANIFEST)
    require(protocol["config_sha256"] == sha256_file(config_path), "The registered configuration has changed.")
    config = protocol["settings"]
    folds = config["data"]["development_folds"]
    prepared = protocol["prepared_inputs"]
    rolling = Path(config["data"]["rolling_root"])
    development_path = (rolling / "development/development_audit.json").as_posix()
    sources = {development_path, *prepared.values()}
    for fold in folds:
        source = manifest["folds"][fold]
        require(source["role"] == "development", f"{fold}: the development entry requires a development fold.")
        snapshot = manifest["snapshots"][source["validation_snapshot"]]
        sources.update(snapshot["paths"][key] for key in GRAPH_ARRAYS)
        sources.update(source[key] for key in ("top10", "user_hits"))
    hashes = {path: sha256_file(project / path) for path in sorted(sources)}
    require(all(manifest["sha256"][path] == digest for path, digest in hashes.items()),
            "A registered development input changed.")
    audit = read_json(project / development_path)
    cutoff = protocol["folds"][folds[-1]]["validation"]["end_exclusive"]
    events, _, first_contacts = load_before_cutoff(project / prepared["events"], project / prepared["first_contacts"],
                                                     cutoff)
    first_seen = first_seen_times(events)
    coverage, group_rows, windows = [], [], {}
    for fold in folds:
        source = manifest["folds"][fold]
        snapshot = manifest["snapshots"][source["validation_snapshot"]]
        counts, metrics, windows[fold] = analyze_fold(project, fold, source, snapshot, audit["folds"][fold],
                                                       first_seen, first_contacts, config)
        coverage.append(counts)
        group_rows.extend(metrics)
    cohorts = config["cohorts"]
    next_fold = dict(zip(folds, folds[1:]))
    migration = [row for origin in cohorts["first_seen_followup"] if origin in next_fold
                 for row in migration_rows(origin, windows[origin], next_fold[origin],
                                           windows[next_fold[origin]], cohorts)]
    contrast = contrast_rows(group_rows, folds, cohorts)
    output = root / OUTPUT_NAME
    with TemporaryDirectory(prefix=".cohorts-", dir=root) as stage:
        stage = Path(stage)
        coverage_path = save_rows(stage, "table1_coverage.csv", coverage)
        save_rows(stage, "table1_migration.csv", migration)
        group_path = save_rows(stage, "table2_baseline.csv", group_rows)
        save_rows(stage, "table2_low_vs_high.csv", contrast)
        plot_tables(stage, coverage_path, group_path)
        write_json(stage / "cohorts_audit.json", {
            "development_folds": folds,
            "deferred_confirmation_fold": config["data"]["confirmation_fold"],
            "deferred_first_seen_followup": [fold for fold in cohorts["first_seen_followup"] if fold not in next_fold],
            "source_sha256": hashes,
            "registration_sha256": {name: sha256_file(root / name) for name in (PROTOCOL, MANIFEST)},
            "artifact_sha256": {path.name: sha256_file(path) for path in sorted(stage.iterdir())},
        })
        if output.exists():
            existing = read_json(output / "cohorts_audit.json")
            current = read_json(stage / "cohorts_audit.json")
            require(current == existing and all(sha256_file(output / name) == digest
                                                for name, digest in existing["artifact_sha256"].items()),
                    "Existing cohort outputs differ from the reconstructed results.")
        else:
            stage.rename(output)
    return coverage, contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    try:
        coverage, contrast = run(parser.parse_args().config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Advanced C cohort analysis failed: {error}\n")
    for row, difference in zip(coverage, contrast):
        print(f"{row['fold']}: KK={row['KK_pairs']}, KU={row['KU_pairs']}, UU={row['UU_pairs']}, "
              f"coverage={row['candidate_coverage']:.4%}, L-H Recall@10={difference['L_minus_H_recall_delta_pp']} pp")
    print(f"Results: {OUTPUT.as_posix()}/{OUTPUT_NAME}/")


if __name__ == "__main__":
    main()
