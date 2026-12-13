"""Diagnose frozen CollegeMsg LR-M5 rankings by historical user degree."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.metrics import average_precision_score

from .advanced_c import CONFIG, MANIFEST, OUTPUT, PROTOCOL
from .advanced_c_cohorts import NA, OUTPUT_NAME as COHORTS, ratio, read_rows, save_rows, user_bands
from .features import COLUMNS
from .rolling_basic import read_json, sha256_file, write_json
from .rolling_diagnose import cutoff_info, derived_ranks, groups
from .split import require


OUTPUT_NAME = "structure_development"
ARRAYS = ("nodes", "edges", "candidates", "labels", "features")
STRATA = ("cross_component", "same_cn0_global_nonzero", "same_cn0_global_zero", "same_cn_positive")
OUTCOMES = ("true_positive", "missed_positive", "false_recommendation")
RANK_BUCKETS = ("1-10", "11-20", "21-100", "101+")
BLOCK_SIZE = 65536


def validate_features(matrix, endpoints, degrees, cross, name):
    for start in range(0, len(matrix), BLOCK_SIZE):
        rows = slice(start, start + BLOCK_SIZE)
        block = matrix[rows]
        cn = block[:, 0]
        require(np.all(np.isfinite(block)) and np.all(block >= 0)
                and np.all(cn <= degrees[endpoints[rows]].min(axis=1))
                and not np.any(block[cross[rows]])
                and not np.any(block[cn == 0, 1:3]),
                f"{name}: frozen structural features violate degree or zero-value invariants.")


def distribute(name, cohort, weights, matrix, positive, cross, strata, percentiles):
    distribution, subset_ap = [], []
    strata_masks = (("all", np.ones(len(positive), dtype=bool)),
                    *((label, strata == index) for index, label in enumerate(STRATA)))
    for stratum, eligible in strata_masks:
        selected = np.flatnonzero(eligible & (weights > 0))
        counts = weights[selected]
        labels = positive[selected]
        total, positives = int(counts.sum()), int(counts[labels].sum())
        common = {"fold": name, "cohort": cohort, "stratum": stratum, "unit": "directed_endpoint",
                  "candidate_endpoints": total, "positive_endpoints": positives,
                  "positive_rate": ratio(positives, total),
                  "cross_component_share": ratio(counts[cross[selected]].sum(), total)}
        for label in (0, 1):
            indices = selected[labels == label]
            repeats = weights[indices]
            count = int(repeats.sum())
            for column, feature in enumerate(COLUMNS):
                values = np.repeat(matrix[indices, column], repeats)
                quantiles = np.percentile(values, percentiles) if count else [NA] * len(percentiles)
                distribution.append({**common, "label": label, "class_endpoints": count, "feature": feature,
                                     "zero_rate": ratio(np.count_nonzero(values == 0), count),
                                     **dict(zip((f"p{value}" for value in percentiles), quantiles)),
                                     "na_reason": "" if count else "No endpoints of this class in the stratum."})

    selected = np.flatnonzero(((strata == 1) | (strata == 2)) & (weights > 0))
    counts, labels = weights[selected], positive[selected]
    total, positives = int(counts.sum()), int(counts[labels].sum())
    for feature in ("Katz", "PPR"):
        defined = 0 < positives < total
        values = matrix[selected, COLUMNS.index(feature)]
        ap = float(average_precision_score(labels, values, sample_weight=counts)) if defined else NA
        subset_ap.append({"fold": name, "cohort": cohort, "stratum": "same_component_cn0",
                          "unit": "directed_endpoint", "feature": feature,
                          "candidate_endpoints": total, "positive_endpoints": positives,
                          "negative_endpoints": total - positives, "positive_rate": ratio(positives, total),
                          "average_precision": ap,
                          "na_reason": "" if defined else "The subset contains fewer than two label classes."})
    return distribution, subset_ap


def diagnostic_rows(name, cohort, owners, ranks, relevant, strata, boundary, candidate_degree,
                    bounds, baseline, high_min):
    positive_ranks = ranks[owners & (relevant != 2)]
    counts = np.bincount(np.searchsorted(bounds, positive_ranks, side="left"), minlength=len(RANK_BUCKETS))
    hits, misses, false_recs = (int(np.count_nonzero(owners & (relevant == index))) for index in range(len(OUTCOMES)))
    positives = int(baseline["in_pool_positive_endpoints"])
    slots = int(baseline["recommendation_slots"])
    require(counts.sum() == positives and hits + misses == positives and counts[0] == hits
            and hits == int(baseline["hits"]) and hits + false_recs == slots,
            f"{name}/{cohort}: rank buckets or outcome counts disagree with the cohort baseline.")
    buckets = [{"fold": name, "cohort": cohort, "method": "LR-M5", "unit": "directed_endpoint",
                "rank_bucket": bucket, "positive_endpoints": positives, "count": int(count),
                "share": ratio(count, positives),
                "na_reason": "" if positives else "No positive endpoints in this cohort."}
               for bucket, count in zip(RANK_BUCKETS, counts)]
    summary = []
    for index, outcome in enumerate(OUTCOMES):
        outcome_mask = owners & (relevant == index)
        for stratum, mask in (("all", outcome_mask),
                              *((label, outcome_mask & (strata == code)) for code, label in enumerate(STRATA))):
            degree = candidate_degree[mask]
            summary.append({"fold": name, "cohort": cohort, "method": "LR-M5", "unit": "directed_endpoint",
                            "outcome": outcome, "stratum": stratum, "count": len(degree),
                            "boundary_tie_endpoints": int(np.count_nonzero(boundary[mask])),
                            "candidate_degree_median": float(np.median(degree)) if len(degree) else NA,
                            "high_degree_candidates": int(np.count_nonzero(degree >= high_min)),
                            "high_degree_candidate_share": ratio(np.count_nonzero(degree >= high_min), len(degree)),
                            "na_reason": "" if len(degree) else "No endpoints for this outcome and stratum."})
    return buckets, summary


def example_rows(name, mask, pairs, sides, outcomes, endpoints, degrees, strata, matrix, scores, rankings,
                 top_k, settings, rng, anonymous):
    cutoffs = {method: cutoff_info(ranks, scores[method], endpoints, len(degrees), top_k)
               for method, ranks in rankings.items()}
    examples = []
    for code, outcome in enumerate(OUTCOMES):
        selected = np.flatnonzero(mask & (outcomes == code))
        sampled = rng.choice(selected, min(len(selected), settings["examples_per_fold_and_outcome"]), replace=False)
        for position in np.sort(sampled):
            pair, side = pairs[position], sides[position]
            user, other = endpoints[pair, [side, 1 - side]]
            example = {"fold": name, "cohort": "L", "outcome": outcome,
                       "list_owner": f"U{anonymous[user]:04d}", "candidate": f"U{anonymous[other]:04d}",
                       "list_owner_degree": int(degrees[user]), "candidate_degree": int(degrees[other]),
                       "stratum": STRATA[strata[pair]], **dict(zip(COLUMNS, matrix[pair]))}
            for method, ranks in rankings.items():
                cutoff, tied = cutoffs[method]
                value = float(scores[method][pair])
                example.update({f"{method}_rank": int(ranks[pair, side]), f"{method}_score": value,
                                f"{method}_score_minus_cutoff": value - cutoff[user]
                                if np.isfinite(cutoff[user]) else NA,
                                f"{method}_boundary_tie": bool(tied[user] and value == cutoff[user])})
            examples.append(example)
    return examples


def analyze_fold(project, name, source, snapshot, baseline_rows, config, rng, anonymous_rng):
    nodes, edges, candidates, labels, matrix = (
        np.load(project / snapshot["paths"][key], mmap_mode="r", allow_pickle=False) for key in ARRAYS)
    endpoints, degrees, _, cross = groups(nodes, edges, candidates)
    validate_features(matrix, endpoints, degrees, cross, name)
    positive = labels == 1
    cn_zero = matrix[:, 0] == 0
    global_nonzero = np.any(matrix[:, 3:] != 0, axis=1)
    strata = np.select((cross, cn_zero & global_nonzero, cn_zero), (0, 1, 2), default=3)
    bands = user_bands(degrees, config["cohorts"])
    low = np.logical_or.reduce([bands[band] for band in config["cohorts"]["L"]])
    masks = {**bands, "L": low, "all_known": np.ones(len(nodes), dtype=bool)}
    high = config["cohorts"]["baseline_contrast"][1]
    high_min = next(band["min_degree"] for band in config["cohorts"]["bands"] if band["name"] == high)
    settings = config["diagnostics"]
    evaluation = config["evaluation"]
    top_k = evaluation["top_k"]
    method = config["baseline"]
    ppr_path = (Path(source["ranks"]).parent / "PPR_ranks.npy").as_posix()
    score_matrix = np.load(project / source["scores"], mmap_mode="r", allow_pickle=False)
    scores = {method: score_matrix[:, source["score_column"]], "Katz": matrix[:, COLUMNS.index("Katz")],
              "PPR": score_matrix[:, source["score_columns"].index("PPR")]}
    require(np.array_equal(scores["PPR"], matrix[:, COLUMNS.index("PPR")]), f"{name}: frozen PPR scores disagree.")
    rankings = {key: np.load(project / path, mmap_mode="r", allow_pickle=False)
                for key, path in ((method, source["ranks"]), ("PPR", ppr_path))}
    rankings.update(derived_ranks(("Katz",), scores, nodes, candidates, labels, evaluation))
    ranks = rankings[method]
    cutoff, cutoff_tie = cutoff_info(ranks, scores[method], endpoints, len(nodes), top_k)
    recommended = ranks <= top_k
    rows, sides = np.nonzero(positive[:, None] | recommended)
    owners = endpoints[rows, sides]
    candidate_degree = degrees[endpoints[rows, 1 - sides]]
    outcomes = np.where(positive[rows], np.where(recommended[rows, sides], 0, 1), 2)
    boundary = cutoff_tie[owners] & (scores[method][rows] == cutoff[owners])

    distributions, ap, buckets, summary = [], [], [], []
    for cohort, mask in masks.items():
        weights = mask[endpoints[:, 0]].astype(np.uint8) + mask[endpoints[:, 1]]
        baseline = baseline_rows[name, cohort]
        require(int(weights[positive].sum()) == int(baseline["in_pool_positive_endpoints"]),
                f"{name}/{cohort}: endpoint weights disagree with the cohort baseline.")
        rows_dist, rows_ap = distribute(name, cohort, weights, matrix, positive, cross, strata,
                                        settings["feature_percentiles"])
        rows_buckets, rows_summary = diagnostic_rows(name, cohort, mask[owners], ranks[rows, sides], outcomes,
                                                      strata[rows], boundary, candidate_degree,
                                                      settings["rank_bucket_upper_bounds"], baseline, high_min)
        distributions.extend(rows_dist)
        ap.extend(rows_ap)
        buckets.extend(rows_buckets)
        summary.extend(rows_summary)
    anonymous = anonymous_rng.permutation(len(nodes)) + 1
    examples = example_rows(name, low[owners], rows, sides, outcomes, endpoints, degrees, strata,
                            matrix, scores, rankings, top_k, settings, rng, anonymous)
    return distributions, ap, buckets, summary, examples


def plot_distributions(path, rows, folds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    source = {(row["fold"], row["cohort"], row["label"], row["feature"]): row
              for row in rows if row["stratum"] == "all"}
    series = (("L", 0, "#167080"), ("L", 1, "#167080"), ("H", 0, "#a85520"), ("H", 1, "#a85520"))
    fig, axes = plt.subplots(len(folds), 3, figsize=(11, 7.2), squeeze=False, sharex="col", layout="constrained")
    labels = ("L negative", "L positive", "H negative", "H positive")
    markers = ("o", "D", "o", "D")
    for fold, (zero, katz, ppr) in zip(folds, axes):
        positions = np.arange(len(COLUMNS))
        for index, (cohort, label, color) in enumerate(series):
            values = [source[fold, cohort, label, feature]["zero_rate"] for feature in COLUMNS]
            zero.scatter([value if value != NA else np.nan for value in values],
                         positions + (index - 1.5) * 0.14, color=color, marker=markers[index], s=18,
                         facecolors="none" if label == 0 else color)
        zero.set_yticks(positions, COLUMNS)
        zero.invert_yaxis()
        zero.set_xlim(-0.04, 1.04)
        zero.xaxis.set_major_formatter(PercentFormatter(1))
        zero.set_ylabel(fold)
        for axis, feature in ((katz, "Katz"), (ppr, "PPR")):
            for index, (cohort, label, color) in enumerate(series):
                record = source[fold, cohort, label, feature]
                lower, median, upper, tail = (record[key] for key in ("p25", "p50", "p75", "p95"))
                if median != NA:
                    axis.hlines(index, lower, tail, color=color, alpha=0.45)
                    axis.hlines(index, lower, upper, color=color, linewidth=3)
                    axis.scatter(median, index, color=color, marker=markers[index], s=22,
                                 facecolors="white" if label == 0 else color, zorder=3)
            axis.set_yticks(range(len(series)), labels)
            axis.set_ylim(len(series) - 0.55, -0.45)
            axis.set_xlim(left=0)
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{1e3 * value:g}"))
        for axis in (zero, katz, ppr):
            axis.grid(axis="x", alpha=0.2)
    for axis, title in zip(axes[0], ("Zero-value rate", "Katz score (×10⁻³)", "PPR score (×10⁻³)")):
        axis.set_title(title)
    axes[-1, 0].set_xlabel("Teal L / brown H · circle negative / diamond positive", fontsize=8)
    axes[-1, 1].set_xlabel("P25–P75 (thick), P50 (marker), P95 (end)")
    axes[-1, 2].set_xlabel("P25–P75 (thick), P50 (marker), P95 (end)")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def run(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT
    registered = read_json(root / PROTOCOL)
    manifest = read_json(root / MANIFEST)
    require(registered["config_sha256"] == sha256_file(config_path), "The registered configuration has changed.")
    config = registered["settings"]
    folds = config["data"]["development_folds"]
    cohort_dir = root / COHORTS
    cohort_audit = read_json(cohort_dir / "cohorts_audit.json")
    registration_hashes = {name: sha256_file(root / name) for name in (PROTOCOL, MANIFEST)}
    group_path = cohort_dir / "table2_baseline.csv"
    require(cohort_audit["registration_sha256"] == registration_hashes
            and cohort_audit["development_folds"] == folds
            and cohort_audit["artifact_sha256"][group_path.name] == sha256_file(group_path),
            "The step 2 baseline does not match the registered protocol or artifact fingerprint.")
    baseline = {(row["fold"], row["cohort"]): row for row in read_rows(group_path)}
    sources = set()
    for fold in folds:
        source = manifest["folds"][fold]
        require(source["role"] == "development", f"{fold}: the development entry requires a development fold.")
        snapshot = manifest["snapshots"][source["validation_snapshot"]]
        sources.update(snapshot["paths"][key] for key in ARRAYS)
        sources.update(source[key] for key in ("scores", "ranks"))
        sources.add((Path(source["ranks"]).parent / "PPR_ranks.npy").as_posix())
    fingerprints = {path: sha256_file(project / path) for path in sorted(sources)}
    require(all(manifest["sha256"][path] == digest for path, digest in fingerprints.items()),
            "A registered structural input changed.")
    seed = config["diagnostics"]["example_seed"]
    rng = np.random.default_rng(seed)
    anonymous_rng = np.random.default_rng(seed + 1)
    tables = {name: [] for name in ("table3_feature_distribution.csv", "table3_subset_ap.csv",
                                   "table4_rank_buckets.csv", "table4_outcome_diagnostics.csv",
                                   "table4_anonymous_examples.csv")}
    for fold in folds:
        source = manifest["folds"][fold]
        snapshot = manifest["snapshots"][source["validation_snapshot"]]
        for target, rows in zip(tables.values(), analyze_fold(project, fold, source, snapshot, baseline,
                                                               config, rng, anonymous_rng)):
            target.extend(rows)
    output = root / OUTPUT_NAME
    with TemporaryDirectory(prefix=".structure-", dir=root) as stage:
        stage = Path(stage)
        for name, rows in tables.items():
            save_rows(stage, name, rows)
        plot_distributions(stage / "figure3_structure.png", tables["table3_feature_distribution.csv"], folds)
        audit = {"development_folds": folds, "deferred_confirmation_fold": config["data"]["confirmation_fold"],
                 "source_sha256": fingerprints, "registration_sha256": registration_hashes,
                 "cohort_baseline_sha256": sha256_file(group_path),
                 "artifact_sha256": {path.name: sha256_file(path) for path in sorted(stage.iterdir())}}
        write_json(stage / "structure_audit.json", audit)
        if output.exists():
            existing = read_json(output / "structure_audit.json")
            require(audit == existing and all(sha256_file(output / name) == digest
                                              for name, digest in existing["artifact_sha256"].items()),
                    "Existing structural outputs differ from the reconstructed results.")
        else:
            stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    try:
        output = run(parser.parse_args().config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Advanced C structure analysis failed: {error}\n")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
