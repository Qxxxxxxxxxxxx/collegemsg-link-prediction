"""Fit and compare the registered advanced C recipes on development folds."""

import argparse
import math
import warnings
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .advanced_c import CONFIG, MANIFEST, OUTPUT, PROTOCOL
from .advanced_c_cohorts import NA, OUTPUT_NAME as COHORTS, mean_ratio, ratio, read_rows, save_rows, user_bands
from .advanced_c_temporal import AUDIT as TEMPORAL_AUDIT, OUTPUT_NAME as TEMPORAL
from .features import COLUMNS, adjacency_for, pair_indices
from .rolling_basic import read_json, sha256_file, write_json
from .rolling_evaluate import SCORES_FILE, evaluate_scores
from .split import require


OUTPUT_NAME = "comparison_development"
AUDIT = "comparison_audit.json"
LOCK = "selection.json"
CONTROL = "B"
METRICS = ("macro_recall_at_10", "macro_precision_at_10", "hits")
SCORE_BATCH = 65536


def checked(path, digest):
    require(sha256_file(path) == digest, f"Input fingerprint differs: {path}.")
    return path


def array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def temporal_path(root, snapshot, source, temporal):
    entry = temporal["snapshots"][snapshot]
    digest = source["sha256"]["candidates"]
    require(entry["candidate_sha256"] == digest
            and temporal["inputs"]["source_sha256"][source["paths"]["candidates"]] == digest,
            f"{snapshot}: temporal and frozen candidate rows are misaligned.")
    return checked(root / TEMPORAL / entry["file"], entry["sha256"])


def recipe_columns(config, temporal):
    groups = config["features"]["groups"]
    columns = [*groups["A"]["columns"], *groups["T"]["columns"]]
    require(columns == temporal["inputs"]["columns"] and tuple(config["features"]["baseline_columns"]) == COLUMNS,
            "The frozen and temporal column schemas disagree with the protocol.")
    return {recipe: tuple(columns.index(column) for group in additions for column in groups[group]["columns"])
            for recipe, additions in config["training"]["recipes"].items()}


def training_rows(project, source, sample_path, frozen_path):
    rows = list(read_rows(sample_path))
    indices = np.array([int(row["candidate_index"]) for row in rows], dtype=np.int64)
    candidates = array(project / source["paths"]["candidates"])
    labels = array(project / source["paths"]["labels"])
    require(len(indices) > 0 and indices[0] >= 0 and indices[-1] < len(candidates)
            and np.all(indices[1:] > indices[:-1]), "M5 sample indices must be ascending and unique.")
    expected = np.array([(int(row["u"]), int(row["v"]), int(row["label"])) for row in rows])
    require(np.array_equal(candidates[indices], expected[:, :2])
            and np.array_equal(labels[indices], expected[:, 2])
            and np.array_equal(indices[expected[:, 2] == 1], np.flatnonzero(labels == 1)),
            "M5 sample rows disagree with canonical training pairs or labels.")
    return indices, array(frozen_path)[indices], labels[indices]


def combine(base, temporal, selected):
    matrix = np.column_stack((base, temporal[:, selected]))
    require(np.array_equal(matrix[:, :len(COLUMNS)], base), "The original five feature columns changed.")
    return matrix


def fit_scores(directory, fold, project, snapshots, source, time_paths, config, columns, fingerprints):
    train, validation = (snapshots[source[key]] for key in ("train_snapshot", "validation_snapshot"))
    sample = project / source["m5_samples"]
    indices, base_train, target = training_rows(project, train, sample, project / train["paths"]["features"])
    trained_temporal = array(time_paths["train"])[indices]
    base_validation = array(project / validation["paths"]["features"])
    validation_temporal = array(time_paths["validation"])
    require(validation_temporal.shape == (len(base_validation), 3) and trained_temporal.shape == (len(indices), 3),
            f"{fold}: invalid temporal feature geometry.")
    frozen_scores = array(project / source["scores"])
    require(source["score_columns"][source["score_column"]] == config["baseline"],
            f"{fold}: registered baseline score column differs.")
    names = [CONTROL, *(recipe for recipe in columns if recipe != CONTROL)]
    scores_file = directory / SCORES_FILE
    scores = np.lib.format.open_memmap(scores_file, mode="w+", dtype=np.float64,
                                      shape=(len(base_validation), len(names)))
    scores[:, 0] = frozen_scores[:, source["score_column"]]
    params = dict(config["training"]["lr"])
    require(params.pop("family") == "A" and config["training"]["standardizer"] == "StandardScaler"
            and config["training"]["sample_weight"] is None, "Expected raw features and unweighted scaled LR.")
    models = {}
    for column, recipe in enumerate(names[1:], start=1):
        selected = columns[recipe]
        matrix = combine(base_train, trained_temporal, selected)
        model = make_pipeline(StandardScaler(), LogisticRegression(**params))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(matrix, target)
        require(np.array_equal(model.classes_, [0, 1]), f"{fold}/{recipe}: unexpected class order.")
        for start in range(0, len(base_validation), SCORE_BATCH):
            rows = slice(start, start + SCORE_BATCH)
            block = combine(base_validation[rows], validation_temporal[rows], selected)
            scores[rows, column] = model.predict_proba(block)[:, 1]
        path = directory / f"{recipe}.joblib"
        joblib.dump(model, path)
        models[recipe] = {"file": path.name, "sha256": sha256_file(path),
                          "time_columns": list(selected), "fit_rows": len(target),
                          "iterations": int(model[-1].n_iter_[0])}
    require(np.isfinite(scores).all() and np.array_equal(scores[:, 0], frozen_scores[:, source["score_column"]]),
            f"{fold}: invalid scores or changed frozen baseline score.")
    scores.flush()
    del scores
    receipt = {"fold": fold, "score_columns": names, "sha256": sha256_file(scores_file),
               "m5_sample_sha256": fingerprints[source["m5_samples"]],
               "validation_candidate_sha256": validation["sha256"]["candidates"],
               "original_features_sha256": {part: info["sha256"]["features"]
                                            for part, info in (("train", train), ("validation", validation))},
               "temporal_feature_sha256": {part: sha256_file(path) for part, path in time_paths.items()},
               "models": models}
    write_json(directory / "score_receipt.json", receipt)
    return receipt


def group_metrics(mask, hits, slots, true_counts):
    return {"users": int(mask.sum()), "precision_users": int(np.count_nonzero(slots[mask])),
            "recall_users": int(np.count_nonzero(true_counts[mask])), "recommendation_slots": int(slots[mask].sum()),
            "positive_endpoints": int(true_counts[mask].sum()), "hits": int(hits[mask].sum()),
            "macro_precision_at_10": mean_ratio(hits[mask], slots[mask]),
            "macro_recall_at_10": mean_ratio(hits[mask], true_counts[mask]),
            "endpoint_hit_rate": ratio(hits[mask].sum(), true_counts[mask].sum()),
            "na_reason": ("No in-pool positive users." if not np.any(true_counts[mask]) else "") +
                         (" No users with candidates." if not np.any(slots[mask]) else "")}


def difference(value, control):
    return value - control if NA not in (value, control) else NA


def settlement(directory, fold, project, source, fingerprints, graph, frozen, cohort_rows, config, receipt):
    checked(directory / SCORES_FILE, receipt["sha256"])
    label_path = graph["paths"]["labels"]
    labels = array(checked(project / label_path, fingerprints[label_path]))
    nodes, edges, candidates = (array(project / graph["paths"][key]) for key in ("nodes", "edges", "candidates"))
    evaluation = config["evaluation"]
    top_k = evaluation["top_k"]
    names = receipt["score_columns"]
    pairs, hits, counts, positives, rank_files = evaluate_scores(directory, nodes, candidates, labels, names,
                                                               evaluation, frozen["window"])
    require(np.array_equal(array(directory / rank_files[CONTROL]), array(project / source["ranks"])),
            f"{fold}: reproduced B rankings differ from frozen LR-M5.")
    baseline = frozen["metrics"][config["baseline"]]
    for metric in (*METRICS, "average_precision", "roc_auc", "precision_users", "recall_users",
                   "recommendation_slots", "eligible_positive_user_endpoints"):
        require(pairs[CONTROL][metric] == baseline[metric], f"{fold}: frozen B differs for {metric}.")

    degrees = np.diff(adjacency_for(nodes, edges).indptr)
    bands = user_bands(degrees, config["cohorts"])
    masks = {**bands, "L": np.logical_or.reduce([bands[key] for key in config["cohorts"]["L"]]),
             "all_known": np.ones(len(nodes), dtype=bool)}
    slots = np.minimum(counts, top_k)
    group_rows, lookup = [], {}
    for name in names:
        for group, mask in masks.items():
            stats = group_metrics(mask, hits[name], slots, positives)
            lookup[name, group] = stats
            if name == CONTROL:
                prior = cohort_rows[fold, group]
                for field, expected in (("hits", "hits"), ("positive_endpoints", "in_pool_positive_endpoints"),
                                        ("precision_users", "precision_users"), ("recall_users", "recall_users"),
                                        ("recommendation_slots", "recommendation_slots")):
                    require(stats[field] == int(prior[expected]), f"{fold}/{group}: frozen B counts differ for {field}.")
                for field in METRICS[:2]:
                    value = prior[field]
                    require((value == stats[field] == NA) or
                            (value != NA and stats[field] != NA and math.isclose(stats[field], float(value), rel_tol=1e-12)),
                            f"{fold}/{group}: frozen B metric differs for {field}.")
            deltas = {f"delta_vs_B_{key}": difference(stats[key], lookup[CONTROL, group][key]) for key in METRICS}
            global_metrics = {key: pairs[name][key] if pairs[name][key] is not None else NA
                              for key in ("average_precision", "roc_auc")} if group == "all_known" else {
                                  "average_precision": NA, "roc_auc": NA}
            reason = pairs[name]["pair_metric_na_reason"] if group == "all_known" else "AP and ROC-AUC apply to the full pair pool."
            group_rows.append({"fold": fold, "recipe": name, "cohort": group, **stats, **deltas, **global_metrics,
                               "pair_positive_rate": frozen["window"]["positive_rate"] if group == "all_known" else NA,
                               "pair_metric_na_reason": reason or ""})
        require(all(sum(lookup[name, group][key] for group in bands) == lookup[name, "all_known"][key]
                    for key in ("hits", "positive_endpoints", "recommendation_slots")),
                f"{fold}/{name}: degree-band totals do not close.")
    comparisons = [(name, CONTROL) for name in names[1:]]
    comparisons += [("B+A+T", recipe) for recipe in ("B+A", "B+T") if "B+A+T" in names and recipe in names]
    changes, endpoints, ablation = paired_changes(directory, fold, names, comparisons, rank_files, labels,
                                                   nodes, candidates, degrees, hits, masks, bands, positives,
                                                   lookup, top_k, config["diagnostics"]["example_seed"])
    return group_rows, changes, endpoints, ablation


def paired_changes(directory, fold, names, comparisons, rank_files, labels, nodes, candidates, degrees,
                   hits, masks, bands, positives, metrics, top_k, seed):
    positive_rows = np.flatnonzero(labels == 1)
    endpoints = pair_indices(nodes, candidates[positive_rows])
    top = {name: array(directory / rank_files[name])[positive_rows] <= top_k for name in names}
    anonymous = np.random.default_rng(np.random.SeedSequence([seed, int(fold[1:])])).permutation(len(nodes)) + 1
    changes, detail, ablation = [], [], []
    for name, control in comparisons:
        gained = top[name] & ~top[control]
        lost = top[control] & ~top[name]
        n_gained = np.bincount(endpoints[gained], minlength=len(nodes))
        n_lost = np.bincount(endpoints[lost], minlength=len(nodes))
        net = n_gained - n_lost
        require(np.array_equal(net, hits[name] - hits[control]), f"{fold}/{name}/{control}: paired hits do not close.")
        require(sum(net[masks[group]].sum() for group in bands) == net.sum(),
                f"{fold}/{name}/{control}: group net changes do not close.")
        for group, mask in masks.items():
            eligible = mask & (positives > 0)
            changes.append({"fold": fold, "recipe": name, "control": control, "cohort": group,
                            "gained_hits": int(n_gained[mask].sum()), "lost_hits": int(n_lost[mask].sum()),
                            "net_hits": int(net[mask].sum()), "paired_recall_users": int(eligible.sum()),
                            "recall_improved_users": int(np.count_nonzero(net[eligible] > 0)),
                            "recall_unchanged_users": int(np.count_nonzero(net[eligible] == 0)),
                            "recall_declined_users": int(np.count_nonzero(net[eligible] < 0))})
            if control != CONTROL:
                ablation.append({"fold": fold, "recipe": name, "control": control, "cohort": group,
                                 **{f"delta_{key}": difference(metrics[name, group][key], metrics[control, group][key])
                                    for key in METRICS}})
        for kind, changed in (("gained", gained), ("lost", lost)):
            for row, side in zip(*np.nonzero(changed)):
                owner, candidate = endpoints[row, [side, 1 - side]]
                group = next(key for key in bands if bands[key][owner])
                detail.append({"fold": fold, "recipe": name, "control": control, "change": kind,
                               "list_owner": f"U{anonymous[owner]:04d}", "candidate": f"U{anonymous[candidate]:04d}",
                               "list_owner_cohort": group, "list_owner_degree": int(degrees[owner]),
                               "candidate_degree": int(degrees[candidate])})
    return changes, detail, ablation


def choose(rows, folds, columns, rules):
    indexed = {(row["fold"], row["recipe"], row["cohort"]): row for row in rows}
    settings = rules["development"]
    outcomes, qualifiers = {}, []
    key = lambda metric: f"delta_vs_B_{metric}"
    for recipe in rules["tie_break_recipes"]:
        weekly = {fold: {group: {metric: indexed[fold, recipe, group][key(metric)] for metric in METRICS}
                         for group in (rules["primary_cohort"], "all_known")} for fold in folds}
        low = [item[rules["primary_cohort"]] for item in weekly.values()]
        overall = [item["all_known"] for item in weekly.values()]
        complete = all(NA not in metric.values() for metric in (*low, *overall))
        outcome = {"weekly_deltas": weekly, "added_columns": len(columns[recipe]),
                   "overall_decline_folds": [fold for fold, item in weekly.items()
                                              if any(value != NA and value < 0 for value in item["all_known"].values())],
                   "eligible": False, "status": "insufficient_evidence"}
        if complete:
            recall, precision, hits = METRICS
            low_positive = sum(item[recall] > 0 for item in low)
            low_recall = mean(item[recall] for item in low)
            low_precision = mean(item[precision] for item in low)
            low_hits = sum(item[hits] for item in low)
            overall_recall = mean(item[recall] for item in overall)
            overall_precision = mean(item[precision] for item in overall)
            overall_hits = sum(item[hits] for item in overall)
            checks = {"low_positive_folds": low_positive >= settings["min_positive_L_recall_folds"],
                      "low_mean_recall": low_recall > 0 or not settings["require_positive_mean_L_recall_delta"],
                      "low_mean_precision": low_precision >= settings["min_mean_L_precision_delta"],
                      "low_total_hits": low_hits >= settings["min_total_L_hits_delta"],
                      "overall_mean_recall": overall_recall >= settings["min_mean_overall_recall_delta"],
                      "overall_mean_precision": overall_precision >= settings["min_mean_overall_precision_delta"],
                      "overall_total_hits": overall_hits >= settings["min_total_overall_hits_delta"]}
            eligible = all(checks.values())
            outcome.update({"checks": checks, "eligible": eligible, "status": "eligible" if eligible else "ineligible",
                            "positive_L_recall_folds": low_positive, "mean_L_recall_delta": low_recall,
                            "mean_L_precision_delta": low_precision, "total_L_hits_delta": low_hits,
                            "mean_overall_recall_delta": overall_recall, "mean_overall_precision_delta": overall_precision,
                            "total_overall_hits_delta": overall_hits})
            if eligible:
                qualifiers.append(recipe)
        outcomes[recipe] = outcome
    require(rules["order"] == ["mean_L_recall_delta_desc", "total_L_hits_delta_desc", "added_columns_asc"]
            and rules["primary_metric"] == METRICS[0] and rules["fold_weighting"] == "equal",
            "Unsupported development selection order.")
    tie_order = rules["tie_break_recipes"]
    qualifiers.sort(key=lambda recipe: (-outcomes[recipe]["mean_L_recall_delta"],
                                       -outcomes[recipe]["total_L_hits_delta"],
                                       outcomes[recipe]["added_columns"], tie_order.index(recipe)))
    return {"selected_recipe": qualifiers[0] if qualifiers else rules["fallback"],
            "eligible_order": qualifiers, "candidates": outcomes}


def plot_deltas(path, rows, folds, recipes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mapping = {(row["fold"], row["recipe"], row["cohort"]): row for row in rows}
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.3), layout="constrained", sharex="col", sharey=True)
    colors = ("#15616d", "#ad572b", "#74539b")
    titles = ("Macro Recall@10 (pp)", "Macro Precision@10 (pp)", "Hits")
    for axes_row, group in zip(axes, ("L", "all_known")):
        for axis, metric, title in zip(axes_row, METRICS, titles):
            for recipe, color, offset in zip(recipes, colors, (-0.22, 0, 0.22)):
                data = [mapping[fold, recipe, group][f"delta_vs_B_{metric}"] for fold in folds]
                values = [float("nan") if value == NA else value * (1 if metric == "hits" else 100) for value in data]
                axis.scatter(values, np.arange(len(folds)) + offset, color=color, s=26, label=recipe, zorder=3)
            axis.axvline(0, color="#525a63", linewidth=0.9)
            axis.grid(axis="x", alpha=0.2)
            axis.set_yticks(np.arange(len(folds)), folds)
            axis.set_xlabel(title)
        axes_row[0].set_ylabel("Low degree (1–3)" if group == "L" else "All known users")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(recipes), frameon=False)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def run(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT
    protocol, manifest = (read_json(root / name) for name in (PROTOCOL, MANIFEST))
    require(protocol["config_sha256"] == sha256_file(config_path), "The registered configuration has changed.")
    config = protocol["settings"]
    folds = config["data"]["development_folds"]
    registered = {name: sha256_file(root / name) for name in (PROTOCOL, MANIFEST)}
    cohort_dir = root / COHORTS
    cohort_audit = read_json(cohort_dir / "cohorts_audit.json")
    baseline_path = checked(cohort_dir / "table2_baseline.csv",
                            cohort_audit["artifact_sha256"]["table2_baseline.csv"])
    temporal_audit_path = root / TEMPORAL / TEMPORAL_AUDIT
    temporal = read_json(temporal_audit_path)
    require(cohort_audit["registration_sha256"] == temporal["inputs"]["registration_sha256"] == registered
            and cohort_audit["development_folds"] == folds, "Upstream advanced C registrations disagree.")
    columns = recipe_columns(config, temporal)
    cohort_rows = {(row["fold"], row["cohort"]): row for row in read_rows(baseline_path)}
    rolling = Path(config["data"]["rolling_root"])
    development_path = (rolling / "development/development_audit.json").as_posix()
    sources = {development_path}
    time_paths = {}
    for fold in folds:
        source = manifest["folds"][fold]
        require(source["role"] == "development", f"{fold}: expected a development fold.")
        sources.update(source[key] for key in ("scores", "ranks", "m5_samples"))
        time_paths[fold] = {}
        for part, keys in (("train", ("candidates", "labels", "features")),
                           ("validation", ("nodes", "edges", "candidates", "labels", "features"))):
            snapshot = source[f"{part}_snapshot"]
            require(temporal["inputs"]["fold_snapshots"][fold][part] == snapshot, f"{fold}: temporal window differs.")
            graph = manifest["snapshots"][snapshot]
            sources.update(graph["paths"][key] for key in keys)
            time_paths[fold][part] = temporal_path(root, snapshot, graph, temporal)

    fingerprints = {name: manifest["sha256"][name] for name in sorted(sources)}
    validation_labels = {manifest["snapshots"][manifest["folds"][fold]["validation_snapshot"]]["paths"]["labels"]
                         for fold in folds}
    # Reused training labels from a prior snapshot are checked in the fitting loop.
    for name in fingerprints.keys() - validation_labels:
        checked(project / name, fingerprints[name])
    inputs = {"registration_sha256": registered, "source_sha256": fingerprints,
              "temporal_audit_sha256": sha256_file(temporal_audit_path),
              "cohort_baseline_sha256": sha256_file(baseline_path), "code_sha256": sha256_file(Path(__file__))}
    output = root / OUTPUT_NAME
    if output.exists():
        audit = read_json(output / AUDIT)
        require(audit["inputs"] == inputs, "The existing comparison has different inputs.")
        for name, digest in fingerprints.items():
            checked(project / name, digest)
        for name, digest in audit["artifact_sha256"].items():
            checked(output / name, digest)
        return read_json(output / LOCK)

    frozen = read_json(project / development_path)["folds"]
    with TemporaryDirectory(prefix=".comparison-", dir=root) as stage_path, threadpool_limits(limits=1):
        directory = Path(stage_path)
        metrics, changes, endpoints, ablation = [], [], [], []
        receipts = {}
        for fold in folds:
            stage = directory / fold
            stage.mkdir()
            source = manifest["folds"][fold]
            snapshots = manifest["snapshots"]
            train_labels = snapshots[source["train_snapshot"]]["paths"]["labels"]
            checked(project / train_labels, fingerprints[train_labels])
            receipt = fit_scores(stage, fold, project, snapshots, source, time_paths[fold], config, columns, fingerprints)
            receipts[fold] = sha256_file(stage / "score_receipt.json")
            results = settlement(stage, fold, project, source, fingerprints, snapshots[source["validation_snapshot"]],
                                 frozen[fold], cohort_rows, config, receipt)
            for target, rows in zip((metrics, changes, endpoints, ablation), results):
                target.extend(rows)
        for filename, rows in (("table5_metrics.csv", metrics), ("table5_ablation_deltas.csv", ablation),
                               ("table6_paired_hits.csv", changes)):
            save_rows(directory, filename, rows)
        if endpoints:
            save_rows(directory, "table6_endpoint_changes.csv", endpoints)
        plot_deltas(directory / "figure4_deltas.png", metrics, folds, config["decision"]["tie_break_recipes"])
        selection = {"state": "locked_before_W4_advanced_evaluation", "development_folds": folds,
                     "confirmation_fold": config["data"]["confirmation_fold"],
                     "locked_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                     "rules": config["decision"], "inputs": inputs, "score_receipt_sha256": receipts,
                     "development_metrics_sha256": sha256_file(directory / "table5_metrics.csv"),
                     **choose(metrics, folds, columns, config["decision"])}
        write_json(directory / LOCK, selection)
        write_json(directory / AUDIT, {"inputs": inputs, "numpy_version": np.__version__,
                                      "scikit_learn_version": sklearn.__version__,
                                      "fits": sum(len(columns) - 1 for _ in folds),
                                      "artifact_sha256": {path.relative_to(directory).as_posix(): sha256_file(path)
                                                          for path in sorted(directory.rglob("*")) if path.is_file()}})
        directory.rename(output)
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    try:
        selection = run(parser.parse_args().config)
    except (KeyError, OSError, ValueError, ConvergenceWarning) as error:
        parser.exit(1, f"Advanced C comparison failed: {error}\n")
    for recipe, outcome in selection["candidates"].items():
        print(f"{recipe}: {outcome['status']}, L mean recall delta={outcome.get('mean_L_recall_delta', NA)}")
    print(f"Locked for W4: {selection['selected_recipe']}. Results: {OUTPUT.as_posix()}/{OUTPUT_NAME}/")


if __name__ == "__main__":
    main()
