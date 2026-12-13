"""Diagnose development recommendations and lock the W4 challenger."""

import argparse
import csv
from pathlib import Path
from shutil import rmtree
from statistics import mean
from uuid import uuid4

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score

from .evaluate import rank_users
from .features import COLUMNS, adjacency_for, pair_indices
from .rolling_basic import (
    FINGERPRINT_FILE, OUTPUT_DIR, PROTOCOL_FILE, build_protocol, read_json, write_json,
)
from .rolling_evaluate import AUDIT_FILE, SCORES_FILE, ranking_setup
from .rolling_features import AUDIT_FILE as FEATURES_AUDIT
from .rolling_split import AUDIT_FILE as SPLIT_AUDIT
from .split import require, sha256_file
from .train import check_hash


DEVELOPMENT = "development"
DIAGNOSTICS = "diagnostics"
SELECTION = "selection.json"
BASELINE = "LR-U5"
CHALLENGERS = ("LR-U10", "LR-M5")
PAIRS = ((BASELINE, "PPR"), *((name, BASELINE) for name in CHALLENGERS))
RANK_METHODS = (BASELINE, "PPR", "Katz")
BUCKETS = ("1-10", "11-20", "21-100", "101+")
PERCENTILES = (0, 25, 50, 75, 95, 100)


def array(path, digest):
    check_hash(path, digest)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class DiscardRows:
    def writerows(self, rows):
        pass


def derived_ranks(methods, scores, nodes, candidates, labels, rule):
    endpoints, rows, _, _, true_counts, priorities = ranking_setup(
        nodes, candidates, labels, rule["pair_hash_payload"]
    )
    writer = DiscardRows()
    result = {}
    for method in methods:
        ranks = np.empty(endpoints.shape, dtype=np.int32)
        # Ranking uses only scores and the registered tie rule.
        rank_users(scores[method], nodes, endpoints, rows, priorities, labels, true_counts,
                   rule["top_k"], method, writer, ranks)
        result[method] = ranks
    return result


def groups(nodes, edges, candidates):
    graph = adjacency_for(nodes, edges)
    endpoints = pair_indices(nodes, candidates)
    _, components = connected_components(graph, directed=False)
    degrees = np.asarray(graph.sum(axis=1)).ravel().astype(int)
    cross = components[endpoints[:, 0]] != components[endpoints[:, 1]]
    return endpoints, degrees, components, cross


def cutoff_info(ranks, values, endpoints, node_count, top_k):
    at_k, at_next = (np.full(node_count, np.nan) for _ in range(2))
    for cutoff, output in ((top_k, at_k), (top_k + 1, at_next)):
        rows, sides = np.nonzero(ranks == cutoff)
        output[endpoints[rows, sides]] = values[rows]
    return at_k, at_k == at_next


def detail_rows(fold, mask, labels, matrix, ranks, scores, endpoints, degrees, components, top_k):
    cutoffs = {method: cutoff_info(ranks[method], scores[method], endpoints, len(degrees), top_k)
               for method in ranks}
    rows, sides = np.nonzero(mask)
    for index, side in zip(rows, sides):
        user, other = endpoints[index, [side, 1 - side]]
        record = {
            "fold": fold, "user": f"U{user + 1:04d}", "candidate": f"U{other + 1:04d}",
            "label": int(labels[index]), "user_degree": degrees[user], "candidate_degree": degrees[other],
            "user_component": int(components[user]), "candidate_component": int(components[other]),
            "same_component": bool(components[user] == components[other]),
            **dict(zip(COLUMNS, matrix[index])),
        }
        for method, (cutoff, tied) in cutoffs.items():
            score = scores[method][index]
            record[f"{method}_rank"] = int(ranks[method][index, side])
            record[f"{method}_score_minus_cutoff"] = float(score - cutoff[user]) if np.isfinite(cutoff[user]) else None
            record[f"{method}_cutoff_tie"] = bool(tied[user] and score == cutoff[user])
        yield record


def subset_statistics(fold, matrix, labels, zero, cross):
    rows = []
    for component, mask in (("all", zero), ("same", zero & ~cross), ("cross", zero & cross)):
        subset = labels[mask]
        positives = int(subset.sum())
        for method in ("Katz", "PPR"):
            scores = matrix[mask, COLUMNS.index(method)]
            ap = float(average_precision_score(subset, scores)) if 0 < positives < len(subset) else None
            for label in (0, 1):
                values = scores[subset == label]
                quantiles = np.percentile(values, PERCENTILES).tolist() if len(values) else [None] * len(PERCENTILES)
                rows.append({
                    "fold": fold, "component": component, "method": method, "candidates": len(subset),
                    "positives": positives, "negatives": len(subset) - positives,
                    "positive_rate": positives / len(subset) if len(subset) else None,
                    "average_precision": ap, "label": label, "class_count": len(values),
                    **dict(zip((f"p{percentile}" for percentile in PERCENTILES), quantiles)),
                })
    return rows


def summarize(fold, ranks, positive, zero, cross, top_k, result):
    performance, changes, buckets = [], [], []
    strata = (("CN=0", zero), ("CN>0", ~zero))
    top = {method: values <= top_k for method, values in ranks.items()}
    for method, ranked in ranks.items():
        for group, group_mask in strata:
            for component, mask in (("all", group_mask), ("same", group_mask & ~cross), ("cross", group_mask & cross)):
                true = positive[mask]
                recommended = top[method][mask]
                hits = int(recommended[true].sum())
                total = 2 * int(true.sum())
                slots = int(recommended.sum())
                performance.append({
                    "fold": fold, "method": method, "cn_group": group, "component": component,
                    "positive_endpoints": total, "hits": hits, "misses": total - hits,
                    "false_recommendations": slots - hits, "slots": slots,
                    "endpoint_hit_rate": hits / total if total else None,
                    "macro_recall_at_10_full_pool": result["metrics"].get(method, {}).get("macro_recall_at_10"),
                })
                if method in RANK_METHODS:
                    numbers = np.bincount(np.digitize(ranked[mask & positive].ravel(), [11, 21, 101]), minlength=4)
                    require(numbers.sum() == total, "Rank buckets do not close.")
                    buckets.extend({
                        "fold": fold, "method": method, "cn_group": group, "component": component,
                        "rank_bucket": bucket, "count": int(count), "positive_endpoints": total,
                    } for bucket, count in zip(BUCKETS, numbers))

    for method, control in PAIRS:
        if method not in top or control not in top:
            continue
        net_total = 0
        for group, mask in strata:
            population = mask & positive
            current, previous = top[method][population], top[control][population]
            gained = int((current & ~previous).sum())
            lost = int((previous & ~current).sum())
            slots = int(top[method][mask].sum())
            control_slots = int(top[control][mask].sum())
            require(int(current.sum()) - int(previous.sum()) == gained - lost, "Paired hits do not close.")
            net_total += gained - lost
            changes.append({
                "fold": fold, "method": method, "control": control, "cn_group": group,
                "positive_endpoints": current.size, "gained_hits": gained, "lost_hits": lost,
                "net_hits": gained - lost, "slots": slots, "control_slots": control_slots,
                "net_slots": slots - control_slots,
            })
        require(net_total == result["metrics"][method]["hits"] - result["metrics"][control]["hits"],
                "CN strata do not reproduce the development net hits.")
    return performance, changes, buckets


def load_development(root, fold, result, split, features, rule):
    directory = root / DEVELOPMENT / fold
    snapshot = str(result["window"]["start"])
    hashes = split["artifact_sha256"]
    nodes, edges, candidates, labels = (
        array(root / "split" / snapshot / f"{stem}.npy", hashes[f"{snapshot}/{stem}.npy"])
        for stem in ("nodes", "edges", "candidates", "labels")
    )
    feature = features["snapshots"][snapshot]
    matrix = array(root / "features" / feature["file"], feature["sha256"])
    artifact = result["artifact_sha256"]
    score_matrix = array(directory / SCORES_FILE, artifact[SCORES_FILE])
    scores = {method: score_matrix[:, index] for index, method in enumerate(result["score_columns"])}
    scores["Katz"] = matrix[:, COLUMNS.index("Katz")]
    ranks = {name: array(directory / path, artifact[path]) for name, path in result["rank_files"].items()}
    ranks.update(derived_ranks(("Katz",), scores, nodes, candidates, labels, rule))
    return nodes, edges, candidates, labels, matrix, scores, ranks


def choose(protocol, development, changes, fingerprints):
    challenge = protocol["settings"]["decision"]["challenge"]
    folds = protocol["settings"]["data"]["development_folds"]
    results = {}
    for method in challenge["candidates"]:
        rows = [next(row for row in development["folds"][fold]["paired_comparisons"] if row["method"] == method)
                for fold in folds]
        keys = ("delta_macro_recall_at_10", "delta_macro_precision_at_10", "delta_hits")
        valid = all(row["status"] == "ready" and all(row[key] is not None for key in keys) for row in rows)
        if not valid:
            results[method] = {"eligible": False, "reason": "A registered development comparison is unavailable."}
            continue
        recall, precision, hits = ([row[key] for row in rows] for key in keys)
        positive_folds = sum(value > 0 for value in recall)
        cn_zero = {row["fold"]: row["net_hits"] for row in changes
                   if row["method"] == method and row["cn_group"] == "CN=0"}
        eligible = (
            positive_folds >= challenge["min_positive_development_recall_folds"]
            and (not challenge["require_positive_mean_development_recall"] or mean(recall) > 0)
            and mean(precision) >= challenge["min_mean_development_precision_delta"]
            and sum(hits) >= challenge["min_total_development_hits_delta"]
        )
        results[method] = {
            "eligible": eligible, "recall_positive_folds": positive_folds,
            "mean_recall_delta": mean(recall), "mean_precision_delta": mean(precision),
            "total_hits_delta": sum(hits), "cn_zero_net_hits_by_fold": cn_zero,
            "cn_zero_repeated_net_gain": sum(value > 0 for value in cn_zero.values()) >= 2,
        }
    eligible = [name for name, result in results.items() if result["eligible"]]
    chosen = max(eligible, key=lambda name: (results[name]["mean_recall_delta"],
                                             results[name]["total_hits_delta"], name == "LR-U10"), default=None)
    settings = protocol["settings"]
    return {
        "state": "locked_before_confirmation",
        "development_folds": folds, "confirmation_fold": settings["data"]["confirmation_fold"],
        "control": challenge["control"], "challenger": chosen,
        "confirmation_methods": settings["models"]["confirmation_methods"] + ([chosen] if chosen else []),
        "registered_challenge_rules": challenge,
        "results": results, "input_sha256": fingerprints,
        "optional_seed_check": "skipped",
    }


def archive(project, rolling, output, rule):
    baseline = read_json(rolling / FINGERPRINT_FILE)
    def frozen(relative):
        return array(project / relative, baseline[relative])

    split = "data/processed/split/test/"
    evaluation = "results/evaluation/"
    metrics_path = evaluation + "test_metrics.json"
    check_hash(project / metrics_path, baseline[metrics_path])
    audit = read_json(project / metrics_path)
    nodes, edges, pairs, labels = (frozen(split + stem + ".npy") for stem in ("nodes", "edges", "candidates", "labels"))
    scores = frozen(evaluation + "test_scores.npy")
    primary = frozen(evaluation + "primary_ranks.npy")
    endpoints, degrees, components, _ = groups(nodes, edges, pairs)
    score_columns = audit["score_columns"]
    matrix = scores[:, :len(COLUMNS)]
    require(tuple(score_columns[:len(COLUMNS)]) == COLUMNS, "Unexpected frozen score columns.")
    values = {name: scores[:, score_columns.index(name)] for name in ("lr_A", "PPR", "Katz")}
    mask = (labels[:, None] == 1) & (matrix[:, :1] == 0) & (primary > rule["top_k"])
    require(int(mask.sum()) == 1247, "Frozen CN=0 miss inventory does not match the documented count.")
    ranks = {"lr_A": primary, **derived_ranks(("PPR", "Katz"), values, nodes, pairs, labels, rule)}
    output.mkdir()
    table(output / "cn_zero_misses.csv", list(detail_rows(
        "frozen_test", mask, labels, matrix, ranks, values, endpoints, degrees, components, rule["top_k"]
    )))


def diagnose(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT_DIR
    protocol_path = root / PROTOCOL_FILE
    development_path = root / DEVELOPMENT / AUDIT_FILE
    split_path = root / "split" / SPLIT_AUDIT
    feature_path = root / "features" / FEATURES_AUDIT
    protocol, development, split, features = map(read_json, (protocol_path, development_path, split_path, feature_path))
    require(protocol == build_protocol(read_json(config_path)), "Configuration differs from registration.")
    for name, path in (("protocol", protocol_path), ("split_audit", split_path), ("features_audit", feature_path)):
        check_hash(path, development["input_sha256"][name])
    fingerprints = {"protocol": sha256_file(protocol_path), "development_audit": sha256_file(development_path)}
    target = root / DIAGNOSTICS
    if target.exists():
        lock = read_json(target / SELECTION)
        audit = read_json(target / "diagnostics_audit.json")
        require(lock["input_sha256"] == fingerprints, "Diagnostic inputs differ from the locked selection.")
        for name, digest in audit["artifact_sha256"].items():
            check_hash(target / name, digest)
        return lock

    stage = target.with_name(f".diagnostics-{uuid4().hex}")
    stage.mkdir()
    try:
        summary, paired, buckets, subsets, examples = [], [], [], [], []
        rule = protocol["settings"]["evaluation"]
        top_k = rule["top_k"]
        rng = np.random.Generator(np.random.PCG64(42))
        for fold in protocol["settings"]["data"]["development_folds"]:
            result = development["folds"][fold]
            nodes, edges, candidates, labels, matrix, scores, ranks = load_development(
                root, fold, result, split, features, rule
            )
            endpoints, degrees, components, cross = groups(nodes, edges, candidates)
            positive = labels == 1
            zero = matrix[:, COLUMNS.index("CN")] == 0
            require(not np.any(matrix[cross]), f"{fold}: across-component pairs have nonzero features.")
            stats, changes, ranked_counts = summarize(fold, ranks, positive, zero, cross, top_k, result)
            summary.extend(stats)
            paired.extend(changes)
            buckets.extend(ranked_counts)
            subsets.extend(subset_statistics(fold, matrix, labels, zero, cross))

            relevant = np.broadcast_to(positive[:, None], ranks[BASELINE].shape).copy()
            for ranked in ranks.values():
                relevant |= ranked <= top_k
            details = list(detail_rows(
                fold, relevant, labels, matrix, ranks, scores, endpoints, degrees, components, top_k
            ))
            table(stage / f"{fold}_endpoint_details.csv", details)
            for kind, filtered in (
                ("cn_zero_true_lr_miss", [row for row in details if row["CN"] == 0
                                         and row["label"] == 1 and row[f"{BASELINE}_rank"] > top_k]),
                ("cn_zero_false_lr_recommendation", [row for row in details if row["CN"] == 0
                                                     and row["label"] == 0 and row[f"{BASELINE}_rank"] <= top_k]),
            ):
                for index in sorted(rng.choice(len(filtered), min(3, len(filtered)), replace=False)):
                    examples.append({"case_type": kind, **filtered[index]})
        for name, rows in (("endpoint_summary", summary), ("paired_hits", paired), ("rank_buckets", buckets),
                           ("cn_zero_score_distribution", subsets), ("anonymous_cases", examples)):
            if rows:
                table(stage / f"{name}.csv", rows)
        lock = choose(protocol, development, paired, fingerprints)
        write_json(stage / SELECTION, lock)
        archive(project, root, stage / "frozen_archive", rule)
        write_json(stage / "diagnostics_audit.json", {
            "artifact_sha256": {path.relative_to(stage).as_posix(): sha256_file(path)
                                for path in sorted(stage.rglob("*")) if path.is_file()},
        })
        stage.rename(target)
    finally:
        if stage.exists():
            rmtree(stage)
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.rolling_basic.json"))
    try:
        lock = diagnose(parser.parse_args().config)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Rolling diagnostics failed: {exc}\n")
    print(f"W4 confirmation methods: {', '.join(lock['confirmation_methods'])}")


if __name__ == "__main__":
    main()
