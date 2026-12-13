"""Compare user-matched negative sampling and pairwise ranking on later weeks."""

import argparse
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .advanced_c import MANIFEST, OUTPUT as ADVANCED_C, PROTOCOL
from .advanced_c_cohorts import NA, ratio, save_rows, user_bands
from .advanced_c_compare import group_metrics
from .features import COLUMNS, adjacency_for, compute_features, pair_indices, spectral_radius
from .rolling_basic import read_json, sha256_file, utc, write_json
from .rolling_evaluate import SCORES_FILE, evaluate_scores, ranking_setup
from .rolling_split import load_before_cutoff
from .rolling_train import sample_recipes
from .split import interval, require, window_data
from .train import fit_lr


CONFIG = Path("config.advanced_c_ranking.json")
OUTPUT = ADVANCED_C / "ranking"
CONTROL = "LR-M5"
POINTWISE = "user_hard_pointwise"
PAIRWISE = "user_hard_pairwise"
FIELDS = ("macro_recall_at_10", "macro_precision_at_10", "hits")


def graph_snapshot(events, times, contacts, contact_times, start, config, base_beta):
    end = start + config["window_seconds"]
    nodes, edges, candidates, labels, stats, _, _, _ = window_data(events, times, contacts, start, end, 128)
    graph = adjacency_for(nodes, edges)
    degrees = np.diff(graph.indptr)
    endpoints = pair_indices(nodes, candidates)
    feature_settings = config["features"]
    radius = spectral_radius(graph, str(start))["spectral_radius"]
    beta = base_beta if base_beta * radius < feature_settings["katz_guard"] else (
        feature_settings["katz_fallback_multiplier"] / radius)
    features, diagnostics = compute_features(graph, endpoints, beta, feature_settings["ppr_alpha"],
                                             feature_settings["block_size"])
    top_k = config["top_k"]
    counts = len(nodes) - 1 - degrees
    window = {**interval(start, end, contact_times), **stats,
              "precision_users": int(np.count_nonzero(counts)), "recall_users": stats["users_with_positive"],
              "recommendation_slots": int(np.minimum(top_k, counts).sum()),
              "eligible_positive_user_endpoints": 2 * stats["positives"],
              "katz_beta": beta, "katz_beta_times_radius": beta * radius, "feature_diagnostics": diagnostics}
    return nodes, candidates, labels, features, degrees, window


def user_contrasts(nodes, candidates, labels, ppr, config, start):
    endpoints, user_rows, _, positive, _, priorities = ranking_setup(
        nodes, candidates, labels, config["pair_hash_payload"])
    settings = config["negative_sampling"]
    hard_count = settings["hard_per_positive"]
    uniform_count = settings["uniform_per_positive"]
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], start]))
    owners, pos_rows, neg_rows, sources = [], [], [], []
    for owner, incident in enumerate(user_rows):
        rows = incident // 2
        positives = rows[positive[rows]]
        if not len(positives):
            continue
        negatives = rows[~positive[rows]]
        require(len(negatives) >= hard_count + uniform_count, "Too few same-user training negatives.")
        order = negatives[np.lexsort((priorities[negatives], -ppr[negatives]))]
        pool = order[:settings["hard_pool_size"]]
        for pos_row in positives:
            hard = rng.choice(pool, size=hard_count, replace=False)
            uniform = rng.choice(np.setdiff1d(negatives, hard, assume_unique=True), size=uniform_count, replace=False)
            owners.extend([owner] * (hard_count + uniform_count))
            pos_rows.extend([pos_row] * (hard_count + uniform_count))
            neg_rows.extend((*hard, *uniform))
            sources.extend(["hard"] * hard_count + ["uniform"] * uniform_count)
    owners, pos_rows, neg_rows = map(lambda values: np.asarray(values, dtype=np.int64),
                                    (owners, pos_rows, neg_rows))
    require(len(owners) > 0 and np.all(positive[pos_rows]) and not np.any(positive[neg_rows])
            and np.all((endpoints[pos_rows] == owners[:, None]).any(axis=1))
            and np.all((endpoints[neg_rows] == owners[:, None]).any(axis=1))
            and len(owners) == 2 * int(positive.sum()) * (hard_count + uniform_count),
            "Same-user contrasts failed ownership, label, or count validation.")
    counts = np.bincount(owners, minlength=len(nodes))
    weights = 1 / counts[owners]
    weights /= weights.mean()
    return owners, pos_rows, neg_rows, sources, weights


def train_models(directory, snapshot, methods, config, sampling):
    nodes, candidates, labels, features, _, window = snapshot
    ppr = features[:, COLUMNS.index("PPR")]
    params = {**config["training"], "penalty": "l2"}
    positives, recipes, _, _ = sample_recipes(labels, candidates, ppr, sampling, config["pair_hash_payload"])
    rows = np.sort(np.concatenate((positives, *recipes["M5"].values())))
    baseline, details = fit_lr(features[rows], labels[rows], "A", None, params)
    require(details["converged"], "The LR-M5 control failed to converge.")
    models = {CONTROL: (baseline, None)}
    stats = {"LR-M5_training_pairs": len(rows), "LR-M5_training_positives": len(positives)}
    if len(methods) == 1:
        return models, stats

    owners, pos_rows, neg_rows, sources, weights = user_contrasts(nodes, candidates, labels, ppr, config,
                                                                 window["start"])
    save_rows(directory, "training_contrasts.csv",
              [{"owner_node_index": owner, "positive_pair_row": positive, "negative_pair_row": negative,
                "negative_source": source, "weight": weight}
               for owner, positive, negative, source, weight in zip(owners, pos_rows, neg_rows, sources, weights)])
    pos, neg = features[pos_rows], features[neg_rows]
    count = len(weights)
    examples = np.vstack((pos, neg))
    sample_weight = np.tile(weights, 2)
    target = np.repeat((1, 0), count)
    scaler = StandardScaler().fit(examples, sample_weight=sample_weight)
    if POINTWISE in methods:
        model = LogisticRegression(**params).fit(scaler.transform(examples), target, sample_weight=sample_weight)
        models[POINTWISE] = (model, scaler)
    if PAIRWISE in methods:
        contrast = (pos - neg) / scaler.scale_
        model = LogisticRegression(fit_intercept=False, **params).fit(
            np.vstack((contrast, -contrast)), target, sample_weight=sample_weight)
        models[PAIRWISE] = (model, scaler)
    for name in methods[1:]:
        require(int(models[name][0].n_iter_[0]) < params["max_iter"], f"{name} failed to converge.")
    stats.update({"training_contrasts": count, "training_owners": int(np.unique(owners).size),
                  "hard_contrasts": sources.count("hard"), "uniform_contrasts": sources.count("uniform")})
    return models, stats


def scores_and_metrics(directory, name, snapshot, models, config, cohorts):
    nodes, candidates, labels, features, degrees, window = snapshot
    score_path = directory / SCORES_FILE
    scores = np.lib.format.open_memmap(score_path, mode="w+", dtype=np.float64,
                                      shape=(len(candidates), len(models)))
    for index, (method, (model, scaler)) in enumerate(models.items()):
        joblib.dump({"estimator": model, "scaler": scaler, "columns": COLUMNS}, directory / f"{method}.joblib")
        for start in range(0, len(candidates), 65536):
            rows = slice(start, start + 65536)
            values = features[rows]
            if method == CONTROL:
                scores[rows, index] = model.predict_proba(values)[:, 1]
            else:
                scores[rows, index] = model.decision_function(scaler.transform(values))
    require(np.isfinite(scores).all(), "Expected finite recommendation scores.")
    scores.flush()
    del scores
    write_json(directory / "score_receipt.json", {"columns": list(models), "sha256": sha256_file(score_path),
               "candidate_order_sha256": sha256_file(directory / "candidates.npy")})
    pairs, hits, counts, positives, rank_files = evaluate_scores(directory, nodes, candidates, labels,
                                                               models, config, window)
    masks = user_bands(degrees, cohorts)
    masks["L"] = np.logical_or.reduce([masks[band] for band in cohorts["L"]])
    masks["all_known"] = np.ones(len(nodes), dtype=bool)
    slots = np.minimum(counts, config["top_k"])
    positive_rows = np.flatnonzero(labels == 1)
    endpoints = pair_indices(nodes, candidates[positive_rows])
    recommended = {method: np.load(directory / path, mmap_mode="r")[positive_rows] <= config["top_k"]
                   for method, path in rank_files.items()}
    rows = []
    for method in models:
        gained = np.bincount(endpoints[recommended[method] & ~recommended[CONTROL]], minlength=len(nodes))
        lost = np.bincount(endpoints[recommended[CONTROL] & ~recommended[method]], minlength=len(nodes))
        net = hits[method] - hits[CONTROL]
        require(np.array_equal(gained - lost, net), "Gained and lost recommendations must reproduce net hits.")
        for cohort, mask in masks.items():
            stats = group_metrics(mask, hits[method], slots, positives)
            baseline = group_metrics(mask, hits[CONTROL], slots, positives)
            deltas = {f"delta_{key}": stats[key] - baseline[key] if NA not in (stats[key], baseline[key]) else NA
                      for key in FIELDS}
            eligible = mask & (positives > 0)
            rows.append({"fold": name, "method": method, "cohort": cohort, **stats, **deltas,
                         "gained_hits": int(gained[mask].sum()), "lost_hits": int(lost[mask].sum()),
                         "improved_recall_users": int(np.count_nonzero(net[eligible] > 0)),
                         "declined_recall_users": int(np.count_nonzero(net[eligible] < 0)),
                         "unchanged_recall_users": int(np.count_nonzero(net[eligible] == 0)),
                         **{key: pairs[method][key] if cohort == "all_known" and pairs[method][key] is not None else NA
                            for key in ("average_precision", "roc_auc")}})
    return rows


def assess(rows, methods, config, development):
    outcomes = {}
    for method in methods:
        groups = {"low_degree": config["selection"]["primary_cohort"], "overall": "all_known"}
        summaries, weekly, checks = {}, {}, {}
        for group, cohort in groups.items():
            weekly[group] = {row["fold"]: {field: row[f"delta_{field}"] for field in FIELDS}
                             for row in rows if row["cohort"] == cohort and row["method"] == method}
            summaries[group] = {}
            for field in FIELDS:
                values = [deltas[field] for deltas in weekly[group].values()]
                value = (sum(values) if field == "hits" else mean(values)) if values and NA not in values else NA
                summaries[group][field] = value
                strict = group == "low_degree" and field == FIELDS[0]
                checks[f"{group}_{field}"] = value != NA and (value > 0 if strict else value >= 0)
        weekly_low = weekly["low_degree"].values()
        positive_weeks = sum(delta[FIELDS[0]] != NA and delta[FIELDS[0]] > 0 for delta in weekly_low)
        if development:
            checks["positive_low_degree_weeks"] = positive_weeks >= config["selection"]["min_positive_development_weeks"]
        outcomes[method] = {"passed": all(checks.values()), "checks": checks, "summary": summaries,
                            "weekly": weekly, "positive_low_degree_weeks": positive_weeks}
    return outcomes


def write_findings(path, decision, coverage):
    lines = ["# CollegeMsg 进阶 C 排序优化", "",
             "W5–W7 比较三种模型。W8 在锁定方法后复核。每折使用上一完整周的监督样本，"
             "使用预测起点前的累计历史生成五项结构特征，并按同一候选池排名。", "",
             "| 开发方法 | L 组宏 Recall@10 平均差（百分点） | 全体平均差（百分点） | L 组净命中 | 全体净命中 | 通过 |",
             "|---|---:|---:|---:|---:|---|"]
    for method, outcome in decision["development"].items():
        low, overall = (outcome["summary"][key] for key in ("low_degree", "overall"))
        values = [f"{100 * item[FIELDS[0]]:+.3f}" if item[FIELDS[0]] != NA else NA for item in (low, overall)]
        lines.append(f"| {method} | {values[0]} | {values[1]} | {low['hits']} | {overall['hits']} | "
                     f"{'是' if outcome['passed'] else '否'} |")
    lines.extend(["", f"开发后锁定 **{decision['locked_method']}**，最终保留 **{decision['retained_method']}**。"])
    if decision["confirmation"]:
        method, outcome = next(iter(decision["confirmation"].items()))
        low, overall = (outcome["summary"][key] for key in ("low_degree", "overall"))
        values = [f"{100 * item[FIELDS[0]]:+.3f}" if item[FIELDS[0]] != NA else NA for item in (low, overall)]
        lines.append(f"W8 的 {method} 相对 LR-M5，低度组宏召回差为 {values[0]} 个百分点，全体为 {values[1]} 个百分点。")
    else:
        lines.append("开发窗没有达标的挑战者，W8 结算 LR-M5 基线。")
    lines.extend(["", "| 窗口 | 池内首次联系 | 池外首次联系 | 候选覆盖率 |",
                  "|---|---:|---:|---:|"])
    for row in coverage:
        rate = row["coverage"]
        lines.append(f"| {row['fold']} | {row['positives']} | {row['out_of_pool']} | "
                     f"{format(rate, '.2%') if rate != NA else NA} |")
    lines.extend(["", "点式和成对模型共用同一批按用户抽样的训练对照及权重。两者的差异反映成对训练目标的影响。"
                  "与 LR-M5 的差异同时包含采样和用户权重的变化。成对训练要求真实目标"
                  "分数高于同一用户的负例，评分时仍对每个无序候选对输出一个分数。三种方法共用原五列。"
                  "所有候选池只含预测起点已经可见的用户。", "",
                  "W5–W8 的日期位于原 135 天描述性测试期内，数据来自同一校园和同一日志。"
                  "此处的 W8 是新排序方法的时间复核，结果的外部适用性仍需其他数据验证。"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(project, config_path, output):
    config = read_json(config_path)
    root = project / ADVANCED_C
    protocol = read_json(root / PROTOCOL)
    manifest = read_json(root / MANIFEST)
    original = protocol["settings"]
    require(config["start_utc"] == utc(original["data"]["cutoff_exclusive"])
            and config["window_seconds"] == original["data"]["window_seconds"]
            and all(config[key] == original["evaluation"][key] for key in ("top_k", "pair_hash_payload"))
            and tuple(config["features"]["columns"]) == COLUMNS, "Ranking protocol differs from the registered baseline.")
    rolling_dir = project / original["data"]["rolling_root"]
    base_protocol = read_json(rolling_dir / "protocol.json")["settings"]
    sampling = base_protocol["sampling"]
    params = base_protocol["models"]["lr"]
    require(all(config["training"][key] == params[key] for key in config["training"]),
            "Control and challenger logistic regression settings differ.")
    feature_audit = read_json(rolling_dir / "features/features_audit.json")
    prepared = protocol["prepared_inputs"]
    sources = {*prepared.values(), (Path(original["data"]["rolling_root"]) / "protocol.json").as_posix(),
               (Path(original["data"]["rolling_root"]) / "features/features_audit.json").as_posix()}
    hashes = {name: sha256_file(project / name) for name in sorted(sources)}
    require(all(manifest["sha256"][name] == digest for name, digest in hashes.items()), "A frozen source changed.")
    inputs = {"config_sha256": sha256_file(config_path), "code_sha256": sha256_file(Path(__file__)), "source_sha256": hashes,
              "original_protocol_sha256": sha256_file(root / PROTOCOL), "original_manifest_sha256": sha256_file(root / MANIFEST)}
    if output.exists():
        audit = read_json(output / "audit.json")
        require(audit["inputs"] == inputs and all(sha256_file(output / name) == digest
                                                 for name, digest in audit["artifacts"].items()),
                "Existing ranking experiment changed.")
        return read_json(output / "decision.json")
    development = config["development_folds"]
    confirmation = config["confirmation_fold"]
    methods = config["selection"]["tie_order"]
    week, start = config["window_seconds"], original["data"]["cutoff_exclusive"]
    last_start = start + len(development) * week
    rows, coverage = [], []
    with TemporaryDirectory(prefix=".ranking-", dir=output.parent) as temporary, threadpool_limits(limits=1):
        stage = Path(temporary)
        write_json(stage / "protocol.json", {"settings": config, "inputs": inputs,
                   "registered_at_utc": datetime.now(UTC).isoformat(timespec="seconds")})
        paths = (project / prepared[key] for key in ("events", "first_contacts"))
        events_path, contacts_path = paths
        events, times, contacts = load_before_cutoff(events_path, contacts_path, last_start)
        contact_times = sorted(contacts.values())
        make_snapshot = lambda begins: graph_snapshot(events, times, contacts, contact_times, begins,
                                                       config, feature_audit["katz_beta"])
        train_snapshot = make_snapshot(start - week)
        for index, name in enumerate([*development, confirmation]):
            is_confirmation = name == confirmation
            if is_confirmation:
                outcomes = assess(rows, methods, config, development=True)
                eligible = [method for method in methods if outcomes[method]["passed"]]
                eligible.sort(key=lambda method: (-outcomes[method]["summary"]["low_degree"][FIELDS[0]],
                                                  -outcomes[method]["summary"]["low_degree"]["hits"], methods.index(method)))
                locked = eligible[0] if eligible else CONTROL
                write_json(stage / "selection.json", {"locked_method": locked, "eligible": eligible, "development": outcomes,
                           "locked_at_utc": datetime.now(UTC).isoformat(timespec="seconds")})
                events, times, contacts = load_before_cutoff(events_path, contacts_path, last_start + week)
                contact_times = sorted(contacts.values())
            chosen = [CONTROL, *([locked] if locked != CONTROL else [])] if is_confirmation else [CONTROL, *methods]
            directory = stage / name
            directory.mkdir()
            validation = make_snapshot(start + index * week)
            np.save(directory / "nodes.npy", validation[0], allow_pickle=False)
            np.save(directory / "candidates.npy", validation[1], allow_pickle=False)
            models, training = train_models(directory, train_snapshot, chosen, config, sampling)
            rows.extend(scores_and_metrics(directory, name, validation, models, config, original["cohorts"]))
            window = validation[-1]
            coverage.append({"fold": name, "start_utc": window["start_utc"], "end_utc_exclusive": window["end_utc_exclusive"],
                             "positives": window["positives"], "out_of_pool": window["excluded_new_pairs"],
                             "all_first_contacts": window["first_contacts"], "coverage": ratio(window["positives"], window["first_contacts"])})
            write_json(directory / "window_audit.json", {"train": train_snapshot[-1], "validation": window, "training": training})
            train_snapshot = validation
            print(f"{name}: {window['positives']} in-pool first contacts, scored {', '.join(chosen)}.", flush=True)
        confirmed = assess([row for row in rows if row["fold"] == confirmation], chosen[1:], config, development=False)
        retained = locked if confirmed and confirmed[locked]["passed"] else CONTROL
        decision = {"locked_method": locked, "retained_method": retained, "development": outcomes, "confirmation": confirmed}
        save_rows(stage, "metrics.csv", rows)
        save_rows(stage, "coverage.csv", coverage)
        write_json(stage / "decision.json", decision)
        write_findings(stage / "findings.md", decision, coverage)
        write_json(stage / "audit.json", {"inputs": inputs, "versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                    "scikit_learn": sklearn.__version__}, "artifacts": {path.relative_to(stage).as_posix(): sha256_file(path)
                                                                    for path in sorted(stage.rglob("*")) if path.is_file()}})
        stage.rename(output)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    config_path = parser.parse_args().config.resolve()
    project = config_path.parent
    try:
        decision = run(project, config_path, project / OUTPUT)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Ranking experiment failed: {error}\n")
    print(f"Retained {decision['retained_method']}. Results: {OUTPUT.as_posix()}/")


if __name__ == "__main__":
    main()
