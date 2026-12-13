"""Summarize the saved CollegeMsg test, without training or scoring models."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from . import analysis_plots as plots
from .features import COLUMNS, adjacency_for, pair_indices
from .split import read_triplets, require, sha256_file
from .train import read_json


METRICS = ("average_precision", "roc_auc", "macro_precision_at_10", "macro_recall_at_10")
QUANTILES = ("min", "p25", "p50", "p75", "p95", "max")


def checked(path, digest):
    require(sha256_file(path) == digest, f"Artifact fingerprint mismatch: {path}.")
    return path


def table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def metric_tables(audit, freeze, train):
    primary = audit["primary_model"]
    validation = freeze["validation"]
    main = [
        {"phase": "validation", "method": method, "selected": method == primary,
         **{key: validation[key] for key in ("candidates", "positives", "negatives", "prevalence")},
         "average_precision": ap, "selection_rule": validation["reason"],
         "tie_tolerance": validation["absolute_tie_tolerance"]}
        for method, ap in validation["average_precision"].items()
    ]
    for method in freeze["final_test"]["single_features"] + freeze["final_test"]["complete_models"]:
        main.append({"phase": "test", "method": method, "selected": method == primary,
                     **{key: audit[key] for key in ("candidates", "positives", "negatives", "prevalence")},
                     **audit["metrics"][method]})
    ablations = []
    full = audit["metrics"][primary]
    for model in freeze["final_test"]["ablations"]:
        item = train["models"][model]
        result = audit["metrics"][model]
        ablations.append({
            "removed_feature": item["dropped_feature"], "method": model,
            **result, **{f"delta_{metric}": full[metric] - result[metric] for metric in METRICS},
            "delta_hits": full["hits"] - result["hits"],
            "removed_standardized_coefficient": train["models"][primary]["standardized_coefficients"][
                item["dropped_feature"]],
        })
    return main, ablations


def rank_relation(left, right):
    if np.all(left == left[0]) or np.all(right == right[0]):
        return "NA", "constant feature"
    return float(spearmanr(left, right).statistic), ""


def katz_diagnostics(training, scores, labels, names):
    cn, katz = (scores[:, names.index(name)] for name in ("CN", "Katz"))
    relations = []
    for scope, features in (("train_sample_1_to_5", training), ("test_all_candidates", scores[:, :len(COLUMNS)])):
        for left, right in combinations(COLUMNS, 2):
            rho, reason = rank_relation(features[:, COLUMNS.index(left)], features[:, COLUMNS.index(right)])
            relations.append({"section": "spearman_average_ranks", "population": scope,
                              "feature_x": left, "feature_y": right, "candidates": len(features),
                              "spearman_rho": rho, "reason": reason})
    subset = cn == 0
    values, target = katz[subset], labels[subset]
    positives = int(target.sum())
    two_classes = 0 < positives < len(target)
    prevalence = positives / len(target) if len(target) else "NA"
    common = {"population": "test_cn_zero", "candidates": len(target), "positives": positives,
              "negatives": len(target) - positives, "prevalence": prevalence}
    comparisons = [
        {"section": "ranking", **common, "method": "Katz",
         "nonzero_rate": float(np.mean(values != 0)) if len(values) else "NA",
         "average_precision": float(average_precision_score(target, values)) if two_classes else "NA",
         "roc_auc": float(roc_auc_score(target, values)) if two_classes else "NA",
         "reason": "" if two_classes else "both label classes required"},
        {"section": "ranking", **common, "method": "CN (constant zero)", "nonzero_rate": 0.0,
         "average_precision": prevalence if two_classes else "NA",
         "roc_auc": 0.5 if two_classes else "NA",
         "reason": "all scores tied" if two_classes else "both label classes required"},
    ]
    quantile_rows = []
    for name, value in (("negative", 0), ("positive", 1)):
        group = values[target == value]
        percentiles = (np.percentile(group, [0, 25, 50, 75, 95, 100]).tolist()
                       if len(group) else ["NA"] * len(QUANTILES))
        quantile_rows.append({"section": "Katz quantiles", **common, "class": name,
                              "class_count": len(group), **dict(zip(QUANTILES, percentiles)),
                              "reason": "" if len(group) else "empty score group"})
    return relations + comparisons + quantile_rows, comparisons[0]


def error_cases(nodes, adjacency, endpoints, ranks, labels, scores, audit, rule, top_k):
    primary_scores = scores[:, audit["score_columns"].index(audit["primary_model"])]
    degrees = np.asarray(adjacency.sum(axis=1)).ravel().astype(int)
    _, components = connected_components(adjacency, directed=False)
    left, right = endpoints.T
    cross_component = components[left] != components[right]
    no_cn = scores[:, audit["score_columns"].index("CN")] == 0
    cutoff = np.full(len(nodes), np.nan)
    next_score = np.full(len(nodes), np.nan)
    for rank, values in ((top_k, cutoff), (top_k + 1, next_score)):
        rows, sides = np.nonzero(ranks == rank)
        values[endpoints[rows, sides]] = primary_scores[rows]
    shared_cutoff = cutoff == next_score
    rng = np.random.Generator(np.random.PCG64(rule["seed"]))
    definitions = zip(rule["types"], ((labels[:, None] == 0) & (ranks <= top_k),
                                      (labels[:, None] == 1) & (ranks > top_k)))
    summaries, selected = [], []
    for kind, mask in definitions:
        rows, sides = np.nonzero(mask)
        user = endpoints[rows, sides]
        tie_at_cutoff = shared_cutoff[user] & (primary_scores[rows] == cutoff[user])
        summaries.append({"section": "population", "error_type": kind, "user_pair_count": len(rows),
                          "cn_zero_count": int(no_cn[rows].sum()),
                          "cross_component_count": int(cross_component[rows].sum()),
                          "cutoff_tie_count": int(tie_at_cutoff.sum())})
        draw = np.sort(rng.choice(len(rows), min(len(rows), rule["per_type"]), replace=False))
        for position in draw:
            selected.append((kind, rows[position], sides[position], bool(tie_at_cutoff[position])))

    flat = endpoints.ravel()
    source_order = np.argsort(flat, kind="stable")
    bounds = np.searchsorted(flat[source_order], np.arange(len(nodes) + 1))
    endpoint_set = sorted({int(node) for _, row, _, _ in selected for node in endpoints[row]})
    anonymized = {node: f"U{index:02d}" for index, node in enumerate(endpoint_set, start=1)}
    cases = []
    for kind, row, side, tie_at_cutoff in selected:
        user, other = endpoints[row, [side, 1 - side]]
        candidate_rows = source_order[bounds[user]:bounds[user + 1]] // 2
        tied_size = int(np.count_nonzero(primary_scores[candidate_rows] == primary_scores[row]))
        cases.append({"section": "sample", "error_type": kind, "user": anonymized[user],
                      "other_user": anonymized[other], "user_degree": degrees[user],
                      "other_degree": degrees[other], **dict(zip(COLUMNS, scores[row, :len(COLUMNS)])),
                      "primary_score": primary_scores[row], "user_rank": ranks[row, side],
                      "label": labels[row], "same_component": not cross_component[row],
                      "score_tied": tied_size > 1, "tie_group_size_including_self": tied_size,
                      "tie_at_top10_cutoff": tie_at_cutoff})
    return summaries + cases, summaries


def interpretation(audit, split, ablations, diagnostics, katz, errors, train):
    primary = audit["primary_model"]
    full, cn = audit["metrics"][primary], audit["metrics"]["CN"]
    windows = split["windows"]
    largest_ap = max(ablations, key=lambda row: abs(row["delta_average_precision"]))
    largest_recall = max(ablations, key=lambda row: abs(row["delta_macro_recall_at_10"]))
    coeff = train["models"][primary]["standardized_coefficients"]
    rho_train, rho_test = [row["spearman_rho"] for row in diagnostics
                           if row.get("feature_x") == "CN" and row.get("feature_y") == "Katz"]
    rho_pair = max((row for row in diagnostics if row["population"] == "train_sample_1_to_5"
                    and isinstance(row["spearman_rho"], float)), key=lambda row: abs(row["spearman_rho"]))
    lines = [
        "# CollegeMsg 基础实验结果",
        "",
        "## RQ1 · 预测与推荐",
        "",
        f"冻结主模型 {primary} 相对共同邻居 CN 的测试 AP 从 {cn['average_precision']:.8f} 提高到 "
        f"{full['average_precision']:.8f}，绝对差为 {full['average_precision'] - cn['average_precision']:+.8f}。"
        f"ROC-AUC 从 {cn['roc_auc']:.6f} 提高到 {full['roc_auc']:.6f}。",
        "",
        f"每种方法共 {full['recommendation_slots']:,} 个推荐位。主模型命中 {full['hits']} 次，CN 命中 "
        f"{cn['hits']} 次。Precision@10 从 {cn['macro_precision_at_10']:.4%} 到 "
        f"{full['macro_precision_at_10']:.4%}。对 {full['recall_users']} 名有可预测真联系的用户宏平均，"
        f"Recall@10 从 {cn['macro_recall_at_10']:.4%} 到 {full['macro_recall_at_10']:.4%}，"
        f"绝对差为 {(full['macro_recall_at_10'] - cn['macro_recall_at_10']) * 100:+.4f} 个百分点。"
        f"测试全候选正例率为 {audit['prevalence']:.4%}。",
        "",
        "## RQ2 · 特征贡献",
        "",
        "| 删除特征 | 完整 − 消融 AP | 完整 − 消融 Recall@10（百分点） | 完整模型标准化系数 |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(f"| {row['removed_feature']} | {row['delta_average_precision']:+.8f} | "
                 f"{100 * row['delta_macro_recall_at_10']:+.4f} | {coeff[row['removed_feature']]:+.5f} |"
                 for row in ablations)
    lines += [
        "",
        f"AP 变化幅度最大的是 {largest_ap['removed_feature']}，Recall@10 变化幅度最大的是 "
        f"{largest_recall['removed_feature']}。两项差值分别衡量全候选排序和用户前十排序。"
        f"训练样本里绝对秩相关最高的一组是 {rho_pair['feature_x']} 与 {rho_pair['feature_y']}"
        f"（Spearman ρ={rho_pair['spearman_rho']:.4f}）。标准化系数反映其他特征给定时的模型权重，"
        "相关特征的可替代程度结合表 4 中删列重拟合后的变化判断。",
        "",
        f"CN 与 Katz 的 Spearman ρ 在 1:5 训练样本和全测试候选上分别为 {rho_train:.4f}、{rho_test:.4f}。"
        f"测试的 CN=0 子集包含 {katz['candidates']:,} 个候选和 {katz['positives']:,} 个正例，"
        f"其中 {katz['nonzero_rate']:.4%} 的 Katz 分数非零。Katz AP 为 {katz['average_precision']:.8f}，"
        f"高于恒零 CN 对照的 {katz['prevalence']:.8f}。Katz ROC-AUC 为 {katz['roc_auc']:.6f}，"
        "该子集的 CN ROC-AUC 为 0.5。没有共同邻居时，较长的游走仍能提供排序信息。",
        "",
        "## 错例与局限",
        "",
    ]
    for row, title in zip(errors, ("前十误推荐", "漏进前十的真联系")):
        lines.append(f"- {title}共 {row['user_pair_count']:,} 个用户视角，其中 "
                     f"{row['cn_zero_count']:,} 个无共同邻居、{row['cross_component_count']:,} 个跨分量、"
                     f"{row['cutoff_tie_count']:,} 个受前十同分截断影响。")
    lines += [
        "",
        f"训练、验证和测试窗分别约为 {windows['train']['duration_days']:.2f}、"
        f"{windows['validation']['duration_days']:.2f} 和 {windows['test']['duration_days']:.2f} 天。"
        "这些结果适用于该次时间切分和历史节点候选池。首次私信是建立新联系的代理。窗口负例表示窗内未首次联系。"
        f"测试期另有 {windows['test']['excluded_new_pairs']} 对首次联系因端点冷启动排除。"
        "采样训练得到的分数用于排序，无法直接解释成全候选联系概率。",
        "",
        "表 1–6 位于 `results/tables/`，图 1–4 位于 `results/figures/`。"
        "表 6 的匿名标识只在本批抽样案例内保持一致。",
    ]
    return "\n".join(lines) + "\n"


def analyze(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    config = read_json(config_path)
    processed = project / config["prepare"]["output"]
    results = project / "results"
    evaluation = results / "evaluation"
    model_root = project / config["train"]["output"]
    audit = read_json(evaluation / "test_metrics.json")
    inputs = audit["input_sha256"]
    split = read_json(checked(processed / "split" / "split_audit.json", inputs["split_audit"]))
    prepare_path = checked(processed / "prepare_audit.json", split["input_sha256"]["prepare_audit.json"])
    prepared = read_json(prepare_path)
    freeze = read_json(checked(model_root / "freeze_manifest.json", inputs["freeze_manifest"]))
    train = read_json(checked(model_root / "train_audit.json", inputs["train_audit"]))
    for key in ("test_scores.npy", "primary_ranks.npy"):
        checked(evaluation / key, audit["artifact_sha256"][key])
    split_test = processed / "split" / "test"
    arrays = {name: np.load(checked(split_test / f"{name}.npy", inputs[name]), allow_pickle=False)
              for name in ("nodes", "edges", "candidates", "labels")}
    scores = np.load(evaluation / "test_scores.npy", mmap_mode="r", allow_pickle=False)
    ranks = np.load(evaluation / "primary_ranks.npy", mmap_mode="r", allow_pickle=False)
    train_scores = np.load(checked(processed / "features" / "train.npy",
                                   train["training_data"]["sha256"]["features"]),
                           allow_pickle=False)
    require(audit["primary_model"] == freeze["primary_model"]
            and tuple(audit["score_columns"][:len(COLUMNS)]) == COLUMNS
            and scores.shape == (len(arrays["labels"]), len(audit["score_columns"]))
            and ranks.shape == arrays["candidates"].shape == (len(scores), 2),
            "Saved score, ranking or candidate schema does not match the final test.")

    main, ablations = metric_tables(audit, freeze, train)
    diagnostics, katz = katz_diagnostics(train_scores, scores, arrays["labels"], audit["score_columns"])
    graph = adjacency_for(arrays["nodes"], arrays["edges"])
    endpoints = pair_indices(arrays["nodes"], arrays["candidates"])
    rule = freeze["final_test"]
    cases, errors = error_cases(arrays["nodes"], graph, endpoints, ranks, arrays["labels"], scores, audit,
                                rule["diagnostics"]["error_cases"], rule["top_k"])
    events_name, contacts_name = "events.csv", "first_contacts.csv"
    events = np.asarray(read_triplets(checked(processed / events_name, split["input_sha256"][events_name]),
                                      ("sender", "receiver", "timestamp")))
    contacts = np.asarray(read_triplets(checked(processed / contacts_name, split["input_sha256"][contacts_name]),
                                        ("u", "v", "first_timestamp")))
    degrees = {}
    for window, spec in split["windows"].items():
        directory = processed / "split" / window
        nodes, edges = [
            np.load(checked(directory / f"{name}.npy", split["artifact_sha256"][f"{window}/{name}.npy"]),
                    allow_pickle=False)
            for name in ("nodes", "edges")
        ]
        degrees[spec["snapshot"]] = np.asarray(adjacency_for(nodes, edges).sum(axis=1)).ravel().astype(int)

    stage = results / f".analysis-{uuid4().hex}"
    stage.mkdir()
    try:
        tables, figures = stage / "tables", stage / "figures"
        tables.mkdir()
        figures.mkdir()
        source = [
            {"field": "format", "value": "sender receiver UTC Unix timestamp (seconds)"},
            *({"field": key, "value": value} for key, value in prepared.items() if key != "baseline_differences"),
        ]
        split_rows = [{"window": "initial_history", **split["initial_history"]}]
        split_rows.extend({"window": name, **details} for name, details in split["windows"].items())
        for filename, rows in zip(
            ("table1_data.csv", "table2_snapshots.csv", "table3_metrics.csv",
             "table4_ablations.csv", "table5_katz.csv", "table6_errors.csv"),
            (source, split_rows, main, ablations, diagnostics, cases),
        ):
            table(tables / filename, rows)

        plots.event_activity(figures / "figure1_activity.png", events, contacts, split["cut_seconds"])
        plots.degree_distribution(figures / "figure2_degree.png", degrees)
        plots.precision_recall(figures / "figure3_pr.png", scores, arrays["labels"], audit, audit["primary_model"])
        plots.ablations(figures / "figure4_ablations.png", ablations)
        report = interpretation(audit, split, ablations, diagnostics, katz, errors, train)
        (stage / "basic_findings.md").write_text(report, encoding="utf-8")
        for directory in (tables, figures):
            final = results / directory.name
            final.mkdir(exist_ok=True)
            for path in directory.iterdir():
                path.replace(final / path.name)
        (stage / "basic_findings.md").replace(results / "basic_findings.md")
    finally:
        rmtree(stage)
    print(f"Saved six tables, four figures and findings. Primary model: {audit['primary_model']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    analyze(parser.parse_args().config)


if __name__ == "__main__":
    main()
