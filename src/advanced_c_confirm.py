"""Settle the locked CollegeMsg baseline on W4 and publish the four-week results."""

import argparse
import platform
from pathlib import Path
from shutil import copyfile
from statistics import mean
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from .advanced_c import CONFIG, MANIFEST, OUTPUT, PROTOCOL, register
from .advanced_c_analysis import OUTPUT_NAME as STRUCTURE, analyze_fold as diagnose_fold, plot_distributions
from .advanced_c_cohorts import (
    NA, OUTPUT_NAME as COHORTS, analyze_fold, contrast_rows, first_seen_times, migration_rows,
    plot_tables, read_rows, save_rows,
)
from .advanced_c_compare import AUDIT as COMPARISON_AUDIT, LOCK, METRICS, OUTPUT_NAME as COMPARISON, plot_deltas
from .rolling_basic import read_json, sha256_file, write_json
from .rolling_split import load_before_cutoff
from .split import require


OUTPUT_NAME = "confirmation"
AUDIT = "confirmation_audit.json"
REPORT = "advanced_c_findings.md"
COMMANDS = [
    "python -B -m src.advanced_c",
    "python -B -m src.advanced_c_cohorts",
    "python -B -m src.advanced_c_analysis",
    "python -B -m src.advanced_c_temporal",
    "python -B -m src.advanced_c_compare",
    "python -B -m src.advanced_c_confirm",
]
STRUCTURE_TABLES = (
    "table3_feature_distribution.csv", "table3_subset_ap.csv", "table4_rank_buckets.csv",
    "table4_outcome_diagnostics.csv", "table4_anonymous_examples.csv",
)


def verify_audit(directory, audit_name):
    path = directory / audit_name
    audit = read_json(path)
    for relative, digest in audit["artifact_sha256"].items():
        require(sha256_file(directory / relative) == digest, f"Advanced C artifact changed: {directory.name}/{relative}.")
    return audit, sha256_file(path)


def merge_rows(directory, filename, added):
    existing = list(read_rows(directory / filename))
    require(existing, f"Missing development rows in {filename}.")
    fields = tuple(existing[0])
    require(all(row.keys() == existing[0].keys() for row in added), f"Columns changed in {filename}.")
    return existing + [{field: row[field] for field in fields} for row in added]


def plot_rows(rows, fields, integers=()):
    return [{**row, **{key: (int(row[key]) if key in integers else float(row[key])) for key in fields if row[key] != NA}}
            for row in rows]


def baseline_comparison(rows):
    result = []
    for row in rows:
        if row["cohort"] == "cold_start":
            continue
        result.append({
            "fold": row["fold"], "recipe": "B", "cohort": row["cohort"],
            **{field: row[field] for field in ("users", "precision_users", "recall_users", "recommendation_slots")},
            "positive_endpoints": row["in_pool_positive_endpoints"], "hits": row["hits"],
            **{field: row[field] for field in ("macro_precision_at_10", "macro_recall_at_10", "endpoint_hit_rate")},
            "na_reason": "" if row["recall_users"] and row["precision_users"] else row["na_reason"],
            **{f"delta_vs_B_{metric}": 0 if row[metric] != NA else NA for metric in METRICS},
            **{field: row[field] for field in ("average_precision", "roc_auc", "pair_positive_rate")},
            "pair_metric_na_reason": row["na_reason"] if row["cohort"] != "all_known" or row["average_precision"] == NA else "",
        })
    return result


def contrast_summary(contrasts, minimum):
    defined = [(row["fold"], row["L_minus_H_recall_delta"]) for row in contrasts
               if row["L_minus_H_recall_delta"] != NA]
    positive = sum(delta > 0 for _, delta in defined)
    negative = sum(delta < 0 for _, delta in defined)
    worst = min(defined, key=lambda item: item[1]) if defined else None
    return {"defined_weeks": len(defined), "positive_weeks": positive, "negative_weeks": negative,
            "equal_week_mean_delta": mean(delta for _, delta in defined) if len(defined) == len(contrasts) else NA,
            "worst_week": worst[0] if worst else NA, "worst_week_delta": worst[1] if worst else NA,
            "consistent_direction": ("L_above_H" if positive >= minimum else "L_below_H" if negative >= minimum
                                     else "window_dependent")}


def write_report(path, coverage, baseline, contrasts, summary, migration, structure, lock):
    lines = ["# CollegeMsg 进阶 C 四周实验结论", "",
             "W1–W3 用于开发。W4 在锁定基线后用于回顾性时间复核。四周共享历史，组间差异为描述性结果。", "",
             "## RQ1 低度组的冻结基线表现", "",
             "| 窗口 | L 组宏 Recall@10 | H 组宏 Recall@10 | L−H（百分点） | L/H 召回用户数 |",
             "|---|---:|---:|---:|---:|"]
    for row in contrasts:
        lines.append(f"| {row['fold']} | {row['L_macro_recall_at_10']:.2%} | {row['H_macro_recall_at_10']:.2%} | "
                     f"{row['L_minus_H_recall_delta_pp']:+.2f} | {row['L_recall_users']}/{row['H_recall_users']} |")
    last = baseline[contrasts[-1]["fold"], "all_known"]
    lines.extend(["", f"四周等权差为 {100 * summary['equal_week_mean_delta']:+.2f} 个百分点，"
                  f"最小差出现在 {summary['worst_week']}（{100 * summary['worst_week_delta']:+.2f} 个百分点）。"
                  f"L 组领先 {summary['positive_weeks']}/4 周。W4 全体使用 {int(last['recommendation_slots']):,} 个推荐位，"
                  f"取得 {last['hits']} 次命中，宏召回分母为 {last['recall_users']} 名用户。", "",
                  "## RQ2 结构特征与排序误差", "",
                  "| 窗口 | L 正例 CN=0 | H 正例 CN=0 | L 正例排第 101 名及以后 | L 漏推荐中处于边界同分 |",
                  "|---|---:|---:|---:|---:|"])
    distributions, _, buckets, outcomes, _ = structure
    for fold in (row["fold"] for row in contrasts):
        cn = {row["cohort"]: float(row["zero_rate"]) for row in distributions if row["fold"] == fold
              and row["stratum"] == "all" and str(row["label"]) == "1" and row["feature"] == "CN"
              and row["cohort"] in ("L", "H")}
        bucket = next(row for row in buckets if row["fold"] == fold and row["cohort"] == "L" and row["rank_bucket"] == "101+")
        missed = next(row for row in outcomes if row["fold"] == fold and row["cohort"] == "L"
                      and row["outcome"] == "missed_positive" and row["stratum"] == "all")
        lines.append(f"| {fold} | {cn['L']:.2%} | {cn['H']:.2%} | {float(bucket['share']):.2%} | "
                     f"{missed['boundary_tie_endpoints']}/{missed['count']} |")
    lines.extend(["", "低度正例常缺少共同邻居。大量真实联系的全候选名次落在 100 名之后，"
                  "边界同分只涉及少数漏推荐。表 3 补充同分量 CN=0 子集的 Katz、PPR 端点 AP 与正例率，"
                  "表 4 给出分量分层和候选端度数。", "", "## RQ3 冷启动覆盖与首次互动后启动", "",
                  "| 窗口 | KK | KU | UU | 候选覆盖 | 已知用户池内宏召回 | 已知用户覆盖调整宏召回 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for row in coverage:
        stats = baseline[row["fold"], "all_known"]
        lines.append(f"| {row['fold']} | {row['KK_pairs']} | {row['KU_pairs']} | {row['UU_pairs']} | "
                     f"{float(row['candidate_coverage']):.2%} | {float(stats['macro_recall_at_10']):.2%} | "
                     f"{float(stats['coverage_adjusted_macro_recall_at_10']):.2%} |")
    lines.append("")
    for fold in ("W1", "W2", "W3"):
        arrivals = [row for row in migration if row["first_seen_fold"] == fold and row["cohort"] == "first_seen"]
        entrants = sum(int(row["users_with_candidates"]) for row in arrivals)
        positives = sum(int(row["in_pool_positive_endpoints"]) for row in arrivals)
        lines.append(f"- {fold} 首现用户中有 {entrants} 人在下一起点可接收推荐，随后一周有 {positives} 个池内正例端点。")
    lines.extend(["", "系统可在首次观察到互动后的下一预测起点开始服务。迁移表以同起点、同历史度的老用户作参照。"
                  "起点不可见的用户缺少可发放的候选名单，其条件 Precision@10 和 Recall@10 为 NA。"
                  "私信日志没有注册名册，注册时即时推荐的效果无法据此估计。", "",
                  "## RQ4 时间特征的增量与锁定决策", "",
                  "| 开发配方 | L 组平均宏召回差（百分点） | L 组净命中 | 全体净命中 | 全体指标有下降的窗 |",
                  "|---|---:|---:|---:|---|"])
    for recipe, outcome in lock["candidates"].items():
        lines.append(f"| {recipe} | {100 * outcome['mean_L_recall_delta']:+.3f} | {outcome['total_L_hits_delta']:+d} | "
                     f"{outcome['total_overall_hits_delta']:+d} | {', '.join(outcome['overall_decline_folds'])} |")
    lines.extend(["", "三个增量配方均未通过预登记门槛，W4 锁定保留 LR-M5（B）。"
                  "B+T 有两周提高低度组宏召回，三周平均低度宏召回、低度宏精确率和整体宏召回均下降。"
                  "表 5 含 W4 冻结基线，表 6 和图 4 记录有配对对照的三个开发窗。"
                  "W4 增量比较为 NA，选型后进入复核的配方为 B。", "",
                  "表内比例采用 0–1 小数。端点指标按名单所属用户展开，AP 和 ROC-AUC 的全局指标按无序候选对计数。"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT
    protocol, manifest = (read_json(root / path) for path in (PROTOCOL, MANIFEST))
    require(protocol["config_sha256"] == sha256_file(config_path), "The registered configuration has changed.")
    config = protocol["settings"]
    registration = {name: sha256_file(root / name) for name in (PROTOCOL, MANIFEST)}
    audits = {}
    for directory, filename in ((COHORTS, "cohorts_audit.json"), (STRUCTURE, "structure_audit.json"),
                                (COMPARISON, COMPARISON_AUDIT)):
        audit, digest = verify_audit(root / directory, filename)
        require(audit.get("inputs", audit)["registration_sha256"] == registration,
                f"{directory}: advanced C registration changed.")
        audits[f"{directory}/{filename}"] = digest
    lock = read_json(root / COMPARISON / LOCK)
    development = config["data"]["development_folds"]
    fold = config["data"]["confirmation_fold"]
    require(lock["state"] == "locked_before_W4_advanced_evaluation" and lock["rules"] == config["decision"]
            and lock["development_folds"] == development and lock["confirmation_fold"] == fold
            and lock["selected_recipe"] == config["decision"]["fallback"] == "B"
            and not lock["eligible_order"] and not any(outcome["eligible"] for outcome in lock["candidates"].values()),
            "This confirmation entry requires the registered lock to have retained B.")
    register(project, config_path, root)
    inputs = {"registration_sha256": registration, "development_audit_sha256": audits,
              "selection_sha256": sha256_file(root / COMPARISON / LOCK), "code_sha256": sha256_file(Path(__file__))}
    output = root / OUTPUT_NAME
    if output.exists():
        audit, _ = verify_audit(output, AUDIT)
        require(audit["inputs"] == inputs, "The existing confirmation has different registered inputs.")
        return read_json(output / "decision.json")

    paths = protocol["prepared_inputs"]
    stop = protocol["folds"][fold]["validation"]["end_exclusive"]
    events, _, contacts = load_before_cutoff(project / paths["events"], project / paths["first_contacts"], stop)
    first_seen = first_seen_times(events)
    rolling = project / config["data"]["rolling_root"]
    result = read_json(rolling / "confirmation/confirmation_audit.json")["results"]
    source = manifest["folds"][fold]
    snapshot = manifest["snapshots"][source["validation_snapshot"]]
    cover, groups, window = analyze_fold(project, fold, source, snapshot, result, first_seen, contacts, config)
    by_cohort = {row["cohort"]: row for row in groups}
    totals = by_cohort["all_known"]
    require((cover["KK_pairs"], cover["out_of_pool_pairs"], totals["hits"], totals["recall_users"],
             totals["recommendation_slots"]) == (457, 207, 44, 386, 16260), "W4 frozen control totals differ.")
    previous = development[-1]
    start = protocol["folds"][previous]["validation"]["start"]
    end = protocol["folds"][previous]["validation"]["end_exclusive"]
    previous_new = {user for user, timestamp in first_seen.items() if start <= timestamp < end}
    migration = migration_rows(previous, {"new_users": previous_new}, fold, window, config["cohorts"])

    seed = config["diagnostics"]["example_seed"]
    rank_baseline = {(fold, name): {**row, "hits": str(row["hits"])} for name, row in by_cohort.items()}
    with threadpool_limits(limits=1):
        diagnostics = diagnose_fold(project, fold, source, snapshot, rank_baseline, config,
                                   np.random.default_rng(seed), np.random.default_rng(seed + 1))
    all_folds = [*development, fold]
    cohort_dir = root / COHORTS
    structure_dir = root / STRUCTURE
    comparison_dir = root / COMPARISON
    coverage = merge_rows(cohort_dir, "table1_coverage.csv", [cover])
    migration = merge_rows(cohort_dir, "table1_migration.csv", migration)
    baseline = merge_rows(cohort_dir, "table2_baseline.csv", groups)
    contrasts = contrast_rows(
        plot_rows(baseline, ("macro_recall_at_10", "recall_users"), integers=("recall_users",)),
        all_folds, config["cohorts"])
    summary = contrast_summary(contrasts, config["cohorts"]["min_same_direction_folds"])
    structure = [merge_rows(structure_dir, name, rows) for name, rows in zip(STRUCTURE_TABLES, diagnostics)]
    comparison = merge_rows(comparison_dir, "table5_metrics.csv", baseline_comparison(groups))
    decision = {"confirmation_fold": fold, "locked_recipe": lock["selected_recipe"],
                "retained_method": config["baseline"], "status": "baseline_only_after_development_selection",
                "new_model_fits": 0, "advanced_comparison": NA, "low_high_recall": summary,
                "frozen_counts": {name: totals[name] for name in ("hits", "recall_users", "recommendation_slots")},
                "coverage": {"known_known": cover["KK_pairs"], "out_of_pool": cover["out_of_pool_pairs"]}}
    with TemporaryDirectory(prefix=".confirmation-", dir=root) as temp:
        stage = Path(temp)
        coverage_path = save_rows(stage, "table1_coverage.csv", coverage)
        save_rows(stage, "table1_migration.csv", migration)
        baseline_path = save_rows(stage, "table2_baseline.csv", baseline)
        save_rows(stage, "table2_low_vs_high.csv", contrasts)
        for name, rows in zip(STRUCTURE_TABLES, structure):
            save_rows(stage, name, rows)
        comparison_path = save_rows(stage, "table5_metrics.csv", comparison)
        for name in ("table5_ablation_deltas.csv", "table6_paired_hits.csv", "table6_endpoint_changes.csv", LOCK):
            copyfile(comparison_dir / name, stage / name)
        plot_tables(stage, coverage_path, baseline_path)
        feature_rows = plot_rows(read_rows(stage / STRUCTURE_TABLES[0]),
                                 ("label", "zero_rate", "p25", "p50", "p75", "p95"), integers=("label",))
        plot_distributions(stage / "figure3_structure.png", feature_rows, all_folds)
        plot_deltas(stage / "figure4_deltas.png",
                    plot_rows(read_rows(comparison_path), tuple(f"delta_vs_B_{name}" for name in METRICS)),
                    development, config["decision"]["tie_break_recipes"])
        write_report(stage / REPORT, coverage, {(row["fold"], row["cohort"]): row for row in baseline},
                     contrasts, summary, migration, structure, lock)
        write_json(stage / "decision.json", decision)
        register(project, config_path, root)
        write_json(stage / AUDIT, {
            "inputs": inputs, "frozen_source_count": len(manifest["sha256"]), "frozen_preservation_verified": True,
            "commands": COMMANDS, "seed": seed, "versions": {"python": platform.python_version(),
                "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                "matplotlib": matplotlib.__version__},
            "artifact_sha256": {path.name: sha256_file(path) for path in sorted(stage.iterdir())},
        })
        stage.rename(output)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    try:
        decision = run(parser.parse_args().config)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Advanced C confirmation failed: {error}\n")
    print(f"{decision['confirmation_fold']}: retained {decision['retained_method']}; "
          f"{decision['new_model_fits']} new fits. Results: {OUTPUT.as_posix()}/{OUTPUT_NAME}/")


if __name__ == "__main__":
    main()
