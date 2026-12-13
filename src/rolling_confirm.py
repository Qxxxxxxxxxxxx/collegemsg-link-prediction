"""Run the locked CollegeMsg confirmation fold and summarize rolling results."""

import argparse
import csv
from pathlib import Path
from shutil import rmtree
from statistics import mean, median
from uuid import uuid4

import numpy as np
from threadpoolctl import threadpool_limits

from .rolling_basic import OUTPUT_DIR, PROTOCOL_FILE, read_json, register, write_json
from .rolling_diagnose import DIAGNOSTICS, SELECTION, diagnose
from .rolling_evaluate import (
    AUDIT_FILE as DEVELOPMENT_AUDIT, delta, evaluate_development, evaluate_fold, fold_inputs, write_tables,
)
from .rolling_features import AUDIT_FILE as FEATURES_AUDIT
from .rolling_split import AUDIT_FILE as SPLIT_AUDIT
from .rolling_train import PPR, load_training, sample_recipes, write_recipe
from .split import require, sha256_file
from .train import check_hash, fit_lr, save_model


AUDIT_FILE = "confirmation_audit.json"
SUMMARY_FILE = "rolling_findings.md"


def fit_locked(directory, root, fold, split, features, lock, settings):
    matrix, labels, candidates, training = load_training(
        root / "split", root / "features", split, features, fold
    )
    methods = [lock["control"], *([lock["challenger"]] if lock["challenger"] else [])]
    positives, recipes, skipped, hard_pool_size = sample_recipes(
        labels, candidates, matrix[:, PPR], settings["sampling"], settings["evaluation"]["pair_hash_payload"]
    )
    parameters = dict(settings["models"]["lr"])
    family = parameters.pop("family")
    models, samples = {}, {}
    for method in methods:
        recipe = method.removeprefix("LR-")
        if recipe in skipped:
            models[method] = {"status": "infeasible", "recipe": recipe, "reason": skipped[recipe]}
            continue
        indices, sample = write_recipe(directory, recipe, positives, recipes[recipe], candidates, labels, matrix)
        estimator, info = fit_lr(matrix[indices], labels[indices], family, None, parameters)
        require(info["converged"] and estimator.named_steps["scaler"].n_samples_seen_ == len(indices),
                f"{fold}: {method} did not converge on the registered sample.")
        models[method] = save_model(directory, method, estimator, {
            **info, "status": "ready", "recipe": recipe, "sample_sha256": sample["sha256"],
        })
        samples[recipe] = sample
    return {**training, "seed": settings["sampling"]["seed"], "hard_pool_size": hard_pool_size,
            "models": models, "samples": samples}


def comparison(results, method, control):
    first, second = (results["metrics"][name] for name in (method, control))
    return {
        "recall": delta(first.get("macro_recall_at_10"), second.get("macro_recall_at_10")),
        "precision": delta(first.get("macro_precision_at_10"), second.get("macro_precision_at_10")),
        "hits": delta(first.get("hits"), second.get("hits")),
    }


def decisions(folds, lock, rules):
    stability = rules["stability"]
    last = lock["confirmation_fold"]
    weeks = {fold: comparison(result, *stability["comparison"]) for fold, result in folds.items()}
    complete = all(None not in row.values() for row in weeks.values())
    statistics = {}
    if complete:
        recall = [row["recall"] for row in weeks.values()]
        statistics = {
            "positive_folds": sum(value > 0 for value in recall),
            "mean_recall_delta": mean(recall), "median_recall_delta": median(recall),
            "worst_fold": min(weeks, key=lambda fold: weeks[fold]["recall"]),
            "mean_precision_delta": mean(row["precision"] for row in weeks.values()),
            "total_hits_delta": sum(row["hits"] for row in weeks.values()),
        }
    stable = complete and (
        statistics["positive_folds"] >= stability["min_positive_recall_folds"]
        and (not stability["require_positive_confirmation_recall"] or weeks[last]["recall"] > 0)
        and statistics["mean_precision_delta"] >= stability["min_mean_precision_delta"]
        and statistics["total_hits_delta"] >= stability["min_total_hits_delta"]
    )
    challenger = lock["challenger"]
    challenge = rules["challenge"]
    final_delta = comparison(folds[last], challenger, lock["control"]) if challenger else None
    passed = bool(final_delta and None not in final_delta.values()
                  and (not challenge["require_positive_confirmation_recall"] or final_delta["recall"] > 0)
                  and final_delta["precision"] >= challenge["min_confirmation_precision_delta"]
                  and final_delta["hits"] >= challenge["min_confirmation_hits_delta"])
    return {
        "stability": {"status": "passed" if stable else ("window_dependent" if complete else "insufficient"),
                      "weekly_deltas": weeks, **statistics},
        "challenge": {"challenger": challenger, "confirmation_deltas": final_delta, "passed": passed,
                      "retained_recipe": challenger if passed else challenge["fallback"]},
    }


def write_four_week_tables(stage, development, last, result, methods):
    report = stage / "tables"
    report.mkdir()
    write_tables(report, {last: result}, methods)
    for kind in ("metrics", "comparisons"):
        source = f"development_{kind}.csv"
        with (development / source).open(encoding="utf-8", newline="") as previous, \
             (report / source).open(encoding="utf-8", newline="") as final, \
             (stage / f"four_week_{kind}.csv").open("w", encoding="utf-8", newline="") as output:
            previous_rows, final_rows = csv.reader(previous), csv.reader(final)
            header = next(previous_rows)
            require(header == next(final_rows), f"Comparison schemas disagree for {kind}.")
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(previous_rows)
            writer.writerows(row for row in final_rows if kind == "metrics" or row[1] in methods)
    for name in ("development_metrics.csv", "development_comparisons.csv"):
        (report / name).unlink()
    report.rmdir()


def write_findings(path, folds, outcome, lock, diagnostic_path):
    stable = outcome["stability"]
    challenge = outcome["challenge"]
    last = lock["confirmation_fold"]
    def pct(value):
        return "NA" if value is None else f"{100 * value:+.4f}"

    lines = [
        "# CollegeMsg 基础实验滚动验证结论", "",
        "W1–W3 用于开发，W4 在锁定挑战者后复核。各周使用完整候选池，宏指标按用户计算。", "",
        "## LR-U5 相对 PPR", "",
        "| 折 | 宏 Recall@10 差（百分点） | 宏 Precision@10 差（百分点） | 命中差 |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(f"| {fold} | {pct(row['recall'])} | {pct(row['precision'])} | {row['hits']} |"
                 for fold, row in stable["weekly_deltas"].items())
    statement = {"passed": "达到预登记的跨周稳定性标准。",
                 "window_dependent": "增益随窗口变化。", "insufficient": "可比窗口不足。"}
    lines.extend(["", statement[stable["status"]]])
    if "mean_recall_delta" in stable:
        worst = stable["worst_fold"]
        lines.append(f"Recall@10 在 {stable['positive_folds']}/4 周领先，四周等权平均差 "
                     f"{pct(stable['mean_recall_delta'])} 个百分点，中位数 {pct(stable['median_recall_delta'])}，"
                     f"最差窗 {worst} 为 {pct(stable['weekly_deltas'][worst]['recall'])}。"
                     f"四周平均 Precision@10 差 {pct(stable['mean_precision_delta'])} 个百分点，"
                     f"累计命中差 {stable['total_hits_delta']:+d}。")
    lines.extend(["", "## W4 采样复核", ""])
    if lock["challenger"]:
        change = challenge["confirmation_deltas"]
        lines.append(f"{lock['challenger']} 相对 LR-U5 的 W4 宏 Recall@10 差为 {pct(change['recall'])} 个百分点，"
                     f"宏 Precision@10 差为 {pct(change['precision'])} 个百分点，命中差为 {change['hits']}。")
    lines.extend([f"按预登记规则保留 **{challenge['retained_recipe']}**。", "",
                  "## CN=0 开发窗诊断", ""])
    if lock["challenger"]:
        with diagnostic_path.open(encoding="utf-8", newline="") as stream:
            selected = [row for row in csv.DictReader(stream) if row["method"] == lock["challenger"]]
        for group in ("CN=0", "CN>0"):
            rows = [row for row in selected if row["cn_group"] == group]
            gained, lost = (sum(int(row[key]) for row in rows) for key in ("gained_hits", "lost_hits"))
            lines.append(f"- {group} 组在 W1–W3 救回 {gained} 次用户视角命中，"
                         f"丢失 {lost} 次，净变化 {gained - lost:+d}。")
    lines.extend(["", f"W4 有 {folds[last]['window']['positives']:,} 个可预测正例，"
                  f"宏 Recall@10 涉及 {folds[last]['window']['recall_users']:,} 名用户。"
                  "结论适用于这四周的已知节点候选池。四周共享历史，原 135 天冻结测试只作为描述性参照。", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def confirm(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT_DIR
    register(project, config_path, root)
    require((root / "development" / DEVELOPMENT_AUDIT).is_file()
            and (root / DIAGNOSTICS / SELECTION).is_file(),
            "Development results and the pre-confirmation selection are required.")
    development = evaluate_development(config_path)
    lock = diagnose(config_path)
    protocol = read_json(root / PROTOCOL_FILE)
    settings = protocol["settings"]
    rules = settings["decision"]
    fold = settings["data"]["confirmation_fold"]
    chosen = lock["challenger"]
    methods = settings["models"]["confirmation_methods"] + ([chosen] if chosen else [])
    require(lock["state"] == "locked_before_confirmation" and lock["confirmation_fold"] == fold
            and lock["registered_challenge_rules"] == rules["challenge"]
            and lock["control"] == rules["challenge"]["control"]
            and (chosen is None or (chosen in rules["challenge"]["candidates"] and lock["results"][chosen]["eligible"]))
            and lock["confirmation_methods"] == methods, "Confirmation methods disagree with the locked protocol.")
    inputs = {
        "selection": root / DIAGNOSTICS / SELECTION, "protocol": root / PROTOCOL_FILE,
        "development": root / "development" / DEVELOPMENT_AUDIT, "split": root / "split" / SPLIT_AUDIT,
        "features": root / "features" / FEATURES_AUDIT,
    }
    fingerprints = {name: sha256_file(path) for name, path in inputs.items()}
    output = root / "confirmation"
    if output.exists():
        audit = read_json(output / AUDIT_FILE)
        require(audit["input_sha256"] == fingerprints, "Inputs differ from the completed confirmation.")
        for name, digest in audit["artifact_sha256"].items():
            check_hash(output / name, digest)
        return audit

    split, features = (read_json(inputs[name]) for name in ("split", "features"))
    require(features["folds"][fold]["status"] == "ready", "W4 feature comparisons are unavailable.")
    stage = output.with_name(f".confirmation-{uuid4().hex}")
    stage.mkdir()
    try:
        with threadpool_limits(limits=1):
            training = fit_locked(stage, root, fold, split, features, lock, settings)
            info, paths = fold_inputs(root, fold, protocol, split, features, training)
            for method, model in training["models"].items():
                if model["status"] == "ready":
                    paths[method] = (stage / model["file"], model["sha256"])
            results = evaluate_fold(stage, methods, settings["evaluation"], info, paths, training)
        folds = {**development["folds"], fold: results}
        outcome = decisions(folds, lock, rules)
        write_four_week_tables(stage, root / "development", fold, results, methods)
        write_findings(stage / SUMMARY_FILE, folds, outcome, lock, root / DIAGNOSTICS / "paired_hits.csv")
        audit = {
            "input_sha256": fingerprints, "confirmation_fold": fold, "training": training,
            "results": results, "decisions": outcome,
            "artifact_sha256": {path.name: sha256_file(path) for path in sorted(stage.iterdir())},
        }
        write_json(stage / AUDIT_FILE, audit)
        stage.rename(output)
    finally:
        if stage.exists():
            rmtree(stage)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.rolling_basic.json"))
    try:
        result = confirm(parser.parse_args().config)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Rolling confirmation failed: {exc}\n")
    print(f"W4 confirmation recorded. Retained recipe: {result['decisions']['challenge']['retained_recipe']}")


if __name__ == "__main__":
    main()
