"""Build the registered Advanced B diagnostics, figures and findings."""

import argparse
import math
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import connected_components

from .advanced_b_evaluate import AUDIT as EVALUATION_AUDIT, DELTAS_FILE, METRICS_FILE, UNITS, write_table
from .advanced_b_protocol import ADVANCED_C, CONFIG, FINGERPRINTS, METRICS, OUTPUT, PROTOCOL, csv_rows
from .advanced_b_split import MANIFEST, SPLIT_DIR
from .advanced_b_static import AUDIT as STATIC_AUDIT, STATIC_DIR, STRUCTURE_COLUMNS
from .features import adjacency_for, pair_indices
from .rolling_basic import read_json, write_json
from .split import read_triplets, require, sha256_file


DIAGNOSTICS = "diagnostics.csv"
FIGURE_DELTAS = "figure1_protocol_deltas.png"
FIGURE_POPULATION = "figure2_population.png"
FINDINGS = "findings.md"
REPORT_AUDIT = "report_audit.json"
PRECISION = "macro_precision_at_10"
RECALL = "macro_recall_at_10"
BANDS = ("degree_1_3", "degree_4_9", "degree_10_plus")
TITLES = {RECALL: "Macro Recall@10", PRECISION: "Macro Precision@10",
          "average_precision": "Average precision", "roc_auc": "ROC-AUC"}
BASE_FIELDS = ("fold", "protocol", "seed", "nodes", "edges", "candidates", "positives", "all_target_edges",
               "out_of_pool_edges", "positive_rate", "coverage", "average_precision",
               "sampled_training_negatives", "training_negatives_in_score_pool", "training_negative_overlap_rate")
COMMON_FIELDS = ("shared_nodes", "static_only_nodes", "temporal_only_nodes",
                 *(f"common_{metric}_{field}" for metric in ("precision", "recall")
                   for field in ("users", "static", "temporal", "delta_pp")))


def verify(path, digest):
    require(sha256_file(path) == digest, f"SHA-256 mismatch: {path}.")


def user_macro(users, denominator, mask):
    chosen = users[mask]
    return float(np.mean(chosen[:, 4] / chosen[:, denominator])) if len(chosen) else None


def graph_diagnostics(row, fold, first_contact, nodes, edges, positives, users, structure=None):
    label_count = int(row["positives"])
    require(len(positives) == label_count and len(nodes) == int(row["nodes"]) and len(edges) == int(row["edges"])
            and np.array_equal(users[:, 0], nodes) and int(users[:, 2].sum()) == 2 * label_count
            and int(users[:, 4].sum()) == int(row["hits"]), "Graph, positive or user rows are misaligned.")
    adjacency = adjacency_for(nodes, edges)
    if structure is None:
        left, right = pair_indices(nodes, positives).T
        cn_zero = np.asarray(adjacency[left].multiply(adjacency[right]).sum(axis=1)).ravel() == 0
        _, components = connected_components(adjacency, directed=False)
        structure = np.column_stack((cn_zero, components[left] != components[right]))
    require(structure.shape == (label_count, 2) and structure.dtype == np.bool_,
            "Invalid positive-pair structure flags.")
    cutoff = fold["validation"]["start"]
    end = fold["validation"]["end_exclusive"]
    times = [first_contact[tuple(edge)] for edge in edges]
    recent = sum(cutoff <= time < end for time in times)
    require(max(times) < end and (row["protocol"] == "static" or recent == 0),
            "Scoring graph contains edges outside its allowed time boundary.")
    result = {field: row[field] for field in BASE_FIELDS}
    result.update(ap_over_prevalence=float(row["average_precision"]) / float(row["positive_rate"]),
                  cn_zero_positive_pairs=int(structure[:, 0].sum()), cn_zero_positive_rate=float(structure[:, 0].mean()),
                  cross_component_positive_pairs=int(structure[:, 1].sum()),
                  cross_component_positive_rate=float(structure[:, 1].mean()),
                  evaluation_week_graph_edges=recent, evaluation_week_graph_edge_rate=recent / len(edges),
                  earliest_graph_edge_timestamp=min(times), latest_graph_edge_timestamp=max(times))
    degree = adjacency.getnnz(axis=1)
    require(np.all(degree > 0), "Scoring nodes should all have at least one visible edge.")
    for band, in_band in zip(BANDS, (degree <= 3, (degree >= 4) & (degree <= 9), degree >= 10)):
        mask = in_band & (users[:, 2] > 0)
        result[f"{band}_visible_users"] = int(in_band.sum())
        result[f"{band}_recall_users"] = int(mask.sum())
        result[f"{band}_macro_recall_at_10"] = user_macro(users, 2, mask)
    require(sum(result[f"{band}_recall_users"] for band in BANDS) == int(row["recall_users"]),
            "Degree bands do not cover the recall denominator.")
    weighted = sum(result[f"{band}_recall_users"] * (result[f"{band}_macro_recall_at_10"] or 0) for band in BANDS)
    require(math.isclose(weighted / int(row["recall_users"]), float(row[RECALL]), rel_tol=1e-12),
            "Degree strata do not reconstruct the overall recall.")
    return result


def common_users(static, temporal):
    shared, si, ti = np.intersect1d(static[:, 0], temporal[:, 0], assume_unique=True, return_indices=True)
    result = {"shared_nodes": len(shared), "static_only_nodes": len(static) - len(shared),
              "temporal_only_nodes": len(temporal) - len(shared)}
    left, right = static[si], temporal[ti]
    for metric, denominator in (("precision", 3), ("recall", 2)):
        mask = (left[:, denominator] > 0) & (right[:, denominator] > 0)
        static_value, temporal_value = (user_macro(table, denominator, mask) for table in (left, right))
        key = f"common_{metric}"
        result.update({f"{key}_users": int(mask.sum()), f"{key}_static": static_value,
                       f"{key}_temporal": temporal_value,
                       f"{key}_delta_pp": (static_value - temporal_value) * 100 if mask.any() else None})
    return result


def diagnostics(project, root, metrics, protocol, inventory, split, static, remember):
    def load(base, relative, expected):
        path = remember(base / relative, expected)
        return np.load(path, mmap_mode="r", allow_pickle=False)

    first = {(left, right): time for left, right, time in read_triplets(
        project / protocol["first_contacts"], ("u", "v", "first_timestamp")
    )}
    rows, weekly_users = [], {}
    for row in metrics:
        name, mode, seed = (row[key] for key in ("fold", "protocol", "seed"))
        fold = protocol["folds"][name]
        fields = ("nodes", "edges", "candidates", "labels")
        structure = None
        if mode == "temporal":
            official = fold["temporal"]["files"]
            graph = {key: load(project, official[key], inventory[official[key]]) for key in fields}
            users_path = root / "evaluation" / mode / name / "user_hits.csv"
        else:
            case = f"{name}/{seed}"
            paths = {key: f"{case}/score/{key}.npy" for key in fields[:-1]}
            paths["labels"] = f"{case}/holdout/labels.npy"
            graph = {key: load(root / SPLIT_DIR, path, split["artifact_sha256"][path])
                     for key, path in paths.items()}
            run = static["runs"][case]
            receipt_path = remember(root / STATIC_DIR / run["receipt"], run["receipt_sha256"])
            receipt = read_json(receipt_path)
            require(receipt["structure_columns"] == list(STRUCTURE_COLUMNS)
                    and receipt["inputs"]["score_sha256"]["candidates"] == split["artifact_sha256"][paths["candidates"]],
                    f"{case}: structural flags use different candidates.")
            flags = load(receipt_path.parent, "score_structure.npy", receipt["artifact_sha256"]["score_structure.npy"])
            structure = flags[graph["labels"] == 1]
            users_path = root / "evaluation" / mode / name / seed / "user_hits.csv"
        users = np.asarray([[int(item[key]) for key in
                             ("user_id", "candidates", "positive_count", "recommendation_slots", "hits")]
                            for item in csv_rows(users_path)], dtype=np.int64)
        result = graph_diagnostics(row, fold, first, graph["nodes"], graph["edges"],
                                   graph["candidates"][graph["labels"] == 1], users, structure)
        if mode == "temporal":
            weekly_users[name] = users
        else:
            result.update(common_users(users, weekly_users[name]))
        rows.append(result)
    return rows


def figure_deltas(path, metrics, comparisons, folds, seeds):
    indexed = {(row["fold"], row["protocol"], row["seed"]): row for row in metrics}
    summaries = {(row["fold"], row["metric"]): row for row in comparisons}
    figure, panels = plt.subplots(2, 2, figsize=(10.4, 6.9), layout="constrained")
    figure.suptitle("Static reconstruction minus seven-day prediction", fontweight="bold")
    colors = ("#329198", "#276F80", "#2EA392", "#527C9A", "#608555")
    for axis, metric in zip(panels.flat, METRICS):
        scale = 100 if UNITS[metric] == "percentage_points" else 1
        for index, fold in enumerate(folds):
            reference = float(indexed[fold, "temporal", ""][metric])
            values = [(float(indexed[fold, "static", str(seed)][metric]) - reference) * scale for seed in seeds]
            offsets = np.linspace(-0.17, 0.17, len(seeds))
            axis.scatter(index + offsets, values, color=colors, s=32, alpha=0.88, zorder=3)
            axis.scatter(index, float(summaries[fold, metric]["delta"]), marker="D",
                         color="#263344", s=44, edgecolors="white", linewidths=0.6, zorder=4)
        axis.axhline(0, color="#64748b", linewidth=0.9, linestyle="--")
        axis.set(xticks=range(len(folds)), xticklabels=folds, title=TITLES[metric],
                 ylabel="Difference (pp)" if scale == 100 else "Absolute difference")
        axis.grid(axis="y", color="#dbe3ea", linewidth=0.7)
    panels.flat[0].scatter([], [], color="#329198", s=30, label="One static seed")
    panels.flat[0].scatter([], [], color="#263344", s=35, marker="D", label="Five-seed mean")
    panels.flat[0].legend(loc="best", frameon=False, fontsize=8, ncols=2)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def figure_population(path, diagnostics_rows, folds):
    figure, panels = plt.subplots(2, 2, figsize=(10.4, 6.9), layout="constrained")
    figure.suptitle("Candidate coverage and positive-pair structure", fontweight="bold")
    panels_info = (("coverage", "Target edges in candidate pool"),
                   ("positive_rate", "Positives among candidates"),
                   ("cn_zero_positive_rate", "Positives with zero common neighbors"),
                   ("cross_component_positive_rate", "Positives across components"))
    for axis, (field, title) in zip(panels.flat, panels_info):
        pos = np.arange(len(folds))
        temporal = [next(float(row[field]) for row in diagnostics_rows
                         if row["fold"] == fold and row["protocol"] == "temporal") * 100 for fold in folds]
        values = [[float(row[field]) * 100 for row in diagnostics_rows
                   if row["fold"] == fold and row["protocol"] == "static"] for fold in folds]
        means = [fmean(group) for group in values]
        axis.bar(pos - 0.19, means, width=0.36, color="#267D83", label="Static mean")
        axis.bar(pos + 0.19, temporal, width=0.36, color="#9A6337", label="Temporal")
        axis.vlines(pos - 0.19, [min(group) for group in values], [max(group) for group in values],
                    color="#1d3440", linewidth=1.25, label="Static seed range")
        axis.set(xticks=pos, xticklabels=folds, title=title, ylabel="Percent")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dbe3ea", linewidth=0.7)
    panels.flat[0].set_ylim(0, 110)
    panels.flat[0].legend(loc="lower right", frameon=False, fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def findings(path, diagnostics_rows, comparisons, folds, minimum):
    overall = {row["metric"]: row for row in comparisons if row["fold"] == "overall"}
    weekly = {(row["fold"], row["metric"]): row for row in comparisons if row["fold"] != "overall"}
    static = {fold: [row for row in diagnostics_rows if row["fold"] == fold and row["protocol"] == "static"]
              for fold in folds}
    temporal = {row["fold"]: row for row in diagnostics_rows if row["protocol"] == "temporal"}

    def avg(fold, field):
        return fmean(float(row[field]) for row in static[fold])

    def val(fold, field):
        return float(temporal[fold][field])

    main = overall[RECALL]
    difference = float(main["delta"])
    if difference > 0 and int(main["positive_folds"]) >= minimum:
        verdict = "静态宏 Recall@10 对七天推荐表现给出较乐观的估计"
    elif difference < 0 and int(main["negative_folds"]) >= minimum:
        verdict = "静态宏 Recall@10 对七天推荐表现给出较保守的估计"
    else:
        verdict = "静态与时序宏 Recall@10 的差异依赖窗口"
    main_weeks = [float(weekly[fold, RECALL]["delta"]) for fold in folds]
    exceptions = [fold for fold, delta in zip(folds, main_weeks) if np.sign(delta) != np.sign(difference)]
    exception_text = f"方向例外为 {'、'.join(exceptions)}。" if exceptions else "四周方向一致。"
    lines = [
        "# CollegeMsg 进阶 B 实验结果", "",
        "## 静态边重建和七天预测", "",
        "每折使用截至评估周末的同一首次联系前缀。静态侧按五个预注册种子随机留边重建，"
        "时序侧用评估周开始前的图预测随后七天首次联系。两侧沿用五项结构特征和 LR-M5 配方，并在完整候选池评估。",
        "", f"在这四个前缀和 LR-M5 配方下，{verdict}。四周等权的宏 Recall@10 "
        f"为静态 {float(main['static_mean']):.2%}、时序 {float(main['temporal']):.2%}，"
        f"差 {difference:+.2f} 个百分点。{exception_text}", "",
        "| 指标 | 静态四周等权均值 | 时序四周等权均值 | 静态减时序 |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        row = overall[metric]
        if UNITS[metric] == "percentage_points":
            lines.append(f"| {TITLES[metric]} | {float(row['static_mean']):.2%} | {float(row['temporal']):.2%} "
                         f"| {float(row['delta']):+.2f} 个百分点 |")
        else:
            lines.append(f"| {TITLES[metric]} | {float(row['static_mean']):.4f} | {float(row['temporal']):.4f} "
                         f"| {float(row['delta']):+.4f} |")
    lines.extend([
        "", "| 折 | 静态宏 Recall@10 均值 | 静态种子标准差（百分点） | 静态种子范围 | 时序宏 Recall@10 | 差值（百分点） |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for fold in folds:
        row = weekly[fold, RECALL]
        lines.append(f"| {fold} | {float(row['static_mean']):.2%} | {100 * float(row['static_seed_sd']):.2f} "
                     f"| {float(row['static_min']):.2%}–{float(row['static_max']):.2%} "
                     f"| {float(row['temporal']):.2%} | {float(row['delta']):+.2f} |")
    lines.extend([
        "", "![各折四项指标差值](figure1_protocol_deltas.png)", "",
        "## 候选覆盖、结构与时间边界", "",
        "表中静态值为同一折五个种子的均值。池内正例覆盖率以本协议的全部目标边为分母。"
        "随机排序的 AP 参照为候选池正例率，AP/正例率用于描述相对该参照的提升。"
        "该比值仍受候选难度和构成影响。", "",
        "| 折 | 可见用户 静态 / 时序 | 正例覆盖 静态 / 时序 | 候选正例率 静态 / 时序 | AP/正例率 静态 / 时序 | 静态图中的评估周边占比 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for fold in folds:
        lines.append(f"| {fold} | {avg(fold, 'nodes'):.1f} / {val(fold, 'nodes'):.0f} "
                     f"| {avg(fold, 'coverage'):.2%} / {val(fold, 'coverage'):.2%} "
                     f"| {avg(fold, 'positive_rate'):.3%} / {val(fold, 'positive_rate'):.3%} "
                     f"| {avg(fold, 'ap_over_prevalence'):.2f} / {val(fold, 'ap_over_prevalence'):.2f} "
                     f"| {avg(fold, 'evaluation_week_graph_edge_rate'):.2%} |")
    lines.extend(["", "时序图中评估周首次联系数四折均为零。静态图中这些边在真实预测时点尚未出现，"
                  "可能改变共同邻居与路径等特征。诊断表记录每折每种子的边数和占比。"
                  "覆盖率影响有多少目标边可被评估，宏召回的分母仍是有池内正例的用户。",
                  "", "![候选池与正例结构](figure2_population.png)", "",
                  "### 按名单用户的历史度分层", "",
                  "表内召回使用各协议各自的原始前十名单。用户数为该度数组中有池内正例的名单用户数。"
                  "静态召回与用户数先在各折对五个种子取均值，随后和时序参照分别按四周等权汇总。", "",
                  "| 历史度 | 静态 / 时序召回用户数 | 静态 / 时序宏 Recall@10 | 静态召回更高的周数 |",
                  "|---|---:|---:|---:|"])
    for band, label in zip(BANDS, ("1–3", "4–9", "≥10")):
        recall, users = f"{band}_macro_recall_at_10", f"{band}_recall_users"
        lines.append(f"| {label} | {fmean(avg(fold, users) for fold in folds):.1f} / "
                     f"{fmean(val(fold, users) for fold in folds):.1f} | {fmean(avg(fold, recall) for fold in folds):.2%} / "
                     f"{fmean(val(fold, recall) for fold in folds):.2%} | "
                     f"{sum(avg(fold, recall) > val(fold, recall) for fold in folds)}/{len(folds)} |")
    if all(avg(fold, f"{band}_macro_recall_at_10") > val(fold, f"{band}_macro_recall_at_10")
           for band in BANDS for fold in folds):
        lines.append("\n每个度数组内，静态召回均在四周高于时序召回。差异在固定度数区间内仍存在，"
                     "组内用户及候选构成仍可能不同。")
    for field, label in (("cn_zero_positive_rate", "正例无共同邻居比例"),
                         ("cross_component_positive_rate", "正例跨分量比例")):
        lines.append(f"\n四周等权的{label}为静态 {fmean(avg(fold, field) for fold in folds):.2%}、"
                     f"时序 {fmean(val(fold, field) for fold in folds):.2%}。")
    lines.extend([
        "", "### 只看两侧共同的名单用户", "",
        "Precision 限两侧都有候选的用户，Recall 限两侧都有池内正例的用户。"
        "每个折和种子配对后使用原名单计算指标，候选与正例在两侧仍可能不同。", "",
        "| 折 | 共同 Precision 用户数 | Precision 差（百分点） | 共同 Recall 用户数 | Recall 差（百分点） |",
        "|---|---:|---:|---:|---:|",
    ])
    for fold in folds:
        lines.append(f"| {fold} | {avg(fold, 'common_precision_users'):.1f} | {avg(fold, 'common_precision_delta_pp'):+.2f} "
                     f"| {avg(fold, 'common_recall_users'):.1f} | {avg(fold, 'common_recall_delta_pp'):+.2f} |")
    common_precision, common_recall = (fmean(avg(fold, f"common_{metric}_delta_pp") for fold in folds)
                                       for metric in ("precision", "recall"))
    common_interpretation = (
        "限制为共同用户后，召回差缩小，提示名单用户构成可能影响整体差值。"
        if abs(common_recall) < abs(difference)
        else "限制为共同用户后，召回差仍达到完整名单用户的差值幅度。"
    )
    lines.extend([
        "", f"共同用户的四周等权差值为 Precision {common_precision:+.2f}、Recall {common_recall:+.2f} 个百分点。"
        f"完整名单用户的对应差值为 {float(overall[PRECISION]['delta']):+.2f}、{difference:+.2f} 个百分点。"
        f"{common_interpretation}",
        "", "## 解释范围与复现", "",
        "两种协议评估的是同一模型配方在两种任务中的表现。覆盖率、类别基准率、用户构成和图的可见年代同时变化，"
        "当前对照无法识别各因素分别造成的差值。四个窗口共享历史，种子范围描述随机划分敏感性。"
        "训练负例在评分候选中的再出现情况按折和种子记录在诊断表中。", "",
        "从实验目录运行以下命令。已有冻结的滚动产物及进阶 C 正式产物用于交叉检验。", "",
        "```sh", "python -m pip install -r requirements.txt",
        *(f"python -B -m src.advanced_b_{step}" for step in ("protocol", "split", "static", "evaluate", "report")),
        "```", "",
        "结果表见 [原始指标](metrics.csv)、[配对差值](paired_deltas.csv) 和 [诊断明细](diagnostics.csv)。", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def report(config_path):
    config_path = config_path.resolve()
    project = config_path.parent
    root = project / OUTPUT
    inputs = {}

    def remember(path, expected=None):
        relative = path.relative_to(project).as_posix()
        if relative not in inputs:
            inputs[relative] = sha256_file(path)
        require(expected is None or inputs[relative] == expected, f"SHA-256 mismatch: {relative}.")
        return path

    protocol = read_json(remember(root / PROTOCOL))
    inventory = read_json(remember(root / FINGERPRINTS))
    evaluation = read_json(remember(root / EVALUATION_AUDIT))
    require(evaluation["complete"] and read_json(config_path) == protocol["settings"],
            "Completed evaluation and registered configuration are required.")
    for name, digest in {**inventory, **evaluation["inputs_sha256"]}.items():
        remember(project / name, digest)
    for name, digest in evaluation["artifact_sha256"].items():
        remember(root / name, digest)
    remember(project / "src/advanced_b_report.py")
    metrics = csv_rows(root / METRICS_FILE)
    comparisons = csv_rows(root / DELTAS_FILE)
    folds = list(protocol["folds"])
    seeds = protocol["settings"]["static"]["seeds"]
    expected_rows = {(fold, "temporal", "") for fold in folds}
    expected_rows.update((fold, "static", str(seed)) for fold in folds for seed in seeds)
    require(len(metrics) == len(expected_rows)
            and {(row["fold"], row["protocol"], row["seed"]) for row in metrics} == expected_rows
            and all(row["status"] == "ready" for row in (*metrics, *comparisons)),
            "The result tables do not cover the registered comparison.")
    order = {fold: index for index, fold in enumerate(folds)}
    metrics.sort(key=lambda row: (order[row["fold"]], row["protocol"] != "temporal", row["seed"]))

    split = read_json(remember(root / SPLIT_DIR / MANIFEST))
    static = read_json(remember(root / STATIC_DIR / STATIC_AUDIT))
    rows = diagnostics(project, root, metrics, protocol, inventory, split, static, remember)
    c_dir = project / ADVANCED_C / "confirmation"
    c_audit = read_json(remember(c_dir / "confirmation_audit.json"))
    c_baseline = csv_rows(remember(c_dir / "table2_baseline.csv", c_audit["artifact_sha256"]["table2_baseline.csv"]))
    frozen = {row["cohort"]: row for row in c_baseline if row["fold"] == "W4" and row["method"] == "LR-M5"}
    w4 = next(row for row in rows if row["fold"] == "W4" and row["protocol"] == "temporal")
    for band, cohort in zip(BANDS, ("L", "degree_4_9", "H")):
        require(w4[f"{band}_recall_users"] == int(frozen[cohort]["recall_users"])
                and math.isclose(w4[f"{band}_macro_recall_at_10"], float(frozen[cohort][RECALL]), rel_tol=1e-12),
                f"W4 {band} temporal cohort differs from the advanced C audit.")

    with TemporaryDirectory(prefix=".advanced-b-report-", dir=root) as temp:
        stage = Path(temp)
        write_table(stage / DIAGNOSTICS, (*rows[0], *COMMON_FIELDS), rows)
        diagnostic_table = csv_rows(stage / DIAGNOSTICS)
        figure_deltas(stage / FIGURE_DELTAS, metrics, comparisons, folds, seeds)
        figure_population(stage / FIGURE_POPULATION, diagnostic_table, folds)
        findings(stage / FINDINGS, diagnostic_table, comparisons, folds,
                 protocol["settings"]["comparison"]["min_same_direction_folds"])
        for relative, digest in inputs.items():
            verify(project / relative, digest)
        artifacts = {path.name: sha256_file(path) for path in sorted(stage.iterdir())}
        write_json(stage / REPORT_AUDIT, {"inputs_sha256": dict(sorted(inputs.items())),
                                        "artifact_sha256": artifacts, "w4_degree_strata_verified": True})
        for name in (*artifacts, REPORT_AUDIT):
            (stage / name).replace(root / name)
    return len(rows), len(inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    try:
        rows, sources = report(parser.parse_args().config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Advanced B report failed: {error}\n")
    print(f"Advanced B report generated in {OUTPUT.as_posix()}: {rows} cases, {sources} verified inputs.")


if __name__ == "__main__":
    main()
