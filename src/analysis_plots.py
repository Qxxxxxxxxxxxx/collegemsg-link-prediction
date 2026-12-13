"""Generate the four figures for the CollegeMsg basic experiment."""

from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

from .split import require


COLORS = ("#15616d", "#ae4a2d", "#6154a4", "#5e6f7e", "#232832")


def save_figure(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def event_activity(path, events, contacts, cuts):
    start = min(events[0, 2], contacts[0, 2]) // 86400
    stop = max(events[-1, 2], contacts[-1, 2]) // 86400
    days = np.arange(start, stop + 1)
    dates = [datetime.fromtimestamp(int(day) * 86400, timezone.utc) for day in days]
    cut_dates = [datetime.fromtimestamp(second, timezone.utc) for second in cuts[:3]]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.5), sharex=True, layout="constrained")
    for axis, rows, title, color in zip(
        axes, (events, contacts), ("Deduplicated messages per day", "First-contact pairs per day"), COLORS
    ):
        counts = np.bincount(rows[:, 2] // 86400 - start, minlength=len(days))
        axis.plot(dates, counts, color=color, lw=1.25)
        axis.set(ylabel="Count", title=title, ylim=(0, None))
        axis.grid(axis="y", alpha=0.22)
        for date in cut_dates:
            axis.axvline(date, color="#5e6f7e", lw=1, linestyle="--")
    for date, label, height in zip(cut_dates, ("G55", "G70", "G85"), (0.96, 0.82, 0.96)):
        axes[0].annotate(label, (mdates.date2num(date), height), xycoords=axes[0].get_xaxis_transform(),
                         xytext=(3, -2), textcoords="offset points", va="top", fontsize=9)
    locator = mdates.AutoDateLocator(minticks=6, maxticks=9, tz=timezone.utc)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d", tz=timezone.utc))
    axes[-1].set_xlabel("Date in 2004 (UTC)")
    save_figure(fig, path)


def degree_distribution(path, degree_series):
    fig, axis = plt.subplots(figsize=(8.8, 5.1), layout="constrained")
    for (name, degrees), color, marker in zip(degree_series.items(), COLORS, ("o", "s", "^")):
        frequency = np.bincount(degrees)
        observed = np.flatnonzero(frequency)
        axis.scatter(observed, frequency[observed] / len(degrees),
                     s=21, alpha=0.65, c=color, marker=marker, label=name)
    axis.set(yscale="log", xscale="log", xlabel="Undirected degree (neighbors)",
             ylabel="Share of users in snapshot", title="Degree distribution by historical snapshot")
    axis.set_xlim(left=0.9)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=None))
    axis.grid(alpha=0.22, which="major")
    axis.legend()
    save_figure(fig, path)


def precision_recall(path, scores, labels, audit, primary):
    fig, axis = plt.subplots(figsize=(8.8, 5.4), layout="constrained")
    display = {primary: f"Primary {primary.replace('_', ' ')}", "CN": "CN", "Katz": "Katz",
               "PPR": "PPR", "gbdt": "GBDT"}
    for (method, label), color in zip(display.items(), COLORS):
        values = scores[:, audit["score_columns"].index(method)]
        precision, recall, _ = precision_recall_curve(labels, values)
        area = float(-np.sum(np.diff(recall) * precision[:-1]))
        ap = audit["metrics"][method]["average_precision"]
        require(np.isclose(area, ap, rtol=1e-12, atol=1e-15), f"{method} PR curve disagrees with saved AP.")
        axis.step(recall[::-1], np.ma.masked_less_equal(precision[::-1], 0), where="pre",
                  label=f"{label} (AP {ap:.4%})", lw=1.45, color=color)
    baseline = audit["prevalence"]
    axis.axhline(baseline, color="#5e6f7e", linestyle="--",
                 label=f"Positive prevalence ({baseline:.4%})")
    axis.set(xlim=(0, 1), ylim=(baseline / 2, 1.05), yscale="log",
             xlabel="Recall", ylabel="Precision (log scale)", title="Test precision–recall curves")
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(alpha=0.22)
    axis.legend(loc="upper right", fontsize=9)
    save_figure(fig, path)


def ablations(path, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    for axis, key, title in zip(
        axes, ("delta_average_precision", "delta_macro_recall_at_10"), ("Average precision", "Recall@10")
    ):
        changes = [row[key] * 100 for row in rows]
        axis.barh([row["removed_feature"] for row in rows], changes,
                  color=[COLORS[0] if value >= 0 else COLORS[1] for value in changes])
        axis.axvline(0, color="#232832", lw=1)
        axis.set(xlabel="Full minus ablated (percentage points)", title=title)
        axis.grid(axis="x", alpha=0.22)
    axes[0].invert_yaxis()
    fig.suptitle("Effect of removing one feature")
    save_figure(fig, path)
