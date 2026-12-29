"""Regenerate validation reliability plots and grouped statistics."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from credit_risk.calibration import RESULTS, select

INK, TEAL, ORANGE = "#142F49", "#00796E", "#BA4829"
STYLE = {"raw": (INK, "o", "--"), "sigmoid": (TEAL, "s", "-"), "isotonic": (ORANGE, "^", ":")}
FAMILIES = ["Forest", "LightGBM", "XGBoost", "Logistic"]
LABELS = {"Forest": "Random Forest", "Logistic": "Logistic regression"}
FIGURES = RESULTS.parent / "figures"


def decorate(ax):
    ax.spines[:].set_visible(False)
    ax.grid(color="#DAE4EC", linewidth=0.7)
    ax.tick_params(length=0, pad=5, colors=INK)
    ax.set_axisbelow(True)


def save(fig, file):
    fig.savefig(FIGURES / file, dpi=160, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def reliability_plot(rows):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    fig.subplots_adjust(top=0.84, hspace=0.32, wspace=0.25)
    fig.text(
        0.07,
        0.956,
        "UCI 350   /   VALIDATION ONLY     +     3,000 ACCOUNTS",
        weight="bold",
        color=TEAL,
    )
    fig.text(
        0.07,
        0.91,
        "How closely do probabilities track observed defaults?",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    for name, ax in zip(FAMILIES, axes.flat, strict=True):
        decorate(ax)
        ax.plot([0, 1], [0, 1], color="#869AAD", lw=1.5, label="Perfect calibration")
        for row in rows:
            if row["family"] != name:
                continue
            bins = row["bins"]
            x = [g["predicted"] for g in bins]
            y = [g["observed"] for g in bins]
            color, marker, ls = STYLE[row["method"]]
            ax.plot(
                x, y, ls=ls, color=color, lw=1.7, label=row["method"].title(), marker=marker, ms=4
            )
            ax.scatter(
                x, y, s=[g["n"] * 0.12 for g in bins], color=color, marker=marker, alpha=0.27
            )
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_title(LABELS.get(name, name), loc="left", color=INK, weight="bold")
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.50, 0.90),
        frameon=False,
        ncol=4,
    )
    fig.text(0.04, 0.48, "Observed default rate", rotation=90, ha="center", va="center", color=INK)
    fig.text(0.51, 0.052, "Mean predicted probability", ha="center", color=INK)
    fig.text(
        0.07,
        0.015,
        "Shaded marker area scales with group size. Sparse neighboring bins are combined. Exact counts appear in the tables.",
        fontsize=9,
        color=INK,
    )
    save(fig, "calibration.png")


def detail(row):
    bins = row["bins"]
    x = np.arange(len(bins))
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(10, 6), height_ratios=[2, 1])
    fig.subplots_adjust(top=0.79, hspace=0.12)
    fig.text(
        0.10,
        0.925,
        f"Selected predictor   /   {LABELS.get(row['family'], row['family'])} ({row['method']})",
        fontsize=16,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.10,
        0.865,
        "Validation only   /   ordered by mean predicted probability   /   counts refer to the same groups in both panels",
        color=INK,
        fontsize=10,
    )
    for ax in (a, b):
        decorate(ax)
        ax.grid(False, axis="x")
    a.plot(x, [g["predicted"] for g in bins], color=INK, marker="o", label="Mean predicted")
    a.plot(x, [g["observed"] for g in bins], color=TEAL, marker="s", label="Observed")
    a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    a.set_ylabel("Default rate")
    a.legend(frameon=False)
    bars = b.bar(x, [g["n"] for g in bins], color="#47718A", width=0.64)
    b.bar_label(bars, padding=2, color=INK)
    b.set_ylim(0, 1.30 * max(g["n"] for g in bins))
    b.set_xticks(x, [f"{g['predicted']:.1%}" for g in bins])
    b.set_ylabel("Accounts")
    b.set_xlabel("Group mean predicted probability")
    save(fig, "calibration_selected.png")


def main():
    data = json.loads(RESULTS.read_bytes())
    rows = data["scores"]
    best = select(rows)
    if len(rows) != 13 or [best["family"], best["method"]] != data["selected"]:
        raise ValueError("Incomplete or inconsistent results")
    FIGURES.mkdir(exist_ok=True)
    lines = [
        "# Validation reliability groups",
        "",
        "[Interpretation and methods](calibration.md)",
        "",
        "| Family | Method | Accounts | Mean predicted | Observed |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        bins = row["bins"]
        if sum(g["n"] for g in bins) != data["n"]:
            raise ValueError("Missing validation accounts")
        np.testing.assert_allclose(sum(g["n"] * g["observed"] for g in bins), data["defaults"])
        np.testing.assert_allclose(
            sum(g["n"] * g["predicted"] for g in bins), data["n"] * row["mean_pd"]
        )
        for g in bins:
            lines.append(
                f"| {row['family']} | {row['method']} | {g['n']} | {g['predicted']:.3%} | {g['observed']:.3%} |"
            )
    RESULTS.with_name("reliability.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    reliability_plot(rows)
    detail(best)


if __name__ == "__main__":
    main()
