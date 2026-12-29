"""Render final figures and tables from aggregates alone."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter

INK, TEAL, RED, GRID = "#142F49", "#00796E", "#BA4829", "#DCE6ED"


def table(data):
    lines = [
        "# Frozen holdout results",
        "",
        f"Taiwan, 2005 | {data['n']:,} accounts | {data['defaults']:,} next-month defaults",
        "",
        "Random Forest v1 with sigmoid calibration. All decisions use inclusive thresholds.",
        f"Evaluation commit `{data['evaluation_commit']}`. Costs are hypothetical (FP 1, FN 5).",
        "",
        "## Probability quality",
        "",
        "| Metric | Estimate | 95% interval |",
        "|---|---:|---:|",
    ]

    def cell(group, k):
        value = data[group][k]
        if value is None:
            return "Undefined", ""
        lo, hi = data["bootstrap"]["ci95"][group][k]["bounds"]
        fmt = (
            ".2%"
            if k
            in {
                "precision",
                "recall",
                "flag_rate",
                "f1",
                "relative_reduction",
                "mean_pd",
                "prevalence",
            }
            else (
                ",.2f"
                if group == "comparison" or k in {"cost", "cost_1000", "tn", "fp", "fn", "tp"}
                else ".5f"
            )
        )
        return format(value, fmt), f"[{lo:{fmt}}, {hi:{fmt}}]"

    for k, name in zip(
        data["scores"],
        [
            "ROC-AUC",
            "PR-AUC (trapezoidal)",
            "Average precision",
            "Brier score",
            "Log loss",
            "Mean PD",
            "Observed rate",
        ],
        strict=True,
    ):
        a, b = cell("scores", k)
        lines.append(f"| {name} | {a} | {b} |")
    lines.extend(
        [
            "",
            "## Decision policies",
            "",
            f"Frozen cut {data['official']['threshold']!r}. Each column uses the same accounts.",
            "",
            "| Metric | Frozen | 95% interval | 50% | 95% interval |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, name in zip(
        ["tn", "fp", "fn", "tp", "precision", "recall", "f1", "flag_rate", "cost", "cost_1000"],
        [
            "TN",
            "FP",
            "FN",
            "TP",
            "Precision",
            "Recall",
            "F1",
            "Flag rate",
            "Cost",
            "Cost per 1,000",
        ],
        strict=True,
    ):
        a, b = cell("official", k)
        c, d = cell("reference", k)
        lines.append(f"| {name} | {a} | {b} | {c} | {d} |")
    lines.extend(
        [
            "",
            "## Paired cost reductions",
            "",
            "Positive values favor the frozen cut.",
            "",
            "| Measure | Estimate | 95% interval |",
            "|---|---:|---:|",
        ]
    )
    for k, name in zip(
        data["comparison"], ["Total units", "Units per 1,000", "Relative reduction"], strict=True
    ):
        a, b = cell("comparison", k)
        lines.append(f"| {name} | {a} | {b} |")
    boot = data["bootstrap"]
    lines.extend(
        [
            "",
            (
                f"Percentile bootstrap with {boot['repeats']:,} paired account draws, seed 42. "
                f"{boot['two_class_draws']:,} draws contained both classes. Intervals condition on the trained system."
            ),
            "",
            "![Confusion matrices](figures/holdout_matrices.png)",
            "",
            "![Reliability and simulated costs](figures/holdout_quality.png)",
        ]
    )
    return "\n".join(lines) + "\n"


def render(data, folder):
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    (folder / "holdout.md").write_text(table(data), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    fig.suptitle("Next-month default   /   Final holdout", color=INK, weight="bold", size=17)
    for ax, key, title in zip(
        axes, ["reference", "official"], ["Reference", "Frozen policy"], strict=True
    ):
        row = data[key]
        ax.set_title(f"{title}   |   {row['threshold']:.4%}", color=INK, pad=12)
        ax.imshow([[0, 1], [1, 0]], cmap=ListedColormap(["#E0F4EF", "#FFEBE2"]))
        for i, k in enumerate(["tn", "fp", "fn", "tp"]):
            ax.text(
                i % 2,
                i // 2,
                f"{k.upper()}\n{row[k]:,}",
                ha="center",
                va="center",
                weight="bold",
                size=16,
                color=RED if k.startswith("f") else TEAL,
            )
        ax.set_xticks([0, 1], ["No alert", "Alert"])
        ax.set_yticks([0, 1], ["No default", "Default"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.savefig(figures / "holdout_matrices.png", dpi=165)
    plt.close(fig)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for a in (ax, bx):
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.grid(color=GRID, axis="y")
    ax.set_title("Reliability   /   Ten equal-count groups", color=INK, weight="bold")
    ax.plot([0, 1], [0, 1], "--", color=INK, lw=1, label="Perfect calibration")
    ax.plot(
        [r["mean_pd"] for r in data["calibration"]],
        [r["observed"] for r in data["calibration"]],
        "o-",
        color=TEAL,
        label="Frozen model",
    )
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed default rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    bx.set_title("Cost per 1,000   /   95% bootstrap intervals", color=INK, weight="bold")
    for i, k in enumerate(["reference", "official"]):
        v = data[k]["cost_1000"]
        lo, hi = data["bootstrap"]["ci95"][k]["cost_1000"]["bounds"]
        bx.bar(i, v, width=0.54, color=[INK, TEAL][i])
        bx.vlines(i, lo, hi, color=RED, lw=2)
        bx.hlines([lo, hi], i - 0.06, i + 0.06, color=RED)
        bx.text(i, hi * 1.03, f"{v:,.2f}", ha="center", weight="bold", color=INK)
    bx.set_xticks([0, 1], ["50% reference", "Frozen policy"])
    bx.set_ylabel("Hypothetical units")
    bx.margins(y=0.18)
    fig.savefig(figures / "holdout_quality.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path("reports")
    render(json.loads((folder / "metrics.json").read_bytes()), folder)
