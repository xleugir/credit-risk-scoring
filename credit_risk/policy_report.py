"""Verify the frozen release and plot validation-only threshold trade-offs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from credit_risk.policy import DIGESTS, FOLDER, MODEL_HASH, PRIMARY, REPORT, digest

INK, TEAL, RED, GRID = "#142F49", "#00796E", "#BA4829", "#DCE6ED"
FIGURES = REPORT.parent / "figures"


def verified_release(folder=FOLDER):
    manifest = (folder / "manifest.json").read_bytes()
    if digest(manifest) != "f8d46c03ca92da95abfcf0f13d5495029aa5b6efaa4d28ee99a7d1b0ce648770":
        raise ValueError("Frozen manifest mismatch")
    meta = json.loads(manifest)
    raw = (folder / "dashboard.json").read_bytes()
    result = REPORT.read_bytes().replace(b"\r\n", b"\n")
    tables = json.loads(raw)
    report = json.loads(result)
    primary = next(c for c in report["scenarios"] if c["fn_cost"] == PRIMARY)
    if not (
        digest((folder / "model.joblib").read_bytes()) == meta["model_sha256"] == MODEL_HASH
        and meta["splits"] == DIGESTS
        and tables["validation_sha256"] == DIGESTS["validation"]
        and meta["dashboard_sha256"] == digest(raw)
        and meta["report_sha256"] == digest(result)
        and meta["policy"] == tables["official"] == primary["optimal"]
        and meta["fp_cost"] == 1
        and meta["fn_cost"] == PRIMARY
        and meta["lock_sha256"] == digest(Path("uv.lock").read_bytes())
    ):
        raise ValueError("Frozen release mismatch")
    for name, value in meta["code"].items():
        if digest(Path("credit_risk", name).read_bytes().replace(b"\r\n", b"\n")) != value:
            raise ValueError(f"Frozen source differs: {name}")
    return report, tables


def layout(title, subtitle, rows, cols, height):
    fig, axes = plt.subplots(rows, cols, figsize=(12, height), squeeze=False)
    fig.subplots_adjust(
        left=0.085, right=0.97, top=1 - 1.6 / height, bottom=0.7 / height, wspace=0.31, hspace=0.48
    )
    fig.text(
        0.045,
        1 - 0.28 / height,
        "UCI 350   /   VALIDATION ONLY     +     3,000 ACCOUNTS",
        weight="bold",
        color=TEAL,
    )
    fig.text(0.045, 1 - 0.72 / height, title, weight="bold", fontsize=18, color=INK)
    fig.text(0.045, 1 - 1.03 / height, subtitle, color=INK, fontsize=10)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors=INK, labelsize=9)
        ax.set_axisbelow(True)
    return fig, axes.ravel()


def save(fig, file):
    fig.savefig(FIGURES / file, dpi=160, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def decorate(ax):
    ax.grid(color=GRID, lw=0.7)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.set_xlabel("Decision threshold", color=INK, labelpad=9)


def costs(scenarios, curve):
    fig, axes = layout(
        "How the cost of a missed default changes the cutoff",
        "Total simulated cost   /   FP cost = 1   /   green dot = exact optimum   /   orange diamond = theory   /   gray line = 50%",
        1,
        3,
        5.1,
    )
    for ax, case in zip(axes, scenarios, strict=True):
        w = case["fn_cost"]
        opt = case["optimal"]
        theory = case["theory"]
        values = {t: fp + w * fn for t, fp, fn, _, _ in curve}
        for row in [opt, theory]:
            values[100 * row["threshold"]] = row["cost"]
        x = sorted(values)
        decorate(ax)
        ax.set_title(
            f"FN cost {w}    /    minimum {opt['cost']:,}",
            loc="left",
            color=INK,
            weight="bold",
            fontsize=11,
        )
        ax.axvline(50, color="#8295A4", ls="--")
        ax.plot(x, [values[t] for t in x], color=INK, lw=2)
        ax.scatter(100 * theory["threshold"], theory["cost"], s=90, marker="D", color=RED, zorder=3)
        ax.scatter(
            100 * opt["threshold"], opt["cost"], s=50, color=TEAL, edgecolor="white", zorder=4
        )
        ax.margins(y=0.16)
        ax.text(
            0.95,
            0.06,
            f"Optimum {opt['threshold']:.2%}",
            ha="right",
            transform=ax.transAxes,
            color=TEAL,
            weight="bold",
        )
    save(fig, "threshold_costs.png")


def tradeoff(official, curve):
    fig, axes = layout(
        "Detection, error counts and review volume",
        "Dashed line = frozen threshold   /   dotted line = 50%   /   precision is undefined when no accounts are flagged",
        1,
        3,
        5.3,
    )
    t, fp, fn, tp, tn = np.array(curve).T
    rate = (tp + fp) / (tp + fp + tn + fn)
    precision = np.divide(tp, tp + fp, out=np.full(len(tp), np.nan), where=tp + fp > 0)
    panels = [
        [("Recall", tp / (tp + fn)), ("Precision", precision)],
        [("False positives", fp), ("False negatives", fn)],
        [("Flagged share", rate)],
    ]
    for i, (ax, series) in enumerate(zip(axes, panels, strict=True)):
        decorate(ax)
        ax.axvline(official["threshold"] * 100, color=INK, ls="--", lw=1.2)
        ax.axvline(50, color="#63788A", ls=":", lw=1.6)
        for (name, y), color in zip(series, [TEAL, RED]):
            ax.plot(t, y, color=color, lw=2.2, label=name)
        if i != 1:
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        else:
            ax.set_ylim(bottom=0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=8)
    save(fig, "threshold_tradeoff.png")


def matrices(scenarios):
    fig, axes = layout(
        "Who gets flagged at each cutoff?",
        "Rows = actual outcome   /   columns = decision   /   orange cells = classification errors   /   counts refer to the same validation accounts",
        1,
        4,
        4.35,
    )
    rows = [scenarios[0]["reference"]] + [s["optimal"] for s in scenarios]
    for ax, row, title in zip(
        axes, rows, ["Reference", "FN cost 2", "FN cost 5", "FN cost 10"], strict=True
    ):
        ax.set_title(f"{title}   /   {row['threshold']:.2%}", color=INK, weight="bold", fontsize=10)
        ax.set_xticks([0, 1], ["No flag", "Flag"])
        ax.set_yticks([0, 1], ["No default", "Default"] if ax == axes[0] else ["", ""])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(1.5, -0.5)
        for k, key in enumerate(["tn", "fp", "fn", "tp"]):
            i, j = divmod(k, 2)
            ax.add_patch(
                plt.Rectangle(
                    (j - 0.49, i - 0.49), 0.98, 0.98, color="#DAF0ED" if i == j else "#FDE6DC"
                )
            )
            ax.text(
                j,
                i,
                f"{key.upper()}\n{row[key]:,}",
                ha="center",
                va="center",
                color=TEAL if i == j else RED,
                weight="bold",
                fontsize=12,
            )
    save(fig, "threshold_matrices.png")


def main():
    report, tables = verified_release()
    FIGURES.mkdir(exist_ok=True)
    costs(report["scenarios"], tables["Curve"])
    tradeoff(tables["official"], tables["Curve"])
    matrices(report["scenarios"])


if __name__ == "__main__":
    main()
