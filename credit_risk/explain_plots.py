"""Publish grouped SHAP figures and retain individual validation plots locally."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap

from credit_risk.data import INPUTS
from credit_risk.policy_report import FIGURES, GRID, INK, RED, TEAL


def canvas(title, caption, rows=1, cols=1, height=7):
    fig, axes = plt.subplots(rows, cols, figsize=(12, height), squeeze=False)
    fig.subplots_adjust(
        left=0.15,
        right=0.955,
        bottom=0.85 / height,
        top=1 - 1.42 / height,
        wspace=0.34,
        hspace=0.65,
    )
    fig.text(0.055, 1 - 0.48 / height, title, size=20, weight="bold", color=INK)
    fig.text(0.055, 1 - 0.86 / height, caption, size=11, color=TEAL)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
    return fig, axes.flat


def save(fig, name):
    fig.savefig(FIGURES / f"shap_{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def importance(values):
    means = pd.Series(np.abs(values).mean(axis=0) * 100, index=INPUTS).sort_values()
    fig, axes = canvas(
        "Which inputs move the forecast most?",
        "Validation sample   /   Mean absolute contribution to calibrated default probability",
        height=8,
    )
    ax = axes[0]
    ax.barh(means.index, means, color=[TEAL] * 16 + [INK] * 3, height=0.65)
    for i, v in enumerate(means):
        ax.text(v + 0.06, i, f"{v:.2f}", va="center", color=INK)
    ax.set_xlim(0, means.max() * 1.1)
    ax.set_xlabel("Mean absolute SHAP value (percentage points)")
    save(fig, "importance")
    return means.index[::-1].tolist()


def swarm(frame, values, names):
    fig, axes = canvas(
        "How contributions vary across accounts",
        "Each dot averages 10 accounts sorted by contribution within a row. Color shows mean input rank.",
    )
    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list("rank", [TEAL, "#B7BECF", RED])
    ax.axvline(0, color=INK, lw=1)
    for i, name in enumerate(reversed(names[:10])):
        v = values[:, INPUTS.index(name)] * 100
        blocks = v.argsort(kind="stable").reshape(-1, 10)
        x = v[blocks].mean(axis=1)
        color = frame[name].rank(pct=True).to_numpy()[blocks].mean(axis=1)
        levels = []
        for j, point in enumerate(x):
            used = {levels[k] for k in range(j) if point - x[k] < 0.55}
            levels.append(next(z for n in range(25) for z in (n, -n) if z not in used))
        dots = ax.scatter(
            x,
            i + np.array(levels) * 0.035,
            c=color,
            cmap=cmap,
            vmin=0,
            vmax=1,
            s=35,
            edgecolors="white",
            linewidths=0.35,
        )
    ax.set_yticks(range(10), names[:10][::-1])
    ax.set_xlabel("Mean signed SHAP value (percentage points)")
    fig.colorbar(dots, ax=ax, shrink=0.6, ticks=[0, 1], pad=0.03).ax.set_yticklabels(
        ["Low", "High"]
    )
    save(fig, "swarm")


def dependence(frame, values):
    fig, axes = canvas(
        "Recent status, payments and credit limits",
        "Mean signed SHAP in percentage points   /   Labels show group size   /   Amounts in NT$",
        2,
        2,
        8,
    )
    for ax, name in zip(axes, ["PAY_0", "PAY_2", "PAY_AMT1", "LIMIT_BAL"], strict=True):
        x = frame[name]
        if name in ("PAY_0", "PAY_2"):
            bins = x.clip(upper=2).astype(int).astype(str).replace("2", "2+")
            order = ["-2", "-1", "0", "1", "2+"]
        elif name == "PAY_AMT1":
            order = ["0", "1-2k", ">2-5k", ">5k"]
            bins = pd.cut(x, [-1, 0, 2000, 5000, np.inf], labels=order)
        else:
            order = ["Up to 50k", ">50-150k", ">150-300k", ">300k"]
            bins = pd.cut(x, [0, 50000, 150000, 300000, np.inf], labels=order)
        v = pd.Series(values[:, INPUTS.index(name)] * 100, index=x.index)
        t = v.groupby(bins, observed=True).agg(["size", "mean"]).reindex(order)
        t = t[t["size"] >= 10]
        print(name, t.round(3))
        ax.grid(False)
        ax.axhline(0, color=INK, lw=0.8)
        ax.bar(t.index.tolist(), t["mean"], color=np.where(t["mean"] > 0, RED, TEAL), width=0.58)
        ax.set_xticks(range(len(t)), [f"{a}\nn={int(n)}" for a, n in zip(t.index, t["size"])])
        ax.bar_label(ax.containers[0], fmt="%+.2f", padding=3, color=INK)
        ax.margins(y=0.23)
        ax.set_title(name, loc="left", weight="bold", color=INK)
    save(fig, "dependence")


def render(sample, values, base, folder):
    size = len(sample) - 2
    frame = sample.iloc[:size]
    names = importance(values[:size])
    swarm(frame, values[:size], names)
    dependence(frame, values[:size])
    explanation = shap.Explanation(
        values=100 * values, base_values=100 * base, data=sample.to_numpy(), feature_names=INPUTS
    )
    np.random.seed(42)
    shap.plots.beeswarm(explanation[:size], max_display=15, show=False)
    plt.xlabel("SHAP value in percentage points")
    plt.savefig(folder / "beeswarm.png", bbox_inches="tight", dpi=160)
    plt.close()
    for field in ("PAY_0", "PAY_2", "LIMIT_BAL", "PAY_AMT1"):
        shap.plots.scatter(explanation[:size, field], show=False)
        plt.ylabel("SHAP value (percentage points)")
        plt.savefig(folder / f"dependence_{field}.png", bbox_inches="tight", dpi=160)
        plt.close()
    for i, name in enumerate(["steady", "late"]):
        shap.plots.waterfall(explanation[size + i], max_display=9, show=False)
        plt.gcf().suptitle(
            f"Synthetic profile / {name} payments   •   Default probability (%)",
            y=1.09,
            color=INK,
            weight="bold",
        )
        save(plt.gcf(), name)
