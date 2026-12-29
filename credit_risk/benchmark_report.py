"""Rebuild the comparison tables and figures from aggregate fold scores."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

from credit_risk.benchmark import METRICS, OUTPUT, SEED, winners
from credit_risk.eda import TRAIN_HASH

INK, TEAL, RED, GRID = "#142F49", "#00796E", "#BA4829", "#DCE6ED"
FIGURES = OUTPUT.parent / "figures"


def weight_label(weight):
    return "None" if weight in (None, 1) else str(weight)


def flatten(rows):
    return pd.DataFrame(
        [
            {
                "Model": r["family"],
                "Features": "Enriched" if r["enriched"] else "Raw",
                "Weight": weight_label(r["weight"]),
                "Draw": r["draw"],
                **r["cv_mean"],
                "Train": r["train_mean"]["roc"],
                "Gap": r["gap"],
                "Fit (s)": r["fit_seconds"],
                "SD": r["cv_sd"]["roc"],
            }
            for r in rows
        ]
    )


def paired_changes(frame):
    """Match draws before varying either representation or class weighting."""
    study = frame[frame.Draw > 0]
    changes = []
    for field, base, control in [("Features", "Raw", "Weight"), ("Weight", "None", "Features")]:
        keys = ["Model", "Draw", control]
        pairs = study[study[field] != base].merge(
            study[study[field] == base], on=keys, suffixes=("", "_base"), validate="many_to_one"
        )
        if len(pairs) != len(study[study[field] != base]):
            raise ValueError("Unmatched candidate")
        for (model, value), block in pairs.groupby(["Model", field]):
            delta = {m: (block[m] - block[m + "_base"]).mean() for m in METRICS}
            changes.append({"Model": model, "Change": value, "Pairs": len(block), **delta})
    return pd.DataFrame(changes)


def markdown(frame):
    def fmt(x):
        return f"{x:.4f}" if isinstance(x, float) else str(x)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + " --- |" * len(frame.columns)]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(map(fmt, row)) + " |")
    return "\n".join(lines)


def report(data, best, frame, changes):
    selected = flatten(best)
    leaders = selected[
        ["Model", "Features", "Weight", "Draw", "roc", "SD", "Train", "Gap", "Fit (s)"]
    ]
    groups = (
        frame[frame.Draw > 0]
        .sort_values("roc", ascending=False)
        .drop_duplicates(["Model", "Features", "Weight"])
        .sort_values(["Model", "Features", "Weight"])
    )
    params = "\n".join(
        f"- **{r['family']}** - `{json.dumps(r['params'], sort_keys=True)}`" for r in best
    )
    folds = pd.DataFrame(
        [
            {"Model": r["family"], **{f"Fold {i}": v for i, v in enumerate(r["cv"]["roc"], 1)}}
            for r in best
        ]
    )
    sd = pd.DataFrame([{"Model": r["family"], **r["cv_sd"]} for r in best])
    return f"""# Cross-validation tables

[Study design and interpretation](models.md) | [All fold scores and parameters](benchmark.json)

Training only. {len(frame)} candidates, five folds each, {data["workers"]} workers.
Search wall time was {data["seconds"]:.1f} seconds including scoring and worker startup.
Fit (s) is mean pipeline fitting time per fold under concurrent load. SD is the sample
standard deviation of fold ROC-AUC. Gap equals training minus held-fold ROC-AUC.
Draw 0 uses the reference settings. Weight denotes balanced training or the positive multiplier.
Every held fold keeps its observed class distribution.

## Top mean ROC-AUC within each family

{markdown(leaders)}

{markdown(selected[["Model", *METRICS]])}

### Selected search parameters

{params}

Fixed settings are in [model_spec](../credit_risk/benchmark.py). Empty braces mean no overrides.

## Held-fold ROC-AUC

{markdown(folds)}

## Held-fold sample standard deviations

{markdown(sd)}

## Matched mean differences

Enriched minus raw at fixed class weight, or weighted minus unweighted at fixed representation.
Each pair has identical sampled hyperparameters and folds. Each row averages paired differences
across the indicated number of configurations. Negative Brier differences indicate improvement.

{markdown(changes)}

## Unweighted raw references

{markdown(frame[frame.Draw == 0])}

## Best sampled candidate in each comparison cell

{markdown(groups)}

## All candidates by family and mean ROC-AUC

{markdown(frame.sort_values(["Model", "roc"], ascending=[True, False]))}
"""


def chart(title, subtitle):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.15, top=0.72, wspace=0.46)
    fig.text(
        0.045,
        0.925,
        "UCI 350   /   TRAINING ONLY     +     FIVE STRATIFIED FOLDS",
        fontsize=10,
        color=TEAL,
        weight="bold",
    )
    fig.text(0.045, 0.84, title, fontsize=18, color=INK, weight="bold")
    fig.text(0.045, 0.775, subtitle, fontsize=10, color=INK)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.margins(x=0.12, y=0.15)
    return fig, axes


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def stability(best):
    rows = [r for r in best if r["family"] != "Prior"]
    fig, (a, b) = chart(
        "Ranking stability and the training gap",
        "Best mean ROC-AUC per family   /   gray dots = held folds   /   green = held mean   /   orange = training mean",
    )
    for i, r in enumerate(rows):
        cv = r["cv_mean"]["roc"]
        train = r["train_mean"]["roc"]
        a.scatter(r["cv"]["roc"], i + np.linspace(-0.11, 0.11, 5), s=42, color="#91A7B5")
        a.scatter(cv, i, color=TEAL, s=65, marker="D")
        b.plot([cv, train], [i, i], color="#91A7B5", lw=2)
        b.scatter(cv, i, color=TEAL, s=55)
        b.scatter(train, i, color=RED, s=55)
    for ax, label in [(a, "Held-fold ROC-AUC"), (b, "ROC-AUC on fit and held rows")]:
        ax.set_yticks(range(len(rows)), [r["family"] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel(label, color=INK, labelpad=10)
    save(fig, "cv_stability.png")


def effects(changes):
    fig, (a, b) = chart(
        "What changes when defaults receive more weight?",
        "Recall at 0.50 and Brier on probabilities   /   each comparison holds the features and hyperparameters constant",
    )
    weights = changes[changes.Change != "Enriched"].copy()
    labels = [f"{r.Model}  {r.Change}" for r in weights.itertuples()]
    for ax, m, title in [
        (a, "recall", "Recall change  /  higher detects more"),
        (b, "brier", "Brier change  /  lower is better"),
    ]:
        ax.barh(labels, weights[m], height=0.57, color=TEAL if m == "recall" else RED)
        ax.axvline(0, color=INK, lw=0.8)
        ax.invert_yaxis()
        ax.set_xlabel(title, color=INK, labelpad=10)
    save(fig, "cv_weights.png")


def representation(frame, changes):
    fig, (a, b) = chart(
        "Feature engineering and training time",
        "Green = enriched minus raw ROC-AUC   /   right panel = median of mean fold fit times",
    )
    items = changes[changes.Change == "Enriched"].sort_values("roc", ascending=False)
    y = np.arange(len(items))
    a.barh(y, items.roc, color=TEAL, height=0.55)
    a.axvline(0, color=INK, lw=0.8)
    a.set_xlabel("Mean change in held ROC-AUC", color=INK, labelpad=10)
    times = frame[frame.Draw > 0].groupby(["Model", "Features"])["Fit (s)"].median().unstack()
    for feature, offset, color in [("Raw", -0.17, INK), ("Enriched", 0.17, TEAL)]:
        b.barh(y + offset, times.loc[items.Model, feature], height=0.29, color=color, label=feature)
    b.legend(ncol=2, loc="upper right", bbox_to_anchor=(1, 1.14), frameon=False, fontsize=9)
    b.set_xlabel("Seconds per fit", color=INK, labelpad=10)
    for ax in (a, b):
        ax.set_yticks(y, items.Model)
        ax.invert_yaxis()
    save(fig, "cv_features.png")


def complexity(frame):
    fig, (a, b) = chart(
        "Model complexity and probability error",
        "One point per nonconstant candidate   /   green = unweighted   /   orange = weighted   /   performance on held folds",
    )
    for row in frame[frame.Model != "Prior"].to_dict("records"):
        color = TEAL if row["Weight"] == "None" else RED
        a.scatter(row["Gap"], row["roc"], color=color, alpha=0.72, s=30)
        b.scatter(row["brier"], row["roc"], color=color, alpha=0.72, s=30)
    for ax, title in [(a, "Training minus held ROC-AUC"), (b, "Brier loss  /  lower is better")]:
        ax.set_ylabel("Held ROC-AUC", color=INK)
        ax.set_xlabel(title, color=INK, labelpad=10)
        ax.grid(axis="y", color=GRID)
    save(fig, "cv_candidates.png")


def validate_scores(rows):
    """Check completeness, paired parameters and score summaries before publication."""
    expected = {"Prior": 1, "Logistic": 21, "Forest": 21, "XGBoost": 31, "LightGBM": 31}
    seen = set()
    settings = {}
    for row in rows:
        key = (row["family"], row["draw"])
        variant = (*key, row["weight"], row["enriched"])
        if variant in seen or settings.setdefault(key, row["params"]) != row["params"]:
            raise ValueError("Duplicate or mismatched search configuration")
        seen.add(variant)
        for side in ("cv", "train"):
            for name in METRICS:
                values = np.asarray(row[side][name])
                if values.shape != (5,) or not ((values >= 0) & (values <= 1)).all():
                    raise ValueError("Invalid fold scores")
                np.testing.assert_allclose(values.mean(), row[side + "_mean"][name])
                np.testing.assert_allclose(values.std(ddof=1), row[side + "_sd"][name])
        np.testing.assert_allclose(row["gap"], row["train_mean"]["roc"] - row["cv_mean"]["roc"])
    if pd.Series([r["family"] for r in rows]).value_counts().to_dict() != expected:
        raise ValueError("Incomplete search")


def main():
    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    rows = data["runs"]
    if (
        data["n"] != 18000
        or data["training_hash"] != TRAIN_HASH
        or data["seed"] != SEED
        or len(rows) != 105
    ):
        raise ValueError("Expected a complete training run")
    validate_scores(rows)
    best = winners(rows)
    frame = flatten(rows)
    changes = paired_changes(frame)
    OUTPUT.with_name("cv_tables.md").write_text(
        report(data, best, frame, changes), encoding="utf-8"
    )
    FIGURES.mkdir(exist_ok=True)
    stability(best)
    effects(changes)
    representation(frame, changes)
    complexity(frame)


if __name__ == "__main__":
    main()
