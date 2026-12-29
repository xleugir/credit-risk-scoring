"""Render aggregate training charts without client-level marks."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from credit_risk.data import BILLS, PAYMENTS

INK, TEAL, RED, GRID = "#142F49", "#00796E", "#BA4829", "#DCE6ED"


def canvas(number, title, caption, height=5, columns=2):
    fig, axes = plt.subplots(1, columns, figsize=(11, height), squeeze=False)
    fig.subplots_adjust(
        left=0.1, right=0.96, bottom=0.68 / height, top=1 - 1.42 / height, wspace=0.48
    )
    fig.text(
        0.045,
        1 - 0.28 / height,
        f"UCI 350    /    TRAINING ONLY     +     {number:02}",
        color=TEAL,
        weight="bold",
        fontsize=10,
    )
    fig.text(0.045, 1 - 0.7 / height, title, weight="bold", fontsize=18)
    fig.text(0.045, 1 - 1.02 / height, caption, fontsize=10)
    return fig, axes[0]


def risk(ax, table, base, title):
    p = table.Rate.to_numpy(dtype=float)
    y = np.arange(len(p))
    ax.axvline(base, color=RED, ls="--", lw=1.3)
    ax.errorbar(
        p,
        y,
        xerr=[p - table.Low.to_numpy(float), table.High.to_numpy(float) - p],
        fmt="o",
        color=TEAL,
        capsize=3,
        lw=2,
    )
    ax.set_yticks(y, [f"{i}   ({n:,})" for i, n in zip(table.index, table.N)])
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.set_xlim(0, min(100, max(table.High.max() * 1.14, base * 1.2)))
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.grid(axis="x", color=GRID)
    ax.set_title(title, loc="left", pad=10)


def counts(ax, values, labels, title):
    bars = ax.barh(labels, values, color=INK, height=0.59)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{n:,}   {n / sum(values):.1%}" for n in values], padding=6)
    ax.set_xlim(0, max(values) * 1.52)
    ax.set_xticks([])
    ax.set_title(title, loc="left", pad=10)


def balances(axes, dist):
    for ax, fields, name in zip(axes, [BILLS, PAYMENTS], ["Statements", "Payments"]):
        q = dist.loc[fields[::-1]] / 1000
        x = np.arange(6)
        ax.fill_between(x, q.Q1.to_numpy(float), q.Q3.to_numpy(float), color="#CCEAE5")
        ax.plot(x, q.Median, "o-", lw=2, color=TEAL)
        ax.set_xticks(x, ["Apr", "May", "Jun", "Jul", "Aug", "Sep"])
        ax.grid(axis="y", color=GRID)
        ax.set_ylim(bottom=0)
        ax.set_title(name + "  /  NTD thousands", loc="left", pad=10)


def matrix(fig, ax, corr):
    labels = [
        "Limit",
        *[f"Bill {i}" for i in range(1, 7)],
        *[f"Paid {i}" for i in range(1, 7)],
        "Default",
    ]
    im = ax.imshow(corr, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for (i, j), v in np.ndenumerate(corr.to_numpy()):
        ax.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(v) > 0.58 else INK,
        )
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.025)
    fig.subplots_adjust(bottom=0.12)


@mpl.rc_context(
    {
        "font.size": 9,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
def render(t, folder):
    folder.mkdir(exist_ok=True, parents=True)
    outcome = t["Outcome"].N
    base = 100 * outcome.loc[1] / outcome.sum()
    note = f"Next-month default   /   group size in parentheses   /   95% Wilson intervals   /   dashed line = training rate ({base:.2f}%)"

    def save(fig, name):
        fig.savefig(
            folder / f"{name}.png", dpi=160, facecolor="white", bbox_inches="tight", pad_inches=0.24
        )
        plt.close(fig)

    fig, (a, b) = canvas(
        1,
        "Who is in the training sample?",
        "Existing cardholders in Taiwan   /   credit limits in thousands of New Taiwan dollars   /   upper endpoints included",
    )
    counts(a, outcome, ["No default", "Default"], "Next-month outcome")
    limits = t["Limit (NTD thousands)"]
    counts(b, limits.N, limits.index, "Credit limit")
    save(fig, "sample")

    fig, axes = canvas(
        2,
        "Statements and payments across six months",
        "April to September 2005   /   line = median   /   shading = middle 50% of accounts   /   separate vertical scales",
    )
    balances(axes, t["Distributions"])
    save(fig, "amounts")

    for number, name, title, left, right, height in [
        (
            3,
            "arrears",
            "Recent status and repeated delays",
            ("PAY_0", "September status code"),
            ("Positive months", "Months with a positive status"),
            6.5,
        ),
        (
            4,
            "exposure",
            "Credit limits and September statements",
            ("Limit (NTD thousands)", "Credit limit (NTD thousands)"),
            ("BILL_AMT1", "Statement (NTD)"),
            5.4,
        ),
        (
            5,
            "payments",
            "September payments and age groups",
            ("PAY_AMT1", "Payment (NTD)"),
            ("Age", "Age in years / audit only"),
            5.4,
        ),
    ]:
        fig, axes = canvas(number, title, note, height)
        for ax, (key, label) in zip(axes, [left, right]):
            risk(ax, t[key], base, label)
        save(fig, name)
    fig, (ax,) = canvas(
        6,
        "Which amounts move together?",
        "Spearman rank correlations   /   1 = September, 6 = April   /   last row = association with the binary outcome",
        8.6,
        1,
    )
    matrix(fig, ax, t["Spearman"])
    save(fig, "correlations")
