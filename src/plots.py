"""Charts for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from . import config

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    }
)


def _save(fig, name):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / name)
    plt.close(fig)


def class_balance(genuine, fraud, name):
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    bars = ax.barh(["Fraud", "Genuine"], [fraud, genuine], color=[ORANGE, BLUE], height=0.6)
    for bar, value in zip(bars, [fraud, genuine]):
        ax.text(bar.get_width() + genuine * 0.01, bar.get_y() + bar.get_height() / 2, f"{value:,}", va="center", color=INK)
    ax.set_xlim(0, genuine * 1.15)
    ax.set_title(f"Fraud is {fraud / (fraud + genuine):.2%} of transactions")
    ax.set_xlabel("Number of transactions")
    ax.grid(axis="y", visible=False)
    _save(fig, name)


def fraud_rate_by_hour(table, name):
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar(table.index, table["fraud_rate"] * 100, color=BLUE, width=0.75)
    ax.set_title("Fraud rate by hour of the day")
    ax.set_xlabel("Hour (counted from the first transaction in the data)")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(axis="x", visible=False)
    _save(fig, name)


def amount_distribution(genuine, fraud, name):
    """Share of genuine and of fraudulent transactions in each amount band."""
    edges = [-0.01, 1, 10, 100, 1000, np.inf]
    labels = ["1 or less", "1 to 10", "10 to 100", "100 to 1,000", "over 1,000"]
    shares = [np.histogram(values, bins=edges)[0] / len(values) * 100 for values in (genuine, fraud)]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(labels))
    for offset, share, colour, label in [(-0.2, shares[0], BLUE, "Genuine"), (0.2, shares[1], ORANGE, "Fraud")]:
        bars = ax.bar(x + offset, share, width=0.38, color=colour, label=label)
        for bar, value in zip(bars, share):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value:.0f}%", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, labels)
    ax.set_title("Transaction amounts: fraud is not simply large payments")
    ax.set_xlabel("Amount in euros")
    ax.set_ylabel("Share of each group (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    _save(fig, name)


def precision_recall(y, scores, name):
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    for (label, score), colour in zip(scores, [ORANGE, BLUE]):
        precision, recall, _ = precision_recall_curve(y, score)
        ax.plot(recall, precision, color=colour, linewidth=2, label=label)
    ax.axhline(np.mean(y), color=MUTED, linewidth=1, linestyle="--", label="No skill")
    ax.set_title("Precision and recall on the test set")
    ax.set_xlabel("Recall: share of frauds caught")
    ax.set_ylabel("Precision: share of alerts that are fraud")
    ax.set_ylim(0, 1.03)
    ax.legend(loc="lower left")
    _save(fig, name)


def cost_by_threshold(curve, chosen, name):
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.plot(curve["threshold"], curve["cost"], color=BLUE, linewidth=2)
    best = curve.loc[(curve["threshold"] - chosen).abs().idxmin()]
    ax.scatter([best["threshold"]], [best["cost"]], color=ORANGE, s=60, zorder=3)
    ax.annotate(f"Chosen cut-off {chosen:.2f}", (best["threshold"], best["cost"]), textcoords="offset points", xytext=(12, 14), color=INK)
    ax.set_xscale("log")
    ax.set_title("Total cost at each cut-off (validation set)")
    ax.set_xlabel("Alert cut-off on the model score (log scale)")
    ax.set_ylabel("Cost in euros")
    _save(fig, name)


def outcome_bars(result, name):
    """Where the test-set frauds and alerts ended up at the chosen cut-off."""
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    labels = ["Frauds caught", "Frauds missed", "False alarms"]
    values = [result["frauds_caught"], result["frauds_missed"], result["false_alarms"]]
    bars = ax.barh(labels[::-1], values[::-1], color=[MUTED, ORANGE, BLUE], height=0.6)
    for bar, value in zip(bars, values[::-1]):
        ax.text(bar.get_width() + max(values) * 0.015, bar.get_y() + bar.get_height() / 2, f"{value:,}", va="center", color=INK)
    ax.set_xlim(0, max(values) * 1.12)
    ax.set_title(f"Test set at the chosen cut-off: {result['alerts']:,} alerts from {result['transactions']:,} transactions")
    ax.set_xlabel("Number of transactions")
    ax.grid(axis="y", visible=False)
    _save(fig, name)


def cost_comparison(costs, name):
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    labels = list(costs)
    values = [costs[k] for k in labels]
    bars = ax.bar(labels, values, color=[MUTED, MUTED, BLUE], width=0.6)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.02, f"{value:,.0f}", ha="center", color=INK)
    ax.set_title("Cost on the test set under each approach (euros)")
    ax.set_ylabel("Fraud losses, fees and review cost")
    ax.grid(axis="x", visible=False)
    _save(fig, name)


def importance(table, name):
    table = table.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.barh(table["feature"], table["share_of_gain"] * 100, color=BLUE, height=0.65)
    ax.set_title("What the model relies on most")
    ax.set_xlabel("Share of total gain (%)")
    ax.grid(axis="y", visible=False)
    _save(fig, name)
