"""Evaluation metrics and multi-window PR-AUC crossover plotting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.01) -> float:
    """Return the highest recall achievable with false positive rate <= max_fpr."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score, dtype=float)
    if yt.size == 0 or np.unique(yt).size < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(yt, ys)
    return float(np.max(tpr[fpr <= max_fpr]))


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    predict_seconds: float,
    max_fpr: float = 0.01,
) -> dict[str, float]:
    """Compute PR-AUC, prediction speed (s/1k), Recall@FPR, and ROC-AUC."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score, dtype=float)
    n_rows = int(yt.size)
    speed = (float(predict_seconds) / n_rows * 1000.0) if n_rows > 0 else float("nan")
    recall_key = "recall_at_1pct_fpr" if max_fpr == 0.01 else f"recall_at_{max_fpr:g}_fpr"

    if n_rows == 0 or np.unique(yt).size < 2:
        return {"pr_auc": float("nan"), "speed_s_per_1k": speed, recall_key: float("nan"), "roc_auc": float("nan")}

    return {
        "pr_auc": float(average_precision_score(yt, ys)),
        "speed_s_per_1k": speed,
        recall_key: recall_at_fpr(yt, ys, max_fpr=max_fpr),
        "roc_auc": float(roc_auc_score(yt, ys)),
    }


def plot_crossover_chart(
    results_df: pd.DataFrame,
    output_path: str | Path,
    block_order: list[str] | None = None,
    title: str = "PR-AUC by training window across test splits",
) -> Path:
    """Save a multi-panel PR-AUC line chart across test windows."""
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    test_windows = list(pd.unique(results_df["test_window"]))
    blocks = block_order or list(pd.unique(results_df["block"]))
    block_pos = {b: i for i, b in enumerate(blocks)}
    models = list(pd.unique(results_df["model"]))

    fig, axes = plt.subplots(1, len(test_windows), figsize=(4.8 * len(test_windows), 4.4), sharey=True)
    if len(test_windows) == 1:
        axes = [axes]

    finite_scores = results_df["pr_auc"].dropna()
    if not finite_scores.empty:
        y_min, y_max = float(finite_scores.min()), float(finite_scores.max())
        pad = max((y_max - y_min) * 0.12, 0.02)
        y_lim = (max(0.0, y_min - pad), min(1.0, y_max + pad))
    else:
        y_lim = (0.0, 1.0)

    legend_entries: dict[str, object] = {}
    for ax, test_win in zip(axes, test_windows):
        sub = results_df[results_df["test_window"] == test_win]
        for model in models:
            msub = sub[sub["model"] == model]
            if msub.empty:
                continue
            order = msub["block"].map(block_pos).argsort()
            msub = msub.iloc[order]
            label = f"{model} ({msub['device'].iloc[0]})"
            (line,) = ax.plot(msub["block"].map(block_pos), msub["pr_auc"], label=label, marker="o", linewidth=2.2)
            legend_entries.setdefault(label, line)

        ax.set_title(test_win, fontsize=12, fontweight="bold")
        ax.set_xticks(range(len(blocks)))
        ax.set_xticklabels(blocks)
        ax.set_xlabel("Training window")
        ax.set_ylim(*y_lim)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("PR-AUC")
    fig.legend(legend_entries.values(), legend_entries.keys(), loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=len(legend_entries), frameon=False)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.85])
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
