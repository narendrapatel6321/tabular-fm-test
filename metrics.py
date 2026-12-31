"""Assumption-free evaluation metrics and plain Markdown table formatting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.01) -> float:
    """Return the highest fraud recall achievable with false positive rate <= max_fpr."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score, dtype=float)
    if yt.size == 0 or np.unique(yt).size < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(yt, ys)
    valid = fpr <= max_fpr
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def evaluate_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    predict_seconds: float,
    max_fpr: float = 0.01,
) -> dict[str, float]:
    """Compute primary evaluation metrics (PR-AUC, speed) and secondary metrics."""
    yt = np.asarray(y_true)
    ys = np.asarray(y_score, dtype=float)
    n_rows = int(yt.size)
    speed = (float(predict_seconds) / n_rows * 1000.0) if n_rows > 0 else float("nan")

    if n_rows == 0 or np.unique(yt).size < 2:
        return {
            "pr_auc": float("nan"),
            "speed_s_per_1k": speed,
            "recall_at_1pct_fpr": float("nan"),
            "roc_auc": float("nan"),
        }

    return {
        "pr_auc": float(average_precision_score(yt, ys)),
        "speed_s_per_1k": speed,
        "recall_at_1pct_fpr": recall_at_fpr(yt, ys, max_fpr=max_fpr),
        "roc_auc": float(roc_auc_score(yt, ys)),
    }


def format_readme_table(results_df: pd.DataFrame) -> str:
    """Render evaluation results as a Markdown summary table."""
    header = (
        "| Block | Model | Test Window | Device | Train Rows | PR-AUC | Speed (s/1k) | "
        "Recall @ 1% FPR | ROC-AUC (footnote) | Notes |\n"
        "|---|---|---|---|---:|---:|---:|---:|---:|---|"
    )
    lines = [header]
    for _, row in results_df.iterrows():
        notes = "" if pd.isna(row.get("notes")) else str(row.get("notes"))
        lines.append(
            f"| {row['block']} | {row['model']} | {row['test_window']} | {row['device']} | "
            f"{int(row['n_train']):,} | {float(row['pr_auc']):.4f} | {float(row['speed_s_per_1k']):.3f} | "
            f"{float(row['recall_at_1pct_fpr']):.4f} | {float(row['roc_auc']):.4f} | {notes} |"
        )
    return "\n".join(lines)
