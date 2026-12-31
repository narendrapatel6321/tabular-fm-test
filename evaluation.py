"""Assumption-free evaluation metrics, Markdown table formatting, and crossover plotting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

# ---------------------------------------------------------------------------
# Metrics and Markdown reporting
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Crossover chart plotting
# ---------------------------------------------------------------------------

# Colorblind-friendly model palette.
_MODEL_STYLES: dict[str, dict[str, str]] = {
    "Logistic": {"color": "#7f7f7f", "marker": "s", "linestyle": "--"},
    "XGBoost": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    "LightGBM": {"color": "#2ca02c", "marker": "^", "linestyle": "-"},
    "TabPFN": {"color": "#d62728", "marker": "D", "linestyle": "-"},
}
_FALLBACK_COLORS = ["#9467bd", "#ff7f0e", "#8c564b", "#17becf"]


def _speed_summary_note(results_df: pd.DataFrame) -> str:
    """Format footer text comparing average prediction speed across models."""
    if "model" not in results_df.columns or "speed_s_per_1k" not in results_df.columns:
        return ""
    means = results_df.groupby(["model", "device"], as_index=False)["speed_s_per_1k"].mean()
    parts = [f"{r['model']} ({r['device']}): {r['speed_s_per_1k']:.2f}s/1k" for _, r in means.iterrows()]
    ratio_txt = ""
    xgb = means[means["model"] == "XGBoost"]
    fm = means[means["model"] == "TabPFN"]
    if not fm.empty and not xgb.empty and float(xgb["speed_s_per_1k"].iloc[0]) > 0:
        ratio = float(fm["speed_s_per_1k"].iloc[0]) / float(xgb["speed_s_per_1k"].iloc[0])
        fm_dev = str(fm["device"].iloc[0])
        ratio_txt = f"  |  TabPFN avg is ~{ratio:.0f}x slower than XGBoost ({fm_dev} vs CPU noted)"
    return "Avg prediction speed — " + "  ·  ".join(parts) + ratio_txt


def plot_crossover_chart(
    results_df: pd.DataFrame,
    output_path: str | Path,
    block_order: list[str] | None = None,
    title: str = "When Do Tabular Foundation Models Beat Standard ML?",
    subtitle: str = "PR-AUC as intact training history grows — tested on 3 separate future months (higher is better)",
) -> Path:
    """Save a multi-panel PR-AUC crossover plot across future test windows."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    test_windows = list(dict.fromkeys(results_df["test_window"].tolist()))
    if not test_windows:
        raise ValueError("results_df has no test_window rows to plot.")

    blocks = block_order or list(dict.fromkeys(results_df["block"].tolist()))
    block_pos = {b: i for i, b in enumerate(blocks)}
    models = list(dict.fromkeys(results_df["model"].tolist()))

    fig, axes = plt.subplots(1, len(test_windows), figsize=(4.8 * len(test_windows), 4.6), sharey=True)
    if len(test_windows) == 1:
        axes = [axes]

    y_min = float(results_df["pr_auc"].min())
    y_max = float(results_df["pr_auc"].max())
    pad = max((y_max - y_min) * 0.12, 0.02)

    for ax, test_win in zip(axes, test_windows):
        sub = results_df[results_df["test_window"] == test_win]
        for idx, model in enumerate(models):
            msub = sub[sub["model"] == model].copy()
            if msub.empty:
                continue
            msub["_x"] = msub["block"].map(block_pos)
            msub = msub.sort_values("_x")
            device = str(msub["device"].iloc[0])
            style = _MODEL_STYLES.get(
                model,
                {"color": _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)], "marker": "o", "linestyle": "-"},
            )
            ax.plot(
                msub["_x"],
                msub["pr_auc"],
                label=f"{model} ({device})",
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.3,
                markersize=6.5,
            )

        ax.set_title(test_win, fontsize=12, fontweight="bold", pad=8)
        ax.set_xticks(range(len(blocks)))
        ax.set_xticklabels(blocks, fontsize=10)
        ax.set_xlabel("Intact training window", fontsize=10)
        ax.set_ylim(max(0.0, y_min - pad), min(1.0, y_max + pad))
        ax.grid(axis="y", linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("PR-AUC (fraud-catching score)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.87), ncol=len(models), frameon=False, fontsize=9.5)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    fig.text(0.5, 0.92, subtitle, ha="center", fontsize=10, color="#444444")

    note = _speed_summary_note(results_df)
    if note:
        fig.text(0.5, 0.015, note, ha="center", fontsize=8.5, color="#555555")

    fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.84])
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
