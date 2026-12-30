"""Fast CPU-only tests for simple_benchmark (no GPU or libomp needed)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _make_synthetic_ieee(n_days: int = 183, rows_per_day: int = 4, seed: int = 7) -> pd.DataFrame:
    """Create a small, realistic IEEE-CIS-like DataFrame for unit tests."""
    rng = np.random.default_rng(seed)
    total = n_days * rows_per_day
    days = np.repeat(np.arange(1, n_days + 1), rows_per_day)
    offsets = rng.integers(0, 86400, size=total)
    # Include a few duplicate timestamps deliberately.
    if total >= 6:
        offsets[1] = offsets[0]
        days[1] = days[0]

    tx_dt = days * 86400 + offsets
    y = (rng.random(total) < 0.08).astype(int)
    if y.sum() < 5:
        y[:5] = 1

    card1 = rng.choice([1001, 1002, 1003, 1004, 1005], size=total)
    addr1 = rng.choice([100.0, 200.0, 300.0, np.nan], size=total)
    d1 = rng.integers(0, 60, size=total).astype(float)
    d1[rng.random(total) < 0.1] = np.nan
    d15 = rng.integers(0, 90, size=total).astype(float)
    c13 = rng.integers(0, 20, size=total).astype(float)
    amt = rng.lognormal(mean=4.0, sigma=0.8, size=total).round(2)

    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, total + 1),
            "isFraud": y,
            "TransactionDT": tx_dt,
            "TransactionAmt": amt,
            "ProductCD": rng.choice(["W", "H", "C", "S"], size=total),
            "card1": card1,
            "card2": rng.choice([111.0, 222.0, np.nan], size=total),
            "card4": rng.choice(["visa", "mastercard", np.nan], size=total),
            "card6": rng.choice(["debit", "credit", np.nan], size=total),
            "addr1": addr1,
            "addr2": rng.choice([87.0, 96.0, np.nan], size=total),
            "dist1": rng.choice([1.0, 5.0, 20.0, np.nan], size=total),
            "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "rare1.net", np.nan], size=total),
            "R_emaildomain": rng.choice(["gmail.com", "rare2.net", np.nan], size=total),
            "C1": rng.integers(0, 10, size=total).astype(float),
            "C13": c13,
            "C14": rng.integers(0, 10, size=total).astype(float),
            "D1": d1,
            "D10": rng.integers(0, 40, size=total).astype(float),
            "D15": d15,
            "M4": rng.choice(["M0", "M1", "M2", np.nan], size=total),
            "M6": rng.choice(["T", "F", np.nan], size=total),
            "id_30": rng.choice(["Windows 10", "iOS 11", "tinyOS", np.nan], size=total),
            "id_31": rng.choice(["chrome 63", "safari 11", "tinyBrowser", np.nan], size=total),
            "DeviceInfo": rng.choice(["Windows", "iOS Device", "rarePhone", np.nan], size=total),
            "V258": rng.normal(size=total),
            "V70": rng.normal(size=total),
        }
    )
    # Shuffle rows to ensure ordering is never assumed.
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Task 1: Splits & intact growing blocks
# ---------------------------------------------------------------------------


def test_layout_a_splits_strict_day_order_and_unsorted_input():
    from simple_benchmark.splits import make_layout_a_splits

    df = _make_synthetic_ieee(n_days=183, rows_per_day=3)
    splits = make_layout_a_splits(df, train_days=78, val_days=14, test_days=30, dt_col="TransactionDT")

    assert list(splits.tests.keys()) == ["Test 1", "Test 2", "Test 3"]
    all_parts = [splits.train, splits.val, splits.tests["Test 1"], splits.tests["Test 2"], splits.tests["Test 3"]]
    assert all(len(part) > 0 for part in all_parts)
    assert sum(len(part) for part in all_parts) == len(df)

    days = [part["TransactionDT"].astype("int64") // 86400 for part in all_parts]
    for earlier, later in zip(days, days[1:]):
        assert int(earlier.max()) < int(later.min())

    assert int(days[0].max() - days[0].min()) + 1 == 78
    assert int(days[1].max() - days[1].min()) + 1 == 14
    assert int(days[2].max() - days[2].min()) + 1 == 30
    assert int(days[3].max() - days[3].min()) + 1 == 30
    assert int(days[4].max() - days[4].min()) + 1 == 31


def test_layout_a_splits_raises_on_too_short_data():
    from simple_benchmark.splits import make_layout_a_splits

    df = _make_synthetic_ieee(n_days=50, rows_per_day=2)
    with pytest.raises(ValueError, match="days"):
        make_layout_a_splits(df, train_days=78, val_days=14, test_days=30, dt_col="TransactionDT")


def test_make_train_blocks_intact_and_right_aligned():
    from simple_benchmark.splits import make_layout_a_splits, make_train_blocks

    df = _make_synthetic_ieee(n_days=183, rows_per_day=3)
    splits = make_layout_a_splits(df, train_days=78, val_days=14, test_days=30, dt_col="TransactionDT")
    specs = [("1w", 7), ("2w", 14), ("1m", 30), ("full", None)]
    blocks = make_train_blocks(splits.train, block_specs=specs, dt_col="TransactionDT")

    assert [name for name, _ in blocks] == ["1w", "2w", "1m", "full"]
    train_max_day = int((splits.train["TransactionDT"].astype("int64") // 86400).max())

    expected_days = {"1w": 7, "2w": 14, "1m": 30, "full": 78}
    prev_ids: set[int] = set()
    for name, block_df in blocks:
        block_days = block_df["TransactionDT"].astype("int64") // 86400
        assert int(block_days.max()) == train_max_day
        assert int(block_days.max() - block_days.min()) + 1 == expected_days[name]
        # Every single day inside the intact block is present (no gaps).
        assert block_days.nunique() == expected_days[name]
        ids = set(block_df["TransactionID"].tolist())
        assert prev_ids.issubset(ids)
        prev_ids = ids


def test_summarize_splits_reports_rows_days_fraud_rate():
    from simple_benchmark.splits import make_layout_a_splits, summarize_splits

    df = _make_synthetic_ieee(n_days=183, rows_per_day=3)
    splits = make_layout_a_splits(df, train_days=78, val_days=14, test_days=30, dt_col="TransactionDT")
    summary = summarize_splits(splits, target_col="isFraud")

    assert list(summary.columns) == ["split", "rows", "start_day", "end_day", "n_days", "fraud_rate"]
    assert list(summary["split"]) == ["Train", "Val", "Test 1", "Test 2", "Test 3"]
    assert int(summary["rows"].sum()) == len(df)
    assert math.isclose(
        float(summary.loc[summary["split"] == "Train", "fraud_rate"].iloc[0]),
        float(splits.train["isFraud"].mean()),
    )


# ---------------------------------------------------------------------------
# Task 2: Leakage-free Features B pipeline
# ---------------------------------------------------------------------------


def test_select_v_columns_groups_by_nan_and_prunes_duplicates():
    from simple_benchmark.features import select_v_columns

    rng = np.random.default_rng(1)
    n = 120
    base = rng.integers(0, 5, size=n).astype(float)
    v1 = base.copy()
    v2 = base * 2.0 + rng.normal(0, 1e-6, size=n)  # higher nunique, corr ~ 1.0
    v1[0:10] = np.nan
    v2[0:10] = np.nan
    v3 = np.full(n, np.nan)
    v4 = np.ones(n)
    v5 = rng.normal(size=n)

    df = pd.DataFrame({"V1": v1, "V2": v2, "V3": v3, "V4": v4, "V5": v5})
    kept = select_v_columns(df, corr_threshold=0.85, max_nan_frac=0.95)

    assert "V3" not in kept
    assert "V4" not in kept
    assert "V5" in kept
    assert len([c for c in ("V1", "V2") if c in kept]) == 1
    assert "V2" in kept  # higher unique count wins tie-break


def test_build_features_drops_forbidden_columns():
    from simple_benchmark.features import build_features
    from simple_benchmark.splits import make_layout_a_splits

    df = _make_synthetic_ieee(n_days=183, rows_per_day=4)
    splits = make_layout_a_splits(df, train_days=78, val_days=14, test_days=30)
    bundle = build_features(splits.train, splits.val, splits.tests, rare_min_count=3)

    forbidden = {"TransactionDT", "tx_day", "uid", "isFraud", "TransactionID"}
    for frame in [bundle.X_train, bundle.X_val, *bundle.X_tests.values()]:
        assert forbidden.isdisjoint(set(frame.columns))
        assert list(frame.columns) == list(bundle.X_train.columns)


def test_build_features_no_leakage_from_val_or_test():
    from simple_benchmark.features import build_features
    from simple_benchmark.splits import make_layout_a_splits

    df = _make_synthetic_ieee(n_days=183, rows_per_day=4)
    splits = make_layout_a_splits(df, train_days=78, val_days=14, test_days=30)
    base_bundle = build_features(splits.train, splits.val, splits.tests, rare_min_count=3)

    # Perturb Test 1 aggressively (huge amounts, unseen categories, repeated existing uid rows).
    dirty_test1 = splits.tests["Test 1"].copy()
    dirty_test1["TransactionAmt"] = 1e9
    dirty_test1["card1"] = 999999
    dirty_test1["P_emaildomain"] = "brandnew.evil"
    dirty_test1 = pd.concat([dirty_test1, dirty_test1.iloc[:20]], ignore_index=True)
    dirty_tests = dict(splits.tests)
    dirty_tests["Test 1"] = dirty_test1

    dirty_bundle = build_features(splits.train, splits.val, dirty_tests, rare_min_count=3)
    pd.testing.assert_frame_equal(base_bundle.X_train, dirty_bundle.X_train)
    pd.testing.assert_frame_equal(base_bundle.X_val, dirty_bundle.X_val)

    # Perturb Val aggressively; X_train must remain identical.
    dirty_val = splits.val.copy()
    dirty_val["TransactionAmt"] = 1e9
    dirty_val["P_emaildomain"] = "valonly.evil"
    dirty_val_bundle = build_features(splits.train, dirty_val, splits.tests, rare_min_count=3)
    pd.testing.assert_frame_equal(base_bundle.X_train, dirty_val_bundle.X_train)


def test_build_features_handles_unseen_categories_and_uids():
    from simple_benchmark.features import build_features
    from simple_benchmark.splits import make_layout_a_splits

    df = _make_synthetic_ieee(n_days=183, rows_per_day=4)
    splits = make_layout_a_splits(df, train_days=78, val_days=14, test_days=30)

    test1 = splits.tests["Test 1"].copy()
    test1["card1"] = 888888
    test1["addr1"] = 777.0
    test1["id_30"] = "FutureOS 99"
    test1["DeviceInfo"] = "QuantumPhone"
    test1["P_emaildomain"] = "newdomain.example"
    tests = dict(splits.tests)
    tests["Test 1"] = test1

    bundle = build_features(splits.train, splits.val, tests, rare_min_count=3)
    xt1 = bundle.X_tests["Test 1"]
    assert (xt1["id_30"].astype(str) == "Other").all()
    assert (xt1["DeviceInfo"].astype(str) == "Other").all()
    assert (xt1["P_emaildomain"].astype(str) == "Other").all()
    assert (xt1["card1_freq"] == 0).all()
    assert (xt1["uid_freq"] == 0).all()
    assert not np.isinf(xt1[bundle.num_cols].to_numpy(dtype=float)).any()


def test_build_features_handles_tiny_constant_or_all_nan_block():
    from simple_benchmark.features import build_features
    from simple_benchmark.splits import make_layout_a_splits

    df = _make_synthetic_ieee(n_days=183, rows_per_day=4)
    splits = make_layout_a_splits(df, train_days=78, val_days=14, test_days=30)
    tiny_train = splits.train.tail(20).copy()
    tiny_train["D15"] = np.nan
    tiny_train["V70"] = np.nan
    tiny_train["V258"] = 3.14

    bundle = build_features(tiny_train, splits.val, splits.tests, v_keep=["V70", "V258"], rare_min_count=2)
    assert list(bundle.X_train.columns) == list(bundle.X_val.columns)
    for frame in [bundle.X_train, bundle.X_val, *bundle.X_tests.values()]:
        assert not np.isinf(frame[bundle.num_cols].to_numpy(dtype=float)).any()


def test_build_features_normalizes_d_columns_and_adds_expected_signals():
    from simple_benchmark.features import build_features
    from simple_benchmark.splits import make_layout_a_splits

    df = _make_synthetic_ieee(n_days=183, rows_per_day=4)
    splits = make_layout_a_splits(df, train_days=78, val_days=14, test_days=30)
    bundle = build_features(splits.train, splits.val, splits.tests, rare_min_count=3)

    expected_cols = {
        "TransactionAmt_log1p",
        "TransactionAmt_cents",
        "tx_hour",
        "tx_dow",
        "D1n",
        "D10n",
        "D15n",
        "has_identity",
        "n_missing",
        "card1_freq",
        "uid_freq",
        "uid_amt_mean",
        "uid_amt_std",
        "uid_amt_ratio",
        "uid_d15n_mean",
        "uid_c13_mean",
    }
    assert expected_cols.issubset(set(bundle.X_train.columns))
    assert "D1" not in bundle.X_train.columns
    assert "D15" not in bundle.X_train.columns

    # Spot-check D1n formula on a non-NaN row.
    valid = splits.train["D1"].notna()
    idx = valid[valid].index[0]
    tx_day = int(splits.train.loc[idx, "TransactionDT"]) // 86400
    expected_d1n = tx_day - float(splits.train.loc[idx, "D1"])
    assert math.isclose(float(bundle.X_train.loc[idx, "D1n"]), expected_d1n)


# ---------------------------------------------------------------------------
# Task 3: Swappable model registry & adapters
# ---------------------------------------------------------------------------


def test_registry_contains_four_locked_models_and_allows_swap():
    from simple_benchmark.models import MODEL_REGISTRY, build_models, register_model

    assert list(MODEL_REGISTRY.keys()) == ["Logistic", "XGBoost", "LightGBM", "TabICLv2"]

    class DummySwapAdapter:
        name = "DummySwap"
        device = "CPU"
        notes = "test adapter"

        def fit(self, X_train, y_train, X_val, y_val, num_cols, cat_cols, low_card_cat_cols):
            self._p = float(np.mean(y_train))
            return self

        def predict_proba(self, X):
            return np.full(len(X), self._p, dtype=float)

    register_model("DummySwap", DummySwapAdapter)
    try:
        adapters = build_models(["DummySwap"])
        assert len(adapters) == 1
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        y = np.array([0, 1, 0])
        adapters[0].fit(X, y, X, y, ["a"], [], [])
        preds = adapters[0].predict_proba(X)
        assert preds.shape == (3,)
        assert np.all((preds >= 0.0) & (preds <= 1.0))
    finally:
        MODEL_REGISTRY.pop("DummySwap", None)


def test_logistic_adapter_handles_nan_unseen_cats_and_all_nan_col():
    from simple_benchmark.features import build_features
    from simple_benchmark.models import LogisticBaselineAdapter
    from simple_benchmark.splits import make_layout_a_splits

    df = _make_synthetic_ieee(n_days=183, rows_per_day=4)
    splits = make_layout_a_splits(df, train_days=78, val_days=14, test_days=30)
    train_df = splits.train.copy()
    train_df["V70"] = np.nan
    test1 = splits.tests["Test 1"].copy()
    test1["ProductCD"] = "UNSEEN"
    test1["P_emaildomain"] = "new.example"
    tests = dict(splits.tests)
    tests["Test 1"] = test1

    bundle = build_features(train_df, splits.val, tests, v_keep=["V70", "V258"], rare_min_count=3)
    adapter = LogisticBaselineAdapter(C=1.0, max_iter=500, random_state=42)
    adapter.fit(
        bundle.X_train,
        splits.train["isFraud"].to_numpy(),
        bundle.X_val,
        splits.val["isFraud"].to_numpy(),
        bundle.num_cols,
        bundle.cat_cols,
        bundle.low_card_cat_cols,
    )
    preds = adapter.predict_proba(bundle.X_tests["Test 1"])
    assert adapter.device == "CPU"
    assert preds.shape == (len(test1),)
    assert np.isfinite(preds).all()
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_tabicl_adapter_notes_record_colab_knobs():
    from simple_benchmark.models import TabICLv2Adapter

    adapter = TabICLv2Adapter(batch_size=4, offload="cpu", device="GPU", random_state=42)
    assert adapter.device == "GPU"
    assert "batch_size=4" in adapter.notes
    assert "offload=cpu" in adapter.notes


# ---------------------------------------------------------------------------
# Task 4: Assumption-free metrics & LinkedIn chart
# ---------------------------------------------------------------------------


def test_evaluate_predictions_perfect_and_speed():
    from simple_benchmark.metrics import evaluate_predictions

    y_true = np.array([0] * 180 + [1] * 20)
    y_score = np.linspace(0.0, 1.0, 200)
    out = evaluate_predictions(y_true, y_score, predict_seconds=0.5, max_fpr=0.01)

    assert math.isclose(out["pr_auc"], 1.0)
    assert math.isclose(out["recall_at_1pct_fpr"], 1.0)
    assert math.isclose(out["roc_auc"], 1.0)
    assert math.isclose(out["speed_s_per_1k"], 2.5)


def test_metrics_single_class_returns_nan():
    from simple_benchmark.metrics import evaluate_predictions

    y_true = np.zeros(50, dtype=int)
    y_score = np.linspace(0.0, 1.0, 50)
    out = evaluate_predictions(y_true, y_score, predict_seconds=0.1, max_fpr=0.01)

    assert math.isnan(out["pr_auc"])
    assert math.isnan(out["recall_at_1pct_fpr"])
    assert math.isnan(out["roc_auc"])
    assert math.isclose(out["speed_s_per_1k"], 2.0)


def test_recall_at_fpr_respects_bound_with_tied_scores():
    from simple_benchmark.metrics import recall_at_fpr

    # 100 negatives, 10 positives; top 4 positives scored 0.9, rest tied at 0.2.
    y_true = np.array([0] * 100 + [1] * 10)
    y_score = np.array([0.2] * 98 + [0.9, 0.9] + [0.2] * 6 + [0.9] * 4)
    # At threshold 0.9: FP=2/100=0.02 (>0.01), so must drop to stricter point (0.0 recall).
    assert math.isclose(recall_at_fpr(y_true, y_score, max_fpr=0.01), 0.0)
    # At max_fpr=0.02: FP=2/100=0.02 catches 4/10=0.4.
    assert math.isclose(recall_at_fpr(y_true, y_score, max_fpr=0.02), 0.4)


def test_format_readme_table_contains_expected_headers_and_no_top2_or_vdr():
    from simple_benchmark.metrics import format_readme_table

    results = pd.DataFrame(
        [
            {
                "block": "1w",
                "model": "XGBoost",
                "test_window": "Test 1",
                "device": "CPU",
                "n_train": 20000,
                "n_test": 95000,
                "pr_auc": 0.44,
                "speed_s_per_1k": 0.22,
                "recall_at_1pct_fpr": 0.35,
                "roc_auc": 0.89,
                "notes": "best_iter=120",
            }
        ]
    )
    md = format_readme_table(results)
    assert "PR-AUC" in md
    assert "Speed (s/1k)" in md
    assert "Recall @ 1% FPR" in md
    assert "ROC-AUC" in md
    assert "Top 2%" not in md
    assert "VDR" not in md


def test_plot_crossover_chart_writes_png(tmp_path: Path):
    from simple_benchmark.plotting import plot_crossover_chart

    rows = []
    for t_idx, test_win in enumerate(["Test 1", "Test 2", "Test 3"]):
        for b_idx, block in enumerate(["1w", "2w", "1m", "full"]):
            for model, device, base, spd in [
                ("Logistic", "CPU", 0.30, 0.05),
                ("XGBoost", "CPU", 0.42 + 0.04 * b_idx, 0.20),
                ("LightGBM", "CPU", 0.41 + 0.04 * b_idx, 0.16),
                ("TabICLv2", "GPU", 0.45 + 0.025 * b_idx, 12.0),
            ]:
                rows.append(
                    {
                        "block": block,
                        "model": model,
                        "test_window": test_win,
                        "device": device,
                        "n_train": 20000 * (b_idx + 1),
                        "n_test": 95000,
                        "pr_auc": base - 0.015 * t_idx,
                        "speed_s_per_1k": spd,
                        "recall_at_1pct_fpr": 0.3,
                        "roc_auc": 0.88,
                        "notes": "",
                    }
                )
    out_path = tmp_path / "crossover_chart.png"
    saved = plot_crossover_chart(pd.DataFrame(rows), out_path, block_order=["1w", "2w", "1m", "full"])
    assert saved == out_path
    assert out_path.exists()
    assert out_path.stat().st_size > 10_000


def test_format_readme_table_sanitizes_nan_notes():
    from simple_benchmark.metrics import format_readme_table

    results = pd.DataFrame(
        [
            {
                "block": "1w",
                "model": "Logistic",
                "test_window": "Test 1",
                "device": "CPU",
                "n_train": 20000,
                "n_test": 95000,
                "pr_auc": 0.30,
                "speed_s_per_1k": 0.05,
                "recall_at_1pct_fpr": 0.20,
                "roc_auc": 0.80,
                "notes": float("nan"),
            }
        ]
    )
    md = format_readme_table(results)
    assert "| nan |" not in md
