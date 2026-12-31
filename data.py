"""Chronological Layout A splits and leakage-free Features B pipeline.

Every cross-row statistic (rare-category map, frequency map, proxy UID
aggregation, categorical vocabulary, and unsupervised column pruning) is fit
strictly inside the passed training block. Raw TransactionDT, internal tx_day,
and raw proxy uid are always dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Chronological Layout A splits and intact growing training blocks
# ---------------------------------------------------------------------------


@dataclass
class TimeSplits:
    """Five non-overlapping chronological slices: Train | Val | Test 1..3."""

    train: pd.DataFrame
    val: pd.DataFrame
    tests: dict[str, pd.DataFrame]
    day_bounds: dict[str, tuple[int, int]]


def _integer_days(df: pd.DataFrame, dt_col: str) -> pd.Series:
    return df[dt_col].astype("int64") // 86400


def make_layout_a_splits(
    df: pd.DataFrame,
    train_days: int = 78,
    val_days: int = 14,
    test_days: int = 30,
    dt_col: str = "TransactionDT",
) -> TimeSplits:
    """Split a transaction table into strict integer-day windows.

    Layout A: Train | Val | Test 1 | Test 2 | Test 3 (remainder).
    """
    if train_days <= 0 or val_days <= 0 or test_days <= 0:
        raise ValueError("train_days, val_days, and test_days must all be positive integers.")

    sort_cols = [dt_col, "TransactionID"] if "TransactionID" in df.columns else [dt_col]
    ordered = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    days = _integer_days(ordered, dt_col)

    min_day = int(days.min())
    max_day = int(days.max())
    total_days = max_day - min_day + 1
    needed_days = train_days + val_days + 2 * test_days + 1
    if total_days < needed_days:
        raise ValueError(
            f"Dataset spans {total_days} days, need at least {needed_days} days "
            f"for train_days={train_days}, val_days={val_days}, test_days={test_days}."
        )

    train_end = min_day + train_days
    val_end = train_end + val_days
    test1_end = val_end + test_days
    test2_end = test1_end + test_days

    raw_ranges = {
        "Train": (min_day, train_end),
        "Val": (train_end, val_end),
        "Test 1": (val_end, test1_end),
        "Test 2": (test1_end, test2_end),
        "Test 3": (test2_end, max_day + 1),
    }

    parts: dict[str, pd.DataFrame] = {}
    bounds: dict[str, tuple[int, int]] = {}
    for name, (start, end) in raw_ranges.items():
        mask = (days >= start) & (days < end)
        part = ordered.loc[mask].reset_index(drop=True)
        if part.empty:
            raise ValueError(f"Split '{name}' ({start}..{end - 1}) is empty. Adjust day widths.")
        parts[name] = part
        bounds[name] = (start, end - 1)

    return TimeSplits(
        train=parts["Train"],
        val=parts["Val"],
        tests={
            "Test 1": parts["Test 1"],
            "Test 2": parts["Test 2"],
            "Test 3": parts["Test 3"],
        },
        day_bounds=bounds,
    )


def make_train_blocks(
    train_df: pd.DataFrame,
    block_specs: list[tuple[str, int | None]] | None = None,
    dt_col: str = "TransactionDT",
) -> list[tuple[str, pd.DataFrame]]:
    """Build intact chronological blocks ending at train_df's last day."""
    specs = block_specs or [("1w", 7), ("2w", 14), ("1m", 30), ("full", None)]
    days = _integer_days(train_df, dt_col)
    max_day = int(days.max())

    blocks: list[tuple[str, pd.DataFrame]] = []
    for name, n_days in specs:
        if n_days is None:
            block = train_df.reset_index(drop=True)
        else:
            if n_days <= 0:
                raise ValueError(f"Block '{name}' must have positive days or None, got {n_days}.")
            start_day = max_day - n_days + 1
            block = train_df.loc[days >= start_day].reset_index(drop=True)
        if block.empty:
            raise ValueError(f"Training block '{name}' is empty.")
        blocks.append((name, block))
    return blocks


def summarize_splits(
    splits: TimeSplits,
    target_col: str = "isFraud",
    dt_col: str = "TransactionDT",
) -> pd.DataFrame:
    """Return a plain summary table with rows, day range, and fraud rate per split."""
    ordered = [("Train", splits.train), ("Val", splits.val), *splits.tests.items()]
    rows = []
    for name, part in ordered:
        days = _integer_days(part, dt_col)
        start_day = int(days.min())
        end_day = int(days.max())
        fraud_rate = float(part[target_col].mean()) if target_col in part.columns else float("nan")
        rows.append(
            {
                "split": name,
                "rows": len(part),
                "start_day": start_day,
                "end_day": end_day,
                "n_days": end_day - start_day + 1,
                "fraud_rate": fraud_rate,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Leakage-free Features B pipeline
# ---------------------------------------------------------------------------

# Consensus IEEE-CIS column groups.
# Optional missing columns are skipped cleanly so synthetic/subset tables work.
BASE_NUM_COLS: list[str] = ["TransactionAmt", "dist1", "dist2"]
BASE_CAT_COLS: list[str] = ["ProductCD", "card4", "card6"]
COUNT_COLS: list[str] = [f"C{i}" for i in range(1, 15)]
D_COLS: list[str] = [f"D{i}" for i in range(1, 16)]
MATCH_COLS: list[str] = [f"M{i}" for i in range(1, 10)]
HIGH_CARD_COLS: list[str] = ["card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain", "R_emaildomain"]
ID_CLEAN_COLS: list[str] = ["id_30", "id_31", "DeviceInfo", "P_emaildomain", "R_emaildomain"]
MISSING_FLAG_COLS: list[str] = ["dist1", "id_30", "DeviceInfo", "R_emaildomain"]

_FLOAT32_MAX = float(np.finfo(np.float32).max)


@dataclass
class FeatureBundle:
    """Prepared feature matrices sharing identical columns and fixed categories."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_tests: dict[str, pd.DataFrame]
    num_cols: list[str]
    cat_cols: list[str]
    low_card_cat_cols: list[str]
    v_cols_used: list[str]


def _present(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def _clean_text_series(s: pd.Series) -> pd.Series:
    out = s.astype("string").str.strip().str.lower()
    return out.fillna("Missing")


def _make_uid(df: pd.DataFrame, d1n: pd.Series | None) -> pd.Series:
    """Build internal client proxy key (never passed directly to models)."""
    parts: list[pd.Series] = []
    for col in ("card1", "addr1"):
        if col in df.columns:
            parts.append(df[col].astype("string").fillna("NA"))
    if d1n is not None:
        parts.append(d1n.round(0).astype("string").fillna("NA"))
    if not parts:
        return pd.Series("NA", index=df.index, dtype="string")
    uid = parts[0]
    for part in parts[1:]:
        uid = uid + "_" + part
    return uid


def select_v_columns(
    train_df: pd.DataFrame,
    corr_threshold: float = 0.70,
    max_nan_frac: float = 0.90,
    max_dominant_frac: float = 0.995,
) -> list[str]:
    """Prune redundant or dead anonymized V* columns using ONLY train_df.

    1. Drop columns with too many NaNs, constant values, or near-constant values.
    2. Compute pairwise |corr| across all surviving V* columns (not just exact
       matching NaN masks, so near-duplicates with minor missingness differences
       are still pruned).
    3. Greedily drop columns with |corr| > corr_threshold against a kept column,
       preferring lower NaN fraction, then higher nunique, then original order.
    """
    v_cols = [c for c in train_df.columns if c.startswith("V") and c[1:].isdigit()]
    if not v_cols:
        return []

    nan_frac_map: dict[str, float] = {}
    nunique_map: dict[str, int] = {}
    col_pos = {c: i for i, c in enumerate(v_cols)}
    candidates: list[str] = []

    for col in v_cols:
        series = train_df[col]
        nan_frac = float(series.isna().mean())
        if nan_frac > max_nan_frac:
            continue
        non_null = series.dropna()
        nunique = int(non_null.nunique())
        if nunique <= 1:
            continue
        dominant_frac = float(non_null.value_counts(normalize=True).iloc[0])
        if dominant_frac > max_dominant_frac:
            continue
        nan_frac_map[col] = nan_frac
        nunique_map[col] = nunique
        candidates.append(col)

    if len(candidates) <= 1:
        return candidates

    # Prefer cleaner (fewer NaNs), richer (higher nunique), then earlier columns.
    ordered = sorted(candidates, key=lambda c: (nan_frac_map[c], -nunique_map[c], col_pos[c]))
    corr_matrix = train_df[ordered].corr().abs().fillna(0.0)

    kept: list[str] = []
    for col in ordered:
        if all(float(corr_matrix.loc[col, prev]) <= corr_threshold for prev in kept):
            kept.append(col)

    return sorted(kept, key=lambda c: col_pos[c])


def _to_float32_safe(s: pd.Series) -> pd.Series:
    """Convert to numeric and downcast to float32 when finite values fit safely."""
    num = pd.to_numeric(s, errors="coerce")
    vals = num.to_numpy(dtype="float64", na_value=np.nan)
    finite = np.isfinite(vals)
    if finite.any() and float(np.abs(vals[finite]).max()) > _FLOAT32_MAX:
        return num
    return num.astype("float32")


def _finalize_frame(
    frame: pd.DataFrame,
    all_cols: list[str],
    num_col_set: set[str],
    cat_specs: dict[str, tuple[pd.Index, pd.CategoricalDtype]],
) -> pd.DataFrame:
    """Build final defragmented frame with fixed categories and no infinities."""
    final_cols: dict[str, pd.Series] = {}
    for col in all_cols:
        s = frame[col]
        if col in cat_specs:
            cats, cat_dtype = cat_specs[col]
            cleaned = s if s.dtype == "string" else s.astype("string")
            cleaned = cleaned.fillna("Missing")
            final_cols[col] = cleaned.where(cleaned.isin(cats), "Other").astype(cat_dtype)
        elif col in num_col_set and pd.api.types.is_float_dtype(s.dtype):
            vals = s.to_numpy(dtype="float64", na_value=np.nan)
            if np.isinf(vals).any():
                final_cols[col] = s.mask(np.isinf(vals), np.nan)
            else:
                final_cols[col] = s
        else:
            final_cols[col] = s
    return pd.DataFrame(final_cols, index=frame.index).reset_index(drop=True)


def _prepare_single_base(
    df: pd.DataFrame,
    v_cols: list[str],
    dt_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Row-level transforms only (zero cross-row information used)."""
    tx_dt = df[dt_col].astype("int64")
    tx_day = tx_dt // 86400

    cols: dict[str, pd.Series | np.ndarray] = {
        "tx_hour": ((tx_dt // 3600) % 24).astype("int8"),
        "tx_dow": (tx_day % 7).astype("int8"),
    }

    amt_raw: pd.Series | None = None
    for col in _present(df, BASE_NUM_COLS):
        if col == "TransactionAmt":
            amt_raw = pd.to_numeric(df[col], errors="coerce")
            cols[col] = _to_float32_safe(amt_raw)
        else:
            cols[col] = _to_float32_safe(df[col])

    if amt_raw is not None:
        cols["TransactionAmt_log1p"] = _to_float32_safe(np.log1p(amt_raw.clip(lower=0.0)))
        cols["TransactionAmt_cents"] = _to_float32_safe(np.round((amt_raw % 1.0) * 100.0))

    for col in _present(df, COUNT_COLS):
        cols[col] = _to_float32_safe(df[col])

    # Normalize D* time deltas so they represent fixed past dates, not drifting counters.
    tx_day_f = tx_day.astype("float64")
    for col in _present(df, D_COLS):
        cols[f"{col}n"] = _to_float32_safe(tx_day_f - pd.to_numeric(df[col], errors="coerce"))

    for col in _present(df, v_cols):
        cols[col] = _to_float32_safe(df[col])

    # Keep raw high-card numeric columns where useful; text columns cleaned below.
    for col in _present(df, HIGH_CARD_COLS):
        if col in ID_CLEAN_COLS:
            cols[col] = _clean_text_series(df[col])
        else:
            cols[col] = _to_float32_safe(df[col])

    for col in _present(df, ["id_30", "id_31", "DeviceInfo"]):
        cols[col] = _clean_text_series(df[col])

    for col in _present(df, BASE_CAT_COLS + MATCH_COLS):
        cols[col] = _clean_text_series(df[col])

    # Missingness flags (missing identity/device info often correlates with fraud).
    id_cols_present = [c for c in df.columns if c.startswith("id_") or c == "DeviceInfo"]
    if id_cols_present:
        cols["has_identity"] = df[id_cols_present].notna().any(axis=1).astype("int8")
    else:
        cols["has_identity"] = np.zeros(len(df), dtype=np.int8)

    kept_raw_cols = [c for c in df.columns if c not in {dt_col, "TransactionID", "isFraud"}]
    cols["n_missing"] = df[kept_raw_cols].isna().sum(axis=1).astype("int32")

    for col in _present(df, MISSING_FLAG_COLS):
        cols[f"{col}_isna"] = df[col].isna().astype("int8")

    out = pd.DataFrame(cols, index=df.index)
    d1n = out["D1n"] if "D1n" in out.columns else None
    uid = _make_uid(df, d1n)
    return out, uid


def select_unsupervised_columns(
    X_train: pd.DataFrame,
    max_nan_frac: float = 0.90,
    max_dominant_frac: float = 0.995,
    nan_exempt_cols: set[str] | None = None,
) -> list[str]:
    """Keep informative columns using ONLY X_train (no target, no model bias).

    Drops columns that are all-NaN, exceed max_nan_frac (unless exempted, e.g.
    sparse identity columns carrying fraud signal), are constant, or have a
    single non-missing value exceeding max_dominant_frac. Preserves column order.
    """
    exempt = set(ID_CLEAN_COLS) if nan_exempt_cols is None else set(nan_exempt_cols)
    kept: list[str] = []

    for col in X_train.columns:
        s = X_train[col]
        is_cat = isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s.dtype) or s.dtype == object
        if is_cat:
            as_str = s.astype("string")
            is_missing = as_str.isna() | (as_str == "Missing")
            nan_frac = float(is_missing.mean())
            if col not in exempt and nan_frac > max_nan_frac:
                continue
            valid = as_str.loc[~is_missing]
        else:
            nan_frac = float(s.isna().mean())
            if col not in exempt and nan_frac > max_nan_frac:
                continue
            valid = s.dropna()

        if valid.empty or int(valid.nunique()) <= 1:
            continue
        dominant_frac = float(valid.value_counts(normalize=True).iloc[0])
        if dominant_frac > max_dominant_frac:
            continue
        kept.append(col)

    return kept


def build_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_dfs: dict[str, pd.DataFrame],
    v_keep: list[str] | None = None,
    keep_cols: list[str] | None = None,
    prune_unsupervised: bool = True,
    corr_threshold: float = 0.70,
    max_nan_frac: float = 0.90,
    max_dominant_frac: float = 0.995,
    rare_min_count: int = 10,
    dt_col: str = "TransactionDT",
    target_col: str = "isFraud",
) -> FeatureBundle:
    """Build leakage-free Features B matrices for Train, Val, and Test windows."""
    v_cols = list(v_keep) if v_keep is not None else select_v_columns(
        train_df,
        corr_threshold=corr_threshold,
        max_nan_frac=max_nan_frac,
        max_dominant_frac=max_dominant_frac,
    )

    tr, tr_uid = _prepare_single_base(train_df, v_cols, dt_col)
    va, va_uid = _prepare_single_base(val_df, v_cols, dt_col)
    te_names = list(test_dfs.keys())
    te_pairs = {name: _prepare_single_base(test_dfs[name], v_cols, dt_col) for name in te_names}

    # 1. Rare-category grouping (fit strictly on train block).
    clean_text_cols = _present(tr, ID_CLEAN_COLS)
    for col in clean_text_cols:
        counts = tr[col].value_counts()
        common = set(counts[counts >= rare_min_count].index)
        common.add("Missing")
        tr[col] = tr[col].where(tr[col].isin(common), "Other")
        va[col] = va[col].where(va[col].isin(common), "Other")
        for t_df, _ in te_pairs.values():
            t_df[col] = t_df[col].where(t_df[col].isin(common), "Other")

    # Collect all newly derived columns in dicts to avoid DataFrame fragmentation.
    tr_new: dict[str, pd.Series] = {}
    va_new: dict[str, pd.Series] = {}
    te_new: dict[str, dict[str, pd.Series]] = {name: {} for name in te_names}

    # 2. Train-only frequency encoding for high-cardinality columns.
    high_card_present = _present(tr, HIGH_CARD_COLS)
    for col in high_card_present:
        freq_map = tr[col].value_counts(dropna=True)
        feat_name = f"{col}_freq"
        tr_new[feat_name] = tr[col].map(freq_map).fillna(0).astype("float32")
        va_new[feat_name] = va[col].map(freq_map).fillna(0).astype("float32")
        for name, (t_df, _) in te_pairs.items():
            te_new[name][feat_name] = t_df[col].map(freq_map).fillna(0).astype("float32")

    # 3. Train-only proxy UID aggregations (raw uid is never added to output).
    uid_freq_map = tr_uid.value_counts()
    tr_new["uid_freq"] = tr_uid.map(uid_freq_map).fillna(0).astype("float32")
    va_new["uid_freq"] = va_uid.map(uid_freq_map).fillna(0).astype("float32")
    for name, (_, t_uid) in te_pairs.items():
        te_new[name]["uid_freq"] = t_uid.map(uid_freq_map).fillna(0).astype("float32")

    agg_sources: list[tuple[str, str]] = [
        ("TransactionAmt", "amt"),
        ("D15n", "d15n"),
        ("C13", "c13"),
    ]
    for src_col, alias in agg_sources:
        if src_col not in tr.columns:
            continue
        grouped = tr[src_col].groupby(tr_uid)
        mean_map = grouped.mean()
        std_map = grouped.std()

        tr_new[f"uid_{alias}_mean"] = tr_uid.map(mean_map).astype("float32")
        tr_new[f"uid_{alias}_std"] = tr_uid.map(std_map).astype("float32")
        va_new[f"uid_{alias}_mean"] = va_uid.map(mean_map).astype("float32")
        va_new[f"uid_{alias}_std"] = va_uid.map(std_map).astype("float32")
        for name, (_, t_uid) in te_pairs.items():
            te_new[name][f"uid_{alias}_mean"] = t_uid.map(mean_map).astype("float32")
            te_new[name][f"uid_{alias}_std"] = t_uid.map(std_map).astype("float32")

        if src_col == "TransactionAmt":
            tr_denom = tr_new["uid_amt_mean"].replace(0.0, np.nan)
            tr_new["uid_amt_ratio"] = (tr["TransactionAmt"] / tr_denom).astype("float32")
            va_denom = va_new["uid_amt_mean"].replace(0.0, np.nan)
            va_new["uid_amt_ratio"] = (va["TransactionAmt"] / va_denom).astype("float32")
            for name, (t_df, _) in te_pairs.items():
                t_denom = te_new[name]["uid_amt_mean"].replace(0.0, np.nan)
                te_new[name]["uid_amt_ratio"] = (t_df["TransactionAmt"] / t_denom).astype("float32")

    # Release UID string series before assembling wide feature frames.
    te_frames = {name: t_df for name, (t_df, _) in te_pairs.items()}
    del tr_uid, va_uid, te_pairs

    tr = pd.concat([tr, pd.DataFrame(tr_new, index=tr.index)], axis=1)
    del tr_new
    va = pd.concat([va, pd.DataFrame(va_new, index=va.index)], axis=1)
    del va_new
    for name in te_names:
        te_frames[name] = pd.concat(
            [te_frames[name], pd.DataFrame(te_new.pop(name), index=te_frames[name].index)],
            axis=1,
        )
    del te_new

    # Determine column roles explicitly.
    low_card_cat_cols = _present(tr, BASE_CAT_COLS + MATCH_COLS)
    cat_cols = list(dict.fromkeys(low_card_cat_cols + clean_text_cols))
    forbidden = {dt_col, "tx_day", "uid", "TransactionID", target_col}
    all_cols = [c for c in tr.columns if c not in forbidden]
    num_cols = [c for c in all_cols if c not in cat_cols]
    num_col_set = set(num_cols)

    # Fix categorical vocabularies strictly from train_df (including "Other"/"Missing").
    cat_specs: dict[str, tuple[pd.Index, pd.CategoricalDtype]] = {}
    for col in cat_cols:
        s = tr[col] if tr[col].dtype == "string" else tr[col].astype("string")
        cats = pd.Index(s.fillna("Missing").unique())
        for fallback in ("Missing", "Other"):
            if fallback not in cats:
                cats = cats.append(pd.Index([fallback]))
        cat_specs[col] = (cats, pd.CategoricalDtype(categories=cats.tolist()))

    # Finalize one frame at a time and release raw intermediate copies immediately.
    tr_out = _finalize_frame(tr, all_cols, num_col_set, cat_specs)
    del tr
    va_out = _finalize_frame(va, all_cols, num_col_set, cat_specs)
    del va
    te_out = {
        name: _finalize_frame(te_frames.pop(name), all_cols, num_col_set, cat_specs)
        for name in te_names
    }
    del te_frames

    v_cols_used = [c for c in v_cols if c in all_cols]
    selected_cols: list[str] | None = None
    if keep_cols is not None:
        keep_set = set(keep_cols)
        selected_cols = [c for c in all_cols if c in keep_set]
    elif prune_unsupervised:
        selected_cols = select_unsupervised_columns(
            tr_out,
            max_nan_frac=max_nan_frac,
            max_dominant_frac=max_dominant_frac,
        )

    if selected_cols is not None:
        kept_set = set(selected_cols)
        tr_out = tr_out[selected_cols]
        va_out = va_out[selected_cols]
        te_out = {name: df[selected_cols] for name, df in te_out.items()}
        num_cols = [c for c in num_cols if c in kept_set]
        cat_cols = [c for c in cat_cols if c in kept_set]
        low_card_cat_cols = [c for c in low_card_cat_cols if c in kept_set]
        v_cols_used = [c for c in v_cols_used if c in kept_set]

    return FeatureBundle(
        X_train=tr_out,
        X_val=va_out,
        X_tests=te_out,
        num_cols=num_cols,
        cat_cols=cat_cols,
        low_card_cat_cols=low_card_cat_cols,
        v_cols_used=v_cols_used,
    )
