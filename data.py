"""Chronological time splits and leakage-free feature engineering.

Cross-row statistics (rare-category maps, frequency maps, proxy UID
aggregations, categorical vocabularies, and unsupervised column pruning) are fit
strictly inside the passed training block. Raw TransactionDT and proxy uid are
always dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TimeSplits:
    """Five non-overlapping chronological slices: Train | Val | Test 1..3."""

    train: pd.DataFrame
    val: pd.DataFrame
    tests: dict[str, pd.DataFrame]


def make_time_splits(
    df: pd.DataFrame,
    train_days: int = 78,
    val_days: int = 14,
    test_days: int = 30,
    dt_col: str = "TransactionDT",
) -> TimeSplits:
    """Split a table into non-overlapping integer-day Train | Val | Test 1..3 slices."""
    if train_days <= 0 or val_days <= 0 or test_days <= 0:
        raise ValueError("train_days, val_days, and test_days must all be positive integers.")

    sort_cols = [dt_col, "TransactionID"] if "TransactionID" in df.columns else [dt_col]
    ordered = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    days = ordered[dt_col].astype("int64") // 86400

    min_day, max_day = int(days.min()), int(days.max())
    total_days = max_day - min_day + 1
    needed_days = train_days + val_days + 2 * test_days + 1
    if total_days < needed_days:
        raise ValueError(
            f"Dataset spans {total_days} days, need at least {needed_days} days "
            f"for train_days={train_days}, val_days={val_days}, test_days={test_days}."
        )

    t_end = min_day + train_days
    v_end = t_end + val_days
    t1_end = v_end + test_days
    t2_end = t1_end + test_days
    bounds = [
        ("Train", min_day, t_end),
        ("Val", t_end, v_end),
        ("Test 1", v_end, t1_end),
        ("Test 2", t1_end, t2_end),
        ("Test 3", t2_end, max_day + 1),
    ]

    parts: dict[str, pd.DataFrame] = {}
    for name, start, end in bounds:
        part = ordered.loc[(days >= start) & (days < end)].reset_index(drop=True)
        if part.empty:
            raise ValueError(f"Split '{name}' ({start}..{end - 1}) is empty. Adjust day widths.")
        parts[name] = part

    return TimeSplits(
        train=parts["Train"],
        val=parts["Val"],
        tests={"Test 1": parts["Test 1"], "Test 2": parts["Test 2"], "Test 3": parts["Test 3"]},
    )


BASE_NUM_COLS: list[str] = ["TransactionAmt", "dist1", "dist2"]
BASE_CAT_COLS: list[str] = ["ProductCD", "card4", "card6"]
COUNT_COLS: list[str] = [f"C{i}" for i in range(1, 15)]
D_COLS: list[str] = [f"D{i}" for i in range(1, 16)]
MATCH_COLS: list[str] = [f"M{i}" for i in range(1, 10)]
HIGH_CARD_COLS: list[str] = ["card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain", "R_emaildomain"]
ID_CLEAN_COLS: list[str] = ["id_30", "id_31", "DeviceInfo", "P_emaildomain", "R_emaildomain"]
HIGH_CARD_NUM_COLS: list[str] = [c for c in HIGH_CARD_COLS if c not in ID_CLEAN_COLS]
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


def _present(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def _clean_text_series(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower().fillna("Missing")


def _make_uid(df: pd.DataFrame, d1n: pd.Series | None) -> pd.Series:
    """Build internal client proxy key (never passed directly to models)."""
    parts: list[pd.Series] = [
        df[col].astype("string").fillna("NA") for col in ("card1", "addr1") if col in df.columns
    ]
    if d1n is not None:
        parts.append(d1n.round(0).astype("string").fillna("NA"))
    if not parts:
        return pd.Series("NA", index=df.index, dtype="string")
    uid = parts[0]
    for part in parts[1:]:
        uid = uid + "_" + part
    return uid


def _passes_variance_filter(
    s: pd.Series,
    max_nan_frac: float,
    max_dominant_frac: float,
    check_nan: bool = True,
) -> tuple[bool, float, int]:
    """Return (keep, nan_frac, nunique) for numeric or string/categorical series."""
    is_cat = isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s.dtype) or s.dtype == object
    if is_cat:
        as_str = s.astype("string")
        is_missing = as_str.isna() | (as_str == "Missing")
        nan_frac = float(is_missing.mean())
        valid = as_str.loc[~is_missing]
    else:
        nan_frac = float(s.isna().mean())
        valid = s.dropna()

    if check_nan and nan_frac > max_nan_frac:
        return False, nan_frac, 0
    if valid.empty:
        return False, nan_frac, 0
    nunique = int(valid.nunique())
    if nunique <= 1:
        return False, nan_frac, nunique
    if float(valid.value_counts(normalize=True).iloc[0]) > max_dominant_frac:
        return False, nan_frac, nunique
    return True, nan_frac, nunique


def select_v_columns(
    train_df: pd.DataFrame,
    corr_threshold: float = 0.70,
    max_nan_frac: float = 0.90,
    max_dominant_frac: float = 0.995,
) -> list[str]:
    """Prune sparse, near-constant, and correlated V* columns using train_df only."""
    v_cols = [c for c in train_df.columns if c.startswith("V") and c[1:].isdigit()]
    if not v_cols:
        return []

    nan_frac_map: dict[str, float] = {}
    nunique_map: dict[str, int] = {}
    col_pos = {c: i for i, c in enumerate(v_cols)}
    candidates: list[str] = []

    for col in v_cols:
        keep, nan_frac, nunique = _passes_variance_filter(train_df[col], max_nan_frac, max_dominant_frac)
        if keep:
            nan_frac_map[col] = nan_frac
            nunique_map[col] = nunique
            candidates.append(col)

    if len(candidates) <= 1:
        return candidates

    # Prefer fewer NaNs, higher unique count, then original column order.
    ordered = sorted(candidates, key=lambda c: (nan_frac_map[c], -nunique_map[c], col_pos[c]))
    corr_matrix = train_df[ordered].corr().abs().fillna(0.0)

    kept: list[str] = []
    for col in ordered:
        if all(float(corr_matrix.loc[col, prev]) <= corr_threshold for prev in kept):
            kept.append(col)
    return sorted(kept, key=lambda c: col_pos[c])


def _to_float32_safe(s: pd.Series) -> pd.Series:
    """Convert to numeric, map +/-inf to NaN, and downcast to float32 when in range."""
    num = s if pd.api.types.is_numeric_dtype(s.dtype) else pd.to_numeric(s, errors="coerce")
    vals = num.to_numpy(dtype="float64", na_value=np.nan)
    if np.isinf(vals).any():
        num = num.mask(np.isinf(vals), np.nan)
        vals = num.to_numpy(dtype="float64", na_value=np.nan)
    finite = np.isfinite(vals)
    if finite.any() and float(np.abs(vals[finite]).max()) > _FLOAT32_MAX:
        return num
    return num.astype("float32")


def _prepare_base_features(
    df: pd.DataFrame,
    v_cols: list[str],
    dt_col: str,
    target_col: str,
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

    for col in _present(df, COUNT_COLS + HIGH_CARD_NUM_COLS + v_cols):
        cols[col] = _to_float32_safe(df[col])

    # Normalize D* time deltas so they represent fixed past dates, not drifting counters.
    tx_day_f = tx_day.astype("float64")
    for col in _present(df, D_COLS):
        cols[f"{col}n"] = _to_float32_safe(tx_day_f - pd.to_numeric(df[col], errors="coerce"))

    for col in _present(df, ID_CLEAN_COLS + BASE_CAT_COLS + MATCH_COLS):
        cols[col] = _clean_text_series(df[col])

    id_cols_present = [c for c in df.columns if c.startswith("id_") or c == "DeviceInfo"]
    cols["has_identity"] = (
        df[id_cols_present].notna().any(axis=1).astype("int8")
        if id_cols_present
        else np.zeros(len(df), dtype=np.int8)
    )

    kept_raw_cols = [c for c in df.columns if c not in {dt_col, "TransactionID", target_col}]
    cols["n_missing"] = df[kept_raw_cols].isna().sum(axis=1).astype("int32")

    for col in _present(df, MISSING_FLAG_COLS):
        cols[f"{col}_isna"] = df[col].isna().astype("int8")

    out = pd.DataFrame(cols, index=df.index)
    d1n = out["D1n"] if "D1n" in out.columns else None
    return out, _make_uid(df, d1n)


def select_unsupervised_columns(
    X_train: pd.DataFrame,
    max_nan_frac: float = 0.90,
    max_dominant_frac: float = 0.995,
    nan_exempt_cols: set[str] | None = None,
) -> list[str]:
    """Keep informative columns using X_train only (no target labels, no model bias)."""
    exempt = set(ID_CLEAN_COLS) if nan_exempt_cols is None else set(nan_exempt_cols)
    return [
        col
        for col in X_train.columns
        if _passes_variance_filter(
            X_train[col],
            max_nan_frac=max_nan_frac,
            max_dominant_frac=max_dominant_frac,
            check_nan=col not in exempt,
        )[0]
    ]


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
    """Build leakage-free feature matrices for Train, Val, and Test windows."""
    v_cols = list(v_keep) if v_keep is not None else select_v_columns(
        train_df,
        corr_threshold=corr_threshold,
        max_nan_frac=max_nan_frac,
        max_dominant_frac=max_dominant_frac,
    )

    tr, tr_uid = _prepare_base_features(train_df, v_cols, dt_col, target_col)
    va, va_uid = _prepare_base_features(val_df, v_cols, dt_col, target_col)
    te_names = list(test_dfs.keys())
    te_pairs = {name: _prepare_base_features(test_dfs[name], v_cols, dt_col, target_col) for name in te_names}

    # Rare-category grouping (fit strictly on train block).
    clean_text_cols = _present(tr, ID_CLEAN_COLS)
    for col in clean_text_cols:
        counts = tr[col].value_counts()
        common = set(counts[counts >= rare_min_count].index) | {"Missing"}
        tr[col] = tr[col].where(tr[col].isin(common), "Other")
        va[col] = va[col].where(va[col].isin(common), "Other")
        for t_df, _ in te_pairs.values():
            t_df[col] = t_df[col].where(t_df[col].isin(common), "Other")

    # Collect newly derived columns in dicts to avoid DataFrame fragmentation.
    tr_new: dict[str, pd.Series] = {}
    va_new: dict[str, pd.Series] = {}
    te_new: dict[str, dict[str, pd.Series]] = {name: {} for name in te_names}

    for col in _present(tr, HIGH_CARD_COLS):
        freq_map = tr[col].value_counts(dropna=True)
        feat_name = f"{col}_freq"
        tr_new[feat_name] = tr[col].map(freq_map).fillna(0).astype("float32")
        va_new[feat_name] = va[col].map(freq_map).fillna(0).astype("float32")
        for name, (t_df, _) in te_pairs.items():
            te_new[name][feat_name] = t_df[col].map(freq_map).fillna(0).astype("float32")

    uid_freq_map = tr_uid.value_counts()
    tr_new["uid_freq"] = tr_uid.map(uid_freq_map).fillna(0).astype("float32")
    va_new["uid_freq"] = va_uid.map(uid_freq_map).fillna(0).astype("float32")
    for name, (_, t_uid) in te_pairs.items():
        te_new[name]["uid_freq"] = t_uid.map(uid_freq_map).fillna(0).astype("float32")

    for src_col, alias in [("TransactionAmt", "amt"), ("D15n", "d15n"), ("C13", "c13")]:
        if src_col not in tr.columns:
            continue
        grouped = tr[src_col].groupby(tr_uid)
        mean_map, std_map = grouped.mean(), grouped.std()

        tr_new[f"uid_{alias}_mean"] = tr_uid.map(mean_map).astype("float32")
        tr_new[f"uid_{alias}_std"] = tr_uid.map(std_map).astype("float32")
        va_new[f"uid_{alias}_mean"] = va_uid.map(mean_map).astype("float32")
        va_new[f"uid_{alias}_std"] = va_uid.map(std_map).astype("float32")
        for name, (_, t_uid) in te_pairs.items():
            te_new[name][f"uid_{alias}_mean"] = t_uid.map(mean_map).astype("float32")
            te_new[name][f"uid_{alias}_std"] = t_uid.map(std_map).astype("float32")

        if src_col == "TransactionAmt":
            tr_new["uid_amt_ratio"] = (tr["TransactionAmt"] / tr_new["uid_amt_mean"].replace(0.0, np.nan)).astype("float32")
            va_new["uid_amt_ratio"] = (va["TransactionAmt"] / va_new["uid_amt_mean"].replace(0.0, np.nan)).astype("float32")
            for name, (t_df, _) in te_pairs.items():
                te_new[name]["uid_amt_ratio"] = (
                    t_df["TransactionAmt"] / te_new[name]["uid_amt_mean"].replace(0.0, np.nan)
                ).astype("float32")

    te_frames = {name: t_df for name, (t_df, _) in te_pairs.items()}
    del tr_uid, va_uid, te_pairs

    tr = pd.concat([tr, pd.DataFrame(tr_new, index=tr.index)], axis=1)
    del tr_new
    va = pd.concat([va, pd.DataFrame(va_new, index=va.index)], axis=1)
    del va_new
    for name in te_names:
        te_frames[name] = pd.concat([te_frames[name], pd.DataFrame(te_new.pop(name), index=te_frames[name].index)], axis=1)
    del te_new

    # Prune columns before finalizing categories so discarded columns aren't cast.
    all_cols = list(tr.columns)
    if keep_cols is not None:
        keep_set = set(keep_cols)
        selected_cols = [c for c in all_cols if c in keep_set]
    elif prune_unsupervised:
        selected_cols = select_unsupervised_columns(tr, max_nan_frac=max_nan_frac, max_dominant_frac=max_dominant_frac)
    else:
        selected_cols = all_cols

    kept_set = set(selected_cols)
    cat_cols = [c for c in dict.fromkeys(_present(tr, BASE_CAT_COLS + MATCH_COLS) + clean_text_cols) if c in kept_set]
    num_cols = [c for c in selected_cols if c not in set(cat_cols)]

    tr = tr[selected_cols].reset_index(drop=True)
    va = va[selected_cols].reset_index(drop=True)
    for name in te_names:
        te_frames[name] = te_frames[name][selected_cols].reset_index(drop=True)

    # Lock categorical vocabularies strictly from train_df (unseen -> "Other").
    for col in cat_cols:
        cats = pd.Index(tr[col].unique())
        for fallback in ("Missing", "Other"):
            if fallback not in cats:
                cats = cats.append(pd.Index([fallback]))
        cat_dtype = pd.CategoricalDtype(categories=cats.tolist())
        tr[col] = tr[col].astype(cat_dtype)
        va[col] = va[col].where(va[col].isin(cats), "Other").astype(cat_dtype)
        for name in te_names:
            t_df = te_frames[name]
            t_df[col] = t_df[col].where(t_df[col].isin(cats), "Other").astype(cat_dtype)

    return FeatureBundle(X_train=tr, X_val=va, X_tests=te_frames, num_cols=num_cols, cat_cols=cat_cols)
