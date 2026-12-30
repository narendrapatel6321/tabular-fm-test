"""Leakage-free Features B pipeline based on proven IEEE-CIS consensus families.

Every statistic (rare-category map, frequency map, proxy UID aggregation, and
categorical vocabulary) is fit strictly inside the passed training block.
Raw TransactionDT, internal tx_day, and raw proxy uid are always dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Consensus column groups from research_notes_2026-12-30.md.
# Optional missing columns are skipped cleanly so synthetic/subset tables work.
BASE_NUM_COLS: list[str] = ["TransactionAmt", "dist1", "dist2"]
BASE_CAT_COLS: list[str] = ["ProductCD", "card4", "card6"]
COUNT_COLS: list[str] = [f"C{i}" for i in range(1, 15)]
D_COLS: list[str] = [f"D{i}" for i in range(1, 16)]
MATCH_COLS: list[str] = [f"M{i}" for i in range(1, 10)]
HIGH_CARD_COLS: list[str] = ["card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain", "R_emaildomain"]
ID_CLEAN_COLS: list[str] = ["id_30", "id_31", "DeviceInfo", "P_emaildomain", "R_emaildomain"]
MISSING_FLAG_COLS: list[str] = ["dist1", "id_30", "DeviceInfo", "R_emaildomain"]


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
    corr_threshold: float = 0.85,
    max_nan_frac: float = 0.95,
) -> list[str]:
    """Prune redundant anonymized V* columns using ONLY train_df.

    1. Drop columns with too many NaNs or constant values.
    2. Group remaining V* columns by their exact missingness pattern.
    3. Within each group, drop columns with |corr| > corr_threshold against a
       kept column (keeping the higher-nunique column, tie-breaking by order).
    """
    v_cols = [c for c in train_df.columns if c.startswith("V") and c[1:].isdigit()]
    if not v_cols:
        return []

    kept: list[str] = []
    groups: dict[int, list[str]] = {}
    nunique_map: dict[str, int] = {}

    for col in v_cols:
        series = train_df[col]
        if float(series.isna().mean()) > max_nan_frac:
            continue
        nunique = int(series.nunique(dropna=True))
        if nunique <= 1:
            continue
        nunique_map[col] = nunique
        # Hash the boolean NaN mask so columns missing on the same rows group together.
        mask_key = hash(series.isna().to_numpy().tobytes())
        groups.setdefault(mask_key, []).append(col)

    # Preserve original column index order for deterministic tie-breaking.
    col_pos = {c: i for i, c in enumerate(v_cols)}

    for group_cols in groups.values():
        if len(group_cols) == 1:
            kept.append(group_cols[0])
            continue

        # Sort so highest unique count (then earliest column) is tried first.
        ordered = sorted(group_cols, key=lambda c: (-nunique_map[c], col_pos[c]))
        corr_matrix = train_df[ordered].corr().abs().fillna(0.0)

        group_kept: list[str] = []
        for col in ordered:
            if all(float(corr_matrix.loc[col, prev]) <= corr_threshold for prev in group_kept):
                group_kept.append(col)
        kept.extend(group_kept)

    return sorted(kept, key=lambda c: col_pos[c])


def _prepare_single_base(
    df: pd.DataFrame,
    v_cols: list[str],
    dt_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Row-level transforms only (zero cross-row information used)."""
    tx_dt = df[dt_col].astype("int64")
    tx_day = tx_dt // 86400

    out = pd.DataFrame(index=df.index)
    out["tx_hour"] = (tx_dt // 3600) % 24
    out["tx_dow"] = tx_day % 7

    for col in _present(df, BASE_NUM_COLS):
        out[col] = pd.to_numeric(df[col], errors="coerce")

    if "TransactionAmt" in df.columns:
        amt = pd.to_numeric(df["TransactionAmt"], errors="coerce")
        out["TransactionAmt_log1p"] = np.log1p(amt.clip(lower=0.0))
        out["TransactionAmt_cents"] = np.round((amt % 1.0) * 100.0)

    for col in _present(df, COUNT_COLS):
        out[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalize D* time deltas so they represent fixed past dates, not drifting counters.
    for col in _present(df, D_COLS):
        out[f"{col}n"] = tx_day.astype(float) - pd.to_numeric(df[col], errors="coerce")

    for col in _present(df, v_cols):
        out[col] = pd.to_numeric(df[col], errors="coerce")

    # Keep raw high-card numeric columns where useful; text columns cleaned below.
    for col in _present(df, HIGH_CARD_COLS):
        if col in ID_CLEAN_COLS:
            out[col] = _clean_text_series(df[col])
        else:
            out[col] = pd.to_numeric(df[col], errors="coerce")

    for col in _present(df, ["id_30", "id_31", "DeviceInfo"]):
        out[col] = _clean_text_series(df[col])

    for col in _present(df, BASE_CAT_COLS + MATCH_COLS):
        out[col] = _clean_text_series(df[col])

    # Missingness flags (missing identity/device info often correlates with fraud).
    id_cols_present = [c for c in df.columns if c.startswith("id_") or c == "DeviceInfo"]
    if id_cols_present:
        out["has_identity"] = df[id_cols_present].notna().any(axis=1).astype("int8")
    else:
        out["has_identity"] = np.int8(0)

    kept_raw_cols = [c for c in df.columns if c not in {dt_col, "TransactionID", "isFraud"}]
    out["n_missing"] = df[kept_raw_cols].isna().sum(axis=1).astype("int32")

    for col in _present(df, MISSING_FLAG_COLS):
        out[f"{col}_isna"] = df[col].isna().astype("int8")

    d1n = out["D1n"] if "D1n" in out.columns else None
    uid = _make_uid(df, d1n)
    return out, uid


def build_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_dfs: dict[str, pd.DataFrame],
    v_keep: list[str] | None = None,
    corr_threshold: float = 0.85,
    max_nan_frac: float = 0.95,
    rare_min_count: int = 10,
    dt_col: str = "TransactionDT",
    target_col: str = "isFraud",
) -> FeatureBundle:
    """Build leakage-free Features B matrices for Train, Val, and Test windows."""
    v_cols = list(v_keep) if v_keep is not None else select_v_columns(
        train_df, corr_threshold=corr_threshold, max_nan_frac=max_nan_frac
    )

    tr, tr_uid = _prepare_single_base(train_df, v_cols, dt_col)
    va, va_uid = _prepare_single_base(val_df, v_cols, dt_col)
    te_pairs = {name: _prepare_single_base(tdf, v_cols, dt_col) for name, tdf in test_dfs.items()}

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

    # 2. Train-only frequency encoding for high-cardinality columns.
    high_card_present = _present(tr, HIGH_CARD_COLS)
    for col in high_card_present:
        freq_map = tr[col].value_counts(dropna=True)
        feat_name = f"{col}_freq"
        tr[feat_name] = tr[col].map(freq_map).fillna(0).astype("float32")
        va[feat_name] = va[col].map(freq_map).fillna(0).astype("float32")
        for t_df, _ in te_pairs.values():
            t_df[feat_name] = t_df[col].map(freq_map).fillna(0).astype("float32")

    # 3. Train-only proxy UID aggregations (raw uid is never added to output).
    uid_freq_map = tr_uid.value_counts()
    tr["uid_freq"] = tr_uid.map(uid_freq_map).fillna(0).astype("float32")
    va["uid_freq"] = va_uid.map(uid_freq_map).fillna(0).astype("float32")
    for t_df, t_uid in te_pairs.values():
        t_df["uid_freq"] = t_uid.map(uid_freq_map).fillna(0).astype("float32")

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

        tr[f"uid_{alias}_mean"] = tr_uid.map(mean_map).astype("float32")
        tr[f"uid_{alias}_std"] = tr_uid.map(std_map).astype("float32")
        va[f"uid_{alias}_mean"] = va_uid.map(mean_map).astype("float32")
        va[f"uid_{alias}_std"] = va_uid.map(std_map).astype("float32")
        for t_df, t_uid in te_pairs.values():
            t_df[f"uid_{alias}_mean"] = t_uid.map(mean_map).astype("float32")
            t_df[f"uid_{alias}_std"] = t_uid.map(std_map).astype("float32")

        if src_col == "TransactionAmt":
            for frame in [tr, va, *[t for t, _ in te_pairs.values()]]:
                denom = frame["uid_amt_mean"].replace(0.0, np.nan)
                frame["uid_amt_ratio"] = (frame["TransactionAmt"] / denom).astype("float32")

    # Determine column roles explicitly.
    low_card_cat_cols = _present(tr, BASE_CAT_COLS + MATCH_COLS)
    cat_cols = list(dict.fromkeys(low_card_cat_cols + clean_text_cols))
    forbidden = {dt_col, "tx_day", "uid", "TransactionID", target_col}
    all_cols = [c for c in tr.columns if c not in forbidden]
    num_cols = [c for c in all_cols if c not in cat_cols]

    # Fix categorical vocabularies strictly from train_df (including "Other"/"Missing").
    for col in cat_cols:
        cats = pd.Index(tr[col].astype("string").fillna("Missing").unique())
        for fallback in ("Missing", "Other"):
            if fallback not in cats:
                cats = cats.append(pd.Index([fallback]))
        cat_dtype = pd.CategoricalDtype(categories=cats.tolist())
        tr[col] = tr[col].astype("string").fillna("Missing").where(
            tr[col].astype("string").fillna("Missing").isin(cats), "Other"
        ).astype(cat_dtype)
        va[col] = va[col].astype("string").fillna("Missing").where(
            va[col].astype("string").fillna("Missing").isin(cats), "Other"
        ).astype(cat_dtype)
        for t_df, _ in te_pairs.values():
            s = t_df[col].astype("string").fillna("Missing")
            t_df[col] = s.where(s.isin(cats), "Other").astype(cat_dtype)

    # Clean infinities in numeric columns.
    for frame in [tr, va, *[t for t, _ in te_pairs.values()]]:
        frame[num_cols] = frame[num_cols].replace([np.inf, -np.inf], np.nan)

    tr_out = tr[all_cols].reset_index(drop=True)
    va_out = va[all_cols].reset_index(drop=True)
    te_out = {name: t_df[all_cols].reset_index(drop=True) for name, (t_df, _) in te_pairs.items()}

    return FeatureBundle(
        X_train=tr_out,
        X_val=va_out,
        X_tests=te_out,
        num_cols=num_cols,
        cat_cols=cat_cols,
        low_card_cat_cols=low_card_cat_cols,
        v_cols_used=[c for c in v_cols if c in all_cols],
    )
