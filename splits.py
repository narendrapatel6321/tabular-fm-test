"""Chronological 5-part Layout A splits and intact growing training blocks."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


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
