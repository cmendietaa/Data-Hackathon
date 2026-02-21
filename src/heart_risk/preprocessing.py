"""Data loading, cleaning, and feature preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .settings import DROP_COLS, TARGET_COL, TARGET_NEGATIVE, TARGET_POSITIVE, YES_NO_COLS


@dataclass
class DataSummary:
    rows: int
    cols: int
    positive_rate: float
    missing_by_column: Dict[str, int]
    duplicates_removed: int


BP_SPLIT_PATTERN = r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$"


def _parse_blood_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Split Blood_Pressure into systolic/diastolic/pulse pressure features."""
    bp = df["Blood_Pressure"].astype(str).str.extract(BP_SPLIT_PATTERN)
    df["Systolic_BP"] = pd.to_numeric(bp[0], errors="coerce")
    df["Diastolic_BP"] = pd.to_numeric(bp[1], errors="coerce")
    df["Pulse_Pressure"] = df["Systolic_BP"] - df["Diastolic_BP"]
    return df


def _map_yes_no(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.title()
            .map({"Yes": 1, "No": 0})
            .astype("float")
        )
    return df


def _map_target(df: pd.DataFrame) -> pd.DataFrame:
    df[TARGET_COL] = (
        df[TARGET_COL]
        .astype(str)
        .str.strip()
        .map({TARGET_POSITIVE: 1, TARGET_NEGATIVE: 0})
        .astype("float")
    )
    return df


def _normalize_heart_csv_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the classic heart.csv schema to the project target contract.
    Expected source columns include `age, sex, cp, ..., target`.
    """
    if "target" not in df.columns:
        return df

    # Keep features as-is and map target to Heart_Disease for downstream consistency.
    out = df.copy()
    out[TARGET_COL] = pd.to_numeric(out["target"], errors="coerce")
    out = out.drop(columns=["target"])
    return out


def _clip_extreme_values(df: pd.DataFrame, cols: list[str], q_low: float = 0.01, q_high: float = 0.99) -> pd.DataFrame:
    """Winsorize selected numeric columns for robustness with noisy synthetic-like records."""
    for col in cols:
        if col in df.columns:
            low = df[col].quantile(q_low)
            high = df[col].quantile(q_high)
            df[col] = df[col].clip(lower=low, upper=high)
    return df


def load_and_prepare(csv_path: str | Path) -> Tuple[pd.DataFrame, pd.Series, DataSummary]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # Support both original synthetic schema and classic heart.csv schema.
    if "target" in df.columns and TARGET_COL not in df.columns:
        df = _normalize_heart_csv_schema(df)
    else:
        required_cols = {"Blood_Pressure", TARGET_COL}
        missing_required = required_cols - set(df.columns)
        if missing_required:
            raise ValueError(f"Missing required columns: {sorted(missing_required)}")
        df = _parse_blood_pressure(df)
        df = _map_yes_no(df, YES_NO_COLS)
        df = _map_target(df)

    numeric_for_clip = [
        "Daily_Steps",
        "Calories_Intake",
        "Hours_of_Sleep",
        "Heart_Rate",
        "Exercise_Hours_per_Week",
        "Alcohol_Consumption_per_Week",
        "Systolic_BP",
        "Diastolic_BP",
        "Pulse_Pressure",
    ]
    df = _clip_extreme_values(df, numeric_for_clip)

    for col in DROP_COLS + ["target"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Remove exact duplicate records to reduce leakage-like train/test overlap.
    before_dedup = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = int(before_dedup - len(df))

    # Remove rows with missing target only.
    df = df.loc[~df[TARGET_COL].isna()].copy()

    summary = DataSummary(
        rows=int(df.shape[0]),
        cols=int(df.shape[1]),
        positive_rate=float(df[TARGET_COL].mean()),
        missing_by_column={k: int(v) for k, v in df.isna().sum().to_dict().items()},
        duplicates_removed=duplicates_removed,
    )

    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[TARGET_COL])

    # Normalize Gender values but keep as categorical text for encoder.
    if "Gender" in X.columns:
        X["Gender"] = X["Gender"].astype(str).str.strip().str.title()

    # Keep binary fields as integers when fully mapped.
    for col in YES_NO_COLS:
        if col in X.columns:
            X[col] = X[col].astype("Int64")

    # Replace inf values if present.
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y, summary
