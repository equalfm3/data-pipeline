"""Feature engineering transformations for ML pipelines."""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Callable, Any


def add_time_features(
    df: pd.DataFrame,
    timestamp_col: str,
    prefix: str = "",
) -> pd.DataFrame:
    """Extract time-based features from a timestamp column.

    Adds: hour, day_of_week, month, is_weekend, quarter, day_of_year.

    Args:
        df: Input DataFrame.
        timestamp_col: Name of the timestamp column.
        prefix: Prefix for new column names.

    Returns:
        DataFrame with added time features.
    """
    df = df.copy()
    ts = pd.to_datetime(df[timestamp_col])
    p = f"{prefix}_" if prefix else ""

    df[f"{p}hour"] = ts.dt.hour
    df[f"{p}day_of_week"] = ts.dt.dayofweek
    df[f"{p}month"] = ts.dt.month
    df[f"{p}is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    df[f"{p}quarter"] = ts.dt.quarter
    df[f"{p}day_of_year"] = ts.dt.dayofyear

    return df


def add_rolling_features(
    df: pd.DataFrame,
    value_col: str,
    windows: List[int] = (7, 14, 30),
    group_col: Optional[str] = None,
    sort_col: Optional[str] = None,
) -> pd.DataFrame:
    """Add rolling window aggregation features.

    Computes rolling mean, std, min, max for each window size.

    Args:
        df: Input DataFrame.
        value_col: Column to compute rolling stats on.
        windows: List of window sizes.
        group_col: Optional grouping column.
        sort_col: Column to sort by before rolling.

    Returns:
        DataFrame with rolling features added.
    """
    df = df.copy()

    if sort_col:
        df = df.sort_values(sort_col)

    for w in windows:
        if group_col:
            grouped = df.groupby(group_col)[value_col]
            df[f"{value_col}_rolling_mean_{w}"] = grouped.transform(
                lambda x: x.rolling(w, min_periods=1).mean()
            )
            df[f"{value_col}_rolling_std_{w}"] = grouped.transform(
                lambda x: x.rolling(w, min_periods=1).std()
            )
            df[f"{value_col}_rolling_min_{w}"] = grouped.transform(
                lambda x: x.rolling(w, min_periods=1).min()
            )
            df[f"{value_col}_rolling_max_{w}"] = grouped.transform(
                lambda x: x.rolling(w, min_periods=1).max()
            )
        else:
            rolling = df[value_col].rolling(w, min_periods=1)
            df[f"{value_col}_rolling_mean_{w}"] = rolling.mean()
            df[f"{value_col}_rolling_std_{w}"] = rolling.std()
            df[f"{value_col}_rolling_min_{w}"] = rolling.min()
            df[f"{value_col}_rolling_max_{w}"] = rolling.max()

    return df


def add_lag_features(
    df: pd.DataFrame,
    value_col: str,
    lags: List[int] = (1, 3, 7),
    group_col: Optional[str] = None,
) -> pd.DataFrame:
    """Add lag features (previous values).

    Args:
        df: Input DataFrame.
        value_col: Column to create lags for.
        lags: List of lag periods.
        group_col: Optional grouping column.

    Returns:
        DataFrame with lag features.
    """
    df = df.copy()

    for lag in lags:
        col_name = f"{value_col}_lag_{lag}"
        if group_col:
            df[col_name] = df.groupby(group_col)[value_col].shift(lag)
        else:
            df[col_name] = df[value_col].shift(lag)

    return df


def add_interaction_features(
    df: pd.DataFrame,
    col_pairs: List[tuple],
    operations: List[str] = ("multiply", "ratio", "diff"),
) -> pd.DataFrame:
    """Create interaction features between column pairs.

    Args:
        df: Input DataFrame.
        col_pairs: List of (col_a, col_b) tuples.
        operations: List of operations ('multiply', 'ratio', 'diff', 'sum').

    Returns:
        DataFrame with interaction features.
    """
    df = df.copy()

    for col_a, col_b in col_pairs:
        if col_a not in df.columns or col_b not in df.columns:
            continue

        if "multiply" in operations:
            df[f"{col_a}_x_{col_b}"] = df[col_a] * df[col_b]
        if "ratio" in operations:
            df[f"{col_a}_div_{col_b}"] = df[col_a] / df[col_b].replace(0, np.nan)
        if "diff" in operations:
            df[f"{col_a}_minus_{col_b}"] = df[col_a] - df[col_b]
        if "sum" in operations:
            df[f"{col_a}_plus_{col_b}"] = df[col_a] + df[col_b]

    return df


def encode_categorical(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "label",
    max_categories: int = 50,
) -> pd.DataFrame:
    """Encode categorical columns.

    Args:
        df: Input DataFrame.
        columns: Columns to encode.
        method: 'label' for label encoding, 'onehot' for one-hot.
        max_categories: Max categories for one-hot (falls back to label).

    Returns:
        DataFrame with encoded columns.
    """
    df = df.copy()

    for col in columns:
        if col not in df.columns:
            continue

        n_unique = df[col].nunique()

        if method == "onehot" and n_unique <= max_categories:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
        else:
            # Label encoding
            categories = df[col].astype(str).unique()
            mapping = {cat: i for i, cat in enumerate(sorted(categories))}
            df[f"{col}_encoded"] = df[col].astype(str).map(mapping)

    return df


def normalize_numeric(
    df: pd.DataFrame,
    columns: List[str],
    method: str = "standard",
) -> pd.DataFrame:
    """Normalize numeric columns.

    Args:
        df: Input DataFrame.
        columns: Columns to normalize.
        method: 'standard' (z-score), 'minmax' (0-1), or 'robust' (IQR).

    Returns:
        DataFrame with normalized columns.
    """
    df = df.copy()

    for col in columns:
        if col not in df.columns:
            continue

        values = df[col].astype(float)

        if method == "standard":
            mean, std = values.mean(), values.std()
            df[col] = (values - mean) / (std if std > 0 else 1)
        elif method == "minmax":
            vmin, vmax = values.min(), values.max()
            rng = vmax - vmin
            df[col] = (values - vmin) / (rng if rng > 0 else 1)
        elif method == "robust":
            median = values.median()
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            iqr = q3 - q1
            df[col] = (values - median) / (iqr if iqr > 0 else 1)

    return df
