"""ML-ready dataset generation with train/val/test splits."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any
from dataclasses import dataclass


@dataclass
class DatasetSplit:
    """A single dataset split."""
    name: str
    X: pd.DataFrame
    y: Optional[pd.Series]
    num_samples: int
    num_features: int


@dataclass
class MLDataset:
    """Complete ML-ready dataset with splits."""
    train: DatasetSplit
    val: DatasetSplit
    test: DatasetSplit
    feature_names: List[str]
    target_name: Optional[str]
    metadata: Dict[str, Any]


def build_dataset(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    feature_cols: Optional[List[str]] = None,
    exclude_cols: Optional[List[str]] = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify: bool = False,
    time_col: Optional[str] = None,
    random_seed: int = 42,
) -> MLDataset:
    """Build an ML-ready dataset with train/val/test splits.

    Supports random splitting and time-based splitting (no future leakage).

    Args:
        df: Input DataFrame with features and target.
        target_col: Target column name (None for unsupervised).
        feature_cols: Explicit feature columns (None = auto-detect).
        exclude_cols: Columns to exclude from features.
        train_ratio: Fraction for training set.
        val_ratio: Fraction for validation set.
        test_ratio: Fraction for test set.
        stratify: Stratified split on target (classification only).
        time_col: If set, split by time instead of random.
        random_seed: Random seed for reproducibility.

    Returns:
        MLDataset with train/val/test splits.
    """
    df = df.copy()
    exclude = set(exclude_cols or [])
    if target_col:
        exclude.add(target_col)

    # Determine feature columns
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in exclude]
        # Auto-exclude non-numeric and ID-like columns
        feature_cols = [
            c for c in feature_cols
            if df[c].dtype in (np.float64, np.float32, np.int64, np.int32, np.bool_)
            or c.endswith("_encoded")
        ]

    X = df[feature_cols]
    y = df[target_col] if target_col else None

    # Split
    if time_col and time_col in df.columns:
        # Time-based split
        df_sorted = df.sort_values(time_col)
        n = len(df_sorted)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_idx = df_sorted.index[:train_end]
        val_idx = df_sorted.index[train_end:val_end]
        test_idx = df_sorted.index[val_end:]
    elif stratify and y is not None:
        from sklearn.model_selection import train_test_split

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(1 - train_ratio), random_state=random_seed, stratify=y
        )
        relative_val = val_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(1 - relative_val),
            random_state=random_seed, stratify=y_temp
        )

        return MLDataset(
            train=DatasetSplit("train", X_train, y_train, len(X_train), len(feature_cols)),
            val=DatasetSplit("val", X_val, y_val, len(X_val), len(feature_cols)),
            test=DatasetSplit("test", X_test, y_test, len(X_test), len(feature_cols)),
            feature_names=feature_cols,
            target_name=target_col,
            metadata={"split_method": "stratified", "seed": random_seed},
        )
    else:
        # Random split
        rng = np.random.default_rng(random_seed)
        indices = rng.permutation(len(df))
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        test_idx = indices[val_end:]

    X_train, X_val, X_test = X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx]
    y_train = y.iloc[train_idx] if y is not None else None
    y_val = y.iloc[val_idx] if y is not None else None
    y_test = y.iloc[test_idx] if y is not None else None

    dataset = MLDataset(
        train=DatasetSplit("train", X_train, y_train, len(X_train), len(feature_cols)),
        val=DatasetSplit("val", X_val, y_val, len(X_val), len(feature_cols)),
        test=DatasetSplit("test", X_test, y_test, len(X_test), len(feature_cols)),
        feature_names=feature_cols,
        target_name=target_col,
        metadata={
            "split_method": "time" if time_col else "random",
            "seed": random_seed,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
        },
    )

    print(f"Dataset built: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    print(f"  Features: {len(feature_cols)}, Target: {target_col}")

    return dataset


def save_dataset(dataset: MLDataset, output_dir: str):
    """Save dataset splits to Parquet files.

    Args:
        dataset: MLDataset to save.
        output_dir: Output directory.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for split in [dataset.train, dataset.val, dataset.test]:
        df = split.X.copy()
        if split.y is not None:
            df[dataset.target_name] = split.y.values
        df.to_parquet(out / f"{split.name}.parquet", index=False)

    # Save metadata
    import json
    meta = {
        "feature_names": dataset.feature_names,
        "target_name": dataset.target_name,
        "train_samples": dataset.train.num_samples,
        "val_samples": dataset.val.num_samples,
        "test_samples": dataset.test.num_samples,
        **dataset.metadata,
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Dataset saved to {output_dir}")
