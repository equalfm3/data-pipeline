"""Batch data loading from CSV, Parquet, and JSON sources."""

import os
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

import pandas as pd
import pyarrow.parquet as pq


@dataclass
class LoadResult:
    """Result of a batch load operation."""
    num_rows: int
    num_columns: int
    columns: List[str]
    source: str
    format: str
    size_mb: float


def load_csv(
    path: str,
    delimiter: str = ",",
    encoding: str = "utf-8",
    sample_rows: Optional[int] = None,
    dtype: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Load a CSV file into a DataFrame.

    Args:
        path: Path to CSV file.
        delimiter: Column delimiter.
        encoding: File encoding.
        sample_rows: If set, only load this many rows.
        dtype: Column type overrides.

    Returns:
        pandas DataFrame.
    """
    kwargs = {
        "delimiter": delimiter,
        "encoding": encoding,
    }
    if sample_rows:
        kwargs["nrows"] = sample_rows
    if dtype:
        kwargs["dtype"] = dtype

    df = pd.read_csv(path, **kwargs)
    print(f"Loaded CSV: {path} ({len(df)} rows, {len(df.columns)} cols)")
    return df


def load_parquet(
    path: str,
    columns: Optional[List[str]] = None,
    filters: Optional[List] = None,
) -> pd.DataFrame:
    """Load a Parquet file with optional column selection and filtering.

    Args:
        path: Path to Parquet file or directory.
        columns: Subset of columns to load.
        filters: PyArrow filter expressions.

    Returns:
        pandas DataFrame.
    """
    table = pq.read_table(path, columns=columns, filters=filters)
    df = table.to_pandas()
    print(f"Loaded Parquet: {path} ({len(df)} rows, {len(df.columns)} cols)")
    return df


def load_json(
    path: str,
    lines: bool = True,
    sample_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Load a JSON or JSONL file.

    Args:
        path: Path to JSON file.
        lines: True for JSONL (one JSON object per line).
        sample_rows: If set, only load this many rows.

    Returns:
        pandas DataFrame.
    """
    df = pd.read_json(path, lines=lines, nrows=sample_rows)
    print(f"Loaded JSON: {path} ({len(df)} rows, {len(df.columns)} cols)")
    return df


def load_directory(
    directory: str,
    file_format: str = "auto",
    recursive: bool = True,
) -> pd.DataFrame:
    """Load all data files from a directory into a single DataFrame.

    Args:
        directory: Path to directory.
        file_format: 'csv', 'parquet', 'json', or 'auto' (detect from extension).
        recursive: Whether to recurse into subdirectories.

    Returns:
        Concatenated pandas DataFrame.
    """
    root = Path(directory)
    pattern = "**/*" if recursive else "*"
    dfs = []

    format_loaders = {
        ".csv": load_csv,
        ".parquet": load_parquet,
        ".json": lambda p: load_json(p, lines=False),
        ".jsonl": lambda p: load_json(p, lines=True),
    }

    for file_path in sorted(root.glob(pattern)):
        if not file_path.is_file():
            continue

        ext = file_path.suffix.lower()
        if file_format != "auto" and ext != f".{file_format}":
            continue

        loader = format_loaders.get(ext)
        if loader:
            try:
                df = loader(str(file_path))
                df["_source_file"] = str(file_path.relative_to(root))
                dfs.append(df)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")

    if not dfs:
        print(f"No data files found in {directory}")
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Combined: {len(combined)} rows from {len(dfs)} files")
    return combined


def get_load_result(df: pd.DataFrame, source: str, fmt: str) -> LoadResult:
    """Create a LoadResult summary from a DataFrame."""
    return LoadResult(
        num_rows=len(df),
        num_columns=len(df.columns),
        columns=list(df.columns),
        source=source,
        format=fmt,
        size_mb=round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
    )
