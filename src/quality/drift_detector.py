"""Distribution drift detection between reference and current data."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from scipy import stats


@dataclass
class DriftResult:
    """Result of a drift detection check for a single feature."""
    feature: str
    statistic: float
    p_value: float
    drifted: bool
    method: str
    reference_stats: Dict[str, float]
    current_stats: Dict[str, float]


class DriftDetector:
    """Detect distribution drift between reference and current datasets.

    Uses statistical tests to determine if the distribution of features
    has changed significantly.

    Args:
        significance_level: P-value threshold for drift detection.
    """

    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level

    def _basic_stats(self, series: pd.Series) -> Dict[str, float]:
        """Compute basic statistics for a series."""
        return {
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std()), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "median": round(float(series.median()), 4),
        }

    def detect_numeric_drift(
        self,
        reference: pd.Series,
        current: pd.Series,
        method: str = "ks",
    ) -> DriftResult:
        """Detect drift in a numeric feature.

        Args:
            reference: Reference (training) distribution.
            current: Current (production) distribution.
            method: 'ks' (Kolmogorov-Smirnov) or 'wasserstein'.

        Returns:
            DriftResult with test statistics.
        """
        ref_clean = reference.dropna().astype(float)
        cur_clean = current.dropna().astype(float)

        if method == "ks":
            stat, p_value = stats.ks_2samp(ref_clean, cur_clean)
        elif method == "wasserstein":
            stat = float(stats.wasserstein_distance(ref_clean, cur_clean))
            # Approximate p-value via permutation
            p_value = self._permutation_test(ref_clean, cur_clean, stat)
        else:
            raise ValueError(f"Unknown method: {method}")

        return DriftResult(
            feature=reference.name or "unknown",
            statistic=round(stat, 6),
            p_value=round(p_value, 6),
            drifted=p_value < self.significance_level,
            method=method,
            reference_stats=self._basic_stats(ref_clean),
            current_stats=self._basic_stats(cur_clean),
        )

    def detect_categorical_drift(
        self,
        reference: pd.Series,
        current: pd.Series,
    ) -> DriftResult:
        """Detect drift in a categorical feature using chi-squared test.

        Args:
            reference: Reference distribution.
            current: Current distribution.

        Returns:
            DriftResult with chi-squared statistics.
        """
        # Get all categories
        all_cats = set(reference.dropna().unique()) | set(current.dropna().unique())

        ref_counts = reference.value_counts()
        cur_counts = current.value_counts()

        # Align categories
        ref_freq = np.array([ref_counts.get(c, 0) for c in all_cats], dtype=float)
        cur_freq = np.array([cur_counts.get(c, 0) for c in all_cats], dtype=float)

        # Normalize to expected frequencies
        ref_freq = ref_freq / ref_freq.sum() * cur_freq.sum()
        ref_freq = np.maximum(ref_freq, 1e-10)  # Avoid zero expected

        stat, p_value = stats.chisquare(cur_freq, f_exp=ref_freq)

        return DriftResult(
            feature=reference.name or "unknown",
            statistic=round(float(stat), 6),
            p_value=round(float(p_value), 6),
            drifted=p_value < self.significance_level,
            method="chi_squared",
            reference_stats={"n_categories": len(all_cats), "n_samples": len(reference)},
            current_stats={"n_categories": len(all_cats), "n_samples": len(current)},
        )

    def _permutation_test(
        self,
        ref: pd.Series,
        cur: pd.Series,
        observed_stat: float,
        n_permutations: int = 1000,
    ) -> float:
        """Approximate p-value via permutation test."""
        combined = np.concatenate([ref.values, cur.values])
        n_ref = len(ref)
        count = 0

        rng = np.random.default_rng(42)
        for _ in range(n_permutations):
            perm = rng.permutation(combined)
            perm_stat = float(stats.wasserstein_distance(perm[:n_ref], perm[n_ref:]))
            if perm_stat >= observed_stat:
                count += 1

        return count / n_permutations

    def detect_all(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        numeric_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
    ) -> List[DriftResult]:
        """Run drift detection on all specified columns.

        Args:
            reference_df: Reference dataset.
            current_df: Current dataset.
            numeric_cols: Numeric columns to check.
            categorical_cols: Categorical columns to check.

        Returns:
            List of DriftResult for each column.
        """
        results = []

        if numeric_cols is None:
            numeric_cols = reference_df.select_dtypes(include=[np.number]).columns.tolist()
        if categorical_cols is None:
            categorical_cols = reference_df.select_dtypes(include=["object", "category"]).columns.tolist()

        for col in numeric_cols:
            if col in reference_df.columns and col in current_df.columns:
                result = self.detect_numeric_drift(reference_df[col], current_df[col])
                results.append(result)

        for col in categorical_cols:
            if col in reference_df.columns and col in current_df.columns:
                result = self.detect_categorical_drift(reference_df[col], current_df[col])
                results.append(result)

        drifted = [r for r in results if r.drifted]
        print(f"Drift detection: {len(drifted)}/{len(results)} features drifted")

        return results
