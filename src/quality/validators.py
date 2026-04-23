"""Data quality validation: schema checks, null detection, range validation."""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum


class Severity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class ValidationResult:
    """Result of a single validation check."""
    check_name: str
    passed: bool
    severity: Severity
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    """Aggregated validation report."""
    results: List[ValidationResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results if r.severity in (Severity.ERROR, Severity.CRITICAL))

    @property
    def num_passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def num_failed(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    def summary(self) -> str:
        lines = [f"Validation Report: {self.num_passed} passed, {self.num_failed} failed"]
        for r in self.results:
            icon = "✅" if r.passed else "❌"
            lines.append(f"  {icon} [{r.severity.value}] {r.check_name}: {r.message}")
        return "\n".join(lines)


class DataValidator:
    """Validate DataFrames against quality rules.

    Args:
        df: DataFrame to validate.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.report = ValidationReport()

    def check_schema(
        self,
        expected_columns: List[str],
        expected_dtypes: Optional[Dict[str, str]] = None,
    ) -> "DataValidator":
        """Check that expected columns exist with correct types."""
        missing = [c for c in expected_columns if c not in self.df.columns]
        extra = [c for c in self.df.columns if c not in expected_columns]

        self.report.results.append(ValidationResult(
            check_name="schema_columns",
            passed=len(missing) == 0,
            severity=Severity.ERROR,
            message=f"Missing: {missing}" if missing else "All expected columns present",
            details={"missing": missing, "extra": extra},
        ))

        if expected_dtypes:
            type_mismatches = {}
            for col, expected in expected_dtypes.items():
                if col in self.df.columns:
                    actual = str(self.df[col].dtype)
                    if expected not in actual:
                        type_mismatches[col] = {"expected": expected, "actual": actual}

            self.report.results.append(ValidationResult(
                check_name="schema_dtypes",
                passed=len(type_mismatches) == 0,
                severity=Severity.WARNING,
                message=f"Type mismatches: {type_mismatches}" if type_mismatches else "All types match",
                details=type_mismatches,
            ))

        return self

    def check_nulls(
        self,
        columns: Optional[List[str]] = None,
        max_null_fraction: float = 0.0,
    ) -> "DataValidator":
        """Check for null values in specified columns."""
        cols = columns or list(self.df.columns)

        for col in cols:
            if col not in self.df.columns:
                continue

            null_count = self.df[col].isnull().sum()
            null_fraction = null_count / len(self.df) if len(self.df) > 0 else 0

            self.report.results.append(ValidationResult(
                check_name=f"nulls_{col}",
                passed=null_fraction <= max_null_fraction,
                severity=Severity.ERROR if null_fraction > 0.5 else Severity.WARNING,
                message=f"{col}: {null_count} nulls ({null_fraction:.1%})",
                details={"null_count": int(null_count), "null_fraction": round(null_fraction, 4)},
            ))

        return self

    def check_range(
        self,
        column: str,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
    ) -> "DataValidator":
        """Check that values fall within an expected range."""
        if column not in self.df.columns:
            return self

        values = self.df[column].dropna()
        violations = 0

        if min_val is not None:
            violations += (values < min_val).sum()
        if max_val is not None:
            violations += (values > max_val).sum()

        self.report.results.append(ValidationResult(
            check_name=f"range_{column}",
            passed=violations == 0,
            severity=Severity.WARNING,
            message=f"{column}: {violations} out-of-range values (range: [{min_val}, {max_val}])",
            details={"violations": int(violations), "min": min_val, "max": max_val},
        ))

        return self

    def check_uniqueness(
        self,
        columns: List[str],
    ) -> "DataValidator":
        """Check for duplicate rows based on specified columns."""
        existing = [c for c in columns if c in self.df.columns]
        if not existing:
            return self

        duplicates = self.df.duplicated(subset=existing).sum()

        self.report.results.append(ValidationResult(
            check_name=f"uniqueness_{'_'.join(existing)}",
            passed=duplicates == 0,
            severity=Severity.WARNING,
            message=f"{duplicates} duplicate rows on {existing}",
            details={"duplicate_count": int(duplicates)},
        ))

        return self

    def check_row_count(
        self,
        min_rows: int = 1,
        max_rows: Optional[int] = None,
    ) -> "DataValidator":
        """Check that row count is within expected bounds."""
        n = len(self.df)
        passed = n >= min_rows
        if max_rows is not None:
            passed = passed and n <= max_rows

        self.report.results.append(ValidationResult(
            check_name="row_count",
            passed=passed,
            severity=Severity.CRITICAL,
            message=f"{n} rows (expected: [{min_rows}, {max_rows or '∞'}])",
            details={"row_count": n},
        ))

        return self

    def validate(self) -> ValidationReport:
        """Return the validation report."""
        return self.report
