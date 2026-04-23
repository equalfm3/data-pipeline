"""Offline and online feature store using DuckDB and Parquet."""

import os
import time
import json
from pathlib import Path
from typing import List, Optional, Dict, Any

import pandas as pd
import duckdb


class OfflineFeatureStore:
    """Offline feature store backed by Parquet files with DuckDB queries.

    Stores feature tables as Parquet files organized by entity and timestamp.
    Supports point-in-time joins for training data generation.

    Args:
        base_path: Root directory for feature storage.
    """

    def __init__(self, base_path: str = "./feature_store"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect()
        self._registry: Dict[str, Dict] = {}

    def register_feature_table(
        self,
        name: str,
        df: pd.DataFrame,
        entity_col: str,
        timestamp_col: Optional[str] = None,
        description: str = "",
    ):
        """Register and persist a feature table.

        Args:
            name: Feature table name.
            df: DataFrame with features.
            entity_col: Column identifying the entity (e.g., user_id).
            timestamp_col: Optional event timestamp column.
            description: Human-readable description.
        """
        table_path = self.base_path / f"{name}.parquet"
        df.to_parquet(str(table_path), index=False)

        self._registry[name] = {
            "path": str(table_path),
            "entity_col": entity_col,
            "timestamp_col": timestamp_col,
            "columns": list(df.columns),
            "num_rows": len(df),
            "description": description,
            "created_at": time.time(),
        }

        # Register in DuckDB
        self.conn.execute(
            f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_parquet('{table_path}')"
        )

        print(f"Registered feature table '{name}': {len(df)} rows, {len(df.columns)} cols")

    def get_features(
        self,
        table_name: str,
        entity_ids: Optional[List] = None,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Retrieve features from the store.

        Args:
            table_name: Feature table name.
            entity_ids: Optional filter by entity IDs.
            columns: Optional subset of columns.

        Returns:
            DataFrame with requested features.
        """
        if table_name not in self._registry:
            raise ValueError(f"Unknown feature table: {table_name}")

        meta = self._registry[table_name]
        col_str = ", ".join(columns) if columns else "*"
        query = f"SELECT {col_str} FROM {table_name}"

        if entity_ids is not None:
            entity_col = meta["entity_col"]
            ids_str = ", ".join(f"'{eid}'" for eid in entity_ids)
            query += f" WHERE {entity_col} IN ({ids_str})"

        return self.conn.execute(query).fetchdf()

    def point_in_time_join(
        self,
        entity_df: pd.DataFrame,
        feature_tables: List[str],
        entity_col: str,
        timestamp_col: str,
    ) -> pd.DataFrame:
        """Point-in-time correct join for training data.

        For each entity at each timestamp, retrieves the latest features
        that were available at that point in time (no future leakage).

        Args:
            entity_df: DataFrame with entity IDs and timestamps.
            feature_tables: List of feature table names to join.
            entity_col: Entity column name.
            timestamp_col: Timestamp column name.

        Returns:
            Joined DataFrame with features as of each timestamp.
        """
        # Register entity DataFrame
        self.conn.register("entity_df", entity_df)
        result = entity_df.copy()

        for table_name in feature_tables:
            meta = self._registry[table_name]
            feat_ts = meta.get("timestamp_col")

            if feat_ts:
                # Point-in-time join: get latest feature before entity timestamp
                query = f"""
                    SELECT e.*, f.*
                    FROM entity_df e
                    LEFT JOIN LATERAL (
                        SELECT * FROM {table_name} ft
                        WHERE ft.{meta['entity_col']} = e.{entity_col}
                          AND ft.{feat_ts} <= e.{timestamp_col}
                        ORDER BY ft.{feat_ts} DESC
                        LIMIT 1
                    ) f ON TRUE
                """
            else:
                # Simple join without time constraint
                query = f"""
                    SELECT e.*, f.*
                    FROM entity_df e
                    LEFT JOIN {table_name} f
                    ON e.{entity_col} = f.{meta['entity_col']}
                """

            try:
                result = self.conn.execute(query).fetchdf()
                self.conn.register("entity_df", result)
            except Exception as e:
                print(f"Warning: join with {table_name} failed: {e}")

        return result

    def query(self, sql: str) -> pd.DataFrame:
        """Run an arbitrary SQL query against the feature store."""
        return self.conn.execute(sql).fetchdf()

    def list_tables(self) -> Dict[str, Dict]:
        """List all registered feature tables."""
        return {
            name: {k: v for k, v in meta.items() if k != "path"}
            for name, meta in self._registry.items()
        }


class OnlineFeatureStore:
    """Online feature store backed by DuckDB for low-latency lookups.

    Stores the latest feature values per entity for real-time serving.

    Args:
        db_path: Path to DuckDB database file (None for in-memory).
    """

    def __init__(self, db_path: Optional[str] = None):
        self.conn = duckdb.connect(db_path or ":memory:")
        self._tables: Dict[str, str] = {}  # table_name -> entity_col

    def create_table(
        self,
        name: str,
        entity_col: str,
        schema: Dict[str, str],
    ):
        """Create an online feature table.

        Args:
            name: Table name.
            entity_col: Primary entity column.
            schema: Column name -> SQL type mapping.
        """
        cols = ", ".join(f"{col} {dtype}" for col, dtype in schema.items())
        self.conn.execute(f"CREATE TABLE IF NOT EXISTS {name} ({cols})")
        self._tables[name] = entity_col

    def upsert(self, table_name: str, df: pd.DataFrame):
        """Upsert (insert or update) feature values.

        Args:
            table_name: Target table.
            df: DataFrame with features to upsert.
        """
        entity_col = self._tables[table_name]

        # Delete existing rows for these entities
        entity_ids = df[entity_col].unique()
        ids_str = ", ".join(f"'{eid}'" for eid in entity_ids)
        self.conn.execute(f"DELETE FROM {table_name} WHERE {entity_col} IN ({ids_str})")

        # Insert new rows
        self.conn.register("_upsert_df", df)
        self.conn.execute(f"INSERT INTO {table_name} SELECT * FROM _upsert_df")

    def get(
        self,
        table_name: str,
        entity_ids: List[str],
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Get features for specific entities.

        Args:
            table_name: Feature table.
            entity_ids: Entity IDs to look up.
            columns: Optional column subset.

        Returns:
            DataFrame with features.
        """
        entity_col = self._tables[table_name]
        col_str = ", ".join(columns) if columns else "*"
        ids_str = ", ".join(f"'{eid}'" for eid in entity_ids)
        query = f"SELECT {col_str} FROM {table_name} WHERE {entity_col} IN ({ids_str})"
        return self.conn.execute(query).fetchdf()
