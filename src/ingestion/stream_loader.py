"""Streaming data ingestion simulation.

Simulates a streaming data source (e.g., Kafka, Kinesis) by reading
a file in micro-batches with configurable arrival rates and windowing.
"""

import time
import pandas as pd
from typing import Iterator, Callable, Optional, List, Dict, Any
from dataclasses import dataclass, field


@dataclass
class MicroBatch:
    """A single micro-batch of streaming data."""
    batch_id: int
    data: pd.DataFrame
    timestamp: float
    num_records: int
    window_start: Optional[float] = None
    window_end: Optional[float] = None


class StreamSimulator:
    """Simulate a streaming data source from a static dataset.

    Reads a DataFrame in micro-batches, simulating real-time arrival.

    Args:
        data: Source DataFrame to stream from.
        batch_size: Records per micro-batch.
        delay_seconds: Delay between batches (0 for no delay).
        timestamp_col: Column to use for event time (None for processing time).
    """

    def __init__(
        self,
        data: pd.DataFrame,
        batch_size: int = 100,
        delay_seconds: float = 0.0,
        timestamp_col: Optional[str] = None,
    ):
        self.data = data.copy()
        self.batch_size = batch_size
        self.delay_seconds = delay_seconds
        self.timestamp_col = timestamp_col
        self._batch_counter = 0

        # Sort by timestamp if available
        if timestamp_col and timestamp_col in self.data.columns:
            self.data = self.data.sort_values(timestamp_col).reset_index(drop=True)

    def stream(self) -> Iterator[MicroBatch]:
        """Yield micro-batches from the source data.

        Yields:
            MicroBatch objects with data and metadata.
        """
        total_rows = len(self.data)

        for start in range(0, total_rows, self.batch_size):
            end = min(start + self.batch_size, total_rows)
            batch_data = self.data.iloc[start:end].copy()

            self._batch_counter += 1

            batch = MicroBatch(
                batch_id=self._batch_counter,
                data=batch_data,
                timestamp=time.time(),
                num_records=len(batch_data),
            )

            # Set window bounds from timestamp column
            if self.timestamp_col and self.timestamp_col in batch_data.columns:
                batch.window_start = batch_data[self.timestamp_col].min()
                batch.window_end = batch_data[self.timestamp_col].max()

            yield batch

            if self.delay_seconds > 0:
                time.sleep(self.delay_seconds)

    @property
    def total_batches(self) -> int:
        return (len(self.data) + self.batch_size - 1) // self.batch_size


class StreamProcessor:
    """Process a stream of micro-batches with transformations.

    Applies a chain of transformation functions to each micro-batch
    and collects results.

    Args:
        transforms: List of functions that take and return a DataFrame.
        on_batch: Optional callback called after each batch is processed.
    """

    def __init__(
        self,
        transforms: Optional[List[Callable[[pd.DataFrame], pd.DataFrame]]] = None,
        on_batch: Optional[Callable[[MicroBatch], None]] = None,
    ):
        self.transforms = transforms or []
        self.on_batch = on_batch
        self.processed_batches: List[MicroBatch] = []
        self.total_records = 0

    def process_stream(self, stream: Iterator[MicroBatch]) -> pd.DataFrame:
        """Process all micro-batches from a stream.

        Args:
            stream: Iterator of MicroBatch objects.

        Returns:
            Combined DataFrame of all processed batches.
        """
        all_dfs = []

        for batch in stream:
            df = batch.data

            # Apply transforms
            for transform in self.transforms:
                df = transform(df)

            batch.data = df
            self.processed_batches.append(batch)
            self.total_records += len(df)
            all_dfs.append(df)

            if self.on_batch:
                self.on_batch(batch)

        if not all_dfs:
            return pd.DataFrame()

        return pd.concat(all_dfs, ignore_index=True)

    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics."""
        return {
            "total_batches": len(self.processed_batches),
            "total_records": self.total_records,
            "avg_batch_size": (
                self.total_records / len(self.processed_batches)
                if self.processed_batches else 0
            ),
        }
