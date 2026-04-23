# Real-Time Data Pipeline for ML

End-to-end data pipeline with batch and streaming ingestion, feature engineering, offline/online feature store, data quality validation, distribution drift detection, and ML-ready dataset generation. Built with PySpark patterns, DuckDB, and Parquet (Delta Lake-style).

## Theory & Background

### The Feature Engineering Problem

Raw data is rarely suitable for machine learning. Between a database row and a model-ready tensor lies a gauntlet of transformations: timestamps become cyclical features, raw values become rolling aggregates, categorical strings become numeric encodings, and all of it must happen without accidentally leaking future information into training examples.

Getting this wrong is insidious. A model trained on features computed from the full dataset — including future data points — will show excellent offline metrics and fail silently in production. A feature store that serves stale values will cause training-serving skew: the model learned from fresh features but predicts on old ones. A pipeline that doesn't monitor distribution shifts will degrade gradually, with no alarm until a downstream metric collapses.

This project implements a disciplined pipeline that guarantees three properties: **correctness** (no future leakage in time-series joins), **freshness** (features reflect recent data via streaming micro-batches), and **quality** (schema conformance, bounded nulls, stable distributions). Think of it as the plumbing that makes ML systems reliable — unglamorous, but the first thing that breaks when it's missing.

### Pipeline Architecture

The system is organized as a directed flow from raw sources through validation, transformation, and storage to ML-ready output. Each stage is independently testable and composable:

```mermaid
flowchart TD
    subgraph Ingestion
        CSV[CSV Files] --> BL[Batch Loader]
        PQ[Parquet Files] --> BL
        JSON[JSON / JSONL] --> BL
        STREAM[Streaming Source] --> SL[Stream Simulator]
        SL --> MB[Micro-Batch Processor]
    end

    subgraph Quality
        BL --> DV[Data Validator]
        MB --> DV
        DV -->|Schema + Null + Range| QR[Quality Report]
        DV --> DD[Drift Detector]
        DD -->|KS / Chi² Tests| DR[Drift Report]
    end

    subgraph "Feature Engineering"
        DV --> TF[Transformations]
        TF -->|Time Features| T1[Hour / DoW / Quarter]
        TF -->|Rolling Windows| T2[Mean / Std / Min / Max]
        TF -->|Lag Features| T3[Shift 1 / 3 / 7]
        TF -->|Interactions| T4[Multiply / Ratio / Diff]
        TF --> ENC[Encode + Normalize]
    end

    subgraph "Feature Store"
        ENC --> OFS[Offline Store<br/>Parquet + DuckDB]
        ENC --> ONS[Online Store<br/>DuckDB]
        OFS -->|Point-in-Time Join| PIT[Training Data]
        ONS -->|Low-Latency Lookup| SERVE[Serving]
    end

    subgraph Output
        PIT --> DSB[Dataset Builder]
        DSB --> TRAIN[train.parquet]
        DSB --> VAL[val.parquet]
        DSB --> TEST[test.parquet]
    end
```

Data enters from the left (batch files or streaming sources), passes through validation gates, gets transformed into features, lands in a dual-mode feature store, and exits as train/val/test splits ready for model training. The key design choice is that validation happens *before* transformation — bad data is caught early, not after expensive feature computation.

### Data Quality: Catching Problems Before They Propagate

Data quality is the first line of defense. A single corrupted column can silently poison thousands of derived features. The validator uses a fluent API that chains checks and produces an aggregated report with severity levels.

The intuition behind quality metrics is simple: for each column, measure how "complete" and "well-behaved" the values are. **Completeness** asks what fraction of values are non-null. For a column $x$ with $N$ total values:

```math
C(x) = 1 - \frac{|\{i : x_i = \text{null}\}|}{N}
```

A completeness of $C(x) = 0.95$ means 5% of values are missing. Whether that's acceptable depends on the column — a nullable "middle name" field at 0.70 is fine; a primary key at 0.95 is a crisis.

**Range validation** checks that numeric values fall within expected bounds $[a, b]$. The fraction of in-range values is:

```math
V_{\text{range}}(x) = \frac{|\{i : a \le x_i \le b\}|}{N}
```

For example, an "age" column should satisfy $V_{\text{range}}(x) = 1.0$ for bounds $[0, 150]$. A value of 0.98 means 2% of records have impossible ages — likely data corruption or encoding errors.

The **overall quality score** aggregates across all $M$ validated columns. A column passes if it meets both its completeness threshold $\tau_c$ and range threshold $\tau_v$:

```math
Q = \frac{1}{M} \sum_{j=1}^{M} \mathbb{1}\left[ C(x_j) \ge \tau_c \;\wedge\; V_{\text{range}}(x_j) \ge \tau_v \right]
```

where $\mathbb{1}[\cdot]$ is the indicator function. A quality score of $Q = 1.0$ means every column passed every check. The thresholds are configurable per-column — a strict pipeline might set $\tau_c = 0.99$ for critical features and $\tau_c = 0.80$ for optional ones.

The validator also checks **schema conformance** (expected columns exist with correct types), **uniqueness** (no duplicate rows on key columns), and **row count bounds** (the dataset isn't suspiciously empty or bloated). Each check produces a result with a severity level (INFO, WARNING, ERROR, CRITICAL), and the report only fails on ERROR or CRITICAL violations.

### Validation Lifecycle

Each validation check transitions through a state machine. Understanding these states helps diagnose why a pipeline run was rejected:

```mermaid
stateDiagram-v2
    [*] --> Pending: Check registered
    Pending --> Running: Validator.validate() called
    Running --> Passed: All assertions hold
    Running --> Warning: Soft threshold exceeded
    Running --> Failed: Hard threshold violated
    Warning --> Aggregated: Severity < ERROR
    Passed --> Aggregated: Added to report
    Failed --> Aggregated: Added to report
    Aggregated --> ReportPass: All ERROR/CRITICAL checks passed
    Aggregated --> ReportFail: Any ERROR/CRITICAL check failed
    ReportPass --> [*]
    ReportFail --> [*]
```

The key distinction is between WARNING and ERROR severity. A WARNING (e.g., 3% nulls in an optional column) is logged but doesn't block the pipeline. An ERROR (e.g., missing primary key column) halts processing. This lets teams set strict gates on critical columns while tolerating noise in less important ones.

### Distribution Drift Detection

Feature distributions shift over time. Users change behavior, data sources get reformatted, upstream ETL jobs introduce bugs. A model trained on last month's distribution will degrade if this month's data looks fundamentally different. Drift detection catches these shifts before they reach the model.

The core idea is hypothesis testing: given a reference distribution (from training data) and a current distribution (from production), is the difference statistically significant or just sampling noise?

**For numeric features**, the pipeline uses the Kolmogorov-Smirnov (KS) test. The KS statistic measures the maximum vertical distance between two empirical cumulative distribution functions (CDFs):

```math
D_n = \sup_x \left| F_{\text{ref}}(x) - F_{\text{cur}}(x) \right|
```

where $F_{\text{ref}}(x)$ and $F_{\text{cur}}(x)$ are the empirical CDFs of the reference and current distributions. Intuitively, if you plot both CDFs on the same axes, $D_n$ is the widest gap between the two curves. A small gap means the distributions are similar; a large gap means something changed.

The null hypothesis is "both samples come from the same distribution." When the p-value falls below the significance level $\alpha$ (default 0.05), we reject the null and flag the feature as drifted. The KS test is distribution-free — it makes no assumptions about the shape of the underlying distribution — which makes it robust for real-world feature data that is rarely Gaussian.

**For categorical features**, the pipeline uses the chi-squared ($\chi^2$) test, which compares observed category frequencies against expected frequencies derived from the reference distribution:

```math
\chi^2 = \sum_{i=1}^{k} \frac{(O_i - E_i)^2}{E_i}
```

where $O_i$ are the observed counts in the current data, $E_i$ are the expected counts (reference proportions scaled to the current sample size), and $k$ is the number of categories. A large $\chi^2$ value means the category distribution has shifted — perhaps a new category appeared, or a previously common category became rare.

The pipeline also supports the **Wasserstein distance** (earth mover's distance) for numeric features, with p-values computed via permutation testing. The Wasserstein distance measures the minimum "work" needed to transform one distribution into another:

```math
W(P, Q) = \inf_{\gamma \in \Gamma(P, Q)} \mathbb{E}_{(x, y) \sim \gamma} \left[ |x - y| \right]
```

where $\Gamma(P, Q)$ is the set of all joint distributions with marginals $P$ and $Q$. Unlike the KS statistic, which only captures the worst-case pointwise difference, Wasserstein captures the overall shape difference. It's more sensitive to shifts in the tails of distributions, which is useful for detecting subtle drift in features like transaction amounts or latency measurements.

### Drift Detection Tradeoffs

| Test | Best For | Strengths | Weaknesses |
|------|----------|-----------|------------|
| KS test | Numeric features | Distribution-free, fast, well-understood p-values | Sensitive to sample size, misses tail changes |
| Chi-squared | Categorical features | Handles any number of categories | Requires sufficient expected counts per cell ($E_i \ge 5$) |
| Wasserstein | Numeric features (subtle drift) | Captures full distribution shape, sensitive to tails | Permutation p-values are expensive ($O(n \cdot B)$ for $B$ permutations) |

A practical drift monitoring strategy runs KS tests on all numeric features daily (cheap, fast) and Wasserstein tests weekly on high-value features (more sensitive, more expensive). The significance level $\alpha$ should be adjusted for multiple comparisons — testing 100 features at $\alpha = 0.05$ will produce ~5 false positives by chance. Bonferroni correction ($\alpha' = \alpha / M$) or false discovery rate control addresses this.

### Feature Engineering: From Raw Values to Model Inputs

Feature engineering transforms raw columns into representations that capture patterns a model can exploit. The pipeline implements four families of transformations, each targeting a different kind of signal.

**Time features** extract cyclical and calendar patterns from timestamps. A raw timestamp like `2024-03-15 14:30:00` becomes six features: hour (14), day of week (4 = Friday), month (3), is_weekend (0), quarter (1), and day of year (75). These capture patterns like "sales spike on weekends" or "traffic drops in Q4" that a model can't learn from a raw epoch integer.

**Rolling window features** compute statistics over sliding windows of configurable size. For a value column $v$ and window size $w$, the rolling mean at position $t$ is:

```math
\bar{v}_t^{(w)} = \frac{1}{\min(t, w)} \sum_{i=\max(1, t-w+1)}^{t} v_i
```

The pipeline computes mean, standard deviation, min, and max for each window size (default: 7, 14, 30). Rolling features capture trends and volatility — a rising rolling mean indicates an upward trend, while a high rolling standard deviation indicates instability.

**Lag features** are simply shifted copies of a column: $v_{t-1}$, $v_{t-3}$, $v_{t-7}$. They give the model direct access to recent history. The choice of lag periods depends on the domain — daily data might use lags of 1, 7, and 30 (yesterday, last week, last month), while hourly data might use 1, 24, and 168.

**Interaction features** capture relationships between column pairs through arithmetic operations: multiply ($a \times b$), ratio ($a / b$), difference ($a - b$), and sum ($a + b$). These are useful when the signal lives in the relationship between features rather than in either feature alone — for example, price-to-earnings ratio in financial data, or click-through rate (clicks / impressions) in advertising.

### Feature Store: Dual-Store Architecture

The feature store follows a pattern common in production ML systems: separate stores optimized for different access patterns. The **offline store** (Parquet + DuckDB) handles batch reads for training data generation. The **online store** (DuckDB) handles low-latency point lookups for real-time inference.

```mermaid
classDiagram
    class FeatureTable {
        +name: str
        +entity_col: str
        +timestamp_col: str
        +columns: List~str~
        +num_rows: int
        +description: str
    }

    class OfflineFeatureStore {
        -base_path: Path
        -conn: DuckDB
        -_registry: Dict
        +register_feature_table()
        +get_features()
        +point_in_time_join()
        +query(sql)
        +list_tables()
    }

    class OnlineFeatureStore {
        -conn: DuckDB
        -_tables: Dict
        +create_table()
        +upsert()
        +get()
    }

    class DatasetBuilder {
        +build_dataset()
        +save_dataset()
    }

    OfflineFeatureStore --> FeatureTable : registers
    OnlineFeatureStore --> FeatureTable : serves
    OfflineFeatureStore --> DatasetBuilder : feeds training data
```

Both stores share a registration API — you define a feature table once and materialize it to both stores. The offline store persists features as Parquet files and registers them in DuckDB for SQL queries. The online store keeps the latest feature values per entity in a DuckDB table optimized for point lookups.

**Point-in-time correctness** is the critical property of the offline store. When generating training data, you need features *as they existed at the time of each training example*, not as they exist now. Without this, future information leaks into training — the model sees features that wouldn't have been available at prediction time.

For each entity at timestamp $t$, the point-in-time join retrieves the most recent feature row where $\text{event\_time} \le t$. This is implemented via DuckDB's `LATERAL` join:

```mermaid
sequenceDiagram
    participant Client
    participant OfflineStore
    participant DuckDB
    participant Parquet

    Client->>OfflineStore: point_in_time_join(entities, tables)
    OfflineStore->>DuckDB: Register entity DataFrame
    loop For each feature table
        OfflineStore->>DuckDB: LATERAL JOIN<br/>(event_time ≤ entity_time)
        DuckDB->>Parquet: Read feature table
        Parquet-->>DuckDB: Feature rows
        DuckDB-->>OfflineStore: Joined result
    end
    OfflineStore-->>Client: Training DataFrame (no leakage)
```

The `LATERAL` keyword is essential — it allows the subquery to reference columns from the outer query (the entity timestamp), enabling the "most recent feature before time $t$" logic. Without lateral joins, you'd need a correlated subquery or a window function with a self-join, both of which are slower and harder to read.

### Streaming Ingestion: Micro-Batch Processing

Real-time data arrives continuously, but most feature engineering logic is batch-oriented. The streaming module bridges this gap by simulating a streaming source (Kafka, Kinesis) as a sequence of micro-batches — small DataFrames processed one at a time with configurable batch sizes and event-time windowing.

The `StreamSimulator` reads a static dataset in chunks, yielding `MicroBatch` objects with metadata (batch ID, timestamp, window bounds). The `StreamProcessor` applies a chain of transformation functions to each batch and collects results. This mirrors Spark Structured Streaming semantics: each micro-batch is a small DataFrame that flows through the same transformation pipeline as batch data.

```mermaid
gantt
    title Micro-Batch Streaming Timeline
    dateFormat X
    axisFormat %s

    section Ingestion
        Batch 1 (100 rows)    :0, 2
        Batch 2 (100 rows)    :2, 4
        Batch 3 (100 rows)    :4, 6
        Batch 4 (87 rows)     :6, 8

    section Validation
        Validate Batch 1      :1, 3
        Validate Batch 2      :3, 5
        Validate Batch 3      :5, 7
        Validate Batch 4      :7, 9

    section Transformation
        Transform Batch 1     :2, 5
        Transform Batch 2     :4, 7
        Transform Batch 3     :6, 9
        Transform Batch 4     :8, 11

    section Feature Store
        Write Batch 1         :5, 6
        Write Batch 2         :7, 8
        Write Batch 3         :9, 10
        Write Batch 4         :11, 12
```

Each batch flows through ingestion → validation → transformation → store write. Batches overlap in processing — while batch 2 is being validated, batch 1 is already being transformed. This pipelining keeps throughput high even though each individual stage is synchronous.

### Dataset Building: Train/Val/Test Splits

The final stage converts feature-engineered data into ML-ready splits. The dataset builder supports three splitting strategies:

- **Random split**: Shuffles rows and divides by ratio (default 70/15/15). Simple and appropriate for i.i.d. data.
- **Time-based split**: Sorts by a timestamp column and splits chronologically. Training data comes from the past, validation from the near future, test from the far future. This prevents temporal leakage and gives a realistic estimate of production performance.
- **Stratified split**: Preserves the target class distribution across all splits. Essential for imbalanced classification problems where random splitting might leave rare classes underrepresented in the validation set.

Time-based splitting is the default for any dataset with a timestamp column, because it most closely mirrors production conditions. A model will always predict on data from the future relative to its training set — the evaluation should reflect this.

### Tradeoffs and Alternatives

| Decision | Choice | Alternative | Why |
|----------|--------|-------------|-----|
| Feature store backend | DuckDB + Parquet | Redis (online), Feast (managed) | DuckDB is embedded, zero-ops, supports SQL and lateral joins natively |
| Drift detection | KS + Chi-squared | PSI (Population Stability Index), Jensen-Shannon divergence | KS is distribution-free with well-understood p-values; PSI requires binning choices |
| Streaming model | Micro-batch simulation | True streaming (Flink, Kafka Streams) | Micro-batch is simpler, testable without infrastructure, same API as batch |
| Normalization | Standard (z-score) default | MinMax, Robust (IQR) | Z-score is most common; robust normalization available for outlier-heavy data |
| Split strategy | Time-based default | Random, stratified | Time-based prevents temporal leakage, which is the most common silent failure mode |
| Storage format | Parquet | Delta Lake, Iceberg | Parquet is the simplest correct choice; Delta/Iceberg add ACID but require more infrastructure |

**When DuckDB isn't enough**: DuckDB is single-node. For datasets exceeding ~100GB or requiring concurrent writes from multiple processes, a distributed feature store (Feast on Redis/BigQuery, or Tecton) is necessary. The API in this project is designed to be swappable — the `OfflineFeatureStore` and `OnlineFeatureStore` classes can be reimplemented against any backend without changing the pipeline code.

**When micro-batch streaming breaks down**: The micro-batch model assumes that processing time per batch is shorter than the arrival interval. If transformation is expensive (e.g., large rolling windows) and data arrives fast, batches will queue up and latency will grow unboundedly. True streaming frameworks handle this with backpressure mechanisms that slow the source when the sink can't keep up.

### Key References

- Zaharia et al., "Lakehouse: A New Generation of Open Platforms that Unify Data Warehousing and Advanced Analytics" (2021) — [CIDR](http://cidrdb.org/cidr2021/papers/cidr2021_paper17.pdf)
- Armbrust et al., "Delta Lake: High-Performance ACID Table Storage over Cloud Object Stores" (2020) — [VLDB](https://www.vldb.org/pvldb/vol13/p3411-armbrust.pdf)
- Polyzotis et al., "Data Validation for Machine Learning" (2019) — [MLSys](https://mlsys.org/Conferences/2019/doc/2019/167.pdf)
- Schelter et al., "Automating Large-Scale Data Quality Verification" (2018) — [VLDB](http://www.vldb.org/pvldb/vol11/p1781-schelter.pdf)
- Massey, "The Kolmogorov-Smirnov Test for Goodness of Fit" (1951) — [JASA](https://doi.org/10.1080/01621459.1951.10500769)

## Real-World Applications

Reliable ML data pipelines ensure that the features a model trains on match what it sees in production, preventing silent failures that erode prediction quality over time. Organizations that invest in feature infrastructure ship models faster, catch data issues before they reach customers, and maintain trust in ML-driven decisions.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Fintech | Real-time fraud scoring with point-in-time feature joins that prevent data leakage across transaction histories | Reduced false declines by ensuring models train on temporally correct features, protecting revenue on legitimate transactions |
| E-commerce | Personalization features (rolling purchase averages, session behavior lags) served from a dual online/offline store | Faster model iteration cycles — new recommendation features go from idea to production in days instead of weeks |
| Adtech | Drift detection on bid-request distributions to catch upstream data format changes before they degrade click-through predictions | Early warning on feature drift prevents silent model degradation that would otherwise waste ad spend for weeks before detection |
| Insurance | Data quality validation gates on claims ingestion pipelines, enforcing schema conformance and null thresholds on policy data | Fewer downstream model errors from corrupted or incomplete records, reducing manual review burden on actuarial teams |
| Logistics | Streaming micro-batch ingestion of GPS and sensor telemetry, with rolling window features for delivery time prediction | Near-real-time feature freshness enables accurate ETA predictions that adapt to current traffic and weather conditions |

## Project Structure

```
data-pipeline/
├── src/
│   ├── ingestion/
│   │   ├── batch_loader.py        # CSV, Parquet, JSON loading with directory scan
│   │   └── stream_loader.py       # Micro-batch streaming simulation
│   ├── features/
│   │   ├── transformations.py     # Time, rolling, lag, interaction features
│   │   └── feature_store.py       # Offline (Parquet) + online (DuckDB) stores
│   ├── quality/
│   │   ├── validators.py          # Schema, null, range, uniqueness checks
│   │   └── drift_detector.py      # KS test, chi-squared, Wasserstein distance
│   └── output/
│       └── dataset_builder.py     # Train/val/test splits with time-aware splitting
├── data/
│   └── raw/
│       └── generate_sample.py     # Sample data generator
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Load and validate raw data
python -m src.ingestion.batch_loader --input data/raw/

# Run feature engineering
python -m src.features.transformations --output data/features/

# Build ML-ready dataset with train/val/test splits
python -m src.output.dataset_builder
```

## Implementation Details

### What makes this non-trivial

- **Point-in-time joins**: The offline feature store uses DuckDB `LATERAL` joins to guarantee no future leakage — for each training example at time $t$, only features with $\text{event\_time} \le t$ are included. This is the single most important correctness property in the entire pipeline.
- **Dual-store architecture**: Offline store (Parquet-backed, SQL-queryable) for batch training and online store (DuckDB) for low-latency serving, with a shared registration API. Both stores are backed by the same feature definitions, eliminating training-serving skew from inconsistent feature logic.
- **Statistical drift detection**: Kolmogorov-Smirnov for numeric features, chi-squared for categorical, with permutation-based p-values for Wasserstein distance. The detector runs on reference vs. current distributions and produces per-feature drift reports with test statistics and p-values.
- **Composable validation**: Fluent API (`validator.check_schema(...).check_nulls(...).check_range(...).validate()`) with four severity levels and aggregated reporting. The pipeline halts on ERROR/CRITICAL but continues through WARNING/INFO, giving teams fine-grained control over quality gates.
- **Streaming simulation**: Micro-batch processor with configurable batch sizes, event-time windowing, and pluggable transform chains — mirrors Spark Structured Streaming semantics without requiring a Spark cluster.
