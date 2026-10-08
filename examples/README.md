# OpenKL Examples Gallery

A collection of 10 standalone, production-grade examples demonstrating real-world applications of OpenKL's columnar computing engine across financial engineering, geospatial logistics, AI/LLM retrieval, out-of-core data engineering, and scientific computing.

---

## Running the Examples

All examples are standalone Python scripts. Run any example using:

```bash
python3 examples/01_fintech_tick_analytics.py
```

Or run all 10 examples consecutively:

```bash
for script in examples/0*.py examples/10*.py; do
    echo "Running $script..."
    python3 "$script"
done
```

---

## Catalog of Examples

| Script | Domain | Description | Key OpenKL APIs |
| :--- | :--- | :--- | :--- |
| [`01_fintech_tick_analytics.py`](01_fintech_tick_analytics.py) | **Quantitative Finance** | 100k-tick VWAP calculation, bid-ask spreads, and rolling exponential moving averages (EWM). | `okl.DataFrame`, `okl.sql`, `Series.ewm()` |
| [`02_geospatial_logistics.py`](02_geospatial_logistics.py) | **Geospatial & GIS** | Dispatch couriers to customer orders using spatial grid partitioning and Haversine distance. | `openkl.geo.spatial_join`, `haversine_np` |
| [`03_graph_fraud_ring_detection.py`](03_graph_fraud_ring_detection.py) | **Graph Analytics** | Detect circular AML fraud loops and calculate PageRank centrality from transaction logs. | `openkl.graph.Graph`, `pagerank`, `connected_components` |
| [`04_rag_hybrid_vector_search.py`](04_rag_hybrid_vector_search.py) | **AI & RAG** | Hybrid vector embedding retrieval with Cosine Similarity (>20B dims/sec) and metadata filters. | `Series.vec.cosine_similarity`, `from_vectors` |
| [`05_time_series_anomaly_forecasting.py`](05_time_series_anomaly_forecasting.py) | **Time-Series / IoT** | FFT seasonality detection, rolling Z-score thermal anomaly flags, and Holt-Winters forecasting. | `openkl.ts.HoltWinters`, `rolling_zscore`, `decompose` |
| [`06_out_of_core_spill_aggregation.py`](06_out_of_core_spill_aggregation.py) | **Data Engineering** | High-cardinality GroupBy under tight RAM limits with automatic NVMe disk spill buffers. | `df.groupby_spill` |
| [`07_lakehouse_delta_streaming.py`](07_lakehouse_delta_streaming.py) | **Lakehouse & Streaming** | Federated SQL query joining live streaming trade events with historical Delta Lake dimensions. | `openkl.federated.FederatedEngine` |
| [`08_arrow_c_data_zero_copy_interop.py`](08_arrow_c_data_zero_copy_interop.py) | **Zero-Copy Interop** | Nanosecond-scale pointer exchange with PyArrow via the Arrow PyCapsule C Data Interface. | `openkl.c_data.to_c_array`, `from_c_array` |
| [`09_differential_privacy_analytics.py`](09_differential_privacy_analytics.py) | **Privacy & Security** | (ε, δ)-Differential Privacy reporting on HR salary data with Laplace noise and AES-256-GCM. | `df.crypto.dp_mean`, `AESGCMColumnCrypto` |
| [`10_multi_modal_tensor_pipeline.py`](10_multi_modal_tensor_pipeline.py) | **Multi-Modal AI** | Decode binary image blobs into normalized float32 tensors and extract feature vectors. | `df.media.metadata`, `decode_images`, `extract_features` |
