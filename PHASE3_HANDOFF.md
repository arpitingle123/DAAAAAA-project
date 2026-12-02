# Phase 3 Handoff — PaySim Integration & Graph-ML Feature Pipeline

**Project:** RingScope | **Branch:** `v2` | **Status:** Phase 3 Complete

---

## 1. Dataset Status & Type-Filtering Decision
- **Source:** PaySim Synthetic Financial Dataset (`data/paysim/paysim.csv`, 493.5 MB).
- **Raw Volume:** 6,362,620 transactions | 8,213 fraud instances (**0.1291% class imbalance**).
- **Type-Filtering Invariant:** Empirical verification confirmed fraud occurs strictly in:
  - `CASH_OUT`: 4,116 fraud cases out of 2,237,500 transactions.
  - `TRANSFER`: 4,097 fraud cases out of 532,909 transactions.
  - `PAYMENT`, `CASH_IN`, `DEBIT`: 0 fraud cases (0.000%).
- **Filtered Subset:** Retained 2,770,409 rows (`TRANSFER` + `CASH_OUT`), capturing **100.0% of fraud instances** with an enriched fraud rate of 0.2965%.

---

## 2. Feature Schema & Engineering ([`FEATURES.md`](file:///c:/VS%20code/DAA/FEATURES.md))
- **Node-Level Features (25 columns):**
  - *Graph Topology:* `in_degree`, `out_degree`, `total_degree`, `local_clustering_coefficient`.
  - *Densest Subgraph Signals:* `in_peeled_cluster` (peeling membership), `densest_cluster_density`.
  - *Transaction Signals:* `total_amount_sent`, `avg_amount_sent`, `tx_count_sent`, `total_amount_received`, `avg_amount_received`, `tx_count_received`, `total_amount`, `total_tx_count`, `avg_tx_amount`.
  - *Domain Discrepancy & Behavioral:* `balance_inconsistency_orig_max/avg`, `balance_inconsistency_dest_max/avg`, `has_balance_inconsistency`, `cash_out_count`, `transfer_count`, `cash_out_to_transfer_ratio`.
  - *Target Label:* `is_fraud` (strictly isolated from model feature matrix $X$).
- **Cluster-Level Features:** `cluster_density`, `cluster_size`, `avg_in/out_degree` (internal vs external), internal-to-external degree ratio, internal transaction volume, `fraud_tx_fraction` (training label only).
- **Leakage Prevention:** `get_node_feature_matrix()` and `get_cluster_feature_matrix()` guarantee 0 label leakage. Zero silent NaNs across all columns.

---

## 3. Key File Locations
| Component | File Path |
| :--- | :--- |
| **PaySim Data & Loader** | [`data/paysim/paysim.csv`](file:///c:/VS%20code/DAA/data/paysim/paysim.csv), [`data/paysim_loader.py`](file:///c:/VS%20code/DAA/data/paysim_loader.py) |
| **Feature Pipeline** | [`ringscope/features.py`](file:///c:/VS%20code/DAA/ringscope/features.py), [`scripts/build_feature_table.py`](file:///c:/VS%20code/DAA/scripts/build_feature_table.py) |
| **Processed Dataset** | [`data/processed/paysim_features.parquet`](file:///c:/VS%20code/DAA/data/processed/paysim_features.parquet) (256,855 accounts, 15.2 MB) |
| **Feature Schema Spec** | [`FEATURES.md`](file:///c:/VS%20code/DAA/FEATURES.md) |
| **EDA & Validation Script** | [`experiments/eda_paysim.py`](file:///c:/VS%20code/DAA/experiments/eda_paysim.py) |
| **EDA Plots** | [`results/eda_class_balance.png`](file:///c:/VS%20code/DAA/results/eda_class_balance.png), [`results/eda_amount_distribution.png`](file:///c:/VS%20code/DAA/results/eda_amount_distribution.png), [`results/eda_degree_distribution.png`](file:///c:/VS%20code/DAA/results/eda_degree_distribution.png), [`results/eda_density_distribution.png`](file:///c:/VS%20code/DAA/results/eda_density_distribution.png) |
| **Unit Tests (182 total)** | [`tests/test_features.py`](file:///c:/VS%20code/DAA/tests/test_features.py) (6/6 passed) |
| **Changelog Record** | [`CHANGELOG.md`](file:///c:/VS%20code/DAA/CHANGELOG.md) |

---

## 4. EDA Finding: Density vs Fraud Labels
- **Sanity Check Outcome:** Fraud accounts do **not** reside in denser clusters than legitimate accounts.
  - *Fraud Mean Cluster Density:* **0.8143** (Median: 0.8106 | Mean Degree: 1.255)
  - *Non-Fraud Mean Cluster Density:* **0.8742** (Median: 0.8750 | Mean Degree: 1.646)
- **Topological Explanation:** PaySim simulates fraud as isolated 1-to-1 transfer/cash-out pairs ($k=2, \lambda=0.5$), whereas legitimate business accounts interact with high-degree merchant hubs forming denser trees ($\lambda \to 0.875$).
- **Dominant Predictive Signals:** Mean transaction amount is **3.29x higher** for fraud ($1,549,322 vs $470,616), combined with strong balance inconsistency signals and cash-out/transfer ratios.

---

## 5. What Phase 4 Needs to Pick Up
1. **Load Parquet Directly:** Ingest `data/processed/paysim_features.parquet` (256,855 accounts, 16,382 fraud labels).
2. **Feature Extraction:** Call `ringscope.features.get_node_feature_matrix(df)` to retrieve $X$ with zero label leakage.
3. **ML Modeling:** Train tabular/graph baseline models (e.g. LightGBM, XGBoost, CatBoost, or GNN node classifier) using PR-AUC and F1-score given class imbalance.
4. **Hybrid Detection Engine:** Combine densest subgraph cluster scores with node-level ML probabilities.
