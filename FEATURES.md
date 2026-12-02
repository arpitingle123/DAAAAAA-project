# FEATURES.md — RingScope Feature Schema & Data Dictionary

Clean, train-ready feature tables combining graph topology signals with transaction-level behaviors for mobile-money fraud ring detection.

- **Primary Processed Artifact**: `data/processed/paysim_features.parquet`
- **Total Records**: 256,855 accounts
- **Fraud Instances**: 16,382 accounts (6.38% prevalence across all 8,213 PaySim fraud transactions)
- **Null / Missing Values**: 0 (guaranteed zero silent NaNs across all rows and columns)

---

## 1. Node-Level (Account) Feature Schema

| Column Name | Data Type | Feature Category | Description | Leakage Status |
| :--- | :---: | :--- | :--- | :--- |
| `account_id` | `string` | Metadata | Unique account/wallet identifier (e.g. `C1231006815`, `M1979787155`). | **Excluded from Feature Matrix $X$** |
| `in_degree` | `int64` | Graph Topology | Number of distinct incoming transaction counter-parties ($d_{in}$). | Model Feature |
| `out_degree` | `int64` | Graph Topology | Number of distinct outgoing transaction counter-parties ($d_{out}$). | Model Feature |
| `total_degree` | `int64` | Graph Topology | Total transaction degree ($d_{in} + d_{out}$). | Model Feature |
| `local_clustering_coefficient` | `float64` | Graph Topology | Local clustering coefficient on the undirected simple graph projection. | Model Feature |
| `in_peeled_cluster` | `int64` | Graph Peeling | Binary indicator (1 if account was retained in any dense cluster discovered by peeling algorithms, else 0). | Model Feature |
| `densest_cluster_density` | `float64` | Graph Peeling | Edge density $\frac{\|E(S)\|}{\|S\|}$ of the densest cluster containing this account (0.0 if none). | Model Feature |
| `total_amount_sent` | `float64` | Transaction Behavior | Cumulative monetary volume sent as originator (`nameOrig`). | Model Feature |
| `avg_amount_sent` | `float64` | Transaction Behavior | Mean monetary transaction value sent as originator. | Model Feature |
| `tx_count_sent` | `int64` | Transaction Behavior | Total count of transactions initiated by this account. | Model Feature |
| `balance_inconsistency_orig_max` | `float64` | Domain Discrepancy | Maximum discrepancy between balance change and transaction amount: $\max \|\text{oldbalanceOrg} - \text{newbalanceOrig} - \text{amount}\|$. | Model Feature |
| `balance_inconsistency_orig_avg` | `float64` | Domain Discrepancy | Mean discrepancy between balance change and transaction amount as sender. | Model Feature |
| `total_amount_received` | `float64` | Transaction Behavior | Cumulative monetary volume received as destination (`nameDest`). | Model Feature |
| `avg_amount_received` | `float64` | Transaction Behavior | Mean monetary transaction value received as destination. | Model Feature |
| `tx_count_received` | `int64` | Transaction Behavior | Total count of transactions received by this account. | Model Feature |
| `balance_inconsistency_dest_max` | `float64` | Domain Discrepancy | Maximum discrepancy between balance change and transaction amount as receiver: $\max \|\text{newbalanceDest} - \text{oldbalanceDest} - \text{amount}\|$. | Model Feature |
| `balance_inconsistency_dest_avg` | `float64` | Domain Discrepancy | Mean discrepancy between balance change and transaction amount as receiver. | Model Feature |
| `total_amount` | `float64` | Transaction Behavior | Combined transaction volume (`total_amount_sent + total_amount_received`). | Model Feature |
| `total_tx_count` | `int64` | Transaction Behavior | Total transactions (`tx_count_sent + tx_count_received`). | Model Feature |
| `avg_tx_amount` | `float64` | Transaction Behavior | Mean transaction value across all activity involving this account. | Model Feature |
| `has_balance_inconsistency` | `int64` | Domain Discrepancy | Binary flag: 1 if maximum balance discrepancy exceeds $0.01$, else 0. | Model Feature |
| `cash_out_count` | `int64` | Transaction Behavior | Total transactions of type `CASH_OUT` involving this account. | Model Feature |
| `transfer_count` | `int64` | Transaction Behavior | Total transactions of type `TRANSFER` involving this account. | Model Feature |
| `cash_out_to_transfer_ratio` | `float64` | Transaction Behavior | Smoothed ratio: $\frac{\text{cash\_out\_count}}{\text{transfer\_count} + 1.0}$. | Model Feature |
| `is_fraud` | `int64` | Ground-Truth Label | **Target Label**: 1 if account participated in any fraudulent transaction, else 0. | **STRICTLY EXCLUDED from Feature Matrix $X$** |

---

## 2. Cluster-Level Feature Schema (`ringscope.features.extract_cluster_features`)

Used for ring scoring and community-level fraud probability prediction:

| Column Name | Data Type | Feature Category | Description | Leakage Status |
| :--- | :---: | :--- | :--- | :--- |
| `cluster_id` | `int64` | Metadata | Sequential cluster identifier. | Excluded from $X$ |
| `cluster_size` | `int64` | Community Structure | Number of member accounts in the detected ring ($\|C\|$). | Model Feature |
| `internal_edges` | `int64` | Community Structure | Number of internal edges spanning accounts in $C$. | Model Feature |
| `cluster_density` | `float64` | Community Structure | Internal edge density $\frac{\|E(C)\|}{\|C\|}$. | Model Feature |
| `avg_in_degree_internal` | `float64` | Flow Structure | Mean in-degree using strictly internal edges within $C$. | Model Feature |
| `avg_out_degree_internal` | `float64` | Flow Structure | Mean out-degree using strictly internal edges within $C$. | Model Feature |
| `avg_in_degree_external` | `float64` | Flow Structure | Mean in-degree from accounts outside $C$. | Model Feature |
| `avg_out_degree_external` | `float64` | Flow Structure | Mean out-degree to accounts outside $C$. | Model Feature |
| `internal_to_external_degree_ratio` | `float64` | Boundary Isolation | Ratio of internal edges to external boundary edges: $\frac{\|E(C)\|}{\|E_{ext}(C)\| + 1.0}$. | Model Feature |
| `total_tx_amount_internal` | `float64` | Financial Volume | Total monetary volume flowing internally within $C$. | Model Feature |
| `avg_tx_amount_internal` | `float64` | Financial Volume | Mean transaction size of internal transfers in $C$. | Model Feature |
| `fraud_tx_fraction` | `float64` | Ground-Truth Target | Fraction of internal transactions labeled as fraud ($\frac{\sum \text{isFraud}}{\text{internal\_tx\_count}}$). | **STRICTLY EXCLUDED from Feature Matrix $X$** |
| `has_fraud` | `int64` | Ground-Truth Target | Binary indicator: 1 if any internal transaction in $C$ was fraudulent. | **STRICTLY EXCLUDED from Feature Matrix $X$** |

---

## 3. Strict Label Leakage Prevention Invariants

To guarantee scientific validity and prevent synthetic data leakage into Phase 4 machine learning models:
1. `get_node_feature_matrix(df)` explicitly removes `is_fraud`, `fraud_tx_fraction`, `has_fraud`, and `account_id`.
2. `get_cluster_feature_matrix(df)` explicitly removes `fraud_tx_fraction`, `has_fraud`, `is_fraud`, `cluster_id`, and `nodes`.
3. Tested and asserted in `tests/test_features.py::test_no_label_leakage`.
