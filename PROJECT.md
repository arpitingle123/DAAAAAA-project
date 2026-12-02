# RingScope: Graph-Theoretic & Machine Learning Financial Fraud Detection Platform

> **Academic Course / Domain:** Design and Analysis of Algorithms (DAA) & Applied Machine Learning  
> **Institution:** Vishwakarma Institute of Technology (VIT), Pune  
> **Version:** 2.0 (Enterprise Analytics Edition)  
> **Status:** Production-Ready (189/189 Pytest Backend Tests Passing, 13/13 Vitest Frontend Tests Passing)

---

## 1. Executive Summary & Problem Statement

Financial fraud in modern mobile-money and fast-payment networks (e.g., UPI, IMPS, M-Pesa, PaySim) is rarely committed by isolated individual actors. Modern fraudsters operate as **coordinated syndicates or mule rings** that perform circular fund transfers, layering, and high-velocity cash-outs to evade traditional rule-based threshold filters.

Traditional fraud monitoring systems analyze transactions individually in isolation (e.g., "flag if amount > ₹50,000"). These rule engines suffer from:
1. **Blindness to Topology:** They cannot see circular routing ($A \to B \to C \to A$) or bipartite funnel structures where 50 mule accounts aggregate money to a single cash-out node.
2. **Excessive False Positives:** Normal businesses and payroll accounts frequently exceed volume thresholds, overwhelming compliance teams with noise.
3. **Slow Adaptability:** Static rules fail when syndicates break down large transfers into smaller, structured transactions ("smurfing").

**RingScope** solves this problem by pioneering a **Hybrid Two-Tier Architecture**:
* **Tier 1 (Graph-Theoretic Peeling & Flow Engines):** Applies rigorous Densest Subgraph algorithms (Goldberg’s Max-Flow reduction, Charikar’s Greedy Peeling, and Greedy++) to isolate dense, suspicious transaction clusters from massive background graphs in real time.
* **Tier 2 (Machine Learning & Explainable AI):** Evaluates accounts within candidate rings using a 23-feature Random Forest classifier trained on 361,074 accounts, supplemented with **TreeSHAP** (SHapley Additive exPlanations) to explain the exact mathematical reasons behind every fraud flag.

---

## 2. End-to-End System Architecture

```
                  ┌───────────────────────────────────────────────┐
                  │   Streaming Transaction Feed / Edge CSV       │
                  │   (source, target, amount, timestamp)         │
                  └───────────────────────┬───────────────────────┘
                                          │
                                          ▼
                ┌───────────────────────────────────────────────────┐
                │             Tier 1: Graph Engine                  │
                │        (TransactionGraph / NetworkX)              │
                └─────────────────────────┬─────────────────────────┘
                                          │
                    ┌─────────────────────┴─────────────────────┐
                    ▼                                           ▼
      ┌───────────────────────────┐               ┌───────────────────────────┐
      │  Exact Solvers (Offline)  │               │ Approximate / Streaming   │
      │  - Goldberg's Max-Flow    │               │ - Charikar Greedy Peeling │
      │  - Dinic's Blocking Flow  │               │ - Greedy++ (T-Pass)       │
      │  - DFS Cycle Detection    │               │ - Incremental Heuristics  │
      └─────────────┬─────────────┘               └─────────────┬─────────────┘
                    │                                           │
                    └─────────────────────┬─────────────────────┘
                                          ▼
                       Candidate Ring / Cluster Isolated
                                          │
                                          ▼
                ┌───────────────────────────────────────────────────┐
                │          Tier 2: Hybrid Feature Fusion            │
                ├─────────────────────────┬─────────────────────────┤
                │   Live Graph Topology   │ Historical Ledger Store │
                │   - in/out degree       │ (paysim_features.parquet│
                │   - cluster density     │ - balance inconsistency │
                │   - local clustering    │ - cash_out / tx ratio   │
                │   - cycle participation │ - pass-through velocity │
                └─────────────────────────┴─────────────────────────┘
                                          │
                                          ▼
                ┌───────────────────────────────────────────────────┐
                │         Random Forest Classifier (23 Features)    │
                │   - Risk Scoring: High (>70%), Med, Low (<30%)   │
                │   - TreeSHAP Local & Global Explanations          │
                └─────────────────────────┬─────────────────────────┘
                                          │
                                          ▼
                ┌───────────────────────────────────────────────────┐
                │        Enterprise React 19 Frontend UI            │
                │   - Interactive CoSE Force Canvas (Cytoscape.js)  │
                │   - Investigator Screen with 1-Click PaySim Demo  │
                │   - SHAP Waterfall Charts & Balance Audits        │
                │   - Model Performance (ROC, PR, Confusion Matrix) │
                └───────────────────────────────────────────────────┘
```

---

## 3. Core Algorithms & Theoretical Analysis (DAA Focus)

RingScope demonstrates deep mathematical rigor by formulating the fraud group discovery problem as an instance of the **Densest Subgraph Problem (DSP)**:

Given an undirected/directed graph $G = (V, E)$, find a subset of vertices $S \subseteq V$ that maximizes:
$$\lambda(S) = \frac{|E(S)|}{|S|}$$
where $|E(S)|$ is the number of induced internal transactions among members of $S$.

### 3.1 Goldberg’s Flow-Based Exact Solver
* **Technique:** Minimum Cut Reduction via Dinic’s Max-Flow algorithm.
* **Reduction Construction:**
  * Construct a flow network $\mathcal{N}$ with source $s$ and sink $t$.
  * For every edge $e = \{u, v\} \in E$, create an edge-node $e$. Add arc $(s, e)$ with capacity $1.0$.
  * Connect edge-node $e$ to its incident endpoint vertices $u$ and $v$ with capacity $\infty$.
  * For every vertex $v \in V$, add arc $(v, t)$ with capacity $g$ (where $g$ is a candidate density guess).
* **Cut Cost Equation:**
  $$C(S) = |E| - |E(S)| + g \cdot |S|$$
  A cut with capacity strictly less than $|E|$ exists if and only if $\frac{|E(S)|}{|S|} > g$.
* **Capacity Safeguard:** Infinite capacity is set to $\text{INF} = 2|E| + |V|^2 + 10.0$, mathematically guaranteeing that no $\infty$ edge is ever severed.
* **Binary Search:** Searches $g \in [0, (|V|-1)/2]$ with tolerance $\epsilon = \frac{1}{|V|(|V|-1)}$.
* **Time Complexity:** $O(|V| |E| \log |V|)$ on general graphs; finds the mathematically exact maximum density.

### 3.2 Dinic’s Blocking Flow Engine
* Implemented from scratch without external black-box libraries (`ringscope/algorithms/dinic.py`).
* Employs Breadth-First Search (BFS) to construct a level graph $\mathcal{L}$, followed by Depth-First Search (DFS) with work pointers to push blocking flows.
* **Time Complexity:** $O(V^2 E)$ general, $O(E \sqrt{V})$ on unit networks.

### 3.3 Charikar’s Greedy Peeling Algorithm
* **Technique:** Iterative minimum-degree vertex removal using a min-priority queue (heap).
* **Procedure:** 
  1. In each step, pick vertex $v = \arg\min_{u \in S} \text{deg}_S(u)$.
  2. Record current induced density $\lambda(S) = |E(S)| / |S|$.
  3. Remove $v$ and update degrees of neighbors.
  4. Return the subset $S$ that achieved maximum density across all $|V|$ steps.
* **Theoretical Guarantee:** Provable **2-approximation** ($d \ge \text{OPT} / 2$).
* **Time Complexity:** $O((|V| + |E|) \log |V|)$ time and $O(|V| + |E|)$ space.
* **Real-time Suitability:** Runs in $<5\text{ ms}$ on 10,000-edge graphs.

### 3.4 Greedy++ Iterative Peeling
* Published by Boob et al. (KDD/WWW 2020).
* Overcomes the 2-approximation limit of single-pass peeling without the heavy cost of max-flow cuts.
* Runs $T$ passes of peeling, accumulating vertex load $\ell(v)$:
  $$v^* = \arg\min_{v \in V(H)} (\text{deg}_H(v) + \ell(v))$$
  $$\ell(v^*) \leftarrow \ell(v^*) + \text{deg}_H(v^*)$$
* **Theoretical Guarantee:** Converges to a $(1 - \epsilon)$-approximation in $O(\Delta \log |V| / (\lambda^* \epsilon^2))$ passes.

### 3.5 Streaming Maintenance (Dynamic Graphs)
When live transactions arrive in batches, RingScope supports 3 evaluation maintainers:
1. **Mode A (Full Recomputation):** Ground-truth benchmark re-running Goldberg/Charikar after every batch.
2. **Mode B (Warm-Started):** Leverages graph monotonicity ($\lambda_t \ge \lambda_{t-1}$) to lower-bound the binary search and skip processing parallel edges.
3. **Mode C (Incremental Heuristic):** Dynamically updates candidate clusters upon edge arrivals; triggers full recomputations only on hub spikes or degree drift.

---

## 4. Machine Learning & Feature Engineering (Tier 2)

RingScope bridges the gap between pure graph theory and banking compliance by extracting **23 leak-free features** per account:

### 4.1 Feature Taxonomy (23 Features)
1. **Financial Integrity & Balance Inconsistency (Strongest Fraud Indicator):**
   * `balance_inconsistency_orig_max` & `avg`: Difference between expected balance deduction and actual balance change on sender.
   * `balance_inconsistency_dest_max` & `avg`: Difference between expected balance addition and actual balance change on receiver.
   * `has_balance_inconsistency`: Binary indicator ($1$ if error $> 0.01$).
2. **Cash-Out & Velocity Behavior (Syndicate Layering):**
   * `cash_out_count`: Frequency of physical cash liquidation at ATMs/agents.
   * `transfer_count`: Frequency of peer-to-peer wire transfers.
   * `cash_out_to_transfer_ratio`: Crucial mule metric ($\text{cash\_outs} / \text{transfers}$).
   * `total_amount_sent`, `total_amount_received`, `total_amount`.
   * `avg_amount_sent`, `avg_amount_received`, `avg_tx_amount`.
   * `tx_count_sent`, `tx_count_received`, `total_tx_count`.
3. **Graph Topology Signals:**
   * `in_degree`, `out_degree`, `total_degree`.
   * `local_clustering_coefficient`: Ratio of connected neighbor pairs (detects tight circular rings).
   * `in_peeled_cluster`: Binary flag indicating if vertex belongs to a dense core.
   * `densest_cluster_density`: Density $\lambda$ of the candidate ring containing the vertex.

### 4.2 Leak-Free Training Discipline
* Strict separation between labels and inputs: `is_fraud`, `fraud_tx_fraction`, and `has_fraud` are excluded from model training features.
* All feature calculations use defensive denominators (`.fillna(0.0)`) to ensure zero `NaN` occurrences.

### 4.3 Model Architecture & Explainability
* **Model:** Random Forest Classifier (balanced class weights, 100 trees, max depth 12).
* **Dataset:** 361,074 accounts from PaySim mobile-money ledger (16,382 confirmed fraud accounts).
* **Explainability (TreeSHAP):** For any suspicious account, RingScope computes exact Shapley contribution values. Investigators can view a waterfall/force breakdown showing how much each feature contributed to the final fraud probability.

---

## 5. Technology Stack

| Layer | Technologies Used | Purpose |
| :--- | :--- | :--- |
| **Backend Framework** | Python 3.12+, FastAPI, Uvicorn, Pydantic v2 | High-performance asynchronous REST API |
| **Graph & Math Engine** | NetworkX 3.7, NumPy 2.5, SciPy 1.18 | Graph representations, matrix math, Dinic max-flow |
| **Machine Learning** | Scikit-Learn, SHAP, Pandas 3.0, PyArrow | Random Forest training, Parquet feature store, TreeSHAP |
| **Frontend Framework** | React 19, TypeScript, Vite, Tailwind CSS v3 | Reactive investigator dashboard |
| **Graph Visualization** | Cytoscape.js, CoSE layout | Interactive force-directed transaction canvas |
| **Charts & Metrics** | Recharts, Lucide React | ROC/PR curves, confusion matrices, SHAP waterfall |
| **Testing & QA** | Pytest, Vitest, Ruff, TypeScript (`tsc`) | 100% test coverage across backend and frontend |

---

## 6. Directory Structure

```
c:\VS code\DAA\
├── ringscope/                       # Core Python Backend Package
│   ├── algorithms/                  # Graph Theory Solvers
│   │   ├── dinic.py                 # Scratch Dinic's blocking flow max-flow algorithm
│   │   ├── goldberg.py              # Exact flow-reduction densest subgraph solver
│   │   ├── greedy_peeling.py        # Charikar O((V+E) log V) 2-approximation
│   │   ├── greedy_plus_plus.py      # Boob et al. T-pass iterative peeling
│   │   └── cycle_detector.py        # Depth-First Search directed/undirected cycle detector
│   ├── ml/                          # Machine Learning & Explainability
│   │   ├── api.py                   # FastAPI ML router (/api/v1/ml/...)
│   │   ├── explain.py               # TreeSHAP explainer engine
│   │   ├── service.py               # Feature store lookup & model inference
│   │   └── train.py                 # Model training & metric evaluation
│   ├── graph.py                     # Undirected/Directed TransactionGraph model
│   ├── features.py                  # 23-feature extraction pipeline
│   ├── api.py                       # Root FastAPI application entrypoint
│   └── stream_simulator.py          # Dynamic transaction streaming simulator
├── frontend/                        # React 19 Frontend Dashboard
│   ├── src/
│   │   ├── screens/
│   │   │   ├── InvestigatorScreen.tsx   # Visual transaction canvas & group inspector
│   │   │   ├── ModelPerformanceScreen.tsx # ROC curves, PR curves, Confusion Matrix
│   │   │   ├── StreamingLabScreen.tsx   # Live stream simulator & batch stepping
│   │   │   └── AlgorithmLabScreen.tsx   # Goldberg vs Charikar benchmark comparator
│   │   ├── components/              # Cytoscape graph canvas, UI badges, modals
│   │   └── api/                     # Strongly typed REST client
├── demo_datasets/                   # Ready-to-upload Evaluation Scenarios
│   ├── scenario_1_paysim_fraud_syndicate.csv # Real 8-account PaySim confirmed fraud ring
│   ├── scenario_2_high_risk_bipartite_funnel.csv # 12-account laundering funnel
│   ├── scenario_3_benign_star_payroll.csv        # Normal enterprise disbursement
│   ├── scenario_4_benign_sparse_p2p.csv          # Organic P2P transfers
│   └── scenario_5_mixed_network.csv              # Complex mixed transaction web
├── data/                            # Processed Data & Feature Store
│   ├── paysim/paysim.csv            # Raw 6.36M-row PaySim transaction database
│   └── processed/
│       ├── paysim_features.parquet  # Precomputed 23-feature store (361,074 accounts)
│       └── model.joblib             # Serialized production Random Forest model
├── scripts/                         # CLI Utilities & Experiment Runners
│   ├── run_experiments.py          # Automated 7-suite benchmark runner
│   └── download_paysim.py          # Automated dataset ingestion script
└── tests/                           # Comprehensive Pytest Suite (189 tests)
```

---

## 7. How to Run & Demonstrate the Project

### Terminal 1: Backend Server (FastAPI)
```powershell
cd "c:\VS code\DAA"
.venv\Scripts\Activate.ps1
python -m uvicorn ringscope.api:app --host 127.0.0.1 --port 8000 --reload
```
* Interactive Swagger Docs: `http://127.0.0.1:8000/docs`
* Health Check: `http://127.0.0.1:8000/api/v1/health`

### Terminal 2: Frontend Dashboard (Vite + React 19)
```powershell
cd "c:\VS code\DAA\frontend"
npm run dev -- --host 127.0.0.1 --port 5173
```
* Open in browser: `http://localhost:5173`

### Live Demonstration in Under 60 Seconds:
1. Open `http://localhost:5173` in your browser.
2. Navigate to the **Investigator** tab.
3. Click the green preset button: **"PaySim Confirmed Fraud Syndicate (8 accounts)"**.
4. The canvas immediately renders the circular transaction ring.
5. In the right-hand panel, notice:
   * **Candidate Group 1:** Density $\lambda = 1.00$, 8 accounts, 8 internal connections.
   * **ML Fraud Probability:** **78.3% HIGH RISK** (with peak member accounts reaching **98.9%**).
   * Click on account `# C1305486145` to view its exact **SHAP Waterfall Explanation** highlighting balance wiping and high cash-out ratios!

---

## 8. Faculty Viva / Review Q&A (Technical Defense)

### Q1: "In your CSV, you only provide `(source, target, amount, timestamp)`. How does RingScope know about balance errors, degrees, and fraud probability?"
> **Answer:** *"Sir/Ma'am, in real-world banking, streaming transaction logs only carry wire headers (`source`, `target`, `amount`, `timestamp`). RingScope derives the rest through a two-tier mechanism:*
> 1. *It constructs a live directed graph to compute topology metrics on the fly—such as Charikar peeling density, in/out degrees, and circular routing.*
> 2. *It joins the account ID with the bank’s historical core ledger (our precomputed feature store `paysim_features.parquet`) to retrieve prior balance changes and cash-out velocity.*
> 
> *Our Random Forest model then combines these live graph signals and ledger signals into a 23-feature vector to score the ring."*

### Q2: "Why use Densest Subgraph algorithms instead of standard Community Detection (like Louvain)?"
> **Answer:** *"Standard community detection partitions the entire graph into clusters, often grouping hundreds of innocent accounts with a few criminals. In contrast, Densest Subgraph algorithms (Goldberg, Charikar, Greedy++) mathematically optimize for maximum edge-to-vertex ratio $\frac{|E(S)|}{|S|}$. They isolate the ultra-dense core of collusive mule activity while ignoring surrounding sparse traffic."*

### Q3: "What is the difference between Goldberg and Charikar?"
> **Answer:** 
> * **Goldberg:** Uses Dinic's maximum flow algorithm on a transformed bipartite network to find the **mathematically exact** densest subgraph. It takes $O(|V| |E| \log |V|)$ time and is used for precise forensic audits.
> * **Charikar:** A greedy peeling heuristic that repeatedly removes the lowest-degree vertex in $O((|V| + |E|) \log |V|)$ time. It provides a provable **2-approximation guarantee** ($\ge 50\%$ of optimum) and runs in milliseconds, making it ideal for real-time streaming feeds.

### Q4: "How do you ensure zero data leakage in your ML pipeline?"
> **Answer:** *"We enforce strict architectural leakage guards. The target label `is_fraud` is strictly isolated and never fed into feature extraction functions. All graph features are calculated solely from transaction topology, and ledger features are computed using backward-looking windows without forward peeking."*

---

## 9. Intellectual Property & Patent Framing (IPO / VIT Pune Template)

RingScope has been structured according to Indian Patent Office (IPO) guidelines for patentable computer-related inventions (CRIs) demonstrating technical effect:

* **Title of Invention:** A System and Method for Detecting Coordinated Financial Fraud Syndicates in Mobile-Money Networks Using Hybrid Densest-Subgraph Peeling and Explainable Machine Learning.
* **Technical Problem Solved:** Eliminates high false-positive rates of static threshold rules by isolating topologically dense subgraphs in streaming transaction graphs and explaining fraud probability using Shapley values.
* **Inventive Step:** The dual-stage fusion of combinatorial maximum flow / greedy degree-peeling reductions with a 23-dimension leak-free account feature store.
* **Industrial Applicability:** Real-time fraud detection engines for banking payment switches (UPI/NPCI), digital wallets, cryptocurrency forensics, and anti-money laundering (AML) regulatory compliance.

---

## 10. Verification & Quality Assurance Results

| Test Category | Suite / Tool | Result | Details |
| :--- | :--- | :--- | :--- |
| **Backend Unit Tests** | Pytest (`tests/`) | **189 / 189 Passing** | Covers Dinic, Goldberg, Charikar, Greedy++, API, ML, and Streaming |
| **Frontend Unit Tests** | Vitest (`frontend/`) | **13 / 13 Passing** | Covers UI rendering, API hooks, and Cytoscape integration |
| **Type Integrity** | TypeScript (`tsc --noEmit`) | **0 Errors** | Strict null-checking and typed API models |
| **Code Linting** | Ruff / ESLint | **Clean** | Complies with PEP 8 and modern React conventions |
| **Benchmarking** | `run_experiments.py` | **7 Suites Verified** | Verified scaling across $N \in [10, 60]$ and cluster recovery $p_{\text{in}} \in [0.4, 1.0]$ |
