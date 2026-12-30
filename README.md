# Chargeback vs. False-Decline Triage Service

A calibrated payment risk modeling and exact expected-cost 3-way triage service (`chargeback-triage-service`) that routes e-commerce orders into **`auto_approve`**, **`manual_review`**, or **`auto_block`** while surfacing local **TreeSHAP** plain-English reason codes.

> **Synthetic Data Disclaimer (`is_synthetic=True`):** All benchmark metrics below and the default console dataset are generated from a deterministic synthetic pre-authorization e-commerce transaction generator (`seed=42`, `n=10,000`, `3.87%` overall fraud rate). They demonstrate the calibration, expected-cost triage math, leakage validation, and explanation architecture — **not** production merchant payment logs. Run `python -m src.run_pipeline --input-csv ... --adapter ...` to evaluate external CSV/Parquet logs (`is_synthetic=False`).

---

## Problem Statement

Standard fraud classifiers score transactions with a fixed `0.5` probability threshold and optimize ROC-AUC or F1. In payments, that loses money because decision errors are strongly asymmetric and order-specific:

- **False Negative (approving fraud):** loses order amount ($A$), shipping cost ($S$), and the chargeback fee ($F_{\text{cb}}$, default `$15.00`):
  $$C_{\text{FN}} = A + S + F_{\text{cb}}$$
- **False Positive (falsely declining a legitimate shopper):** loses the order's gross margin ($M$) plus expected future customer LTV ($L$, scaled by `ltv_loss_multiplier`, default `1.0`):
  $$C_{\text{FP}} = M + L$$
- **Manual Review:** incurs a fixed analyst fee ($C_{\text{rev}}$, default `$6.00`) and resolves orders with analyst accuracy $\alpha$ (default `0.85`), leaving residual error probability $(1 - \alpha)$ on both fraud and legitimate orders.

---

## Exact Expected-Cost 3-Way Triage Math

Given calibrated fraud probability $p = P(Y = 1 \mid x)$, the expected cost relative to a zero-friction oracle for each action is:

$$\mathbb{E}[\text{Cost}(\text{auto\_approve})] = p \cdot C_{\text{FN}}$$

$$\mathbb{E}[\text{Cost}(\text{auto\_block})] = (1 - p) \cdot C_{\text{FP}}$$

$$\mathbb{E}[\text{Cost}(\text{manual\_review})] = C_{\text{rev}} + (1 - \alpha)\Big(p \cdot C_{\text{FN}} + (1 - p) \cdot C_{\text{FP}}\Big)$$

Each order is routed to the action minimizing expected cost, inducing exact order-specific thresholds:

- **2-way threshold (`auto_approve` vs. `auto_block`):**
  $$p^*_{2\text{-way}} = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$$
- **3-way lower threshold (`auto_approve` vs. `manual_review`):**
  $$p_{\text{low}} = \frac{C_{\text{rev}} + (1 - \alpha) C_{\text{FP}}}{\alpha C_{\text{FN}} + (1 - \alpha) C_{\text{FP}}}$$
- **3-way upper threshold (`manual_review` vs. `auto_block`):**
  $$p_{\text{high}} = \frac{\alpha C_{\text{FP}} - C_{\text{rev}}}{\alpha C_{\text{FP}} + (1 - \alpha) C_{\text{FN}}}$$

When $p_{\text{low}} \ge p_{\text{high}}$ (for example, when manual review cost exceeds the value of analyst verification on a small order), `manual_review` is never cost-optimal and 3-way triage smoothly degenerates to 2-way routing.

On labeled test transactions, realized net margin and net cost satisfy the exact accounting identity:

$$\text{Total Net Margin}(\pi) = \underbrace{\sum_{i:\, y_i = 0} M_i}_{\text{Oracle Max Margin}} - \text{Total Net Cost}(\pi)$$

---

## Architecture

```text
chargeback-triage-service/
├── src/
│   ├── data.py          # Strict pre-auth schema validator, leakage blocker, synthetic generator, chronological 60/20/20 split
│   ├── adapters.py      # Strictly causal IEEE-CIS and ULB Credit Card adapters with explicit proxy cost labeling
│   ├── triage.py        # LightGBM (class-balanced) + Logistic Regression, val OOF Platt/Isotonic calibration, exact 3-way cost router
│   ├── explain.py       # TreeSHAP local attributions -> top-5 plain-English reason codes per flagged transaction
│   ├── api.py           # FastAPI API (/health, /metrics, /score, /score/batch), CORS, optional SPA static serving
│   └── run_pipeline.py  # Deterministic runner supporting default synthetic mode or --input-csv --adapter {ieee_cis,ulb,generic}
├── frontend/
│   ├── src/components/  # React + TypeScript + CSS UI: PolicyOverview, FlaggedSamplesPanel, CalibrationAndCostCharts, LiveOrderScorer
│   ├── src/api.ts       # Typed fetch client wired to FastAPI /health, /metrics, /score, /score/batch
│   ├── src/csvBatch.ts  # Pre-auth CSV parser & leakage guard for batch scoring preview
│   ├── tests/           # Zero-bloat esbuild + node:test React SSR & CSV parser test suite
│   ├── eslint.config.js # Flat ESLint config (TypeScript + React Hooks, zero-warning CI gate)
│   └── package.json     # Lean Vite + React + TypeScript setup (zero heavy UI framework bloat)
├── tests/
│   └── test_pipeline.py # Pytest suite: schema, leakage, adapters/causality, CLI errors, FastAPI/batch/CORS/SPA, cost math, SHAP
├── artifacts/
│   └── metrics_and_policy.json  # Deterministic machine-independent evaluation artifact
├── Dockerfile           # Multi-stage Node 22 + Python 3.11 container serving FastAPI + built frontend/dist
├── render.yaml          # Render Blueprint single-container Docker deployment config
├── railway.json         # Railway Docker deployment config with /health check
└── .github/workflows/ci.yml     # Python 3.11 + Node 22 CI: pytest, mypy, flake8, determinism, live API check, frontend lint/tests/build
```

### Hybrid Data Strategy

This repository uses a **hybrid data strategy** to balance reproducible engineering verification with real-world external benchmark evaluation:

- **Default Synthetic Mode (`seed=42`, `is_synthetic=True`):** Running `python -m src.run_pipeline` with no arguments generates 10,000 deterministic pre-authorization orders containing explicit order economics (`estimated_margin`, `estimated_ltv_loss`, `shipping_cost`). This guarantees zero-download CI reproducibility, byte-for-byte artifact determinism across platforms, and exact validation of the 3-way expected-cost math.
- **External Benchmark & Merchant Mode (`--input-csv`, `is_synthetic=False`):** Use [`src/adapters.py`](src/adapters.py) via CLI flags (`--adapter ieee_cis`, `--adapter ulb`, or `--adapter generic`) to evaluate real datasets locally without committing third-party data to git:
  - **`ieee_cis`:** Maps `TransactionID`, `TransactionDT`, `TransactionAMT`/`TransactionAmt`, and `isFraud` (plus optional `card1`, `ProductCD`, `P_emaildomain`/`R_emaildomain`, `DeviceInfo`, `D1`, `addr2`) into the canonical pre-auth schema using strictly causal (past-only) rolling velocity, 30-day average amount, and device-reuse features.
  - **`ulb`:** Maps `Time`, `Amount`, and `Class` (plus optional row-local `V1..V28` PCA tail-risk magnitude) using strictly causal stream velocity and expanding average amount features.
  - **`generic`:** Loads merchant CSV/Parquet files already matching the canonical pre-authorization contract (accepts either `tx_timestamp` or `timestamp`).
- **Explicit Proxy-Cost Caveats for Public Benchmarks:** Neither IEEE-CIS nor ULB provides true merchant gross margin or customer false-decline LTV loss. Both adapters derive `estimated_margin` and `estimated_ltv_loss` via configurable multipliers (`--margin-rate-proxy`, default `0.30`; `--ltv-loss-proxy-multiplier`, default `0.50`) and explicitly tag every adapted run with `is_synthetic=False`, `cost_assumptions_are_proxies=True`, and human-readable `PROXY:` labels. Dollar savings reported on adapted public benchmarks therefore measure sensitivity under stated proxy economics rather than audited merchant P&L; ULB also omits account, shipping, and device metadata (neutralized to `0`).

### Leakage & Split Safeguards

- **Pre-authorization feature contract:** Only 14 pre-auth features (`tx_amount`, `tx_hour`, `account_age_days`, `velocity_1h`, `velocity_24h`, `avg_amount_30d`, `amount_vs_avg_ratio`, `shipping_billing_mismatch`, `device_reuse_count`, `is_digital_goods`, `prior_chargebacks`, `country_risk_score`, `estimated_margin`, `estimated_ltv_loss`) plus optional pre-auth `shipping_cost` are permitted.
- **Post-authorization leakage rejection:** Any column matching forbidden post-auth names or prefixes (`chargeback_*`, `dispute_*`, `refund_*`, `settlement_*`, `post_auth_*`, `auth_response_*`, `manual_review_outcome`, etc.) raises `LeakageColumnError`.
- **Chronological split:** Strict 60% / 20% / 20% time-ordered split (`2025-01-01`–`2025-02-23` train, `2025-02-23`–`2025-03-13` val, `2025-03-13`–`2025-04-01` test) so future transactions never leak into training or calibration.

---

## Benchmark Results (from `artifacts/metrics_and_policy.json`)

All figures below are copied directly from [`artifacts/metrics_and_policy.json`](artifacts/metrics_and_policy.json) (`is_synthetic=True`, `seed=42`, `n=10,000`: 6,000 train / 2,000 val / 2,000 test; fraud rate `3.87%` overall, `4.00%` test; defaults: `chargeback_fee=$15.00`, `review_cost=$6.00`, `review_accuracy=0.85`, `ltv_loss_multiplier=1.0`).

### 1. Validation Calibration Selection (Out-of-Fold on `val`, `n=2,000`)

| Model | Val Brier Score | Val Log-Loss | Selected |
| :--- | ---: | ---: | :---: |
| Logistic Regression (baseline) | `0.028227` | `0.103738` | — |
| LightGBM (uncalibrated, `class_weight="balanced"`) | `0.031431` | `0.125972` | — |
| **LightGBM + Platt Sigmoid** | **`0.021256`** | **`0.082927`** | **Yes** |
| LightGBM + Isotonic | `0.020198` | `0.084472` | — |

### 2. Held-Out Chronological Test Metrics (`test`, `n=2,000`, 80 fraud / 1,920 legitimate)

| Model | ROC-AUC | PR-AUC | Brier Score | Log-Loss | Confusion @ `p >= 0.5` (TN / FP / FN / TP) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Logistic Regression (baseline) | `0.948594` | `0.526990` | `0.026394` | `0.092683` | `1905 / 15 / 57 / 23` |
| LightGBM (uncalibrated) | `0.981100` | `0.754283` | `0.025000` | `0.101003` | `1876 / 44 / 8 / 72` |
| **LightGBM + Platt Sigmoid (selected)** | **`0.981100`** | **`0.754283`** | **`0.016736`** | **`0.060000`** | **`1905 / 15 / 32 / 48`** |
| LightGBM + Isotonic | `0.977992` | `0.701120` | `0.016735` | `0.061580` | `1895 / 25 / 19 / 61` |

Platt sigmoid calibration on the validation split reduces LightGBM's held-out Brier score by **33.1%** (`0.025000` -> `0.016736`) and log-loss by **40.6%** (`0.101003` -> `0.060000`) while preserving its `0.981100` ROC-AUC and `0.754283` PR-AUC.

### 3. Held-Out Test Economic Policy Comparison (Oracle Max Margin: `$83,858.64`)

| Policy | Auto-Approve | Manual Review | Auto-Block | Total Net Cost | Total Net Margin | Savings vs. `approve_all` | Savings vs. `naive_threshold_0.5` | Savings vs. `cost_optimal_2way` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `approve_all` | 2,000 | 0 | 0 | `$16,431.47` | `$67,427.17` | `$0.00` | `-$5,490.69` | `-$5,574.37` |
| `naive_threshold_0.5` | 1,937 | 0 | 63 | `$10,940.78` | `$72,917.86` | `$5,490.69` | `$0.00` | `-$83.68` |
| `cost_optimal_2way` | 1,945 | 0 | 55 | `$10,857.10` | `$73,001.54` | `$5,574.37` | `$83.68` | `$0.00` |
| **`cost_optimal_3way`** | **1,887** | **104** | **9** | **`$5,975.06`** | **`$77,883.58`** | **`$10,456.41`** | **`$4,965.72`** | **`$4,882.04`** |

Under default cost assumptions, exact 3-way expected-cost triage cuts total realized test cost by **45.4%** (`$4,965.72` saved on 2,000 orders) compared to a fixed `0.5` cutoff and by **45.0%** (`$4,882.04` saved) compared to 2-way cost-optimal routing without a manual review queue (`$3,562.85` expected fraud loss + `$1,788.21` expected false-decline loss + `$624.00` manual review spend).

### 4. Calibration Diagnostics, Multi-Seed Stability & Synthetic-Data Caveats

- **`0.7–0.8` calibration bin diagnostic (`seed=42`):** On the canonical held-out test set, the `[0.7, 0.8)` bin contains `n = 23` orders with `mean_predicted_prob = 0.748935` vs. `empirical_fraud_rate = 0.652174` (`15 / 23` frauds). At `n = 23` and `p = 0.749`, the binomial standard error is `0.0904`, making this deviation `z = -1.07` (exact two-sided binomial `p = 0.3342`) — well within normal finite-sample binomial noise. Pooled across 10 independent seeds (`n = 148` orders in `[0.7, 0.8)`), weighted predicted probability is `0.7476` vs. `0.7162` empirical (`diff = -0.0313`, `p = 0.39`).
- **10-seed stability (`seeds = 7, 13, 21, 42, 77, 99, 123, 256, 1024, 2025`, `n=10,000` each):**
  - `10/10` seeds select Platt sigmoid calibration on validation OOF log-loss, improve held-out Brier score and log-loss over uncalibrated LightGBM, and achieve a mean 10-bin Expected Calibration Error (ECE) of `0.00966 ± 0.00309`.
  - `10/10` seeds beat Logistic Regression on held-out ROC-AUC (`+0.0071` to `+0.0398`).
  - `10/10` seeds populate all three routing buckets and achieve positive 3-way cost savings vs. `naive_threshold_0.5` (`$538.71`–`$5,203.55`, mean `$2,971.92`) and vs. `cost_optimal_2way` (`$237.49`–`$4,882.04`, mean `$2,760.46`).
- **Synthetic-data caveats (`is_synthetic=True`):**
  - The synthetic transaction stream is stationary over 90 days and does not simulate production non-stationarity (seasonal promo spikes, emerging fraud rings, issuer BIN rule shifts, or adversarial label delay where chargebacks arrive 30–90 days post-checkout).
  - Realized manual review evaluation treats `review_accuracy` as a symmetric, constant scalar (`0.85`) and `estimated_ltv_loss` as known per order; production deployments should calibrate separate fraud-catch / false-decline review rates and estimate churn LTV empirically by customer cohort.
  - **Modeling audit — why `estimated_margin` and `estimated_ltv_loss` remain in `PRE_AUTH_FEATURE_COLUMNS`:** Both quantities are known strictly *before* authorization (computed at checkout from SKU gross margin and historical account tenure/AOV) and therefore introduce zero post-authorization label leakage. Retaining them in the 14 pre-auth features preserves genuine commercial-risk interaction signal (e.g., high-margin digital goods combined with account spikes) and keeps the canonical `seed=42` benchmark artifact and verification suite deterministic. Teams whose internal governance requires strict separation between commercial pricing variables and fraud risk scoring can exclude those two columns from the classifier feature list (`train_and_calibrate_models(..., feature_columns=...)`) while keeping them in the expected-cost router (`route_transactions`).
  - All reported dollar savings and classification metrics reflect `is_synthetic=True` (`seed=42`) and must be re-validated on real merchant payment logs (`is_synthetic=False`) before production rollout.

---

## Exact Run Commands

### 1. Create isolated Python 3.11 environment & install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -e ".[dev]"
```

### 2. Run deterministic training, calibration, triage & SHAP pipeline

Default reproducible synthetic run (`seed=42`, `is_synthetic=True`):

```bash
python -m src.run_pipeline
```

External benchmark or merchant CSV runs (`is_synthetic=False`):

```bash
# IEEE-CIS Fraud Detection CSV (explicitly labeled proxy margin/LTV multipliers)
python -m src.run_pipeline \
  --input-csv path/to/train_transaction.csv \
  --adapter ieee_cis \
  --margin-rate-proxy 0.30 \
  --ltv-loss-proxy-multiplier 0.50 \
  --output artifacts/ieee_cis_metrics.json

# ULB Credit Card Fraud CSV (explicitly labeled proxy margin/LTV multipliers)
python -m src.run_pipeline \
  --input-csv path/to/creditcard.csv \
  --adapter ulb \
  --output artifacts/ulb_metrics.json

# Merchant pre-authorization CSV matching canonical schema
python -m src.run_pipeline \
  --input-csv path/to/merchant_transactions.csv \
  --adapter generic \
  --output artifacts/merchant_metrics.json
```

### 3. Run verification suite (tests, static types, lint)

```bash
pytest -v
mypy
flake8
```

### 4. Launch the FastAPI backend (`/health`, `/metrics`, `/score`, `/score/batch`)

`python -m src.run_pipeline` pre-serializes a lightweight git-ignored `artifacts/model_bundle.joblib`, which the FastAPI `lifespan` hook loads eagerly at server startup (falling back to in-memory deterministic training only if the bundle is absent). Configure CORS allowed origins via `TRIAGE_ALLOWED_ORIGINS` (defaults to `http://localhost:5173,http://127.0.0.1:5173`), or set `TRIAGE_SERVE_FRONTEND=true` to serve the built `frontend/dist` bundle directly from FastAPI on `/`:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Verify liveness, metrics artifact, single-order scoring, and batch scoring:

```bash
curl -i http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/metrics | head -n 20

curl -s -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TX-LIVE-001",
    "tx_amount": 176.97,
    "tx_hour": 3,
    "account_age_days": 8,
    "velocity_1h": 4,
    "velocity_24h": 5,
    "avg_amount_30d": 65.0,
    "amount_vs_avg_ratio": 2.72,
    "shipping_billing_mismatch": 1,
    "device_reuse_count": 4,
    "is_digital_goods": 0,
    "prior_chargebacks": 0,
    "country_risk_score": 0.42,
    "estimated_margin": 58.11,
    "estimated_ltv_loss": 95.0,
    "shipping_cost": 9.37
  }'

curl -s -X POST http://127.0.0.1:8000/score/batch \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {
        "transaction_id": "TX-BATCH-001",
        "tx_amount": 48.50,
        "tx_hour": 14,
        "account_age_days": 540,
        "velocity_1h": 0,
        "velocity_24h": 1,
        "avg_amount_30d": 52.0,
        "amount_vs_avg_ratio": 0.93,
        "shipping_billing_mismatch": 0,
        "device_reuse_count": 0,
        "is_digital_goods": 0,
        "prior_chargebacks": 0,
        "country_risk_score": 0.06,
        "estimated_margin": 16.50,
        "estimated_ltv_loss": 135.0,
        "shipping_cost": 6.16
      }
    ]
  }'
```

### 5. Launch & test the React + CSS frontend (`frontend/`)

```bash
cd frontend
npm ci
npm run lint
npm run typecheck
npm test
npm run dev
```

Open `http://localhost:5173` (set `VITE_API_BASE_URL` if the FastAPI backend is hosted on a different origin; when served from the same FastAPI container with `TRIAGE_SERVE_FRONTEND=true`, the UI automatically uses same-origin relative URLs). To build a production static bundle:

```bash
cd frontend
npm run build
```

### 6. Single-Container Deployment (Docker, Render, Railway)

The multi-stage [`Dockerfile`](Dockerfile) builds `frontend/dist`, installs the Python package, pre-serializes `artifacts/model_bundle.joblib`, and launches FastAPI with `TRIAGE_SERVE_FRONTEND=true` serving both the UI (`/`) and API (`/health`, `/metrics`, `/score`, `/score/batch`) on `${PORT:-8000}`:

```bash
# Local Docker build & run
docker build -t chargeback-triage-service .
docker run --rm -p 8000:8000 chargeback-triage-service
# Open http://127.0.0.1:8000
```

- **Render:** Connect the GitHub repository in the Render dashboard using the included [`render.yaml`](render.yaml) Blueprint (Docker runtime, `/health` check, `TRIAGE_SERVE_FRONTEND=true`).
- **Railway:** Create a new service from the GitHub repository; Railway automatically detects [`railway.json`](railway.json) and [`Dockerfile`](Dockerfile) and binds to Railway's injected `$PORT`.
- **Split hosting (optional):** Deploy `frontend/dist` to any static host with `VITE_API_BASE_URL=https://<api-host>` and configure `TRIAGE_ALLOWED_ORIGINS=https://<frontend-host>` on the FastAPI service.

### 7. External Benchmark Reproduction Steps (IEEE-CIS / ULB)

No third-party benchmark CSVs are committed to this repository. To run locally against public Kaggle benchmarks (keeping `artifacts/metrics_and_policy.json` untouched):

1. Download `train_transaction.csv` from Kaggle's **IEEE-CIS Fraud Detection** competition or `creditcard.csv` from the **ULB Machine Learning Group Credit Card Fraud Detection** dataset into a local git-ignored `data/` folder (e.g., `data/train_transaction.csv` or `data/creditcard.csv`).
2. Run the pipeline writing to a separate output file:
   ```bash
   python -m src.run_pipeline \
     --input-csv data/train_transaction.csv \
     --adapter ieee_cis \
     --margin-rate-proxy 0.30 \
     --ltv-loss-proxy-multiplier 0.50 \
     --output artifacts/external_benchmark.json
   ```
   *(Or `--input-csv data/creditcard.csv --adapter ulb --output artifacts/external_benchmark.json`.)*
3. Inspect `artifacts/external_benchmark.json`, which records `is_synthetic: false`, `cost_assumptions_are_proxies: true`, and explicit `PROXY:` labels for `estimated_margin` and `estimated_ltv_loss`.
