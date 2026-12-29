import { useEffect, useState, type ChangeEvent } from "react";
import { scoreBatch, scoreOrder } from "../api";
import { parseBatchCsv, SAMPLE_BATCH_CSV } from "../csvBatch";
import type {
  BatchScoreResponse,
  ScoreRequest,
  ScoreResponse,
  TriageBucket,
} from "../types";

const PRESETS: Record<string, { label: string; payload: ScoreRequest }> = {
  safe: {
    label: "Low-Risk Shopper",
    payload: {
      transaction_id: "TX-LIVE-SAFE",
      tx_amount: 48.5,
      tx_hour: 14,
      account_age_days: 540,
      velocity_1h: 0,
      velocity_24h: 1,
      avg_amount_30d: 52.0,
      amount_vs_avg_ratio: 0.93,
      shipping_billing_mismatch: 0,
      device_reuse_count: 0,
      is_digital_goods: 0,
      prior_chargebacks: 0,
      country_risk_score: 0.06,
      estimated_margin: 16.5,
      estimated_ltv_loss: 135.0,
      shipping_cost: 6.16,
      chargeback_fee: 15.0,
      review_cost: 6.0,
      review_accuracy: 0.85,
      ltv_loss_multiplier: 1.0,
    },
  },
  review: {
    label: "Gray-Zone High-LTV Order",
    payload: {
      transaction_id: "TX-LIVE-REVIEW",
      tx_amount: 146.06,
      tx_hour: 2,
      account_age_days: 195,
      velocity_1h: 2,
      velocity_24h: 4,
      avg_amount_30d: 112.0,
      amount_vs_avg_ratio: 1.3,
      shipping_billing_mismatch: 1,
      device_reuse_count: 2,
      is_digital_goods: 0,
      prior_chargebacks: 0,
      country_risk_score: 0.32,
      estimated_margin: 54.32,
      estimated_ltv_loss: 185.0,
      shipping_cost: 8.6,
      chargeback_fee: 15.0,
      review_cost: 6.0,
      review_accuracy: 0.85,
      ltv_loss_multiplier: 1.0,
    },
  },
  block: {
    label: "High-Risk Fraud Ring",
    payload: {
      transaction_id: "TX-LIVE-BLOCK",
      tx_amount: 176.97,
      tx_hour: 3,
      account_age_days: 8,
      velocity_1h: 4,
      velocity_24h: 5,
      avg_amount_30d: 65.0,
      amount_vs_avg_ratio: 2.72,
      shipping_billing_mismatch: 1,
      device_reuse_count: 4,
      is_digital_goods: 0,
      prior_chargebacks: 1,
      country_risk_score: 0.48,
      estimated_margin: 58.11,
      estimated_ltv_loss: 65.0,
      shipping_cost: 9.37,
      chargeback_fee: 15.0,
      review_cost: 6.0,
      review_accuracy: 0.85,
      ltv_loss_multiplier: 1.0,
    },
  },
};

function bucketBadgeClass(bucket: TriageBucket): string {
  if (bucket === "auto_approve") return "badge badge-approve";
  if (bucket === "manual_review") return "badge badge-review";
  return "badge badge-block";
}

function bucketBarColor(bucket: TriageBucket): string {
  if (bucket === "auto_approve") return "#10b981";
  if (bucket === "manual_review") return "#f59e0b";
  return "#f43f5e";
}

function fmtMoney(val: number): string {
  return `$${val.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function LiveOrderScorer() {
  const [form, setForm] = useState<ScoreRequest>(PRESETS.review.payload);
  const [result, setResult] = useState<ScoreResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [batchResult, setBatchResult] = useState<BatchScoreResponse | null>(null);
  const [batchSourceName, setBatchSourceName] = useState<string | null>(null);
  const [batchLoading, setBatchLoading] = useState<boolean>(false);
  const [batchError, setBatchError] = useState<string | null>(null);

  async function runScore(payload: ScoreRequest): Promise<void> {
    setLoading(true);
    setError(null);
    try {
      const scored = await scoreOrder(payload);
      setResult(scored);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to score order");
    } finally {
      setLoading(false);
    }
  }

  async function runBatchCsvText(csvText: string, sourceLabel: string): Promise<void> {
    setBatchLoading(true);
    setBatchError(null);
    setBatchSourceName(sourceLabel);
    try {
      const transactions = parseBatchCsv(csvText, {
        chargeback_fee: form.chargeback_fee,
        review_cost: form.review_cost,
        review_accuracy: form.review_accuracy,
        ltv_loss_multiplier: form.ltv_loss_multiplier,
      });
      const scored = await scoreBatch({ transactions });
      setBatchResult(scored);
    } catch (err) {
      setBatchResult(null);
      setBatchError(err instanceof Error ? err.message : "Failed to score CSV batch");
    } finally {
      setBatchLoading(false);
    }
  }

  async function handleCsvUpload(event: ChangeEvent<HTMLInputElement>): Promise<void> {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    const text = await file.text();
    await runBatchCsvText(text, file.name);
  }

  useEffect(() => {
    void runScore(PRESETS.review.payload);
  }, []);

  function updateNumber(field: keyof ScoreRequest, raw: string): void {
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return;
    setForm((prev) => ({ ...prev, [field]: parsed }));
  }

  function applyPreset(key: keyof typeof PRESETS): void {
    const next = PRESETS[key].payload;
    setForm(next);
    void runScore(next);
  }

  const maxAbsShap = result
    ? Math.max(...result.top_5_reason_codes.map((r) => Math.abs(r.shap_value)), 0.01)
    : 1;

  return (
    <>
      <section className="scorer-layout">
      <div className="panel">
        <div className="panel-header">
          <div>
            <h2>Pre-Authorization Order Input</h2>
            <p>
              Calls live <code>POST /score</code> using the preloaded calibrated LightGBM +
              TreeSHAP bundle.
            </p>
          </div>
        </div>

        <div className="preset-row">
          {Object.entries(PRESETS).map(([key, item]) => (
            <button
              key={key}
              type="button"
              className="btn"
              onClick={() => applyPreset(key)}
            >
              Preset: {item.label}
            </button>
          ))}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void runScore(form);
          }}
        >
          <div className="form-section-title">Order Economics</div>
          <div className="form-grid">
            <div className="field">
              <label htmlFor="tx_id">Transaction ID</label>
              <input
                id="tx_id"
                type="text"
                value={form.transaction_id}
                onChange={(e) =>
                  setForm((prev) => ({ ...prev, transaction_id: e.target.value }))
                }
                required
              />
            </div>
            <div className="field">
              <label htmlFor="tx_amount">Order Amount ($)</label>
              <input
                id="tx_amount"
                type="number"
                step="0.01"
                min="0"
                value={form.tx_amount}
                onChange={(e) => updateNumber("tx_amount", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="shipping_cost">Shipping Cost ($)</label>
              <input
                id="shipping_cost"
                type="number"
                step="0.01"
                min="0"
                value={form.shipping_cost}
                onChange={(e) => updateNumber("shipping_cost", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="estimated_margin">Estimated Margin ($)</label>
              <input
                id="estimated_margin"
                type="number"
                step="0.01"
                min="0"
                value={form.estimated_margin}
                onChange={(e) => updateNumber("estimated_margin", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="estimated_ltv_loss">Estimated LTV Loss ($)</label>
              <input
                id="estimated_ltv_loss"
                type="number"
                step="0.01"
                min="0"
                value={form.estimated_ltv_loss}
                onChange={(e) => updateNumber("estimated_ltv_loss", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="avg_amount_30d">30d Avg Amount ($)</label>
              <input
                id="avg_amount_30d"
                type="number"
                step="0.01"
                min="0"
                value={form.avg_amount_30d}
                onChange={(e) => updateNumber("avg_amount_30d", e.target.value)}
              />
            </div>
          </div>

          <div className="form-section-title">Velocity, Identity & Risk Signals</div>
          <div className="form-grid">
            <div className="field">
              <label htmlFor="amount_vs_avg_ratio">Amount / 30d Avg Ratio</label>
              <input
                id="amount_vs_avg_ratio"
                type="number"
                step="0.01"
                min="0"
                value={form.amount_vs_avg_ratio}
                onChange={(e) => updateNumber("amount_vs_avg_ratio", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="account_age_days">Account Age (days)</label>
              <input
                id="account_age_days"
                type="number"
                step="1"
                min="0"
                value={form.account_age_days}
                onChange={(e) => updateNumber("account_age_days", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="tx_hour">Transaction Hour (0-23)</label>
              <input
                id="tx_hour"
                type="number"
                step="1"
                min="0"
                max="23"
                value={form.tx_hour}
                onChange={(e) => updateNumber("tx_hour", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="velocity_1h">Velocity (1h orders)</label>
              <input
                id="velocity_1h"
                type="number"
                step="1"
                min="0"
                value={form.velocity_1h}
                onChange={(e) => updateNumber("velocity_1h", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="velocity_24h">Velocity (24h orders)</label>
              <input
                id="velocity_24h"
                type="number"
                step="1"
                min="0"
                value={form.velocity_24h}
                onChange={(e) => updateNumber("velocity_24h", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="device_reuse_count">Device Reuse Count</label>
              <input
                id="device_reuse_count"
                type="number"
                step="1"
                min="0"
                value={form.device_reuse_count}
                onChange={(e) => updateNumber("device_reuse_count", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="prior_chargebacks">Prior Chargebacks</label>
              <input
                id="prior_chargebacks"
                type="number"
                step="1"
                min="0"
                value={form.prior_chargebacks}
                onChange={(e) => updateNumber("prior_chargebacks", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="country_risk_score">Country Risk (0-1)</label>
              <input
                id="country_risk_score"
                type="number"
                step="0.01"
                min="0"
                max="1"
                value={form.country_risk_score}
                onChange={(e) => updateNumber("country_risk_score", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="shipping_billing_mismatch">Address Mismatch</label>
              <select
                id="shipping_billing_mismatch"
                value={form.shipping_billing_mismatch}
                onChange={(e) =>
                  setForm((prev) => ({
                    ...prev,
                    shipping_billing_mismatch: Number(e.target.value) === 1 ? 1 : 0,
                  }))
                }
              >
                <option value={0}>0 (Match)</option>
                <option value={1}>1 (Mismatch)</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="is_digital_goods">Digital Goods</label>
              <select
                id="is_digital_goods"
                value={form.is_digital_goods}
                onChange={(e) =>
                  setForm((prev) => ({
                    ...prev,
                    is_digital_goods: Number(e.target.value) === 1 ? 1 : 0,
                  }))
                }
              >
                <option value={0}>0 (Physical)</option>
                <option value={1}>1 (Digital)</option>
              </select>
            </div>
          </div>

          <div className="form-section-title">Asymmetric Policy Overrides</div>
          <div className="form-grid form-grid-4">
            <div className="field">
              <label htmlFor="chargeback_fee">Chargeback Fee ($)</label>
              <input
                id="chargeback_fee"
                type="number"
                step="1"
                min="0"
                value={form.chargeback_fee ?? 15}
                onChange={(e) => updateNumber("chargeback_fee", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="review_cost">Manual Review Cost ($)</label>
              <input
                id="review_cost"
                type="number"
                step="0.5"
                min="0"
                value={form.review_cost ?? 6}
                onChange={(e) => updateNumber("review_cost", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="review_accuracy">Review Accuracy (0.51-1)</label>
              <input
                id="review_accuracy"
                type="number"
                step="0.01"
                min="0.51"
                max="1"
                value={form.review_accuracy ?? 0.85}
                onChange={(e) => updateNumber("review_accuracy", e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="ltv_loss_multiplier">LTV Loss Multiplier</label>
              <input
                id="ltv_loss_multiplier"
                type="number"
                step="0.1"
                min="0"
                value={form.ltv_loss_multiplier ?? 1.0}
                onChange={(e) => updateNumber("ltv_loss_multiplier", e.target.value)}
              />
            </div>
          </div>

          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? "Scoring..." : "Score Order via POST /score"}
            </button>
            <span className="banner-meta">
              Pre-auth contract enforced (post-auth leakage fields rejected with HTTP 422).
            </span>
          </div>
        </form>
      </div>

      <div className="panel">
        <div className="panel-header">
          <div>
            <h2>Real-Time Triage Decision & SHAP</h2>
            <p>Minimum expected-cost action + top-5 TreeSHAP drivers.</p>
          </div>
        </div>

        {error ? <div className="error-box">Scoring error: {error}</div> : null}

        {result ? (
          <>
            <div className="result-hero">
              <div>
                <div className="kpi-label">Calibrated Fraud Probability</div>
                <div className="prob-display tabular">
                  {(result.calibrated_fraud_prob * 100).toFixed(2)}%
                </div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div className="kpi-label" style={{ marginBottom: "6px" }}>
                  Assigned Bucket
                </div>
                <span className={bucketBadgeClass(result.bucket)}>
                  {result.bucket}
                </span>
              </div>
            </div>

            <div className="prob-bar-wrap">
              <div className="prob-bar-track">
                <div
                  className="prob-bar-fill"
                  style={{
                    width: `${Math.min(100, result.calibrated_fraud_prob * 100).toFixed(2)}%`,
                    background: bucketBarColor(result.bucket),
                  }}
                />
                <div
                  className="threshold-tick"
                  style={{ left: `${(result.thresholds.p_low * 100).toFixed(2)}%` }}
                  title={`p_low = ${result.thresholds.p_low.toFixed(3)}`}
                />
                <div
                  className="threshold-tick"
                  style={{ left: `${(result.thresholds.p_high * 100).toFixed(2)}%` }}
                  title={`p_high = ${result.thresholds.p_high.toFixed(3)}`}
                />
              </div>
              <div className="threshold-labels tabular">
                <span>p_low: {(result.thresholds.p_low * 100).toFixed(1)}%</span>
                <span>p_2way: {(result.thresholds.p_2way * 100).toFixed(1)}%</span>
                <span>p_high: {(result.thresholds.p_high * 100).toFixed(1)}%</span>
              </div>
            </div>

            <div className="form-section-title" style={{ marginTop: 0 }}>
              Expected Cost Breakdown
            </div>
            <div className="cost-cards tabular">
              {(["auto_approve", "manual_review", "auto_block"] as TriageBucket[]).map((b) => {
                const isWinner = result.bucket === b;
                return (
                  <div key={b} className={`cost-card ${isWinner ? "winner" : ""}`}>
                    <span className="cost-card-title">{b.replace("_", " ")}</span>
                    <span className="cost-card-val">{fmtMoney(result.expected_costs[b])}</span>
                    <span className="kpi-sub">{isWinner ? "Optimal action" : "Higher cost"}</span>
                  </div>
                );
              })}
            </div>

            <div className="form-section-title">Top-5 TreeSHAP Reason Codes</div>
            <div className="shap-list">
              {result.top_5_reason_codes.map((rc) => {
                const isUp = rc.direction === "increases_risk";
                const barPct = Math.min(100, (Math.abs(rc.shap_value) / maxAbsShap) * 100);
                return (
                  <div className="shap-item" key={rc.feature}>
                    <div className="shap-top">
                      <span className="shap-reason">{rc.reason_code}</span>
                      <span className={`tabular ${isUp ? "shap-val-up" : "shap-val-down"}`}>
                        {rc.shap_value >= 0 ? "+" : ""}
                        {rc.shap_value.toFixed(3)}
                      </span>
                    </div>
                    <div className="shap-bar-track">
                      <div
                        className={isUp ? "shap-bar-fill-up" : "shap-bar-fill-down"}
                        style={{ width: `${barPct.toFixed(1)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </>
        ) : (
          <p className="banner-meta">Submit an order to inspect live routing and SHAP drivers.</p>
        )}
      </div>
    </section>

      <section className="panel" aria-label="Batch CSV Upload and Preview">
        <div className="panel-header">
          <div>
            <h2>Batch CSV Upload &amp; Preview</h2>
            <p>
              Upload a pre-authorization CSV (up to 500 rows) to score via{" "}
              <code>POST /score/batch</code> using the current policy override defaults.
            </p>
          </div>
          {batchSourceName ? (
            <span className="badge badge-accent">{batchSourceName}</span>
          ) : null}
        </div>

        <div className="batch-controls">
          <label className="btn file-input-label" htmlFor="batch_csv_upload">
            {batchLoading ? "Scoring CSV..." : "Upload Pre-Auth CSV"}
            <input
              id="batch_csv_upload"
              type="file"
              accept=".csv,text/csv"
              className="visually-hidden"
              disabled={batchLoading}
              onChange={(e) => void handleCsvUpload(e)}
            />
          </label>
          <button
            type="button"
            className="btn btn-primary"
            disabled={batchLoading}
            onClick={() => void runBatchCsvText(SAMPLE_BATCH_CSV, "sample_3_orders.csv")}
          >
            {batchLoading ? "Scoring..." : "Run Sample 3-Order CSV"}
          </button>
          {batchResult || batchError ? (
            <button
              type="button"
              className="btn"
              onClick={() => {
                setBatchResult(null);
                setBatchError(null);
                setBatchSourceName(null);
              }}
            >
              Clear Batch
            </button>
          ) : null}
          <span className="banner-meta">
            Required columns: 14 pre-auth features (post-auth leakage columns rejected).
          </span>
        </div>

        {batchError ? <div className="error-box">Batch CSV error: {batchError}</div> : null}

        {batchResult ? (
          <>
            <div className="batch-summary-grid tabular">
              <div className="cost-card">
                <span className="cost-card-title">Total Scored</span>
                <span className="cost-card-val">
                  {batchResult.summary.total_transactions.toLocaleString()}
                </span>
              </div>
              <div className="cost-card">
                <span className="cost-card-title">Auto-Approve</span>
                <span className="cost-card-val positive-delta">
                  {batchResult.summary.bucket_counts.auto_approve.toLocaleString()}
                </span>
              </div>
              <div className="cost-card">
                <span className="cost-card-title">Manual Review</span>
                <span className="cost-card-val">
                  {batchResult.summary.bucket_counts.manual_review.toLocaleString()}
                </span>
              </div>
              <div className="cost-card">
                <span className="cost-card-title">Auto-Block</span>
                <span className="cost-card-val negative-delta">
                  {batchResult.summary.bucket_counts.auto_block.toLocaleString()}
                </span>
              </div>
              <div className="cost-card">
                <span className="cost-card-title">Mean Fraud Risk</span>
                <span className="cost-card-val">
                  {(batchResult.summary.mean_calibrated_fraud_prob * 100).toFixed(2)}%
                </span>
              </div>
              <div className="cost-card">
                <span className="cost-card-title">Total Expected Cost</span>
                <span className="cost-card-val">
                  {fmtMoney(batchResult.summary.total_expected_cost)}
                </span>
              </div>
            </div>

            <div className="table-wrap">
              <table className="data-table tabular">
                <thead>
                  <tr>
                    <th>Transaction ID</th>
                    <th className="num">Calibrated Prob</th>
                    <th>Bucket</th>
                    <th className="num">Expected Cost</th>
                    <th>Top TreeSHAP Reason Code</th>
                  </tr>
                </thead>
                <tbody>
                  {batchResult.results.map((item, idx) => (
                    <tr key={`${item.transaction_id}-${idx}`}>
                      <td>
                        <strong>{item.transaction_id}</strong>
                      </td>
                      <td className="num">{(item.calibrated_fraud_prob * 100).toFixed(2)}%</td>
                      <td>
                        <span className={bucketBadgeClass(item.bucket)}>{item.bucket}</span>
                      </td>
                      <td className="num">{fmtMoney(item.expected_costs[item.bucket])}</td>
                      <td className="batch-reason-cell">
                        {item.top_5_reason_codes[0]?.reason_code ?? "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : null}
      </section>
    </>
  );
}
