import type { SampleFlaggedExplanation, TriageBucket } from "../types";

interface FlaggedSamplesPanelProps {
  samples: SampleFlaggedExplanation[];
}

function bucketBadgeClass(bucket: TriageBucket): string {
  if (bucket === "auto_approve") return "badge badge-approve";
  if (bucket === "manual_review") return "badge badge-review";
  return "badge badge-block";
}

function fmtMoney(val: number): string {
  return `$${val.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function FlaggedSamplesPanel({ samples }: FlaggedSamplesPanelProps) {
  return (
    <section className="panel" aria-label="Flagged Test Samples and TreeSHAP Explanations">
      <div className="panel-header">
        <div>
          <h2>Flagged Held-Out Test Orders &amp; TreeSHAP Reason Codes</h2>
          <p>
            Deterministic top flagged auto-block and manual-review orders from{" "}
            <code>GET /metrics</code> with expected-cost comparisons and local SHAP drivers.
          </p>
        </div>
        <span className="badge badge-accent tabular">{samples.length} flagged samples</span>
      </div>

      {samples.length === 0 ? (
        <p className="banner-meta">No flagged sample explanations were exported for this run.</p>
      ) : (
        <div className="flagged-grid">
          {samples.map((sample) => {
            const maxAbsShap = Math.max(
              ...sample.top_5_reason_codes.map((r) => Math.abs(r.shap_value)),
              0.01
            );
            return (
              <article className="flagged-card" key={sample.transaction_id}>
                <div className="flagged-card-head">
                  <div>
                    <div className="flagged-id tabular">{sample.transaction_id}</div>
                    <div className="banner-meta tabular">
                      Order {fmtMoney(sample.tx_amount)} · Calibrated Risk{" "}
                      <strong>{(sample.calibrated_fraud_prob * 100).toFixed(2)}%</strong>
                    </div>
                  </div>
                  <div className="flagged-badges">
                    <span className={bucketBadgeClass(sample.assigned_bucket)}>
                      {sample.assigned_bucket}
                    </span>
                    <span
                      className={`badge ${
                        sample.actual_is_fraud === 1 ? "badge-block" : "badge-approve"
                      }`}
                    >
                      {sample.actual_is_fraud === 1 ? "Actual Fraud" : "Actual Legit"}
                    </span>
                  </div>
                </div>

                <div className="flagged-costs tabular">
                  {(["auto_approve", "manual_review", "auto_block"] as TriageBucket[]).map(
                    (bucket) => {
                      const isWinner = sample.assigned_bucket === bucket;
                      return (
                        <div
                          key={bucket}
                          className={`flagged-cost-pill ${isWinner ? "winner" : ""}`}
                        >
                          <span>{bucket.replace("_", " ")}</span>
                          <strong>{fmtMoney(sample.expected_costs[bucket])}</strong>
                        </div>
                      );
                    }
                  )}
                </div>

                <div className="shap-list">
                  {sample.top_5_reason_codes.map((rc) => {
                    const isUp = rc.direction === "increases_risk";
                    const barPct = Math.min(100, (Math.abs(rc.shap_value) / maxAbsShap) * 100);
                    return (
                      <div className="shap-item" key={`${sample.transaction_id}-${rc.feature}`}>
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
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
