import type { MetricsArtifact } from "../types";
import { FlaggedSamplesPanel } from "./FlaggedSamplesPanel";

interface PolicyOverviewProps {
  metrics: MetricsArtifact;
}

const MODEL_LABELS: Record<string, string> = {
  logistic_regression: "Logistic Regression (baseline)",
  lightgbm_uncalibrated: "LightGBM (uncalibrated)",
  lightgbm_platt_sigmoid: "LightGBM + Platt Sigmoid",
  lightgbm_isotonic: "LightGBM + Isotonic",
};

const POLICY_LABELS: Record<string, string> = {
  approve_all: "Approve All",
  "naive_threshold_0.5": "Naive Threshold (p ≥ 0.5)",
  cost_optimal_2way: "Cost-Optimal 2-Way",
  cost_optimal_3way: "Cost-Optimal 3-Way",
};

function fmtMoney(val: number): string {
  const sign = val < 0 ? "-" : "";
  return `${sign}$${Math.abs(val).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function PolicyOverview({ metrics }: PolicyOverviewProps) {
  const { data_summary: summary, selected_model: selected } = metrics;
  const p3 = metrics.policy_comparison_test.cost_optimal_3way;
  const naive = metrics.policy_comparison_test["naive_threshold_0.5"];
  const selectedKey = `${selected.model_family}_${selected.calibration_method}`;

  const totalOrders = summary.n_test;
  const costReductionPct =
    naive.total_net_cost > 0
      ? ((naive.total_net_cost - p3.total_net_cost) / naive.total_net_cost) * 100
      : 0;
  const proxyEntries = summary.proxy_cost_labels
    ? Object.entries(summary.proxy_cost_labels)
    : [];

  return (
    <>
      <section
        className={`banner ${summary.is_synthetic ? "synthetic" : "live"}`}
        aria-label="Dataset mode banner"
      >
        <div className="banner-left">
          {summary.is_synthetic ? (
            <span className="badge badge-warn">
              SYNTHETIC DATA MODE (is_synthetic=True)
            </span>
          ) : (
            <span className="badge badge-approve">
              EXTERNAL DATA MODE (is_synthetic=False)
            </span>
          )}
          {summary.adapter ? (
            <span className="badge badge-accent">Adapter: {summary.adapter}</span>
          ) : null}
          <span className="banner-meta tabular">
            {summary.n_total.toLocaleString()} orders ({summary.n_train.toLocaleString()} train /{" "}
            {summary.n_val.toLocaleString()} val / {summary.n_test.toLocaleString()} test) ·{" "}
            {(summary.fraud_rate_total * 100).toFixed(2)}% overall fraud ·{" "}
            {summary.seed !== null ? `seed=${summary.seed}` : summary.source_name}
          </span>
        </div>
        <span className="banner-meta tabular">
          Test window: {summary.split_boundaries.test_start.slice(0, 10)} →{" "}
          {summary.split_boundaries.test_end.slice(0, 10)}
        </span>
      </section>

      {summary.cost_assumptions_are_proxies ? (
        <section className="proxy-warning" aria-label="Proxy cost assumptions warning">
          <div className="proxy-warning-head">
            <span className="badge badge-warn">PROXY COST ASSUMPTIONS</span>
            <span className="banner-meta">
              Public benchmark logs lack audited merchant gross margin and false-decline LTV loss.
              Dollar savings below reflect configured proxy multipliers rather than audited P&amp;L.
            </span>
          </div>
          {proxyEntries.length > 0 ? (
            <ul className="proxy-label-list tabular">
              {proxyEntries.map(([col, label]) => (
                <li key={col}>
                  <code>{col}</code>: {label}
                </li>
              ))}
            </ul>
          ) : null}
        </section>
      ) : null}

      <section className="kpi-grid" aria-label="3-Way Triage Key Metrics">
        <div className="kpi-card accent-sky">
          <span className="kpi-label">3-Way Total Net Cost</span>
          <span className="kpi-value tabular">{fmtMoney(p3.total_net_cost)}</span>
          <span className="kpi-sub tabular">
            Net margin: {fmtMoney(p3.total_net_margin)}
          </span>
        </div>

        <div className="kpi-card accent-approve">
          <span className="kpi-label">Savings vs. Naive 0.5</span>
          <span className="kpi-value tabular positive-delta">
            +{fmtMoney(p3.savings_vs_naive_0_5)}
          </span>
          <span className="kpi-sub tabular">
            -{costReductionPct.toFixed(1)}% cost · +{fmtMoney(p3.savings_vs_2way)} vs 2-way
          </span>
        </div>

        <div className="kpi-card accent-approve">
          <span className="kpi-label">Auto-Approve</span>
          <span className="kpi-value tabular">
            {p3.bucket_counts.auto_approve.toLocaleString()}
          </span>
          <span className="kpi-sub tabular">
            {((p3.bucket_counts.auto_approve / totalOrders) * 100).toFixed(1)}% of test orders
          </span>
        </div>

        <div className="kpi-card accent-review">
          <span className="kpi-label">Manual Review</span>
          <span className="kpi-value tabular">
            {p3.bucket_counts.manual_review.toLocaleString()}
          </span>
          <span className="kpi-sub tabular">
            {((p3.bucket_counts.manual_review / totalOrders) * 100).toFixed(1)}% · spend{" "}
            {fmtMoney(p3.manual_review_spend)}
          </span>
        </div>

        <div className="kpi-card accent-block">
          <span className="kpi-label">Auto-Block</span>
          <span className="kpi-value tabular">
            {p3.bucket_counts.auto_block.toLocaleString()}
          </span>
          <span className="kpi-sub tabular">
            {((p3.bucket_counts.auto_block / totalOrders) * 100).toFixed(2)}% of test orders
          </span>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2>Held-Out Chronological Test Model Comparison</h2>
            <p>
              Trained strictly on train split, calibrated on validation split (OOF CV), evaluated on
              held-out test (n={summary.n_test.toLocaleString()}).
            </p>
          </div>
          <span className="badge badge-accent">
            Selected: {MODEL_LABELS[selectedKey] ?? selectedKey}
          </span>
        </div>

        <div className="table-wrap">
          <table className="data-table tabular">
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">ROC-AUC</th>
                <th className="num">PR-AUC</th>
                <th className="num">Brier Score</th>
                <th className="num">Log-Loss</th>
                <th className="num">Confusion @ 0.5 (TN / FP / FN / TP)</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(metrics.model_comparison_test).map(([key, row]) => {
                const isSelected = key === selectedKey;
                const cm = row.confusion_matrix_at_0_5;
                return (
                  <tr key={key} className={isSelected ? "row-highlight" : undefined}>
                    <td>
                      <strong>{MODEL_LABELS[key] ?? key}</strong>
                      {isSelected ? (
                        <span
                          className="badge badge-accent"
                          style={{ marginLeft: "8px", padding: "2px 7px" }}
                        >
                          Active
                        </span>
                      ) : null}
                    </td>
                    <td className="num">{row.roc_auc.toFixed(6)}</td>
                    <td className="num">{row.pr_auc.toFixed(6)}</td>
                    <td className="num">{row.brier_score.toFixed(6)}</td>
                    <td className="num">{row.log_loss.toFixed(6)}</td>
                    <td className="num">
                      {cm.tn} / {cm.fp} / {cm.fn} / {cm.tp}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2>Economic Policy Benchmark (Held-Out Test)</h2>
            <p>
              Chargeback fee {fmtMoney(metrics.cost_parameters.chargeback_fee)} · Review cost{" "}
              {fmtMoney(metrics.cost_parameters.review_cost)} · Review accuracy{" "}
              {(metrics.cost_parameters.review_accuracy * 100).toFixed(0)}% · Oracle max margin{" "}
              {fmtMoney(p3.oracle_max_margin)}
            </p>
          </div>
        </div>

        <div className="table-wrap">
          <table className="data-table tabular">
            <thead>
              <tr>
                <th>Policy</th>
                <th className="num">Approve</th>
                <th className="num">Review</th>
                <th className="num">Block</th>
                <th className="num">Total Net Cost</th>
                <th className="num">Total Net Margin</th>
                <th className="num">Savings vs. Naive 0.5</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(metrics.policy_comparison_test).map(([key, ev]) => {
                const isBest = key === "cost_optimal_3way";
                return (
                  <tr key={key} className={isBest ? "row-highlight" : undefined}>
                    <td>
                      <strong>{POLICY_LABELS[key] ?? key}</strong>
                    </td>
                    <td className="num">{ev.bucket_counts.auto_approve.toLocaleString()}</td>
                    <td className="num">{ev.bucket_counts.manual_review.toLocaleString()}</td>
                    <td className="num">{ev.bucket_counts.auto_block.toLocaleString()}</td>
                    <td className="num">{fmtMoney(ev.total_net_cost)}</td>
                    <td className="num">{fmtMoney(ev.total_net_margin)}</td>
                    <td
                      className={`num ${
                        ev.savings_vs_naive_0_5 > 0
                          ? "positive-delta"
                          : ev.savings_vs_naive_0_5 < 0
                            ? "negative-delta"
                            : ""
                      }`}
                    >
                      {ev.savings_vs_naive_0_5 > 0 ? "+" : ""}
                      {fmtMoney(ev.savings_vs_naive_0_5)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <FlaggedSamplesPanel samples={metrics.sample_flagged_explanations} />
    </>
  );
}
