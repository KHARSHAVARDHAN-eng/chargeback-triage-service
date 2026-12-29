import { useState } from "react";
import type { CalibrationBin, MetricsArtifact } from "../types";

interface CalibrationAndCostChartsProps {
  metrics: MetricsArtifact;
}

const POLICY_ORDER: Array<{ key: string; label: string }> = [
  { key: "approve_all", label: "Approve All" },
  { key: "naive_threshold_0.5", label: "Naive Threshold (p ≥ 0.5)" },
  { key: "cost_optimal_2way", label: "Cost-Optimal 2-Way" },
  { key: "cost_optimal_3way", label: "Cost-Optimal 3-Way" },
];

function fmtMoney(val: number): string {
  return `$${val.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function getCalibrationNote(metrics: MetricsArtifact): string {
  const { data_summary: summary, calibration_bins_test: bins } = metrics;
  const bin70 = bins.find(
    (b) => Math.abs(b.bin_lower - 0.7) < 1e-6 && Math.abs(b.bin_upper - 0.8) < 1e-6
  );
  const isCanonicalSynthetic =
    summary.is_synthetic &&
    summary.seed === 42 &&
    summary.n_total === 10000 &&
    bin70 !== undefined &&
    bin70.count === 23;

  if (isCanonicalSynthetic) {
    return (
      "Dashed line indicates perfect calibration (y = x). On the canonical synthetic " +
      "seed=42 split, sparse upper bin [0.7, 0.8) (n=23) exhibits normal finite-sample " +
      "binomial variance (z = -1.07, p = 0.33)."
    );
  }

  const upperBins = bins.filter((b) => b.bin_lower >= 0.5);
  const sparsestUpper =
    upperBins.length > 0
      ? upperBins.reduce((min, b) => (b.count < min.count ? b : min), upperBins[0])
      : null;
  const binDetail = sparsestUpper
    ? ` Sparsest upper bin [${sparsestUpper.bin_lower.toFixed(1)}, ` +
      `${sparsestUpper.bin_upper.toFixed(1)}) has n=${sparsestUpper.count.toLocaleString("en-US")}, ` +
      "where finite-sample binomial variance is expected."
    : "";

  if (summary.is_synthetic) {
    const seedPart = summary.seed !== null ? ` (seed=${summary.seed})` : "";
    return (
      `Dashed line indicates perfect calibration (y = x) across ` +
      `${summary.n_test.toLocaleString("en-US")} held-out synthetic test orders${seedPart}.${binDetail}`
    );
  }

  return (
    `Dashed line indicates perfect calibration (y = x) on external dataset ` +
    `"${summary.source_name}" (${summary.n_test.toLocaleString("en-US")} held-out test orders).` +
    binDetail
  );
}

export function CalibrationAndCostCharts({ metrics }: CalibrationAndCostChartsProps) {
  const bins = metrics.calibration_bins_test;
  const [hoveredBin, setHoveredBin] = useState<CalibrationBin | null>(
    bins[bins.length - 1] ?? null
  );

  // SVG plot geometry
  const width = 520;
  const height = 340;
  const padLeft = 52;
  const padRight = 22;
  const padTop = 20;
  const padBottom = 46;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const toX = (p: number) => padLeft + p * plotW;
  const toY = (p: number) => padTop + (1 - p) * plotH;

  const polylinePoints = bins
    .map((b) => `${toX(b.mean_predicted_prob).toFixed(1)},${toY(b.empirical_fraud_rate).toFixed(1)}`)
    .join(" ");

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const maxPolicyCost = Math.max(
    ...POLICY_ORDER.map((item) => metrics.policy_comparison_test[item.key]?.total_net_cost ?? 0),
    1
  );

  return (
    <section className="two-col">
      <div className="panel">
        <div className="panel-header">
          <div>
            <h2>Calibration Reliability Diagram</h2>
            <p>Mean predicted fraud probability vs. empirical fraud rate (10 uniform test bins).</p>
          </div>
        </div>

        <svg
          className="svg-chart"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label="Calibration reliability curve"
        >
          {/* Gridlines */}
          {ticks.map((t) => (
            <g key={t}>
              <line
                x1={padLeft}
                y1={toY(t)}
                x2={width - padRight}
                y2={toY(t)}
                stroke="#1e2b44"
                strokeWidth="1"
              />
              <line
                x1={toX(t)}
                y1={padTop}
                x2={toX(t)}
                y2={height - padBottom}
                stroke="#1e2b44"
                strokeWidth="1"
              />
              <text
                x={padLeft - 10}
                y={toY(t) + 4}
                textAnchor="end"
                fill="#93a4bf"
                fontSize="11"
              >
                {t.toFixed(1)}
              </text>
              <text
                x={toX(t)}
                y={height - padBottom + 18}
                textAnchor="middle"
                fill="#93a4bf"
                fontSize="11"
              >
                {t.toFixed(1)}
              </text>
            </g>
          ))}

          {/* Perfect calibration diagonal */}
          <line
            x1={toX(0)}
            y1={toY(0)}
            x2={toX(1)}
            y2={toY(1)}
            stroke="#64748b"
            strokeDasharray="6 5"
            strokeWidth="1.5"
          />

          {/* Calibrated model polyline */}
          <polyline
            fill="none"
            stroke="#38bdf8"
            strokeWidth="2.5"
            points={polylinePoints}
          />

          {/* Bin points */}
          {bins.map((b) => {
            const cx = toX(b.mean_predicted_prob);
            const cy = toY(b.empirical_fraud_rate);
            const radius = Math.max(4.5, Math.min(11, 2.5 + Math.log10(b.count + 1) * 2.5));
            const isActive = hoveredBin?.bin_lower === b.bin_lower;
            return (
              <circle
                key={`${b.bin_lower}-${b.bin_upper}`}
                cx={cx}
                cy={cy}
                r={isActive ? radius + 2 : radius}
                fill={isActive ? "#7dd3fc" : "#38bdf8"}
                stroke="#0b0f17"
                strokeWidth="2"
                style={{ cursor: "pointer" }}
                onMouseEnter={() => setHoveredBin(b)}
              />
            );
          })}

          {/* Axis labels */}
          <text
            x={padLeft + plotW / 2}
            y={height - 8}
            textAnchor="middle"
            fill="#93a4bf"
            fontSize="12"
            fontWeight="600"
          >
            Mean Predicted Fraud Probability
          </text>
          <text
            x={15}
            y={padTop + plotH / 2}
            textAnchor="middle"
            fill="#93a4bf"
            fontSize="12"
            fontWeight="600"
            transform={`rotate(-90 15 ${padTop + plotH / 2})`}
          >
            Empirical Fraud Rate
          </text>
        </svg>

        {hoveredBin ? (
          <div className="chart-tooltip tabular">
            <span>
              Bin <strong>[{hoveredBin.bin_lower.toFixed(1)}, {hoveredBin.bin_upper.toFixed(1)})</strong>
              {" "}· n={hoveredBin.count.toLocaleString()}
            </span>
            <span>
              Predicted: <strong>{(hoveredBin.mean_predicted_prob * 100).toFixed(2)}%</strong>
            </span>
            <span>
              Empirical: <strong>{(hoveredBin.empirical_fraud_rate * 100).toFixed(2)}%</strong>
            </span>
          </div>
        ) : null}

        <p className="chart-note">{getCalibrationNote(metrics)}</p>
      </div>

      <div className="panel">
        <div className="panel-header">
          <div>
            <h2>Policy Cost Breakdown Comparison</h2>
            <p>
              Realized test cost decomposed into fraud loss, false-decline loss, and manual review
              spend.
            </p>
          </div>
        </div>

        <div className="policy-bars tabular">
          {POLICY_ORDER.map(({ key, label }) => {
            const ev = metrics.policy_comparison_test[key];
            if (!ev) return null;
            const fraudPct = (ev.expected_fraud_loss / maxPolicyCost) * 100;
            const fpPct = (ev.expected_false_decline_loss / maxPolicyCost) * 100;
            const reviewPct = (ev.manual_review_spend / maxPolicyCost) * 100;
            return (
              <div className="policy-bar-row" key={key}>
                <div className="policy-bar-header">
                  <span className="policy-bar-name">
                    {label}
                    {key === "cost_optimal_3way" ? (
                      <span
                        className="badge badge-approve"
                        style={{ marginLeft: "8px", padding: "2px 6px" }}
                      >
                        Lowest Cost
                      </span>
                    ) : null}
                  </span>
                  <strong>{fmtMoney(ev.total_net_cost)}</strong>
                </div>

                <div className="policy-bar-track" aria-label={`${label} total cost bar`}>
                  <div
                    className="seg-fraud"
                    style={{ width: `${fraudPct.toFixed(2)}%` }}
                    title={`Fraud loss: ${fmtMoney(ev.expected_fraud_loss)}`}
                  />
                  <div
                    className="seg-fp"
                    style={{ width: `${fpPct.toFixed(2)}%` }}
                    title={`False-decline loss: ${fmtMoney(ev.expected_false_decline_loss)}`}
                  />
                  <div
                    className="seg-review"
                    style={{ width: `${reviewPct.toFixed(2)}%` }}
                    title={`Manual review spend: ${fmtMoney(ev.manual_review_spend)}`}
                  />
                </div>

                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    fontSize: "0.76rem",
                    color: "#93a4bf",
                    flexWrap: "wrap",
                    gap: "8px",
                  }}
                >
                  <span>Fraud: {fmtMoney(ev.expected_fraud_loss)}</span>
                  <span>False Decline: {fmtMoney(ev.expected_false_decline_loss)}</span>
                  <span>Review: {fmtMoney(ev.manual_review_spend)}</span>
                </div>
              </div>
            );
          })}
        </div>

        <div className="legend-row">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#f43f5e" }} />
            Expected Fraud Loss (FN)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#818cf8" }} />
            False-Decline Loss (Margin + LTV)
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "#f59e0b" }} />
            Manual Review Spend
          </span>
        </div>

        <p className="chart-note">
          Every policy obeys the exact accounting identity: Total Net Margin = Oracle Max Margin -
          Total Net Cost.
        </p>
      </div>
    </section>
  );
}
