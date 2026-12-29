import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import ReactDOMServer from "react-dom/server";
import { resolveApiBaseUrl } from "../src/api";
import { CalibrationAndCostCharts } from "../src/components/CalibrationAndCostCharts";
import { LiveOrderScorer } from "../src/components/LiveOrderScorer";
import { PolicyOverview } from "../src/components/PolicyOverview";
import { parseBatchCsv, SAMPLE_BATCH_CSV } from "../src/csvBatch";
import type { MetricsArtifact } from "../src/types";

function loadCanonicalMetrics(): MetricsArtifact {
  const artifactPath = path.resolve(
    process.cwd(),
    "..",
    "artifacts",
    "metrics_and_policy.json"
  );
  return JSON.parse(readFileSync(artifactPath, "utf-8")) as MetricsArtifact;
}

test("PolicyOverview renders synthetic mode banner and flagged TreeSHAP samples", () => {
  const metrics = loadCanonicalMetrics();
  const html = ReactDOMServer.renderToStaticMarkup(<PolicyOverview metrics={metrics} />);

  assert.match(html, /SYNTHETIC DATA MODE \(is_synthetic=True\)/);
  assert.doesNotMatch(html, /PROXY COST ASSUMPTIONS/);
  assert.match(html, /Flagged Held-Out Test Orders/);
  assert.match(html, /TX-009291/);
  assert.match(html, /Account has 2 prior chargeback/);
  assert.match(html, /6 flagged samples/);
});

test("PolicyOverview renders adapter badge and PROXY cost warning for external proxy runs", () => {
  const base = loadCanonicalMetrics();
  const externalProxyMetrics: MetricsArtifact = {
    ...base,
    data_summary: {
      ...base.data_summary,
      is_synthetic: false,
      source_name: "ieee_cis:train_transaction.csv",
      seed: null,
      adapter: "ieee_cis",
      cost_assumptions_are_proxies: true,
      proxy_cost_labels: {
        estimated_margin: "PROXY: max(tx_amount * 0.30, $1.00) for tx_amount > 0 else $0.00",
        estimated_ltv_loss: "PROXY: max(tx_amount * 0.50, $15.00)",
        shipping_cost: "PROXY: $0.00 flat proxy",
      },
    },
  };

  const html = ReactDOMServer.renderToStaticMarkup(
    <PolicyOverview metrics={externalProxyMetrics} />
  );

  assert.match(html, /EXTERNAL DATA MODE \(is_synthetic=False\)/);
  assert.match(html, /Adapter: ieee_cis/);
  assert.match(html, /PROXY COST ASSUMPTIONS/);
  assert.match(html, /PROXY: max\(tx_amount \* 0\.30/);
  assert.match(html, /PROXY: max\(tx_amount \* 0\.50/);
});

test("CalibrationAndCostCharts gates canonical seed=42 note by dataset metadata", () => {
  const canonical = loadCanonicalMetrics();
  const canonicalHtml = ReactDOMServer.renderToStaticMarkup(
    <CalibrationAndCostCharts metrics={canonical} />
  );
  assert.match(canonicalHtml, /seed=42/);
  assert.match(canonicalHtml, /z = -1\.07/);

  const external: MetricsArtifact = {
    ...canonical,
    data_summary: {
      ...canonical.data_summary,
      is_synthetic: false,
      source_name: "ulb:creditcard.csv",
      seed: null,
      n_test: 56962,
    },
  };
  const externalHtml = ReactDOMServer.renderToStaticMarkup(
    <CalibrationAndCostCharts metrics={external} />
  );
  assert.doesNotMatch(externalHtml, /seed=42/);
  assert.doesNotMatch(externalHtml, /z = -1\.07/);
  assert.match(externalHtml, /ulb:creditcard\.csv/);
  assert.match(externalHtml, /56,962/);
});

test("LiveOrderScorer renders ltv_loss_multiplier override and batch CSV upload controls", () => {
  const html = ReactDOMServer.renderToStaticMarkup(<LiveOrderScorer />);

  assert.match(html, /id="ltv_loss_multiplier"/);
  assert.match(html, /LTV Loss Multiplier/);
  assert.match(html, /Batch CSV Upload/);
  assert.match(html, /id="batch_csv_upload"/);
  assert.match(html, /Run Sample 3-Order CSV/);
});

test("parseBatchCsv parses valid sample CSV, applies defaults, and rejects leakage/missing cols", () => {
  const rows = parseBatchCsv(SAMPLE_BATCH_CSV, {
    chargeback_fee: 20,
    review_cost: 7,
    review_accuracy: 0.88,
    ltv_loss_multiplier: 1.25,
  });
  assert.equal(rows.length, 3);
  assert.equal(rows[0].transaction_id, "CSV-SAFE-001");
  assert.equal(rows[0].tx_amount, 48.5);
  assert.equal(rows[0].ltv_loss_multiplier, 1.25);
  assert.equal(rows[2].shipping_billing_mismatch, 1);

  // Ignores canonical metadata columns tx_timestamp & is_fraud
  const withMeta = SAMPLE_BATCH_CSV.replace(
    "transaction_id,",
    "transaction_id,tx_timestamp,is_fraud,"
  )
    .replace("CSV-SAFE-001,", "CSV-SAFE-001,2025-01-01T00:00:00,0,")
    .replace("CSV-REVIEW-002,", "CSV-REVIEW-002,2025-01-01T00:05:00,0,")
    .replace("CSV-BLOCK-003,", "CSV-BLOCK-003,2025-01-01T00:10:00,1,");
  assert.equal(parseBatchCsv(withMeta).length, 3);

  // Rejects post-authorization leakage column
  const leaky = SAMPLE_BATCH_CSV.replace("transaction_id,", "transaction_id,chargeback_date,")
    .replace("CSV-SAFE-001,", "CSV-SAFE-001,2025-02-01,")
    .replace("CSV-REVIEW-002,", "CSV-REVIEW-002,2025-02-01,")
    .replace("CSV-BLOCK-003,", "CSV-BLOCK-003,2025-02-01,");
  assert.throws(() => parseBatchCsv(leaky), /leakage/i);

  // Rejects missing required pre-auth columns
  assert.throws(() => parseBatchCsv("transaction_id,tx_amount\nTX-1,50.0\n"), /missing required/i);
});

test("resolveApiBaseUrl handles Vite dev, single-container same-origin, and explicit env URLs", () => {
  assert.equal(
    resolveApiBaseUrl(undefined, { protocol: "http:", port: "5173" }),
    "http://127.0.0.1:8000"
  );
  assert.equal(
    resolveApiBaseUrl(undefined, { protocol: "http:", port: "4173" }),
    "http://127.0.0.1:8000"
  );
  assert.equal(resolveApiBaseUrl(undefined, { protocol: "https:", port: "" }), "");
  assert.equal(resolveApiBaseUrl(undefined, { protocol: "http:", port: "8000" }), "");
  assert.equal(
    resolveApiBaseUrl("https://api.example.com///", { protocol: "http:", port: "5173" }),
    "https://api.example.com"
  );
  assert.equal(resolveApiBaseUrl("same-origin", { protocol: "http:", port: "5173" }), "");
});
