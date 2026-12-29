import { useCallback, useEffect, useState } from "react";
import { API_BASE_DISPLAY, fetchHealth, fetchMetrics } from "./api";
import { CalibrationAndCostCharts } from "./components/CalibrationAndCostCharts";
import { LiveOrderScorer } from "./components/LiveOrderScorer";
import { PolicyOverview } from "./components/PolicyOverview";
import type { HealthResponse, MetricsArtifact } from "./types";

type ActiveTab = "overview" | "charts" | "scorer";

export function App() {
  const [tab, setTab] = useState<ActiveTab>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsArtifact | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, m] = await Promise.all([fetchHealth(), fetchMetrics()]);
      setHealth(h);
      setMetrics(m);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to connect to triage API."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <h1>Chargeback vs. False-Decline Triage Console</h1>
            <span>
              Calibrated LightGBM + Expected-Cost 3-Way Routing + TreeSHAP Reason Codes
            </span>
          </div>

          <nav className="nav-tabs" aria-label="Console Views">
            <button
              type="button"
              className={`nav-tab ${tab === "overview" ? "active" : ""}`}
              onClick={() => setTab("overview")}
            >
              Policy Overview
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === "charts" ? "active" : ""}`}
              onClick={() => setTab("charts")}
            >
              Calibration &amp; Cost Curves
            </button>
            <button
              type="button"
              className={`nav-tab ${tab === "scorer" ? "active" : ""}`}
              onClick={() => setTab("scorer")}
            >
              Live Order Scorer
            </button>
          </nav>

          <div className="health-pill tabular">
            <span className={`status-dot ${health ? "" : "offline"}`} />
            {health
              ? `API ok · ${health.calibration_method} (${health.model_source})`
              : "API offline"}
          </div>
        </div>
      </header>

      <main className="main-content">
        {error ? (
          <div className="error-box">
            <strong>Cannot reach FastAPI backend at {API_BASE_DISPLAY}:</strong> {error}. Start
            the API locally with <code>uvicorn src.api:app --host 127.0.0.1 --port 8000</code> and{" "}
            <button
              type="button"
              className="btn"
              style={{ marginLeft: "8px" }}
              onClick={() => void loadData()}
            >
              Retry
            </button>
          </div>
        ) : null}

        {loading && !metrics ? (
          <div className="panel">
            <p className="banner-meta">
              Loading calibrated policy metrics from {API_BASE_DISPLAY}...
            </p>
          </div>
        ) : null}

        {metrics && tab === "overview" ? <PolicyOverview metrics={metrics} /> : null}
        {metrics && tab === "charts" ? <CalibrationAndCostCharts metrics={metrics} /> : null}
        {tab === "scorer" ? <LiveOrderScorer /> : null}
      </main>

      <footer className="footer">
        <span>API Base: {API_BASE_DISPLAY}</span>
        <span>
          Exact expected-cost routing · Deterministic artifact verified by CI
        </span>
      </footer>
    </div>
  );
}

export default App;
