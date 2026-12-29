import type {
  HealthResponse,
  MetricsArtifact,
  ScoreRequest,
  ScoreResponse,
} from "./types";

const RAW_BASE = import.meta.env.VITE_API_BASE_URL as string | undefined;
export const API_BASE_URL = (RAW_BASE?.trim() || "http://127.0.0.1:8000").replace(
  /\/+$/,
  ""
);

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `HTTP ${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body.detail) && body.detail.length > 0) {
        detail = body.detail
          .map((item: { msg?: string; loc?: unknown[] }) => {
            const loc = Array.isArray(item.loc) ? item.loc.join(".") : "";
            return loc ? `${loc}: ${item.msg ?? "invalid"}` : item.msg ?? "invalid";
          })
          .join("; ");
      }
    } catch {
      // Keep status text fallback
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, {
    headers: { Accept: "application/json" },
  });
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function fetchMetrics(): Promise<MetricsArtifact> {
  const res = await fetch(`${API_BASE_URL}/metrics`, {
    headers: { Accept: "application/json" },
  });
  return parseJsonOrThrow<MetricsArtifact>(res);
}

export async function scoreOrder(payload: ScoreRequest): Promise<ScoreResponse> {
  const res = await fetch(`${API_BASE_URL}/score`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<ScoreResponse>(res);
}
