import type {
  BatchScoreRequest,
  BatchScoreResponse,
  HealthResponse,
  MetricsArtifact,
  ScoreRequest,
  ScoreResponse,
} from "./types";

const RAW_BASE = import.meta.env.VITE_API_BASE_URL as string | undefined;

export function resolveApiBaseUrl(
  rawBase?: string,
  loc?: { protocol?: string; port?: string }
): string {
  const trimmed = rawBase?.trim();
  if (trimmed) {
    if (trimmed === "/" || trimmed.toLowerCase() === "same-origin") {
      return "";
    }
    return trimmed.replace(/\/+$/, "");
  }
  if (
    loc &&
    typeof loc.protocol === "string" &&
    loc.protocol.startsWith("http") &&
    loc.port !== "5173" &&
    loc.port !== "4173"
  ) {
    return "";
  }
  return "http://127.0.0.1:8000";
}

export const API_BASE_URL = resolveApiBaseUrl(
  RAW_BASE,
  typeof window !== "undefined" ? window.location : undefined
);
export const API_BASE_DISPLAY = API_BASE_URL || "(same-origin)";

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

export async function scoreBatch(
  payload: BatchScoreRequest
): Promise<BatchScoreResponse> {
  const res = await fetch(`${API_BASE_URL}/score/batch`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<BatchScoreResponse>(res);
}
