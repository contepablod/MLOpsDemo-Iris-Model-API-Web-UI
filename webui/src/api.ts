import { FEATURE_ORDER, BOUNDS, FeatureName } from "./constants";

// ---------- Types ----------
export interface PredictResponseItem {
  prediction_id: number;
  prediction_label: string;
  prediction_confidence: number | null;
}
export interface PredictResponse {
  results: PredictResponseItem[];
}

export interface PredictProbaResponseItem {
  prediction_id: number;
  prediction_label: string;
  probabilities: Record<string, number>;
}
export interface PredictProbaResponse {
  results: PredictProbaResponseItem[];
}

export type Row = Record<FeatureName, number>;
export interface PredictMergedItem extends PredictResponseItem {
  probs: Record<string, number> | null;
}

// ---------- Base URL builder (no double-prefix) ----------
// keep this tiny & boring
function API_BASE(): string {
  const env = (import.meta as any)?.env || {};
  const base = (env.VITE_API_BASE ?? "").replace(/\/+$/, "");      // e.g. http://localhost:5173
  const origin = base || window.location.origin.replace(/\/+$/, "");
  return origin;
}

function API_PREFIX(): string {
  // default to "/api"
  const p = (import.meta as any)?.env?.VITE_API_PREFIX ?? "api";
  return "/" + String(p).replace(/^\/+|\/+$/g, "");
}

function API_URL(path: string): string {
  // path must start with "/"
  return `${API_BASE()}${API_PREFIX()}${path}`;
}

async function postJSON<T>(path: string, body: any): Promise<T> {
  const res = await fetch(API_URL(path), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await res.text().catch(() => `Request failed ${res.status}`));
  return res.json() as Promise<T>;
}


// ---------- Helpers ----------
export function emptyRow(): Row {
  const r: Partial<Row> = {};
  for (const k of FEATURE_ORDER) r[k] = BOUNDS[k][0];
  return r as Row;
}

export async function predict(records: Row[]): Promise<PredictResponse> {
  return postJSON<PredictResponse>("/predict", { records });
}

export async function predictProba(records: Row[]): Promise<PredictProbaResponse> {
  return postJSON<PredictProbaResponse>("/predict_proba", { records });
}

export async function predictMerged(records: Row[]): Promise<PredictMergedItem[]> {
  const base = await predict(records);
  let probs: PredictProbaResponse | null = null;
  try { probs = await predictProba(records); } catch { probs = null; }

  return base.results.map((r, i) => ({
    ...r,
    probs: probs?.results?.[i]?.probabilities ?? null,
  }));
}
