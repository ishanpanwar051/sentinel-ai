import type {
  AnalyticsBreakdown,
  AssistantBrief,
  AssistantChatResponse,
  CustomerBehaviour,
  FraudAlertItem,
  GraphReport,
  HealthResponse,
  ModelsPerformanceResponse,
  OverviewResponse,
  RiskPolicy,
  StreamStatus,
  TokenResponse,
  TransactionAnalysis,
  TransactionSummary,
} from "./types";

const STORAGE_KEY_API = "sentinelai_api_url";
const STORAGE_KEY_TOKEN = "sentinelai_jwt";
const STORAGE_KEY_USER = "sentinelai_user";

export function getDefaultApiUrl(): string {
  const saved = localStorage.getItem(STORAGE_KEY_API);
  if (saved && saved.trim()) return saved.trim().replace(/\/+$/, "");
  const envUrl = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim();
  if (envUrl) return envUrl.replace(/\/+$/, "");
  if (typeof window !== "undefined" && (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1")) {
    return "http://127.0.0.1:8001";
  }
  return "";
}

export function saveApiUrl(url: string): string {
  const cleaned = url.trim().replace(/\/+$/, "");
  if (cleaned) localStorage.setItem(STORAGE_KEY_API, cleaned);
  else localStorage.removeItem(STORAGE_KEY_API);
  apiCache.clear();
  return cleaned;
}

export function getStoredSession() {
  const token = sessionStorage.getItem(STORAGE_KEY_TOKEN);
  const rawUser = sessionStorage.getItem(STORAGE_KEY_USER);
  if (!token || !rawUser) return null;
  try {
    return { token, user: JSON.parse(rawUser) };
  } catch {
    return null;
  }
}

export function saveSession(token: string, user: unknown) {
  sessionStorage.setItem(STORAGE_KEY_TOKEN, token);
  sessionStorage.setItem(STORAGE_KEY_USER, JSON.stringify(user));
}

export function clearSession() {
  sessionStorage.removeItem(STORAGE_KEY_TOKEN);
  sessionStorage.removeItem(STORAGE_KEY_USER);
  apiCache.clear();
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status = 0) {
    super(message);
    this.status = status;
  }
}

// Fast in-memory TTL cache + in-flight GET dedupe (avoids StrictMode duplicate API calls)
const apiCache = new Map<string, { exp: number; data: unknown }>();
const inFlight = new Map<string, Promise<unknown>>();

export function invalidateCache(prefix?: string) {
  if (!prefix) {
    apiCache.clear();
    return;
  }
  for (const k of apiCache.keys()) {
    if (k.startsWith(prefix)) apiCache.delete(k);
  }
}

async function request<T>(
  baseUrl: string,
  path: string,
  opts: {
    method?: string;
    token?: string | null;
    body?: unknown;
    ttlMs?: number;
  } = {},
): Promise<T> {
  if (!baseUrl) {
    throw new ApiError("Backend API URL not configured. Enter your FastAPI server URL in Settings.", 0);
  }
  const method = opts.method ?? "GET";
  const cacheKey = `${baseUrl}|${path}|${opts.token ?? ""}`;
  if (method === "GET" && opts.ttlMs && opts.ttlMs > 0) {
    const hit = apiCache.get(cacheKey);
    if (hit && hit.exp > Date.now()) {
      return hit.data as T;
    }
  }
  if (method === "GET") {
    const pending = inFlight.get(cacheKey);
    if (pending) return pending as Promise<T>;
  }

  const exec = (async () => {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (opts.token) headers["Authorization"] = `Bearer ${opts.token}`;

    let resp: Response;
    try {
      resp = await fetch(`${baseUrl}${path}`, {
        method,
        headers,
        body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      });
    } catch (err) {
      throw new ApiError(
        `Cannot reach FastAPI backend at ${baseUrl}. Check that the server is running and CORS allows this origin (${String(err)}).`,
        0,
      );
    }

    if (!resp.ok) {
      let msg = `${resp.status} ${resp.statusText}`;
      try {
        const json = await resp.json();
        msg = json.message || json.detail || msg;
      } catch {
        /* ignore non-JSON body */
      }
      throw new ApiError(msg, resp.status);
    }

    const data = (await resp.json()) as T;
    if (method === "GET" && opts.ttlMs && opts.ttlMs > 0) {
      apiCache.set(cacheKey, { exp: Date.now() + opts.ttlMs, data });
    }
    return data;
  })();

  if (method === "GET") {
    inFlight.set(cacheKey, exec);
    try {
      return await exec;
    } finally {
      inFlight.delete(cacheKey);
    }
  }
  return exec;
}

export const api = {
  health: (baseUrl: string) => request<HealthResponse>(baseUrl, "/api/v1/health", { ttlMs: 10_000 }),

  login: (baseUrl: string, email: string, password: string) =>
    request<TokenResponse>(baseUrl, "/api/v1/auth/login", {
      method: "POST",
      body: { email, password },
    }),

  register: (baseUrl: string, email: string, fullName: string, password: string) =>
    request<{ id: number; email: string; full_name: string; role: string }>(baseUrl, "/api/v1/auth/register", {
      method: "POST",
      body: { email, full_name: fullName, password, role: "viewer" },
    }),

  overview: (baseUrl: string, token: string, fresh = false) =>
    request<OverviewResponse>(baseUrl, "/api/v1/analytics/overview", { token, ttlMs: fresh ? 0 : 12_000 }),

  listTransactions: (
    baseUrl: string,
    token: string,
    params: { limit?: number; offset?: number; customer_id?: string; risk_category?: string; is_fraud_predicted?: string } = {},
    fresh = false,
  ) => {
    const q = new URLSearchParams();
    q.set("limit", String(params.limit ?? 50));
    q.set("offset", String(params.offset ?? 0));
    if (params.customer_id) q.set("customer_id", params.customer_id);
    if (params.risk_category && params.risk_category !== "All") q.set("risk_category", params.risk_category);
    if (params.is_fraud_predicted === "true" || params.is_fraud_predicted === "false") {
      q.set("is_fraud_predicted", params.is_fraud_predicted);
    }
    return request<{ total: number; limit: number; offset: number; items: TransactionSummary[] }>(
      baseUrl,
      `/api/v1/transactions?${q.toString()}`,
      { token, ttlMs: fresh ? 0 : 8_000 },
    );
  },

  getTransaction: (baseUrl: string, token: string, txId: string) =>
    request<TransactionAnalysis>(baseUrl, `/api/v1/transactions/${encodeURIComponent(txId)}`, { token, ttlMs: 15_000 }),

  analyzeTransaction: async (baseUrl: string, token: string, payload: Record<string, unknown>) => {
    const res = await request<TransactionAnalysis>(baseUrl, "/api/v1/transactions/analyze", {
      method: "POST",
      token,
      body: payload,
    });
    invalidateCache(`${baseUrl}|/api/v1/`);
    return res;
  },

  analyzeBatch: async (baseUrl: string, token: string, transactions: Array<Record<string, unknown>>) => {
    const res = await request<{ total_processed: number; flagged_count: number; results: TransactionAnalysis[] }>(
      baseUrl,
      "/api/v1/transactions/batch",
      { method: "POST", token, body: { transactions } },
    );
    invalidateCache(`${baseUrl}|/api/v1/`);
    return res;
  },

  listAlerts: (
    baseUrl: string,
    token: string,
    params: { status?: string; risk_category?: string; limit?: number } = {},
    fresh = false,
  ) => {
    const q = new URLSearchParams();
    q.set("limit", String(params.limit ?? 100));
    if (params.status && params.status !== "All") q.set("status", params.status);
    if (params.risk_category && params.risk_category !== "All") q.set("risk_category", params.risk_category);
    return request<{ total: number; items: FraudAlertItem[] }>(baseUrl, `/api/v1/fraud/alerts?${q.toString()}`, {
      token,
      ttlMs: fresh ? 0 : 8_000,
    });
  },

  decideAlert: async (
    baseUrl: string,
    token: string,
    alertId: number,
    decision: string,
    confirmHumanApproval: boolean,
    notes: string,
  ) => {
    const res = await request<{ simulated_action_note: string }>(baseUrl, `/api/v1/fraud/alerts/${alertId}/decision`, {
      method: "POST",
      token,
      body: { decision, confirm_human_approval: confirmHumanApproval, notes },
    });
    invalidateCache(`${baseUrl}|/api/v1/`);
    return res;
  },

  listCustomers: (baseUrl: string, token: string) =>
    request<{ total: number; items: Array<{ customer_id: string; tx_count: number; avg_amount: number; max_amount: number }> }>(
      baseUrl,
      "/api/v1/customers?limit=100",
      { token, ttlMs: 15_000 },
    ),

  customerBehavior: (baseUrl: string, token: string, customerId: string, asOf?: string) => {
    const q = asOf ? `?as_of=${encodeURIComponent(asOf)}` : "";
    return request<CustomerBehaviour>(baseUrl, `/api/v1/customers/${encodeURIComponent(customerId)}/behavior${q}`, {
      token,
      ttlMs: 10_000,
    });
  },

  customerGraph: (baseUrl: string, token: string, customerId: string, excludeTx?: string) => {
    const q = excludeTx ? `?exclude_transaction_id=${encodeURIComponent(excludeTx)}` : "";
    return request<GraphReport>(baseUrl, `/api/v1/graph/entity/${encodeURIComponent(customerId)}${q}`, {
      token,
      ttlMs: 10_000,
    });
  },

  investigateTransaction: (baseUrl: string, token: string, txId: string) =>
    request<AssistantBrief>(baseUrl, `/api/v1/assistant/investigate/${encodeURIComponent(txId)}`, {
      method: "POST",
      token,
    }),

  getCachedBrief: (baseUrl: string, token: string, txId: string) =>
    request<{ available: boolean } & Partial<AssistantBrief>>(
      baseUrl,
      `/api/v1/assistant/brief/${encodeURIComponent(txId)}`,
      { token, ttlMs: 5_000 },
    ),

  streamStatus: (baseUrl: string, token: string) =>
    request<{
      enabled: boolean;
      running: boolean;
      paused: boolean;
      cap_reached: boolean;
      interval_seconds: number;
      generated_count: number;
      flagged_count: number;
      max_events: number;
      latest_tx: Record<string, any> | null;
      last_error: string | null;
    }>(baseUrl, "/api/v1/analytics/stream/status", { token }),

  toggleStream: (baseUrl: string, token: string, paused: boolean) =>
    request<Record<string, any>>(baseUrl, `/api/v1/analytics/stream/toggle?paused=${paused}`, {
      method: "POST",
      token,
    }),

  uploadTransactionsCsv: async (baseUrl: string, token: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    const resp = await fetch(`${baseUrl}/api/v1/transactions/upload-csv`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
      body: form,
    });
    if (!resp.ok) {
      let msg = `${resp.status} ${resp.statusText}`;
      try {
        const j = await resp.json();
        msg = j.message || j.detail || msg;
      } catch {
        /* ignore */
      }
      throw new ApiError(msg, resp.status);
    }
    invalidateCache(`${baseUrl}|/api/v1/`);
    return (await resp.json()) as {
      filename: string;
      total_rows: number;
      processed_count: number;
      error_count: number;
      summary: { high_risk: number; medium_risk: number; low_risk: number };
      results: Array<{
        row: number;
        transaction_id: string;
        customer_id: string;
        amount: number;
        payment_method: string;
        location: string | null;
        prediction_result: string;
        fraud_probability: number;
        risk_score: number;
        risk_category: string;
        recommended_action: string | null;
        top_reason: string;
        alert_created: boolean;
      }>;
      errors: Array<{ row: number; transaction_id?: string; error: string }>;
    };
  },

  modelsPerformance: (baseUrl: string, token: string) =>
    request<ModelsPerformanceResponse>(baseUrl, "/api/v1/models/performance", { token, ttlMs: 30_000 }),

  globalShap: (baseUrl: string, token: string) =>
    request<{ features: Array<{ feature: string; label: string; mean_abs_shap: number; mean_signed_shap: number }>; limitations: string[] }>(
      baseUrl,
      "/api/v1/models/explainability/global",
      { token, ttlMs: 30_000 },
    ),

  monitoring: (baseUrl: string, token: string, fresh = false) =>
    request<Record<string, any>>(baseUrl, "/api/v1/models/monitoring", { token, ttlMs: fresh ? 0 : 12_000 }),

  modelIntegrity: (baseUrl: string, token: string) =>
    request<Record<string, any>>(baseUrl, "/api/v1/models/integrity", { token, ttlMs: 30_000 }),

  mlflowRuns: (baseUrl: string, token: string) =>
    request<{ runs: Array<Record<string, any>> }>(baseUrl, "/api/v1/models/mlflow/runs?limit=25", {
      token,
      ttlMs: 25_000,
    }),

  mlflowRegistry: (baseUrl: string, token: string) =>
    request<{ registered_model_name: string; versions: Array<Record<string, any>> }>(
      baseUrl,
      "/api/v1/models/mlflow/registry",
      { token, ttlMs: 25_000 },
    ),

  submitGroundTruth: async (
    baseUrl: string,
    token: string,
    payload: { transaction_id: string; actual_is_fraud: boolean; label_source: string; notes: string },
  ) => {
    const res = await request<Record<string, any>>(baseUrl, "/api/v1/models/monitoring/feedback", {
      method: "POST",
      token,
      body: payload,
    });
    invalidateCache(`${baseUrl}|/api/v1/models/monitoring`);
    return res;
  },

  submitModelApproval: async (baseUrl: string, token: string, modelId: number, notes: string) => {
    const res = await request<Record<string, any>>(baseUrl, `/api/v1/models/${modelId}/submit-approval`, {
      method: "POST",
      token,
      body: { notes },
    });
    invalidateCache(`${baseUrl}|/api/v1/models/`);
    return res;
  },

  promoteModel: async (baseUrl: string, token: string, modelId: number, confirm: boolean, notes: string) => {
    const res = await request<Record<string, any>>(baseUrl, `/api/v1/models/${modelId}/promote`, {
      method: "POST",
      token,
      body: { confirm_validation_passed: confirm, notes },
    });
    invalidateCache(`${baseUrl}|/api/v1/`);
    return res;
  },

  rollbackModel: async (baseUrl: string, token: string, modelId: number, confirm: boolean, reason: string) => {
    const res = await request<Record<string, any>>(baseUrl, `/api/v1/models/${modelId}/rollback`, {
      method: "POST",
      token,
      body: { confirm_rollback: confirm, reason },
    });
    invalidateCache(`${baseUrl}|/api/v1/`);
    return res;
  },

  auditLogs: (baseUrl: string, token: string) =>
    request<{ total: number; items: Array<Record<string, any>> }>(baseUrl, "/api/v1/analytics/audit-logs?limit=60", {
      token,
      ttlMs: 10_000,
    }),

  analyticsBreakdown: (baseUrl: string, token: string, fresh = false) =>
    request<AnalyticsBreakdown>(baseUrl, "/api/v1/analytics/breakdown", { token, ttlMs: fresh ? 0 : 12_000 }),

  getPolicy: (baseUrl: string, token: string) =>
    request<RiskPolicy>(baseUrl, "/api/v1/analytics/settings/policy", { token, ttlMs: 15_000 }),

  savePolicy: async (baseUrl: string, token: string, policy: RiskPolicy) => {
    const res = await request<RiskPolicy>(baseUrl, "/api/v1/analytics/settings/policy", {
      method: "PUT",
      token,
      body: policy,
    });
    invalidateCache(`${baseUrl}|/api/v1/analytics/settings/policy`);
    return res;
  },

  assistantChat: (baseUrl: string, token: string, message: string) =>
    request<AssistantChatResponse>(baseUrl, "/api/v1/assistant/chat", {
      method: "POST",
      token,
      body: { message },
    }),

  streamStatusTyped: (baseUrl: string, token: string) =>
    request<StreamStatus>(baseUrl, "/api/v1/analytics/stream/status", { token }),
};
