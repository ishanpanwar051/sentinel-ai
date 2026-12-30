import { useCallback, useEffect, useState } from "react";
import { Activity, AlertTriangle, DollarSign, ShieldAlert, RefreshCw, ShieldCheck } from "lucide-react";
import {
  Area,
  Bar,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { EmptyBlock, ErrorBanner, KpiCard, SimulationNotice, StatusPill } from "../components/ui";
import { FiveTierBadge, formatMoney, SkeletonCards, SkeletonTable } from "../components/ux";
import type { FraudAlertItem, OverviewResponse, RiskPolicy, TransactionSummary } from "../types";

export default function OverviewPage({
  baseUrl,
  token,
  role,
  policy,
  onNavigate,
  onInspectTx,
}: {
  baseUrl: string;
  token: string;
  role: string;
  policy: RiskPolicy;
  onNavigate: (tab: string) => void;
  onInspectTx: (txId: string) => void;
}) {
  const [ov, setOv] = useState<OverviewResponse | null>(null);
  const [alerts, setAlerts] = useState<FraudAlertItem[]>([]);
  const [txs, setTxs] = useState<TransactionSummary[]>([]);
  const [events, setEvents] = useState<Array<Record<string, any>>>([]);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  const load = useCallback(
    async (fresh = false) => {
      try {
        const [ovRes, alRes, txRes] = await Promise.all([
          api.overview(baseUrl, token, fresh),
          api.listAlerts(baseUrl, token, { limit: 6 }, fresh),
          api.listTransactions(baseUrl, token, { limit: 6, is_fraud_predicted: "true" }, fresh),
        ]);
        setOv(ovRes);
        setAlerts(alRes.items);
        setTxs(txRes.items);
        if (role === "admin" || role === "analyst") {
          api.auditLogs(baseUrl, token).then((a) => setEvents((a.items || []).slice(0, 5))).catch(() => {});
        }
        setErr(null);
      } catch (e) {
        setErr(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    [baseUrl, token, role],
  );

  useEffect(() => {
    void load(false);
    const id = window.setInterval(() => void load(true), 6000);
    return () => window.clearInterval(id);
  }, [load]);

  if (loading) {
    return (
      <div className="space-y-4">
        <SkeletonCards count={5} />
        <SkeletonTable rows={6} />
      </div>
    );
  }

  const distData = ov
    ? Object.entries(ov.risk_distribution).map(([name, value]) => ({ name, value }))
    : [];
  const distColor: Record<string, string> = {
    "Low Risk": "#10b981",
    "Medium Risk": "#f59e0b",
    "High Risk": "#ef4444",
  };
  const criticalAlerts = alerts.filter((a) => a.risk_score > policy.high_max || a.risk_category === "High Risk").slice(0, 5);
  const suspiciousTxs = txs.filter((t) => (t.risk_score ?? 0) > policy.low_max).slice(0, 6);

  return (
    <div className="space-y-4 sx-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Dashboard</h1>
          <p className="text-xs text-[var(--sx-muted)] mt-0.5">
            5-second health check of your payments, flagged risks, pending cases, and security events.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="sx-btn-primary text-xs" onClick={() => onNavigate("analyze")}>
            Analyze Payment
          </button>
          <button type="button" className="sx-btn-ghost text-xs" onClick={() => onNavigate("live")}>
            Live Feed
          </button>
          <button type="button" className="sx-btn-ghost !p-2" onClick={() => void load(true)} title="Refresh now">
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <SimulationNotice />
      {err && <ErrorBanner message={err} onRetry={() => void load(true)} />}

      {ov && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3.5">
            <KpiCard label="Total Transactions" value={ov.total_transactions.toLocaleString()} tone="accent" icon={<Activity className="w-4 h-4 text-blue-400" />} />
            <KpiCard label="Fraud Detected" value={ov.fraudulent_transactions.toLocaleString()} sub={`${(ov.fraud_detection_rate * 100).toFixed(1)}% rate`} tone="high" icon={<AlertTriangle className="w-4 h-4 text-red-400" />} />
            <KpiCard label="Genuine" value={ov.genuine_transactions.toLocaleString()} tone="low" icon={<ShieldCheck className="w-4 h-4 text-emerald-400" />} />
            <KpiCard label="Amount at Risk" value={formatMoney(ov.fraud_amount, policy.currency_symbol)} tone="high" icon={<DollarSign className="w-4 h-4 text-red-400" />} />
            <KpiCard label="Pending Cases" value={ov.open_alerts_count.toLocaleString()} sub={`Blocked: ${ov.simulated_blocked_count}`} tone="medium" icon={<ShieldAlert className="w-4 h-4 text-amber-400" />} />
          </div>

          {ov.data_is_empty ? (
            <EmptyBlock title="No Payments Yet" detail="Run Transaction Analysis or open Live Monitoring to start checking payments." />
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="sx-card p-4 lg:col-span-5">
                <div className="text-sm font-semibold mb-2">Transaction Activity</div>
                <div className="h-[220px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart data={ov.fraud_trends}>
                      <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                      <XAxis dataKey="date" tick={{ fill: "var(--sx-muted)", fontSize: 10 }} />
                      <YAxis tick={{ fill: "var(--sx-muted)", fontSize: 10 }} />
                      <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                      <Bar dataKey="total_transactions" name="Payments" fill="#2563eb" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                      <Area type="monotone" dataKey="flagged_transactions" name="Flagged" fill="rgba(239,68,68,0.12)" stroke="#ef4444" strokeWidth={2} isAnimationActive={false} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="sx-card p-4 lg:col-span-4">
                <div className="text-sm font-semibold mb-2">Fraud Detection Trend</div>
                <div className="h-[220px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={ov.fraud_trends}>
                      <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                      <XAxis dataKey="date" tick={{ fill: "var(--sx-muted)", fontSize: 10 }} />
                      <YAxis tick={{ fill: "var(--sx-muted)", fontSize: 10 }} />
                      <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                      <Line type="monotone" dataKey="avg_risk_score" name="Avg Risk Score" stroke="#f59e0b" strokeWidth={2} dot={{ r: 2.5 }} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="sx-card p-4 lg:col-span-3">
                <div className="text-sm font-semibold mb-2">Risk Distribution</div>
                <div className="h-[180px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie data={distData} dataKey="value" nameKey="name" innerRadius={44} outerRadius={70} paddingAngle={3} isAnimationActive={false}>
                        {distData.map((d) => <Cell key={d.name} fill={distColor[d.name] || "#64748b"} />)}
                      </Pie>
                      <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div className="flex flex-wrap justify-center gap-x-3 gap-y-1 text-[10.5px] text-[var(--sx-muted)]">
                  {distData.map((d) => (
                    <span key={d.name} className="flex items-center gap-1">
                      <span className="w-2 h-2 rounded-full" style={{ backgroundColor: distColor[d.name] || "#64748b" }} />
                      {d.name.replace(" Risk", "")}: <strong className="text-[var(--sx-text)]">{d.value}</strong>
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}
        </>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-start">
        <div className="sx-card p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Recent Suspicious Payments</h2>
            <button type="button" className="text-xs text-blue-400 hover:underline" onClick={() => onNavigate("live")}>
              Live →
            </button>
          </div>
          {suspiciousTxs.length === 0 ? (
            <div className="text-xs text-[var(--sx-muted)] py-4">No suspicious payments in the latest batch.</div>
          ) : (
            <div className="divide-y divide-[var(--sx-border)] text-xs">
              {suspiciousTxs.map((t) => (
                <button
                  key={t.transaction_id}
                  type="button"
                  onClick={() => onInspectTx(t.transaction_id)}
                  className="w-full text-left py-2 flex items-center justify-between gap-2 hover:bg-[var(--sx-surface-alt)]/40 px-1 rounded-lg transition cursor-pointer"
                >
                  <div className="min-w-0">
                    <div className="font-medium truncate">{formatMoney(t.amount, policy.currency_symbol)} · {t.location || "Unknown"}</div>
                    <div className="font-mono text-[10.5px] text-[var(--sx-muted)] truncate">{t.transaction_id}</div>
                  </div>
                  <FiveTierBadge score={t.risk_score} policy={policy} />
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="sx-card p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Critical Alerts</h2>
            <button type="button" className="text-xs text-blue-400 hover:underline" onClick={() => onNavigate("alerts")}>
              Investigate →
            </button>
          </div>
          {criticalAlerts.length === 0 ? (
            <div className="text-xs text-[var(--sx-muted)] py-4">No critical alerts waiting right now.</div>
          ) : (
            <div className="divide-y divide-[var(--sx-border)] text-xs">
              {criticalAlerts.map((a) => (
                <button
                  key={a.id}
                  type="button"
                  onClick={() => onInspectTx(a.transaction_id)}
                  className="w-full text-left py-2 flex items-center justify-between gap-2 hover:bg-[var(--sx-surface-alt)]/40 px-1 rounded-lg transition cursor-pointer"
                >
                  <div className="min-w-0">
                    <div className="font-mono text-[11px] truncate text-red-300">{a.transaction_id}</div>
                    <div className="text-[10.5px] text-[var(--sx-muted)]">Score {a.risk_score}/100 · {formatMoney(a.amount ?? 0, policy.currency_symbol)}</div>
                  </div>
                  <StatusPill status={a.status} />
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="sx-card p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold">Latest Security Events</h2>
            <button type="button" className="text-xs text-blue-400 hover:underline" onClick={() => onNavigate("system")}>
              Logs →
            </button>
          </div>
          {events.length === 0 ? (
            <div className="text-xs text-[var(--sx-muted)] py-4">Sign in as Analyst/Admin to view security events.</div>
          ) : (
            <div className="divide-y divide-[var(--sx-border)] text-xs">
              {events.map((ev) => (
                <div key={String(ev.id)} className="py-2 flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="font-medium truncate">{String(ev.action).replaceAll("_", " ")}</div>
                    <div className="text-[10.5px] text-[var(--sx-muted)] truncate">{String(ev.actor_email)}</div>
                  </div>
                  <span className="text-[10.5px] text-[var(--sx-muted)] shrink-0">{String(ev.created_at).slice(11, 19)}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
