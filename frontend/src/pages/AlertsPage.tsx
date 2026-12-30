import { useCallback, useEffect, useState } from "react";
import { Bot, ChevronDown, ChevronUp, Search } from "lucide-react";
import { api } from "../api";
import { EmptyBlock, ErrorBanner, SimulationNotice, StatusPill } from "../components/ui";
import { ConfirmDialog, FiveTierBadge, formatMoney, MarkdownText, SkeletonTable, useToast } from "../components/ux";
import type { AssistantBrief, CustomerBehaviour, FraudAlertItem, GraphReport, RiskPolicy, TransactionAnalysis } from "../types";

export default function AlertsPage({
  baseUrl,
  token,
  role,
  policy,
  focusTxId,
}: {
  baseUrl: string;
  token: string;
  role: string;
  policy: RiskPolicy;
  focusTxId?: string | null;
}) {
  const [alerts, setAlerts] = useState<FraudAlertItem[]>([]);
  const [totalAlerts, setTotalAlerts] = useState(0);
  const [statusFilter, setStatusFilter] = useState("All");
  const [riskFilter, setRiskFilter] = useState("All");
  const [query, setQuery] = useState(focusTxId || "");
  const [selected, setSelected] = useState<FraudAlertItem | null>(null);
  const [detail, setDetail] = useState<TransactionAnalysis | null>(null);
  const [profile, setProfile] = useState<CustomerBehaviour | null>(null);
  const [graph, setGraph] = useState<GraphReport | null>(null);
  const [brief, setBrief] = useState<AssistantBrief | null>(null);
  const [showTech, setShowTech] = useState(false);
  const [busyBrief, setBusyBrief] = useState(false);
  const [notes, setNotes] = useState("");
  const [pendingDecision, setPendingDecision] = useState<{ decision: string; label: string; danger?: boolean } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const toast = useToast();

  useEffect(() => {
    if (focusTxId) setQuery(focusTxId);
  }, [focusTxId]);

  const loadAlerts = useCallback(
    async (fresh = false) => {
      try {
        const res = await api.listAlerts(baseUrl, token, { status: statusFilter, risk_category: riskFilter, limit: 100 }, fresh);
        setAlerts(res.items);
        setTotalAlerts(res.total);
        setSelected((prev) => {
          if (focusTxId) {
            const match = res.items.find((x) => x.transaction_id === focusTxId);
            if (match) return match;
          }
          return prev ? res.items.find((x) => x.id === prev.id) ?? res.items[0] ?? null : res.items[0] ?? null;
        });
        setErr(null);
      } catch (e) {
        setErr(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    [baseUrl, token, statusFilter, riskFilter, focusTxId],
  );

  useEffect(() => {
    void loadAlerts(false);
    const id = window.setInterval(() => void loadAlerts(true), 6000);
    return () => window.clearInterval(id);
  }, [loadAlerts]);

  useEffect(() => {
    if (!selected) return;
    setBrief(null);
    setShowTech(false);
    void (async () => {
      try {
        const txD = await api.getTransaction(baseUrl, token, selected.transaction_id);
        setDetail(txD);
        const [custB, gRep, cachedBrief] = await Promise.all([
          api.customerBehavior(baseUrl, token, selected.customer_id, txD.timestamp),
          api.customerGraph(baseUrl, token, selected.customer_id, selected.transaction_id),
          api.getCachedBrief(baseUrl, token, selected.transaction_id).catch(() => null),
        ]);
        setProfile(custB);
        setGraph(gRep);
        if (cachedBrief?.available && cachedBrief.summary_markdown) {
          setBrief(cachedBrief as AssistantBrief);
        }
      } catch {
        /* graceful fallback */
      }
    })();
  }, [baseUrl, token, selected?.id]);

  const handleBrief = async () => {
    if (!selected) return;
    setBusyBrief(true);
    try {
      const b = await api.investigateTransaction(baseUrl, token, selected.transaction_id);
      setBrief(b);
      toast.push("success", "Investigation report ready");
    } catch (e) {
      toast.push("error", "Could not generate report", e instanceof Error ? e.message : String(e));
    } finally {
      setBusyBrief(false);
    }
  };

  const submitConfirmedDecision = async () => {
    if (!selected || !pendingDecision) return;
    try {
      const out = await api.decideAlert(
        baseUrl,
        token,
        selected.id,
        pendingDecision.decision,
        pendingDecision.decision === "simulated_blocked",
        notes,
      );
      toast.push("success", `Case updated: ${pendingDecision.label}`, out.simulated_action_note);
      setNotes("");
      await loadAlerts(true);
    } catch (ex) {
      toast.push("error", "Decision rejected", ex instanceof Error ? ex.message : String(ex));
    } finally {
      setPendingDecision(null);
    }
  };

  const filtered = alerts.filter((a) => {
    if (!query.trim()) return true;
    const q = query.trim().toLowerCase();
    return a.transaction_id.toLowerCase().includes(q) || a.customer_id.toLowerCase().includes(q);
  });

  if (loading) return <SkeletonTable rows={8} />;

  const nodeColor: Record<string, string> = {
    customer: "#2563eb",
    device: "#f59e0b",
    ip: "#ef4444",
    merchant: "#10b981",
    payment: "#94a3b8",
  };

  const comparisonRows =
    profile && !profile.insufficient_history && detail
      ? [
          {
            label: "Amount",
            normal: formatMoney(profile.avg_amount ?? 0, policy.currency_symbol),
            current: formatMoney(detail.amount, policy.currency_symbol),
            unusual: (profile.avg_amount ?? 0) > 0 && detail.amount > (profile.avg_amount ?? 0) * 3,
          },
          {
            label: "Location",
            normal: profile.common_locations[0] || "N/A",
            current: detail.location || "Unknown",
            unusual: Boolean(detail.location && !profile.common_locations.includes(detail.location)),
          },
          {
            label: "Device",
            normal: profile.common_devices[0] || "N/A",
            current: detail.device_info || "Unknown",
            unusual: Boolean(detail.device_info && !profile.common_devices.includes(detail.device_info)),
          },
          {
            label: "Frequency",
            normal: `${(profile.tx_frequency_per_day ?? 0).toFixed(1)}/day`,
            current: `${String(detail.behavioural_analysis?.current_signals?.tx_count_last_1h ?? "—")} in 1h`,
            unusual: Number(detail.behavioural_analysis?.current_signals?.tx_count_last_1h ?? 0) >= 3,
          },
        ]
      : [];

  return (
    <div className="space-y-4 sx-fade-in">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Fraud Investigation Center</h1>
        <p className="text-xs text-[var(--sx-muted)] mt-0.5">
          Review flagged cases, compare normal vs current behaviour, add notes, and approve or hold payments.
        </p>
      </div>
      <SimulationNotice />
      {err && <ErrorBanner message={err} onRetry={() => void loadAlerts(true)} />}

      <div className="sx-card p-3 flex flex-wrap gap-3 items-center">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-[var(--sx-muted)]" />
          <input data-global-search className="sx-input !pl-8" placeholder="Search transaction or customer... (press /)" value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
        <select className="sx-input !w-auto" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          <option value="All">All Statuses</option>
          <option value="open">Open</option>
          <option value="escalated">Escalated</option>
          <option value="approved_genuine">Approved Genuine</option>
          <option value="simulated_blocked">Held / Blocked</option>
          <option value="dismissed">Dismissed</option>
        </select>
        <select className="sx-input !w-auto" value={riskFilter} onChange={(e) => setRiskFilter(e.target.value)}>
          <option value="All">All Risk Levels</option>
          <option value="High Risk">High Risk</option>
          <option value="Medium Risk">Medium Risk</option>
        </select>
        <span className="text-[11px] text-[var(--sx-muted)] ml-auto whitespace-nowrap">
          Showing {filtered.length} of {totalAlerts}
        </span>
      </div>

      {filtered.length === 0 ? (
        <EmptyBlock title="No Matching Cases" detail="New suspicious payments appear here automatically." />
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
          <div className="sx-card overflow-hidden xl:col-span-5">
            <div className="max-h-[640px] overflow-y-auto divide-y divide-[var(--sx-border)]">
              {filtered.map((a) => {
                const active = selected?.id === a.id;
                return (
                  <button
                    key={a.id}
                    type="button"
                    onClick={() => setSelected(a)}
                    className={`w-full text-left p-3.5 transition cursor-pointer ${active ? "bg-blue-600/15 border-l-2 border-l-blue-500" : "hover:bg-[var(--sx-surface-alt)]/60"}`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-medium">{a.transaction_id}</span>
                      <FiveTierBadge score={a.risk_score} policy={policy} />
                    </div>
                    <div className="flex items-center justify-between mt-1.5 text-[11px] text-[var(--sx-muted)]">
                      <span>{formatMoney(a.amount ?? 0, policy.currency_symbol)} · Score <strong className="text-[var(--sx-text)]">{a.risk_score}</strong></span>
                      <StatusPill status={a.status} />
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {selected && (
            <div className="sx-card p-5 space-y-4 xl:col-span-7">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--sx-border)] pb-3">
                <div>
                  <div className="text-xs text-[var(--sx-muted)] font-mono">Case #{selected.id} · {selected.transaction_id} · {selected.customer_id}</div>
                  <div className="font-semibold text-lg flex items-center gap-2 mt-0.5">
                    {formatMoney(selected.amount ?? 0, policy.currency_symbol)} · {selected.location || "Unknown"}
                    <FiveTierBadge score={selected.risk_score} policy={policy} />
                  </div>
                </div>
                <StatusPill status={selected.status} />
              </div>

              {comparisonRows.length > 0 ? (
                <div className="overflow-x-auto">
                  <div className="text-xs font-semibold mb-1.5">Prior Normal vs Current Behaviour</div>
                  <table className="w-full text-xs text-left border border-[var(--sx-border)] rounded-xl overflow-hidden">
                    <thead className="bg-[var(--sx-surface-alt)] text-[var(--sx-muted)]">
                      <tr>
                        <th className="px-3 py-1.5 font-medium">Factor</th>
                        <th className="px-3 py-1.5 font-medium">Normal (Prior)</th>
                        <th className="px-3 py-1.5 font-medium">Current</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--sx-border)]">
                      {comparisonRows.map((r) => (
                        <tr key={r.label}>
                          <td className="px-3 py-1.5 font-medium">{r.label}</td>
                          <td className="px-3 py-1.5 text-[var(--sx-muted)]">{r.normal}</td>
                          <td className={`px-3 py-1.5 font-medium ${r.unusual ? "text-red-500 dark:text-red-400" : "text-emerald-600 dark:text-emerald-400"}`}>
                            {r.current} {r.unusual ? "⚠" : ""}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : profile?.insufficient_history ? (
                <div className="text-xs rounded-xl p-3 border border-amber-500/25 bg-amber-500/10 text-amber-800 dark:text-amber-300">
                  <strong>First-Time Customer (Cold Start):</strong> No prior payment history existed before this transaction.
                </div>
              ) : null}

              <div className="text-xs bg-[var(--sx-surface-alt)] rounded-xl p-3 border border-[var(--sx-border)]">
                <strong>Why Flagged:</strong> {selected.explanation_summary || detail?.explanation_summary || "N/A"}
              </div>

              {brief ? (
                <div className="bg-blue-500/10 rounded-xl p-3.5 border border-blue-500/25 space-y-1.5 text-xs">
                  <div className="font-semibold text-blue-600 dark:text-blue-300 flex items-center gap-1.5">
                    <Bot className="w-3.5 h-3.5" /> Investigation Report
                  </div>
                  <MarkdownText text={brief.summary_markdown} />
                </div>
              ) : (role === "admin" || role === "analyst") && (
                <button type="button" className="sx-btn-ghost text-xs flex items-center gap-1.5" disabled={busyBrief} onClick={() => void handleBrief()}>
                  <Bot className="w-3.5 h-3.5" /> {busyBrief ? "Preparing..." : "Generate Investigation Report"}
                </button>
              )}

              {(role === "admin" || role === "analyst") && (
                <div className="p-4 rounded-xl bg-[var(--sx-surface-alt)]/60 border border-[var(--sx-border)] space-y-3 text-xs">
                  <div className="font-semibold">Analyst Action</div>
                  <textarea className="sx-input min-h-[64px]" placeholder="Add investigation notes..." value={notes} onChange={(e) => setNotes(e.target.value)} />
                  <div className="flex flex-wrap gap-2">
                    <button type="button" className="px-3.5 py-2 rounded-lg font-medium bg-red-600 hover:bg-red-500 text-white cursor-pointer" onClick={() => setPendingDecision({ decision: "simulated_blocked", label: "Mark as Fraud (Hold/Block)", danger: true })}>
                      Mark as Fraud
                    </button>
                    <button type="button" className="px-3.5 py-2 rounded-lg font-medium bg-emerald-600/20 text-emerald-300 border border-emerald-500/35 cursor-pointer" onClick={() => setPendingDecision({ decision: "approved_genuine", label: "Mark as Genuine" })}>
                      Mark as Genuine
                    </button>
                    <button type="button" className="sx-btn-ghost text-xs" onClick={() => setPendingDecision({ decision: "escalated", label: "Escalate for Review" })}>
                      Escalate for Review
                    </button>
                  </div>
                </div>
              )}

              <div className="border border-[var(--sx-border)] rounded-xl overflow-hidden">
                <button type="button" onClick={() => setShowTech((v) => !v)} className="w-full px-3.5 py-2.5 flex items-center justify-between text-xs font-medium hover:bg-[var(--sx-surface-alt)]/50 cursor-pointer">
                  <span>Advanced Investigation Details</span>
                  {showTech ? <ChevronUp className="w-4 h-4 text-[var(--sx-muted)]" /> : <ChevronDown className="w-4 h-4 text-[var(--sx-muted)]" />}
                </button>
                {showTech && (
                  <div className="p-4 border-t border-[var(--sx-border)] space-y-3 text-xs">
                    {detail && (
                      <div className="text-[var(--sx-muted)]">
                        Device: <strong className="text-[var(--sx-text)]">{detail.device_info || "—"}</strong> · IP: <strong className="text-[var(--sx-text)]">{detail.ip_address || "—"}</strong>
                      </div>
                    )}
                    {detail?.shap_explanation?.top_risk_factors?.slice(0, 5).map((c) => (
                      <div key={c.feature} className="flex justify-between py-1 border-b border-[var(--sx-border)]">
                        <span>{c.label}</span>
                        <span className={`font-mono ${c.shap_value >= 0 ? "text-red-400" : "text-emerald-400"}`}>
                          {c.shap_value >= 0 ? "+" : ""}{c.shap_value.toFixed(4)}
                        </span>
                      </div>
                    ))}
                    {graph?.ego_subgraph && graph.ego_subgraph.nodes.length > 0 && (
                      <div className="rounded-xl border border-[var(--sx-border)] bg-[var(--sx-bg)] p-2">
                        <svg viewBox="-1.4 -1.2 2.8 2.4" className="w-full h-[190px]">
                          {graph.ego_subgraph.edges.map((ed, i) => {
                            const s = graph.ego_subgraph!.nodes.find((n) => n.id === ed.source);
                            const t = graph.ego_subgraph!.nodes.find((n) => n.id === ed.target);
                            if (!s || !t) return null;
                            return <line key={i} x1={s.x} y1={s.y} x2={t.x} y2={t.y} stroke="#475569" strokeWidth={0.018} strokeOpacity={0.55} />;
                          })}
                          {graph.ego_subgraph.nodes.map((n) => (
                            <g key={n.id}>
                              <circle cx={n.x} cy={n.y} r={n.is_target ? 0.08 : 0.052} fill={nodeColor[n.entity_type] || "#94a3b8"} />
                              <text x={n.x} y={n.y - 0.1} textAnchor="middle" fill="#cbd5e1" fontSize="0.075">{n.label.slice(0, 14)}</text>
                            </g>
                          ))}
                        </svg>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      <ConfirmDialog
        open={pendingDecision !== null}
        title={`Confirm: ${pendingDecision?.label || ""}`}
        message={
          pendingDecision?.decision === "simulated_blocked"
            ? "Holding/blocking updates this demo record to simulated_blocked after your explicit approval. No real bank action is executed."
            : "This decision will be saved to the permanent audit log."
        }
        confirmLabel={pendingDecision?.label || "Confirm"}
        danger={pendingDecision?.danger}
        onConfirm={() => void submitConfirmedDecision()}
        onCancel={() => setPendingDecision(null)}
      />
    </div>
  );
}
