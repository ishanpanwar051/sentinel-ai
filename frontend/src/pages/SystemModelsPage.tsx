import { useCallback, useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { EmptyBlock, ErrorBanner, KpiCard, StatusPill } from "../components/ui";
import { ConfirmDialog, SkeletonCards, SkeletonTable, useToast } from "../components/ux";
import type { ModelsPerformanceResponse, RiskPolicy } from "../types";

export default function SystemModelsPage({
  baseUrl,
  token,
  role,
  policy,
  onPolicyChange,
}: {
  baseUrl: string;
  token: string;
  role: string;
  policy: RiskPolicy;
  onPolicyChange: (next: RiskPolicy) => void;
}) {
  const [tab, setTab] = useState<"thresholds" | "perf" | "xai" | "mon" | "gov" | "perms">("thresholds");
  const [draftPolicy, setDraftPolicy] = useState<RiskPolicy>(policy);
  const [savingPolicy, setSavingPolicy] = useState(false);

  const [perf, setPerf] = useState<ModelsPerformanceResponse | null>(null);
  const [shap, setShap] = useState<{ features: Array<{ feature: string; label: string; mean_abs_shap: number; mean_signed_shap: number }>; limitations: string[] } | null>(null);
  const [mon, setMon] = useState<Record<string, any> | null>(null);
  const [integ, setInteg] = useState<Record<string, any> | null>(null);
  const [runs, setRuns] = useState<Array<Record<string, any>>>([]);
  const [regVers, setRegVers] = useState<Array<Record<string, any>>>([]);
  const [audits, setAudits] = useState<Array<Record<string, any>>>([]);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  const [fbTx, setFbTx] = useState("");
  const [fbFraud, setFbFraud] = useState("true");
  const [promoId, setPromoId] = useState<number | "">("");
  const [promoNotes, setPromoNotes] = useState("");
  const [rbId, setRbId] = useState<number | "">("");
  const [rbReason, setRbReason] = useState("");
  const [confirmAction, setConfirmAction] = useState<"promote" | "rollback" | null>(null);
  const toast = useToast();

  useEffect(() => {
    setDraftPolicy(policy);
  }, [policy]);

  const loadAll = useCallback(async () => {
    setErr(null);
    // Load endpoints independently so Risk Thresholds & Model Performance render immediately
    // without blocking on heavier Monitoring or MLflow calls.
    setLoading(false);
    api.modelsPerformance(baseUrl, token).then((pRes) => {
      setPerf(pRes);
      if (pRes.models.length > 0) {
        setPromoId((prev) => prev || pRes.models[0].id);
        const nonAct = pRes.models.find((m) => m.approval_status !== "approved_active");
        if (nonAct) setRbId((prev) => prev || nonAct.id);
      }
    }).catch((e) => setErr(e instanceof Error ? e.message : String(e)));
    api.globalShap(baseUrl, token).then(setShap).catch(() => {});
    api.monitoring(baseUrl, token).then(setMon).catch(() => {});
    api.modelIntegrity(baseUrl, token).then(setInteg).catch(() => {});
    api.mlflowRuns(baseUrl, token).then((r) => setRuns(r.runs || [])).catch(() => {});
    api.mlflowRegistry(baseUrl, token).then((r) => setRegVers(r.versions || [])).catch(() => {});
    if (role === "admin" || role === "analyst") {
      api.auditLogs(baseUrl, token).then((a) => setAudits(a.items || [])).catch(() => {});
    }
  }, [baseUrl, token, role]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleSavePolicy = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingPolicy(true);
    try {
      const saved = await api.savePolicy(baseUrl, token, draftPolicy);
      onPolicyChange(saved);
      toast.push("success", "Risk policy saved", "All screens now use the updated 5-tier thresholds.");
    } catch (ex) {
      toast.push("error", "Could not save thresholds", ex instanceof Error ? ex.message : String(ex));
    } finally {
      setSavingPolicy(false);
    }
  };

  const handleFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await api.submitGroundTruth(baseUrl, token, {
        transaction_id: fbTx.trim(),
        actual_is_fraud: fbFraud === "true",
        label_source: "chargeback_confirmed",
        notes: "Recorded via SentinelAI Settings",
      });
      toast.push("success", "Verified outcome saved", fbTx.trim());
      setFbTx("");
      await loadAll();
    } catch (ex) {
      toast.push("error", "Feedback rejected", ex instanceof Error ? ex.message : String(ex));
    }
  };

  const executeGovConfirm = async () => {
    if (!confirmAction) return;
    try {
      if (confirmAction === "promote" && promoId) {
        const res = await api.promoteModel(baseUrl, token, Number(promoId), true, promoNotes);
        toast.push("success", "Model promoted", `${res.model_name} (${res.model_version}) is now active.`);
      } else if (confirmAction === "rollback" && rbId) {
        const res = await api.rollbackModel(baseUrl, token, Number(rbId), true, rbReason);
        toast.push("success", "Rollback complete", `Restored ${res.model_name} (${res.model_version}).`);
        setRbReason("");
      }
      await loadAll();
    } catch (ex) {
      toast.push("error", "Model action blocked", ex instanceof Error ? ex.message : String(ex));
    } finally {
      setConfirmAction(null);
    }
  };

  if (loading) {
    return (
      <div className="space-y-4">
        <SkeletonCards count={4} />
        <SkeletonTable rows={6} />
      </div>
    );
  }

  const models = perf?.models ?? [];
  const compBars = models
    .filter((m) => m.test_metrics)
    .map((m) => ({
      name: m.model_name,
      "PR-AUC": Number((m.test_metrics?.pr_auc ?? 0).toFixed(3)),
      F1: Number((m.test_metrics?.f1_score ?? 0).toFixed(3)),
      Recall: Number((m.test_metrics?.recall ?? 0).toFixed(3)),
    }));
  const driftFeats: Array<Record<string, any>> = mon?.data_and_feature_drift?.features ?? [];

  return (
    <div className="space-y-4 sx-fade-in">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Settings &amp; Model Intelligence</h1>
        <p className="text-xs text-[var(--sx-muted)] mt-0.5">
          Configure risk thresholds, inspect ML benchmarks, monitor data drift, manage approvals, and audit actions.
        </p>
      </div>
      {err && <ErrorBanner message={err} onRetry={() => void loadAll()} />}

      <div className="flex flex-wrap gap-1.5">
        {([
          ["thresholds", "Risk Thresholds"],
          ["perf", "Model Performance"],
          ["xai", "Explainable AI"],
          ["mon", "Drift & Audit Logs"],
          ["gov", "Model Approvals"],
          ["perms", "Permissions"],
        ] as const).map(([k, label]) => (
          <button
            key={k}
            type="button"
            onClick={() => setTab(k)}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium cursor-pointer transition ${
              tab === k ? "bg-blue-600 text-white" : "bg-[var(--sx-surface-alt)] text-[var(--sx-muted)] hover:text-[var(--sx-text)]"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {tab === "thresholds" && (
        <form onSubmit={handleSavePolicy} className="sx-card p-5 space-y-5 max-w-2xl">
          <div>
            <div className="text-sm font-semibold">Configurable 5-Tier Risk Thresholds</div>
            <p className="text-xs text-[var(--sx-muted)] mt-0.5">
              Changes apply immediately across Dashboard, Live Monitoring, Analysis, and Investigation Center.
            </p>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <label className="space-y-1">
              <span>Very Low Max (Approve): <strong>0 – {draftPolicy.very_low_max}</strong></span>
              <input className="w-full accent-emerald-500" type="range" min={5} max={35} value={draftPolicy.very_low_max} disabled={role !== "admin"} onChange={(e) => setDraftPolicy({ ...draftPolicy, very_low_max: Number(e.target.value) })} />
            </label>
            <label className="space-y-1">
              <span>Low Max (Approve): <strong>{draftPolicy.very_low_max + 1} – {draftPolicy.low_max}</strong></span>
              <input className="w-full accent-teal-500" type="range" min={20} max={55} value={draftPolicy.low_max} disabled={role !== "admin"} onChange={(e) => setDraftPolicy({ ...draftPolicy, low_max: Number(e.target.value) })} />
            </label>
            <label className="space-y-1">
              <span>Medium Max (Verify): <strong>{draftPolicy.low_max + 1} – {draftPolicy.medium_max}</strong></span>
              <input className="w-full accent-amber-500" type="range" min={40} max={75} value={draftPolicy.medium_max} disabled={role !== "admin"} onChange={(e) => setDraftPolicy({ ...draftPolicy, medium_max: Number(e.target.value) })} />
            </label>
            <label className="space-y-1">
              <span>High Max (Review; above = Critical): <strong>{draftPolicy.medium_max + 1} – {draftPolicy.high_max}</strong></span>
              <input className="w-full accent-red-500" type="range" min={60} max={95} value={draftPolicy.high_max} disabled={role !== "admin"} onChange={(e) => setDraftPolicy({ ...draftPolicy, high_max: Number(e.target.value) })} />
            </label>
          </div>

          <div className="space-y-1.5 text-xs">
            <label className="block font-medium">Display Currency Symbol</label>
            <select className="sx-input !w-48" disabled={role !== "admin"} value={draftPolicy.currency_symbol} onChange={(e) => setDraftPolicy({ ...draftPolicy, currency_symbol: e.target.value as "USD" | "INR" })}>
              <option value="USD">$ (USD — dataset native)</option>
              <option value="INR">₹ (INR display symbol)</option>
            </select>
            <p className="text-[11px] text-[var(--sx-muted)]">Display symbol toggle only — does not apply live FX conversion.</p>
          </div>

          {role === "admin" ? (
            <button type="submit" className="sx-btn-primary text-xs" disabled={savingPolicy}>
              {savingPolicy ? "Saving..." : "Save Risk Policy"}
            </button>
          ) : (
            <div className="text-xs text-amber-300">Admin role required to update risk thresholds.</div>
          )}
        </form>
      )}

      {tab === "perf" && (
        <div className="space-y-4">
          {perf?.active_model && (
            <div className="sx-card p-4 flex flex-wrap items-center justify-between gap-2 border-blue-500/30">
              <div>
                <div className="text-[11px] uppercase tracking-wider text-blue-400 font-semibold">Active Model</div>
                <div className="text-base font-semibold">{perf.active_model.model_name} ({perf.active_model.model_version})</div>
              </div>
              <div className="flex gap-5 text-xs tabular-nums">
                <span>PR-AUC: <strong>{perf.active_model.test_metrics?.pr_auc.toFixed(4)}</strong></span>
                <span>ROC-AUC: <strong>{perf.active_model.test_metrics?.roc_auc.toFixed(4)}</strong></span>
                <span>Recall: <strong>{perf.active_model.test_metrics?.recall.toFixed(4)}</strong></span>
              </div>
            </div>
          )}
          <div className="sx-card p-4 overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-[var(--sx-muted)] border-b border-[var(--sx-border)]">
                <tr>
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="py-2 pr-3 font-medium">Family</th>
                  <th className="py-2 pr-3 font-medium">PR-AUC</th>
                  <th className="py-2 pr-3 font-medium">ROC-AUC</th>
                  <th className="py-2 pr-3 font-medium">F1</th>
                  <th className="py-2 pr-3 font-medium">Recall</th>
                  <th className="py-2 pr-3 font-medium">FPR</th>
                  <th className="py-2 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--sx-border)]">
                {models.map((m) => (
                  <tr key={m.id}>
                    <td className="py-2 pr-3 font-medium">{m.model_name}</td>
                    <td className="py-2 pr-3 capitalize text-[var(--sx-muted)]">{m.model_family}</td>
                    <td className="py-2 pr-3 tabular-nums">{m.test_metrics?.pr_auc.toFixed(4) ?? "—"}</td>
                    <td className="py-2 pr-3 tabular-nums">{m.test_metrics?.roc_auc.toFixed(4) ?? "—"}</td>
                    <td className="py-2 pr-3 tabular-nums">{m.test_metrics?.f1_score.toFixed(4) ?? "—"}</td>
                    <td className="py-2 pr-3 tabular-nums">{m.test_metrics?.recall.toFixed(4) ?? "—"}</td>
                    <td className="py-2 pr-3 tabular-nums">{m.test_metrics?.false_positive_rate.toFixed(4) ?? "—"}</td>
                    <td className="py-2"><StatusPill status={m.approval_status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="sx-card p-4">
            <div className="text-sm font-semibold mb-3">Model Comparison</div>
            <div className="h-[260px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={compBars}>
                  <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                  <XAxis dataKey="name" tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                  <YAxis domain={[0, 1]} tick={{ fill: "var(--sx-muted)", fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="PR-AUC" fill="#2563eb" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  <Bar dataKey="F1" fill="#10b981" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  <Bar dataKey="Recall" fill="#f59e0b" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {tab === "xai" && (
        <div className="sx-card p-4 space-y-4">
          <div className="text-sm font-semibold">Global Feature Importance (SHAP)</div>
          {!shap || shap.features.length === 0 ? (
            <EmptyBlock title="No SHAP Data" detail="Train the model bundle to view feature importance." />
          ) : (
            <div className="h-[340px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shap.features.slice(0, 12)} layout="vertical" margin={{ left: 30 }}>
                  <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                  <XAxis type="number" tick={{ fill: "var(--sx-muted)", fontSize: 11 }} />
                  <YAxis type="category" dataKey="label" width={210} tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                  <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                  <Bar dataKey="mean_abs_shap" name="Importance" fill="#2563eb" radius={[0, 4, 4, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      )}

      {tab === "mon" && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
            <KpiCard label="Model Integrity" value={integ?.integrity?.status || "UNKNOWN"} sub={`Shadow: ${integ?.shadow_model_name || "None"}`} tone={integ?.integrity?.status === "VERIFIED" ? "low" : "medium"} />
            <KpiCard label="Inference P95" value={mon?.latency_telemetry?.inference_latency_ms?.p95_ms != null ? `${mon.latency_telemetry.inference_latency_ms.p95_ms.toFixed(1)} ms` : "N/A"} tone="accent" />
            <KpiCard label="API Error Rate" value={`${((mon?.api_error_telemetry?.api_error_rate ?? 0) * 100).toFixed(2)}%`} tone="low" />
            <KpiCard label="Data Drift" value={mon?.data_and_feature_drift?.status || "N/A"} tone={mon?.data_and_feature_drift?.status === "DRIFT_DETECTED" ? "high" : "low"} />
          </div>

          {driftFeats.length > 0 && (
            <div className="sx-card p-4">
              <div className="text-sm font-semibold mb-3">Feature Drift (PSI)</div>
              <div className="h-[250px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={driftFeats.slice(0, 10)} layout="vertical" margin={{ left: 20 }}>
                    <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                    <XAxis type="number" tick={{ fill: "var(--sx-muted)", fontSize: 11 }} />
                    <YAxis type="category" dataKey="feature" width={160} tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    <Bar dataKey="psi" name="PSI" isAnimationActive={false}>
                      {driftFeats.slice(0, 10).map((f, i) => (
                        <Cell key={i} fill={f.status === "DRIFT_DETECTED" ? "#ef4444" : f.status === "WARNING" ? "#f59e0b" : "#10b981"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {(role === "admin" || role === "analyst") && (
            <form onSubmit={handleFeedback} className="sx-card p-4 flex flex-wrap gap-3 items-end text-xs">
              <div>
                <label className="block text-[var(--sx-muted)] mb-1">Transaction ID</label>
                <input className="sx-input !w-52" placeholder="TXN-..." value={fbTx} onChange={(e) => setFbTx(e.target.value)} required />
              </div>
              <div>
                <label className="block text-[var(--sx-muted)] mb-1">Actual Outcome</label>
                <select className="sx-input !w-auto" value={fbFraud} onChange={(e) => setFbFraud(e.target.value)}>
                  <option value="true">Confirmed Fraud</option>
                  <option value="false">Verified Genuine</option>
                </select>
              </div>
              <button type="submit" className="sx-btn-primary text-xs">Record Outcome</button>
            </form>
          )}

          {audits.length > 0 && (
            <div className="sx-card p-4 overflow-x-auto">
              <div className="text-sm font-semibold mb-2">Audit Logs</div>
              <table className="w-full text-xs text-left">
                <thead className="text-[var(--sx-muted)] border-b border-[var(--sx-border)]">
                  <tr>
                    <th className="py-1.5 pr-3 font-medium">Action</th>
                    <th className="py-1.5 pr-3 font-medium">User</th>
                    <th className="py-1.5 pr-3 font-medium">Resource</th>
                    <th className="py-1.5 font-medium">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--sx-border)]">
                  {audits.slice(0, 15).map((a) => (
                    <tr key={a.id}>
                      <td className="py-1.5 pr-3 font-mono text-[11px]">{a.action}</td>
                      <td className="py-1.5 pr-3">{a.actor_email}</td>
                      <td className="py-1.5 pr-3 text-[var(--sx-muted)]">{a.resource_type}:{a.resource_id}</td>
                      <td className="py-1.5 text-[var(--sx-muted)]">{String(a.created_at).slice(0, 19).replace("T", " ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {tab === "gov" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="space-y-4">
            {role === "admin" ? (
              <>
                <div className="sx-card p-4 space-y-3 text-xs">
                  <div className="text-sm font-semibold">Approve &amp; Promote Model</div>
                  <select className="sx-input" value={promoId} onChange={(e) => setPromoId(Number(e.target.value))}>
                    {models.map((m) => (
                      <option key={m.id} value={m.id}>#{m.id} {m.model_name} ({m.model_version}) [{m.approval_status}]</option>
                    ))}
                  </select>
                  <input className="sx-input" placeholder="Approval notes" value={promoNotes} onChange={(e) => setPromoNotes(e.target.value)} />
                  <button type="button" className="sx-btn-primary text-xs" onClick={() => setConfirmAction("promote")}>Promote Model</button>
                </div>
                <div className="sx-card p-4 space-y-3 text-xs">
                  <div className="text-sm font-semibold">Rollback Model</div>
                  <select className="sx-input" value={rbId} onChange={(e) => setRbId(Number(e.target.value))}>
                    {models.filter((m) => m.approval_status !== "approved_active").map((m) => (
                      <option key={m.id} value={m.id}>#{m.id} {m.model_name} ({m.model_version})</option>
                    ))}
                  </select>
                  <input className="sx-input" placeholder="Reason for rollback" value={rbReason} onChange={(e) => setRbReason(e.target.value)} />
                  <button type="button" className="sx-btn-ghost text-xs" disabled={rbReason.trim().length < 5} onClick={() => setConfirmAction("rollback")}>Execute Rollback</button>
                </div>
              </>
            ) : (
              <div className="sx-card p-4 text-xs text-amber-300">Admin role required for model promotion or rollback.</div>
            )}
          </div>
          <div className="sx-card p-4 space-y-2 text-xs">
            <div className="text-sm font-semibold">Model Registry &amp; Tracked Runs</div>
            {regVers.length === 0 ? (
              <div className="text-[var(--sx-muted)]">No registered model versions found.</div>
            ) : (
              regVers.map((v, i) => (
                <div key={i} className="flex justify-between py-1.5 border-b border-[var(--sx-border)]">
                  <span>v{v.version} ({(v.aliases || []).join(", ") || "none"})</span>
                  <span className="text-[var(--sx-muted)]">{v.status}</span>
                </div>
              ))
            )}
            {runs.length > 0 && <div className="pt-2 text-[var(--sx-muted)]">Tracked runs: <strong>{runs.length}</strong></div>}
          </div>
        </div>
      )}

      {tab === "perms" && (
        <div className="sx-card overflow-hidden max-w-2xl">
          <table className="w-full text-xs text-left">
            <thead className="bg-[var(--sx-surface-alt)] text-[var(--sx-muted)] border-b border-[var(--sx-border)]">
              <tr>
                <th className="px-4 py-2.5 font-medium">Action</th>
                <th className="px-4 py-2.5 font-medium">Viewer</th>
                <th className="px-4 py-2.5 font-medium">Analyst</th>
                <th className="px-4 py-2.5 font-medium">Admin</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--sx-border)]">
              {[
                ["View dashboard, analytics & cases", "Yes", "Yes", "Yes"],
                ["Analyze payments & upload CSVs", "No", "Yes", "Yes"],
                ["Use AI Assistant & decide alerts", "No", "Yes", "Yes"],
                ["Edit risk thresholds & promote/rollback models", "No", "No", "Yes"],
              ].map(([act, v, an, ad]) => (
                <tr key={act}>
                  <td className="px-4 py-2.5">{act}</td>
                  <td className="px-4 py-2.5">{v}</td>
                  <td className="px-4 py-2.5">{an}</td>
                  <td className="px-4 py-2.5 font-semibold text-blue-400">{ad}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <ConfirmDialog
        open={confirmAction !== null}
        title={confirmAction === "promote" ? "Promote Model to Active?" : "Execute Safe Rollback?"}
        message={
          confirmAction === "promote"
            ? "This swaps the active production model after integrity and validation gate checks."
            : "This restores the selected archived model version and logs your reason in the audit trail."
        }
        confirmLabel={confirmAction === "promote" ? "Approve Promotion" : "Confirm Rollback"}
        danger={confirmAction === "rollback"}
        onConfirm={() => void executeGovConfirm()}
        onCancel={() => setConfirmAction(null)}
      />
    </div>
  );
}
