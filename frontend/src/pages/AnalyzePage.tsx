import { useState } from "react";
import { CheckCircle2, ChevronDown, ChevronUp, Download, Loader2, ShieldCheck, Upload } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { ErrorBanner, RiskBadge, SimulationNotice } from "../components/ui";
import { classify5Tier, ConfirmDialog, formatMoney, useToast } from "../components/ux";
import type { RiskPolicy, TransactionAnalysis } from "../types";

const SAMPLE_CSV = `transaction_id,customer_id,amount,payment_method,merchant_id,device_info,location,ip_address,failed_attempts_last_24h
TXN-SAMPLE-101,CUST-CSV-A,49.99,credit_card,MRC-GROC-01,iPhone 15 Pro / iOS 18,"New York, US",198.51.10.22,0
TXN-SAMPLE-102,CUST-CSV-B,89.50,debit_card,MRC-DIN-01,MacBook Pro / Safari,"Chicago, US",198.51.15.44,0
TXN-SAMPLE-103,CUST-CSV-C,3950.00,crypto_gateway,MRC-CRP-99,Headless Chromium / Automated,"Lagos, NG",198.19.40.88,4
TXN-SAMPLE-104,CUST-CSV-D,1250.00,wire_transfer,MRC-ELC-01,Unknown Emulator,"Bucharest, RO",198.19.72.15,2
TXN-SAMPLE-105,CUST-CSV-E,22.40,digital_wallet,MRC-RET-01,Pixel 9 / Android,"Austin, US",198.51.20.11,0
`;

const ANALYSIS_STEPS = [
  "Validating transaction details",
  "Comparing with customer spending history",
  "Running fraud detection models",
  "Calculating 0–100 risk score",
  "Preparing plain-English explanation",
];

function downloadText(filename: string, content: string, mime = "text/csv;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function AnalyzePage({
  baseUrl,
  token,
  role,
  policy,
  onInvestigateTx,
}: {
  baseUrl: string;
  token: string;
  role: string;
  policy: RiskPolicy;
  onInvestigateTx: (txId: string) => void;
}) {
  const [txId, setTxId] = useState(() => `TXN-UI-${Math.floor(10000 + Math.random() * 89999)}`);
  const [customerId, setCustomerId] = useState("CUST-1000");
  const [amount, setAmount] = useState("54.20");
  const [paymentMethod, setPaymentMethod] = useState("credit_card");
  const [merchantId, setMerchantId] = useState("MRC-GROC-01");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showTech, setShowTech] = useState(false);
  const [deviceInfo, setDeviceInfo] = useState("iPhone 15 Pro / iOS 18");
  const [location, setLocation] = useState("New York, US");
  const [ipAddress, setIpAddress] = useState("198.51.10.22");
  const [failedAttempts, setFailedAttempts] = useState("0");
  const [attachBaseline, setAttachBaseline] = useState(false);
  const [busy, setBusy] = useState(false);
  const [animStep, setAnimStep] = useState(-1);
  const [err, setErr] = useState<string | null>(null);
  const [result, setResult] = useState<TransactionAnalysis | null>(null);
  const [pendingAction, setPendingAction] = useState<"approve" | "block" | null>(null);

  const [csvBusy, setCsvBusy] = useState(false);
  const [csvReport, setCsvReport] = useState<Awaited<ReturnType<typeof api.uploadTransactionsCsv>> | null>(null);
  const toast = useToast();

  const canAnalyze = role === "admin" || role === "analyst";

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr(null);
    setResult(null);
    setShowTech(false);
    setAnimStep(0);

    const stepTimer = window.setInterval(() => {
      setAnimStep((s) => (s < ANALYSIS_STEPS.length - 1 ? s + 1 : s));
    }, 180);

    try {
      const nowMs = Date.now();
      const payload: Record<string, unknown> = {
        transaction_id: txId.trim(),
        customer_id: customerId.trim(),
        amount: Number(amount),
        timestamp: new Date(nowMs).toISOString(),
        merchant_id: merchantId.trim(),
        payment_method: paymentMethod,
        device_info: deviceInfo.trim() || "Unknown Device",
        location: location.trim() || "New York, US",
        ip_address: ipAddress.trim() || "198.51.10.22",
        failed_attempts_last_24h: Math.max(0, Number(failedAttempts) || 0),
        is_synthetic_demo: true,
        include_counterfactuals: true,
      };
      if (attachBaseline) {
        payload.previous_transactions = [1, 3, 6].map((d) => ({
          timestamp: new Date(nowMs - d * 86_400_000).toISOString(),
          amount: Number((45 + d * 5).toFixed(2)),
          merchant_id: "MRC-GROC-01",
          merchant_category: "groceries",
          payment_method: "credit_card",
          device_info: "iPhone 15 Pro / iOS 18",
          location: "New York, US",
          ip_address: "198.51.10.22",
          tx_status: "completed",
        }));
      }
      const [res] = await Promise.all([
        api.analyzeTransaction(baseUrl, token, payload),
        new Promise((r) => window.setTimeout(r, 950)),
      ]);
      setAnimStep(ANALYSIS_STEPS.length);
      setResult(res);
      setTxId(`TXN-UI-${Math.floor(10000 + Math.random() * 89999)}`);
      const tier = classify5Tier(res.risk_score, policy);
      toast.push(
        res.risk_score > policy.high_max ? "error" : res.risk_score > policy.medium_max ? "warning" : "success",
        `${tier.tier} Risk (${res.risk_score}/100)`,
        `Recommended action: ${tier.action}`,
      );
    } catch (ex) {
      const msg = ex instanceof Error ? ex.message : String(ex);
      setErr(msg);
      toast.push("error", "Analysis failed", msg);
    } finally {
      window.clearInterval(stepTimer);
      setBusy(false);
    }
  };

  const confirmResultAction = async () => {
    if (!result?.alert_id || !pendingAction) {
      setPendingAction(null);
      return;
    }
    try {
      const decision = pendingAction === "block" ? "simulated_blocked" : "approved_genuine";
      const out = await api.decideAlert(baseUrl, token, result.alert_id, decision, pendingAction === "block", "Action taken from Transaction Analysis.");
      toast.push("success", pendingAction === "block" ? "Payment held (demo)" : "Payment approved", out.simulated_action_note);
      setResult({ ...result, status: decision });
    } catch (ex) {
      toast.push("error", "Action failed", ex instanceof Error ? ex.message : String(ex));
    } finally {
      setPendingAction(null);
    }
  };

  const handleCsvUpload = async (file: File | undefined) => {
    if (!file) return;
    setCsvBusy(true);
    setErr(null);
    try {
      const report = await api.uploadTransactionsCsv(baseUrl, token, file);
      setCsvReport(report);
      toast.push("success", "CSV scan finished", `${report.processed_count}/${report.total_rows} payments checked.`);
    } catch (ex) {
      const msg = ex instanceof Error ? ex.message : String(ex);
      setErr(msg);
      toast.push("error", "CSV upload failed", msg);
    } finally {
      setCsvBusy(false);
    }
  };

  const exportCsvReport = () => {
    if (!csvReport) return;
    const headers = [
      "row",
      "transaction_id",
      "customer_id",
      "amount",
      "payment_method",
      "location",
      "prediction_result",
      "fraud_probability",
      "risk_score",
      "risk_category",
      "recommended_action",
      "top_reason",
      "alert_created",
    ];
    const esc = (v: unknown) => `"${String(v ?? "").replaceAll('"', '""')}"`;
    const lines = [
      headers.join(","),
      ...csvReport.results.map((r) => headers.map((h) => esc(r[h as keyof typeof r])).join(",")),
    ];
    downloadText(`sentinelai-fraud-report-${Date.now()}.csv`, lines.join("\n"));
    toast.push("info", "Report downloaded");
  };

  const tierInfo = result ? classify5Tier(result.risk_score, policy) : null;
  const shapBars = (result?.shap_explanation?.all_contributions ?? []).slice(0, 8).map((c) => ({
    name: c.label.length > 32 ? `${c.label.slice(0, 32)}…` : c.label,
    shap: Number(c.shap_value.toFixed(4)),
  }));

  return (
    <div className="space-y-4 sx-fade-in">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Transaction Analysis</h1>
        <p className="text-xs text-[var(--sx-muted)] mt-0.5">
          Check one payment right away or upload a CSV file to scan many payments at once.
        </p>
      </div>
      <SimulationNotice />
      {err && <ErrorBanner message={err} />}

      {!canAnalyze && (
        <div className="sx-card p-4 text-xs text-amber-300 border-amber-500/30 bg-amber-500/10">
          Viewer role is read-only. Sign in as <strong>Analyst</strong> or <strong>Admin</strong> to analyze payments.
        </div>
      )}

      <div className="sx-card p-5 space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-sm font-semibold flex items-center gap-2">
              <Upload className="w-4 h-4 text-blue-400" />
              Bulk CSV Upload
            </div>
            <p className="text-[11px] text-[var(--sx-muted)] mt-0.5">
              Upload any CSV with an <code>amount</code> column (up to 200 rows) and download the scored report.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className="sx-btn-ghost flex items-center gap-1.5 text-xs" onClick={() => downloadText("sentinelai-sample-transactions.csv", SAMPLE_CSV)}>
              <Download className="w-3.5 h-3.5" /> Sample CSV
            </button>
            <label className={`sx-btn-primary text-xs flex items-center gap-1.5 ${!canAnalyze || csvBusy ? "opacity-50 pointer-events-none" : "cursor-pointer"}`}>
              <Upload className="w-3.5 h-3.5" />
              {csvBusy ? "Scanning..." : "Upload CSV"}
              <input
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                disabled={!canAnalyze || csvBusy}
                onChange={(e) => {
                  void handleCsvUpload(e.target.files?.[0]);
                  e.target.value = "";
                }}
              />
            </label>
          </div>
        </div>

        {csvReport && (
          <div className="space-y-3 pt-2 border-t border-[var(--sx-border)]">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap gap-3">
                <span>Checked: <strong>{csvReport.processed_count}/{csvReport.total_rows}</strong></span>
                <span className="text-red-400">High: <strong>{csvReport.summary.high_risk}</strong></span>
                <span className="text-amber-400">Medium: <strong>{csvReport.summary.medium_risk}</strong></span>
                <span className="text-emerald-400">Low: <strong>{csvReport.summary.low_risk}</strong></span>
              </div>
              <button type="button" className="sx-btn-primary text-xs flex items-center gap-1.5" onClick={exportCsvReport}>
                <Download className="w-3.5 h-3.5" /> Download Report
              </button>
            </div>
            <div className="overflow-x-auto max-h-[220px]">
              <table className="w-full text-xs text-left">
                <thead className="text-[var(--sx-muted)] border-b border-[var(--sx-border)]">
                  <tr>
                    <th className="py-1.5 pr-3 font-medium">Transaction</th>
                    <th className="py-1.5 pr-3 font-medium">Amount</th>
                    <th className="py-1.5 pr-3 font-medium">Score</th>
                    <th className="py-1.5 pr-3 font-medium">Result</th>
                    <th className="py-1.5 font-medium">Main Reason</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--sx-border)]">
                  {csvReport.results.map((r) => (
                    <tr key={r.transaction_id}>
                      <td className="py-1.5 pr-3 font-mono text-[11px]">{r.transaction_id}</td>
                      <td className="py-1.5 pr-3 tabular-nums">{formatMoney(r.amount, policy.currency_symbol)}</td>
                      <td className="py-1.5 pr-3 tabular-nums font-semibold">{r.risk_score}</td>
                      <td className="py-1.5 pr-3"><RiskBadge category={r.risk_category} /></td>
                      <td className="py-1.5 text-[var(--sx-muted)] truncate max-w-[240px]">{r.top_reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {csvReport.errors && csvReport.errors.length > 0 && (
              <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-200 space-y-1">
                <div className="font-semibold">Skipped Rows ({csvReport.error_count})</div>
                {csvReport.errors.map((er, i) => (
                  <div key={i}>
                    Row {er.row}{er.transaction_id ? ` (${er.transaction_id})` : ""}: {er.error}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
        <form onSubmit={onSubmit} className="sx-card p-5 space-y-3.5 xl:col-span-5">
          <div className="text-sm font-semibold">Single Payment Check</div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-[var(--sx-muted)] mb-1">Amount ({policy.currency_symbol === "INR" ? "₹" : "$"})</label>
              <input className="sx-input" type="number" step="0.01" min="0.01" value={amount} onChange={(e) => setAmount(e.target.value)} required />
            </div>
            <div>
              <label className="block text-xs text-[var(--sx-muted)] mb-1">Payment Type</label>
              <select className="sx-input" value={paymentMethod} onChange={(e) => setPaymentMethod(e.target.value)}>
                <option value="credit_card">Credit Card</option>
                <option value="debit_card">Debit Card</option>
                <option value="digital_wallet">Digital Wallet</option>
                <option value="wire_transfer">Bank Transfer</option>
                <option value="crypto_gateway">Crypto Gateway</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-[var(--sx-muted)] mb-1">Customer ID</label>
              <input className="sx-input" value={customerId} onChange={(e) => setCustomerId(e.target.value)} required />
            </div>
            <div>
              <label className="block text-xs text-[var(--sx-muted)] mb-1">Merchant ID</label>
              <input className="sx-input" value={merchantId} onChange={(e) => setMerchantId(e.target.value)} required />
            </div>
          </div>

          <button type="button" className="flex items-center gap-1.5 text-xs font-medium text-blue-400 hover:underline cursor-pointer" onClick={() => setShowAdvanced((v) => !v)}>
            {showAdvanced ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            More Fields (ID, Device, Location, IP)
          </button>

          {showAdvanced && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 border-t border-[var(--sx-border)]">
              <div className="sm:col-span-2">
                <label className="block text-xs text-[var(--sx-muted)] mb-1">Transaction ID</label>
                <input className="sx-input" value={txId} onChange={(e) => setTxId(e.target.value)} required />
              </div>
              <div className="sm:col-span-2">
                <label className="block text-xs text-[var(--sx-muted)] mb-1">Device</label>
                <input className="sx-input" value={deviceInfo} onChange={(e) => setDeviceInfo(e.target.value)} />
              </div>
              <div>
                <label className="block text-xs text-[var(--sx-muted)] mb-1">Location</label>
                <input className="sx-input" value={location} onChange={(e) => setLocation(e.target.value)} />
              </div>
              <div>
                <label className="block text-xs text-[var(--sx-muted)] mb-1">IP Address</label>
                <input className="sx-input" value={ipAddress} onChange={(e) => setIpAddress(e.target.value)} />
              </div>
              <div>
                <label className="block text-xs text-[var(--sx-muted)] mb-1">Failed Attempts (24h)</label>
                <input className="sx-input" type="number" min="0" max="100" value={failedAttempts} onChange={(e) => setFailedAttempts(e.target.value)} />
              </div>
            </div>
          )}

          <div className="flex flex-wrap gap-2">
            <button type="submit" className="sx-btn-primary flex-1" disabled={!canAnalyze || busy}>
              {busy ? "Analyzing..." : "Analyze Transaction"}
            </button>
            <button
              type="button"
              className="sx-btn-ghost"
              onClick={() => {
                setCustomerId("CUST-LIVE-091038");
                setAmount("54.20");
                setPaymentMethod("credit_card");
                setMerchantId("MRC-GROC-01");
                setDeviceInfo("iPhone 15 Pro / iOS 18");
                setLocation("New York, US");
                setIpAddress("198.51.10.22");
                setFailedAttempts("0");
                setAttachBaseline(false);
              }}
            >
              Safe Sample
            </button>
            <button
              type="button"
              className="sx-btn-ghost !text-red-400 !border-red-500/30"
              onClick={() => {
                setCustomerId(`CUST-DEMO-ATK-${Math.floor(100 + Math.random() * 899)}`);
                setAmount("4500.00");
                setPaymentMethod("crypto_gateway");
                setMerchantId("MRC-CRP-99");
                setDeviceInfo("Headless Chromium / Automated");
                setLocation("Lagos, NG");
                setIpAddress("198.19.40.88");
                setFailedAttempts("4");
                setAttachBaseline(true);
              }}
            >
              Scam Sample
            </button>
          </div>
        </form>

        <div className="xl:col-span-7 space-y-4">
          {busy ? (
            <div className="sx-card p-6 space-y-3 sx-fade-in">
              <div className="text-sm font-semibold">Analyzing payment...</div>
              <div className="space-y-2.5 text-xs">
                {ANALYSIS_STEPS.map((label, idx) => {
                  const done = idx < animStep;
                  const active = idx === animStep;
                  return (
                    <div key={label} className={`flex items-center gap-2.5 ${done ? "text-emerald-400" : active ? "text-blue-300 font-medium" : "text-[var(--sx-muted)]"}`}>
                      {done ? <CheckCircle2 className="w-4 h-4 shrink-0" /> : active ? <Loader2 className="w-4 h-4 shrink-0 animate-spin" /> : <span className="w-4 h-4 rounded-full border border-[var(--sx-border)] shrink-0" />}
                      <span>{label}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : !result || !tierInfo ? (
            <div className="sx-card p-10 text-center text-sm text-[var(--sx-muted)]">
              <ShieldCheck className="w-8 h-8 mx-auto mb-2 opacity-50" />
              Click <strong>Safe Sample</strong> or <strong>Scam Sample</strong> → <strong>Analyze Transaction</strong>.
            </div>
          ) : (
            <div className="sx-card p-5 space-y-4 sx-fade-in">
              <div className={`rounded-xl p-4 border flex flex-wrap items-center justify-between gap-3 ${tierInfo.bannerCls}`}>
                <div>
                  <div className="text-[11px] uppercase tracking-wider font-semibold opacity-80">Risk Level</div>
                  <div className="text-2xl font-bold tracking-tight">{tierInfo.tier.toUpperCase()} RISK</div>
                  <div className="text-xs mt-0.5 opacity-90">Recommended: <strong>{tierInfo.action}</strong></div>
                </div>
                <div className="text-right tabular-nums">
                  <div className="text-3xl font-bold">{result.risk_score} / 100</div>
                  <div className="text-xs opacity-85">Fraud probability: {(result.fraud_probability * 100).toFixed(1)}%</div>
                </div>
              </div>

              <div className="space-y-2 text-xs">
                <div className="font-semibold">Why was it flagged?</div>
                <p className="text-[var(--sx-muted)] leading-relaxed">{result.explanation_summary}</p>
                <div className="flex flex-wrap gap-1.5">
                  {result.risk_factors.slice(0, 4).map((rf) => (
                    <span key={rf} className="px-2.5 py-1 rounded-full text-[11px] bg-blue-500/15 text-blue-300 border border-blue-500/25">
                      {rf}
                    </span>
                  ))}
                </div>
              </div>

              {/* Action buttons directly guiding analyst */}
              <div className="flex flex-wrap gap-2 pt-2 border-t border-[var(--sx-border)]">
                <button type="button" className="sx-btn-ghost text-xs" onClick={() => onInvestigateTx(result.transaction_id)}>
                  Investigate
                </button>
                {result.alert_id && canAnalyze && (
                  <>
                    <button type="button" className="px-3.5 py-2 rounded-lg text-xs font-medium bg-emerald-600/20 text-emerald-300 border border-emerald-500/35 cursor-pointer" onClick={() => setPendingAction("approve")}>
                      Approve
                    </button>
                    <button type="button" className="px-3.5 py-2 rounded-lg text-xs font-medium bg-red-600 hover:bg-red-500 text-white cursor-pointer" onClick={() => setPendingAction("block")}>
                      Hold / Block (Demo)
                    </button>
                  </>
                )}
              </div>

              <div className="border border-[var(--sx-border)] rounded-xl overflow-hidden">
                <button type="button" onClick={() => setShowTech((v) => !v)} className="w-full px-3.5 py-2.5 flex items-center justify-between text-xs font-medium hover:bg-[var(--sx-surface-alt)]/50 cursor-pointer">
                  <span>Advanced Diagnostics</span>
                  {showTech ? <ChevronUp className="w-4 h-4 text-[var(--sx-muted)]" /> : <ChevronDown className="w-4 h-4 text-[var(--sx-muted)]" />}
                </button>
                {showTech && (
                  <div className="p-4 border-t border-[var(--sx-border)] space-y-4 text-xs">
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                      <div className="p-2.5 rounded-lg bg-[var(--sx-surface-alt)]">
                        <div className="text-[10px] text-[var(--sx-muted)]">Model</div>
                        <div className="font-semibold">{result.model_name}</div>
                      </div>
                      <div className="p-2.5 rounded-lg bg-[var(--sx-surface-alt)]">
                        <div className="text-[10px] text-[var(--sx-muted)]">Shadow Disagreement</div>
                        <div className="font-semibold">
                          {result.model_disagreement?.absolute_difference !== undefined
                            ? `${(result.model_disagreement.absolute_difference * 100).toFixed(1)} pts`
                            : "N/A"}
                        </div>
                      </div>
                      <div className="p-2.5 rounded-lg bg-[var(--sx-surface-alt)]">
                        <div className="text-[10px] text-[var(--sx-muted)]">Confidence</div>
                        <div className="font-semibold">{(result.prediction_confidence * 100).toFixed(1)}%</div>
                      </div>
                    </div>
                    <div className="h-[220px]">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={shapBars} layout="vertical" margin={{ left: 20 }}>
                          <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                          <XAxis type="number" tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                          <YAxis type="category" dataKey="name" width={185} tick={{ fill: "var(--sx-muted)", fontSize: 10 }} />
                          <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                          <Bar dataKey="shap" name="Impact" isAnimationActive={false}>
                            {shapBars.map((b, i) => <Cell key={i} fill={b.shap >= 0 ? "#ef4444" : "#10b981"} />)}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      <ConfirmDialog
        open={pendingAction !== null}
        title={pendingAction === "block" ? "Hold / Block Payment (Demo Mode)?" : "Approve Payment as Genuine?"}
        message={
          pendingAction === "block"
            ? "This records your human approval to mark the payment as simulated_blocked. No real bank account or money is affected."
            : "This marks the flagged alert as approved_genuine in the audit log."
        }
        confirmLabel={pendingAction === "block" ? "Confirm Hold / Block" : "Confirm Approve"}
        danger={pendingAction === "block"}
        onConfirm={() => void confirmResultAction()}
        onCancel={() => setPendingAction(null)}
      />
    </div>
  );
}
