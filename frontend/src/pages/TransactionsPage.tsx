import { useCallback, useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import { api } from "../api";
import { EmptyBlock, ErrorBanner, LoadingBlock, RiskBadge, StatusPill } from "../components/ui";
import type { TransactionAnalysis, TransactionSummary } from "../types";

export default function TransactionsPage({ baseUrl, token }: { baseUrl: string; token: string }) {
  const [items, setItems] = useState<TransactionSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [customerId, setCustomerId] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");
  const [fraudFilter, setFraudFilter] = useState("All");
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [detail, setDetail] = useState<TransactionAnalysis | null>(null);
  const limit = 25;

  const load = useCallback(async () => {
    setErr(null);
    setLoading(true);
    try {
      const res = await api.listTransactions(baseUrl, token, {
        limit,
        offset,
        customer_id: customerId.trim() || undefined,
        risk_category: riskFilter,
        is_fraud_predicted: fraudFilter,
      });
      setItems(res.items);
      setTotal(res.total);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [baseUrl, token, offset, customerId, riskFilter, fraudFilter]);

  useEffect(() => {
    void load();
  }, [load]);

  const openDetail = async (txId: string) => {
    try {
      const d = await api.getTransaction(baseUrl, token, txId);
      setDetail(d);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Transactions</h1>
        <p className="text-xs text-[var(--sx-muted)] mt-0.5">
          Search and filter past payments. Click any row to see why it was cleared or flagged.
        </p>
      </div>
      {err && <ErrorBanner message={err} onRetry={() => void load()} />}

      <div className="sx-card p-3.5 flex flex-wrap gap-3 items-center">
        <input
          className="sx-input !w-52"
          placeholder="Filter by Customer ID..."
          value={customerId}
          onChange={(e) => {
            setOffset(0);
            setCustomerId(e.target.value);
          }}
        />
        <select
          className="sx-input !w-auto"
          value={riskFilter}
          onChange={(e) => {
            setOffset(0);
            setRiskFilter(e.target.value);
          }}
        >
          <option value="All">All Risk Tiers</option>
          <option value="Low Risk">Low Risk</option>
          <option value="Medium Risk">Medium Risk</option>
          <option value="High Risk">High Risk</option>
        </select>
        <select
          className="sx-input !w-auto"
          value={fraudFilter}
          onChange={(e) => {
            setOffset(0);
            setFraudFilter(e.target.value);
          }}
        >
          <option value="All">All Predictions</option>
          <option value="true">Flagged Fraud Only</option>
          <option value="false">Genuine Only</option>
        </select>
        <span className="ml-auto text-xs text-[var(--sx-muted)]">{total.toLocaleString()} total records</span>
      </div>

      {loading ? (
        <LoadingBlock label="Fetching transactions..." />
      ) : items.length === 0 ? (
        <EmptyBlock title="No Transactions Found" detail="Adjust filters or analyze a transaction first." />
      ) : (
        <div className="sx-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-[var(--sx-surface-alt)]/60 text-[var(--sx-muted)] border-b border-[var(--sx-border)]">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Transaction ID</th>
                  <th className="px-3 py-2.5 font-medium">Customer</th>
                  <th className="px-3 py-2.5 font-medium">Amount</th>
                  <th className="px-3 py-2.5 font-medium">Rail</th>
                  <th className="px-3 py-2.5 font-medium">Location</th>
                  <th className="px-3 py-2.5 font-medium">Risk</th>
                  <th className="px-3 py-2.5 font-medium">Fraud Prob</th>
                  <th className="px-3 py-2.5 font-medium">Status</th>
                  <th className="px-3 py-2.5 font-medium">Time (UTC)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--sx-border)]">
                {items.map((t) => (
                  <tr
                    key={t.transaction_id}
                    onClick={() => void openDetail(t.transaction_id)}
                    className="cursor-pointer hover:bg-[var(--sx-surface-alt)]/50"
                  >
                    <td className="px-4 py-2.5 font-mono text-[11px] text-blue-400">{t.transaction_id}</td>
                    <td className="px-3 py-2.5">{t.customer_id}</td>
                    <td className="px-3 py-2.5 tabular-nums">${t.amount.toFixed(2)}</td>
                    <td className="px-3 py-2.5 capitalize">{t.payment_method.replaceAll("_", " ")}</td>
                    <td className="px-3 py-2.5 text-[var(--sx-muted)]">{t.location || "—"}</td>
                    <td className="px-3 py-2.5"><RiskBadge category={t.risk_category} /></td>
                    <td className="px-3 py-2.5 tabular-nums">{t.fraud_probability !== null ? `${(t.fraud_probability * 100).toFixed(2)}%` : "—"}</td>
                    <td className="px-3 py-2.5"><StatusPill status={t.status} /></td>
                    <td className="px-3 py-2.5 text-[var(--sx-muted)]">{t.timestamp.slice(0, 16).replace("T", " ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="px-4 py-2.5 border-t border-[var(--sx-border)] flex items-center justify-between text-xs text-[var(--sx-muted)]">
            <span>
              Showing {offset + 1}–{Math.min(offset + limit, total)} of {total}
            </span>
            <div className="flex gap-2">
              <button className="sx-btn-ghost flex items-center gap-1" disabled={offset === 0} onClick={() => setOffset((o) => Math.max(0, o - limit))}>
                <ChevronLeft className="w-3.5 h-3.5" /> Prev
              </button>
              <button className="sx-btn-ghost flex items-center gap-1" disabled={offset + limit >= total} onClick={() => setOffset((o) => o + limit)}>
                Next <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}

      {detail && (
        <div className="fixed inset-0 z-50 bg-black/60 flex justify-end" onClick={() => setDetail(null)}>
          <div className="w-full max-w-lg bg-[var(--sx-surface)] h-full overflow-y-auto p-6 border-l border-[var(--sx-border)] space-y-4" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <div>
                <div className="text-xs font-mono text-[var(--sx-muted)]">{detail.transaction_id}</div>
                <div className="text-lg font-semibold flex items-center gap-2 mt-0.5">
                  ${detail.amount.toFixed(2)} <RiskBadge category={detail.risk_category} />
                </div>
              </div>
              <button className="sx-btn-ghost !p-2" onClick={() => setDetail(null)}>
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="p-2.5 rounded-lg bg-[var(--sx-surface-alt)]">
                <div className="text-[10px] text-[var(--sx-muted)]">Calibrated Fraud Prob</div>
                <div className="font-semibold">{(detail.fraud_probability * 100).toFixed(2)}%</div>
              </div>
              <div className="p-2.5 rounded-lg bg-[var(--sx-surface-alt)]">
                <div className="text-[10px] text-[var(--sx-muted)]">Composite Risk Score</div>
                <div className="font-semibold">{detail.risk_score} / 100</div>
              </div>
              <div className="p-2.5 rounded-lg bg-[var(--sx-surface-alt)]">
                <div className="text-[10px] text-[var(--sx-muted)]">Device</div>
                <div className="truncate">{detail.device_info || "—"}</div>
              </div>
              <div className="p-2.5 rounded-lg bg-[var(--sx-surface-alt)]">
                <div className="text-[10px] text-[var(--sx-muted)]">IP / Location</div>
                <div className="truncate">{detail.ip_address || "—"} · {detail.location || "—"}</div>
              </div>
            </div>
            <div className="text-xs bg-[var(--sx-surface-alt)] rounded-xl p-3 border border-[var(--sx-border)]">
              <strong>Explanation:</strong> {detail.explanation_summary}
            </div>
            <div className="space-y-1.5 text-xs">
              <div className="font-semibold">Top SHAP Contributions</div>
              {detail.shap_explanation.all_contributions.slice(0, 8).map((c) => (
                <div key={c.feature} className="flex justify-between py-1 border-b border-[var(--sx-border)]">
                  <span>{c.label}</span>
                  <span className={`font-mono ${c.shap_value >= 0 ? "text-red-400" : "text-emerald-400"}`}>
                    {c.shap_value >= 0 ? "+" : ""}{c.shap_value.toFixed(4)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
