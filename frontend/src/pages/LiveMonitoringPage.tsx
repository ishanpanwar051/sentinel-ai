import { useCallback, useEffect, useRef, useState } from "react";
import { Pause, Play, Radio, RefreshCw } from "lucide-react";
import { api } from "../api";
import { EmptyBlock, ErrorBanner, SimulationNotice } from "../components/ui";
import { FiveTierBadge, formatMoney, SkeletonTable, useToast } from "../components/ux";
import type { RiskPolicy, StreamStatus, TransactionSummary } from "../types";

export default function LiveMonitoringPage({
  baseUrl,
  token,
  role,
  policy,
  onInspectTx,
}: {
  baseUrl: string;
  token: string;
  role: string;
  policy: RiskPolicy;
  onInspectTx: (txId: string) => void;
}) {
  const [txs, setTxs] = useState<TransactionSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [stream, setStream] = useState<StreamStatus | null>(null);
  const [onlyRisky, setOnlyRisky] = useState(false);
  const [loading, setLoading] = useState(true);
  const [busyToggle, setBusyToggle] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [lastSeenId, setLastSeenId] = useState<string | null>(null);
  const seenIdsRef = useRef<Set<string>>(new Set());
  const toggleLockUntilRef = useRef<number>(0);
  const toast = useToast();
  const canMutate = role === "admin" || role === "analyst";

  const load = useCallback(
    async (fresh = false) => {
      try {
        const [txRes, stRes] = await Promise.all([
          api.listTransactions(baseUrl, token, { limit: 40 }, fresh),
          api.streamStatusTyped(baseUrl, token).catch(() => null),
        ]);
        const isInitial = seenIdsRef.current.size === 0;
        let newestNew: TransactionSummary | null = null;
        for (const item of txRes.items) {
          if (!seenIdsRef.current.has(item.transaction_id)) {
            seenIdsRef.current.add(item.transaction_id);
            if (!isInitial) {
              if (!newestNew) newestNew = item;
              if ((item.risk_score ?? 0) > policy.high_max) {
                toast.push(
                  "error",
                  `Critical Risk Payment: ${item.transaction_id}`,
                  `${formatMoney(item.amount, policy.currency_symbol)} · Risk ${item.risk_score ?? 0}/100 (${item.location || "Unknown"})`,
                );
              } else if ((item.risk_score ?? 0) > policy.medium_max) {
                toast.push(
                  "warning",
                  `High Risk Alert: ${item.transaction_id}`,
                  `${formatMoney(item.amount, policy.currency_symbol)} · Risk ${item.risk_score ?? 0}/100`,
                );
              }
            }
          }
        }
        if (newestNew) setLastSeenId(newestNew.transaction_id);
        setTxs(txRes.items);
        setTotal(txRes.total);
        if (stRes && Date.now() >= toggleLockUntilRef.current) setStream(stRes);
        setErr(null);
      } catch (e) {
        setErr(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    [baseUrl, token, policy.currency_symbol, policy.high_max, policy.medium_max, toast],
  );

  useEffect(() => {
    void load(false);
    const id = window.setInterval(() => void load(true), 4000);
    return () => window.clearInterval(id);
  }, [load]);

  const toggleStream = async () => {
    if (!stream) return;
    setBusyToggle(true);
    try {
      toggleLockUntilRef.current = Date.now() + 2500;
      const next = await api.toggleStream(baseUrl, token, !stream.paused);
      setStream(next as StreamStatus);
      toast.push("info", next.paused ? "Live feed paused" : "Live feed resumed");
    } catch (e) {
      toast.push("error", "Could not change live feed", e instanceof Error ? e.message : String(e));
    } finally {
      setBusyToggle(false);
    }
  };

  const rows = onlyRisky ? txs.filter((t) => (t.risk_score ?? 0) > policy.low_max) : txs;

  return (
    <div className="space-y-4 sx-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight flex items-center gap-2">
            <Radio className={`w-5 h-5 ${stream?.running ? "text-emerald-400 animate-pulse" : "text-[var(--sx-muted)]"}`} />
            Live Monitoring
          </h1>
          <p className="text-xs text-[var(--sx-muted)] mt-0.5">
            Real-time stream of payments checked automatically every few seconds — no manual refresh needed.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setOnlyRisky((v) => !v)}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium border cursor-pointer transition ${
              onlyRisky
                ? "bg-red-500/15 text-red-300 border-red-500/35"
                : "bg-[var(--sx-surface-alt)] text-[var(--sx-muted)] border-[var(--sx-border)]"
            }`}
          >
            {onlyRisky ? "Showing Suspicious Only" : "Show Suspicious Only"}
          </button>
          {canMutate && stream?.enabled && !stream.cap_reached && (
            <button type="button" className="sx-btn-ghost flex items-center gap-1.5 text-xs" disabled={busyToggle} onClick={() => void toggleStream()}>
              {stream.paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
              {stream.paused ? "Resume Feed" : "Pause Feed"}
            </button>
          )}
          <button type="button" className="sx-btn-ghost flex items-center gap-1.5 text-xs" onClick={() => void load(true)}>
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
        </div>
      </div>

      <SimulationNotice />
      {err && <ErrorBanner message={err} onRetry={() => void load(true)} />}

      <div className="sx-card px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-4 flex-wrap">
          <span className="flex items-center gap-1.5">
            <span className={`w-2 h-2 rounded-full ${err ? "bg-amber-400 animate-pulse" : stream?.running ? "bg-emerald-400 animate-pulse" : "bg-slate-400"}`} />
            <strong>{err ? "Reconnecting..." : stream?.running ? "Live Feed Active" : stream?.cap_reached ? "Demo Limit Reached" : "Paused"}</strong>
          </span>
          <span className="text-[var(--sx-muted)]">Total stored: <strong className="text-[var(--sx-text)]">{total.toLocaleString()}</strong></span>
          {stream && (
            <span className="text-[var(--sx-muted)]">
              Flagged this session: <strong className="text-amber-400">{stream.flagged_count}</strong> / {stream.generated_count}
            </span>
          )}
        </div>
        <span className="text-[11px] text-[var(--sx-muted)]">Auto-updates every 4s</span>
      </div>

      {loading ? (
        <SkeletonTable rows={8} />
      ) : rows.length === 0 ? (
        <EmptyBlock title="No Payments Match" detail={onlyRisky ? "No suspicious payments in the latest window." : "Waiting for incoming payments."} />
      ) : (
        <div className="sx-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-[var(--sx-surface-alt)]/60 text-[var(--sx-muted)] border-b border-[var(--sx-border)]">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Transaction</th>
                  <th className="px-3 py-2.5 font-medium">Customer</th>
                  <th className="px-3 py-2.5 font-medium">Amount</th>
                  <th className="px-3 py-2.5 font-medium">Location</th>
                  <th className="px-3 py-2.5 font-medium">Risk Score</th>
                  <th className="px-3 py-2.5 font-medium">Status</th>
                  <th className="px-3 py-2.5 font-medium text-right">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--sx-border)]">
                {rows.map((t) => {
                  const score = t.risk_score ?? 0;
                  const isNew = t.transaction_id === lastSeenId;
                  const isHot = score > policy.medium_max;
                  const barColor =
                    score > policy.high_max ? "bg-red-500" : score > policy.medium_max ? "bg-orange-500" : score > policy.low_max ? "bg-amber-500" : "bg-emerald-500";
                  return (
                    <tr
                      key={t.transaction_id}
                      onClick={() => onInspectTx(t.transaction_id)}
                      className={`cursor-pointer transition ${
                        isNew
                          ? "bg-blue-500/15"
                          : isHot
                            ? "bg-red-500/5 hover:bg-red-500/10"
                            : "hover:bg-[var(--sx-surface-alt)]/50"
                      }`}
                    >
                      <td className="px-4 py-2.5 font-mono text-[11px] font-medium text-blue-400">
                        {t.transaction_id}
                        {isNew && <span className="ml-2 px-1.5 py-0.5 rounded text-[9.5px] bg-blue-500/25 text-blue-200 font-sans">NEW</span>}
                      </td>
                      <td className="px-3 py-2.5">{t.customer_id}</td>
                      <td className="px-3 py-2.5 tabular-nums font-medium">{formatMoney(t.amount, policy.currency_symbol)}</td>
                      <td className="px-3 py-2.5 text-[var(--sx-muted)]">{t.location || "—"}</td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center gap-2">
                          <div className="w-16 h-1.5 rounded-full bg-[var(--sx-surface-alt)] overflow-hidden">
                            <div className={`h-full ${barColor}`} style={{ width: `${Math.min(100, Math.max(2, score))}%` }} />
                          </div>
                          <span className="tabular-nums font-semibold w-7">{score}</span>
                        </div>
                      </td>
                      <td className="px-3 py-2.5">
                        <FiveTierBadge score={score} policy={policy} />
                      </td>
                      <td className="px-3 py-2.5 text-right text-[var(--sx-muted)] whitespace-nowrap">
                        {t.timestamp.slice(11, 19)} UTC
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
