import { useCallback, useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { EmptyBlock, ErrorBanner, KpiCard } from "../components/ui";
import { FiveTierBadge, formatMoney, SkeletonCards, SkeletonTable } from "../components/ux";
import type { CustomerBehaviour, RiskPolicy } from "../types";

export default function CustomersPage({
  baseUrl,
  token,
  policy,
  focusCustomerId,
}: {
  baseUrl: string;
  token: string;
  policy: RiskPolicy;
  focusCustomerId?: string | null;
}) {
  const [customers, setCustomers] = useState<Array<{ customer_id: string; tx_count: number; avg_amount: number; max_amount: number }>>([]);
  const [selectedId, setSelectedId] = useState(focusCustomerId || "");
  const [profile, setProfile] = useState<CustomerBehaviour | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (focusCustomerId) setSelectedId(focusCustomerId);
  }, [focusCustomerId]);

  const loadList = useCallback(async () => {
    setErr(null);
    try {
      const res = await api.listCustomers(baseUrl, token);
      setCustomers(res.items);
      if (res.items.length > 0) {
        setSelectedId((prev) => prev || focusCustomerId || res.items[0].customer_id);
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [baseUrl, token, focusCustomerId]);

  useEffect(() => {
    void loadList();
  }, [loadList]);

  useEffect(() => {
    if (!selectedId) return;
    void (async () => {
      try {
        const p = await api.customerBehavior(baseUrl, token, selectedId);
        setProfile(p);
      } catch (e) {
        setErr(e instanceof Error ? e.message : String(e));
      }
    })();
  }, [baseUrl, token, selectedId]);

  if (loading) {
    return (
      <div className="space-y-4">
        <SkeletonCards count={4} />
        <SkeletonTable rows={5} />
      </div>
    );
  }

  const latestTx = profile?.recent_transactions?.[0];
  const normalVsCurrent =
    profile && !profile.insufficient_history && latestTx
      ? [
          {
            param: "Amount",
            normal: formatMoney(profile.avg_amount ?? 0, policy.currency_symbol),
            current: formatMoney(latestTx.amount, policy.currency_symbol),
            unusual: (profile.avg_amount ?? 0) > 0 && latestTx.amount > (profile.avg_amount ?? 0) * 3,
          },
          {
            param: "Location",
            normal: profile.common_locations[0] || "N/A",
            current: latestTx.location || "Unknown",
            unusual: Boolean(latestTx.location && !profile.common_locations.includes(latestTx.location)),
          },
          {
            param: "Device",
            normal: profile.common_devices[0] || "N/A",
            current: latestTx.device_info || "Unknown",
            unusual: Boolean(latestTx.device_info && !profile.common_devices.includes(latestTx.device_info)),
          },
          {
            param: "Frequency",
            normal: `${(profile.tx_frequency_per_day ?? 0).toFixed(1)} / day`,
            current: `${latestTx.risk_score ?? 0}/100 latest risk`,
            unusual: (latestTx.risk_score ?? 0) > policy.medium_max,
          },
        ]
      : [];

  const spendData = (profile?.recent_transactions ?? [])
    .slice()
    .reverse()
    .map((t) => ({ ts: t.timestamp.slice(5, 16).replace("T", " "), amount: t.amount }));
  const riskData = (profile?.risk_trend ?? []).map((r) => ({
    ts: r.timestamp.slice(5, 16).replace("T", " "),
    risk_score: r.risk_score,
  }));

  return (
    <div className="space-y-4 sx-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">User Behaviour Intelligence</h1>
          <p className="text-xs text-[var(--sx-muted)] mt-0.5">
            Compare each customer&apos;s normal habits with their latest payment and track risk over time.
          </p>
        </div>
        {customers.length > 0 && (
          <select className="sx-input !w-auto" value={selectedId} onChange={(e) => setSelectedId(e.target.value)}>
            {customers.map((c) => (
              <option key={c.customer_id} value={c.customer_id}>
                {c.customer_id} ({c.tx_count} payments)
              </option>
            ))}
          </select>
        )}
      </div>

      {err && <ErrorBanner message={err} onRetry={() => void loadList()} />}

      {!profile ? (
        <EmptyBlock title="No Customers Found" detail="Check payments first to build customer behaviour profiles." />
      ) : profile.insufficient_history ? (
        <EmptyBlock title="Not Enough History Yet" detail={profile.message} />
      ) : (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
            <KpiCard label="Past Payments" value={String(profile.tx_count)} tone="accent" />
            <KpiCard label="Average Spend" value={formatMoney(profile.avg_amount ?? 0, policy.currency_symbol)} sub={`Min ${formatMoney(profile.min_amount ?? 0, policy.currency_symbol)}`} tone="low" />
            <KpiCard label="Highest Spend" value={formatMoney(profile.max_amount ?? 0, policy.currency_symbol)} tone="medium" />
            <KpiCard label="Daily Frequency" value={`${(profile.tx_frequency_per_day ?? 0).toFixed(2)} / day`} sub={`Usual hour: ${profile.typical_hour_utc ?? "N/A"} UTC`} tone="accent" />
          </div>

          {normalVsCurrent.length > 0 && (
            <div className="sx-card overflow-hidden">
              <div className="px-4 py-3 border-b border-[var(--sx-border)] text-sm font-semibold">
                Normal vs Latest Payment Comparison
              </div>
              <table className="w-full text-xs text-left">
                <thead className="bg-[var(--sx-surface-alt)]/60 text-[var(--sx-muted)]">
                  <tr>
                    <th className="px-4 py-2 font-medium">Parameter</th>
                    <th className="px-4 py-2 font-medium">Normal Behaviour</th>
                    <th className="px-4 py-2 font-medium">Latest Transaction</th>
                    <th className="px-4 py-2 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--sx-border)]">
                  {normalVsCurrent.map((row) => (
                    <tr key={row.param}>
                      <td className="px-4 py-2.5 font-medium">{row.param}</td>
                      <td className="px-4 py-2.5 text-[var(--sx-muted)]">{row.normal}</td>
                      <td className={`px-4 py-2.5 font-semibold ${row.unusual ? "text-red-400" : "text-emerald-400"}`}>{row.current}</td>
                      <td className="px-4 py-2.5">
                        <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium border ${row.unusual ? "bg-red-500/15 text-red-400 border-red-500/30" : "bg-emerald-500/15 text-emerald-400 border-emerald-500/30"}`}>
                          {row.unusual ? "Unusual" : "Normal"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="sx-card p-4">
              <div className="text-sm font-semibold mb-3">Spending History</div>
              <div className="h-[235px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={spendData}>
                    <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="ts" tick={{ fill: "var(--sx-muted)", fontSize: 10 }} />
                    <YAxis tick={{ fill: "var(--sx-muted)", fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    {profile.avg_amount !== null && <ReferenceLine y={profile.avg_amount} stroke="#f59e0b" strokeDasharray="4 4" />}
                    <Line type="monotone" dataKey="amount" name="Amount" stroke="#2563eb" strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="sx-card p-4">
              <div className="text-sm font-semibold mb-3">Risk Score Timeline</div>
              <div className="h-[235px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={riskData}>
                    <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="ts" tick={{ fill: "var(--sx-muted)", fontSize: 10 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: "var(--sx-muted)", fontSize: 11 }} />
                    <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    <ReferenceLine y={policy.high_max} stroke="#ef4444" strokeDasharray="4 4" />
                    <ReferenceLine y={policy.medium_max} stroke="#f59e0b" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="risk_score" name="Risk Score" stroke="#10b981" strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="sx-card p-4 overflow-x-auto">
            <div className="text-sm font-semibold mb-2">Recent Customer Transactions</div>
            <table className="w-full text-xs text-left">
              <thead className="text-[var(--sx-muted)] border-b border-[var(--sx-border)]">
                <tr>
                  <th className="py-2 pr-3 font-medium">Transaction</th>
                  <th className="py-2 pr-3 font-medium">Amount</th>
                  <th className="py-2 pr-3 font-medium">Device</th>
                  <th className="py-2 pr-3 font-medium">Location</th>
                  <th className="py-2 pr-3 font-medium">Score</th>
                  <th className="py-2 font-medium">Risk Tier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--sx-border)]">
                {profile.recent_transactions.slice(0, 12).map((t) => (
                  <tr key={t.transaction_id}>
                    <td className="py-2 pr-3 font-mono text-[11px]">{t.transaction_id}</td>
                    <td className="py-2 pr-3 tabular-nums">{formatMoney(t.amount, policy.currency_symbol)}</td>
                    <td className="py-2 pr-3 text-[var(--sx-muted)] truncate max-w-[180px]">{t.device_info || "—"}</td>
                    <td className="py-2 pr-3 text-[var(--sx-muted)]">{t.location || "—"}</td>
                    <td className="py-2 pr-3 tabular-nums font-semibold">{t.risk_score ?? 0}</td>
                    <td className="py-2"><FiveTierBadge score={t.risk_score} policy={policy} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
