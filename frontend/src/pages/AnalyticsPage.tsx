import { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { EmptyBlock, ErrorBanner, KpiCard } from "../components/ui";
import { FiveTierBadge, formatMoney, SkeletonCards, SkeletonTable } from "../components/ux";
import type { AnalyticsBreakdown, OverviewResponse, RiskPolicy } from "../types";

export default function AnalyticsPage({
  baseUrl,
  token,
  policy,
  onSelectCustomer,
}: {
  baseUrl: string;
  token: string;
  policy: RiskPolicy;
  onSelectCustomer: (customerId: string) => void;
}) {
  const [data, setData] = useState<AnalyticsBreakdown | null>(null);
  const [ov, setOv] = useState<OverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  const load = useCallback(
    async (fresh = false) => {
      setErr(null);
      try {
        const [bd, o] = await Promise.all([
          api.analyticsBreakdown(baseUrl, token, fresh),
          api.overview(baseUrl, token, fresh),
        ]);
        setData(bd);
        setOv(o);
      } catch (e) {
        setErr(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    [baseUrl, token],
  );

  useEffect(() => {
    void load(false);
  }, [load]);

  if (loading) {
    return (
      <div className="space-y-4">
        <SkeletonCards count={4} />
        <SkeletonTable rows={6} />
      </div>
    );
  }

  const fp = data?.false_positive_analysis;

  return (
    <div className="space-y-4 sx-fade-in">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Fraud Analytics</h1>
          <p className="text-xs text-[var(--sx-muted)] mt-0.5">
            Real breakdowns across locations, payment methods, devices, amounts, trends, and high-risk accounts.
          </p>
        </div>
        <button type="button" className="sx-btn-ghost flex items-center gap-1.5 text-xs" onClick={() => void load(true)}>
          <RefreshCw className="w-3.5 h-3.5" /> Refresh
        </button>
      </div>

      {err && <ErrorBanner message={err} onRetry={() => void load(true)} />}

      {!data || data.rows_analyzed === 0 ? (
        <EmptyBlock title="No Analytics Data Yet" detail="Charts populate once payments are checked by the platform." />
      ) : (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
            <KpiCard label="Transactions Analyzed" value={data.rows_analyzed.toLocaleString()} sub="Stored database window" tone="accent" />
            <KpiCard label="Detection Rate" value={`${((ov?.fraud_detection_rate ?? 0) * 100).toFixed(1)}%`} sub={`${ov?.fraudulent_transactions ?? 0} flagged`} tone="high" />
            <KpiCard
              label="False Positive Rate"
              value={fp?.status === "AVAILABLE" && fp.false_positive_rate_pct !== null ? `${fp.false_positive_rate_pct}%` : "Awaiting Labels"}
              sub={fp?.status === "AVAILABLE" ? `${fp.fp} false alarms across ${fp.labeled_count} verified` : "Record outcomes in Settings"}
              tone={fp?.status === "AVAILABLE" ? "medium" : "accent"}
            />
            <div className="sx-card p-4 flex flex-col gap-1.5 min-w-0">
              <div className="flex items-center gap-2 text-xs font-medium text-[var(--sx-muted)]">
                <span className="w-1.5 h-1.5 rounded-full bg-red-500" />
                Top High-Risk Account
              </div>
              <div
                className="text-base font-semibold tracking-tight font-mono truncate"
                title={data.high_risk_customers[0]?.customer_id || "None"}
              >
                {data.high_risk_customers[0]?.customer_id || "None"}
              </div>
              <div className="text-xs text-[var(--sx-muted)]">
                Avg score {data.high_risk_customers[0]?.avg_risk_score ?? 0}/100
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="sx-card p-4">
              <div className="text-sm font-semibold mb-3">Daily Fraud Trend</div>
              <div className="h-[240px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={ov?.fraud_trends ?? []}>
                    <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="date" tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <YAxis tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="total_transactions" name="Total" stroke="#2563eb" strokeWidth={2} isAnimationActive={false} />
                    <Line type="monotone" dataKey="flagged_transactions" name="Flagged" stroke="#ef4444" strokeWidth={2} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="sx-card p-4">
              <div className="text-sm font-semibold mb-3">Monthly Summary</div>
              <div className="h-[240px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.monthly_trends}>
                    <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="period" tick={{ fill: "var(--sx-muted)", fontSize: 11 }} />
                    <YAxis tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="total" name="Total" fill="#2563eb" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="fraud" name="Flagged" fill="#ef4444" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="sx-card p-4">
              <div className="text-sm font-semibold mb-3">Fraud by Location</div>
              <div className="h-[245px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.by_location} layout="vertical" margin={{ left: 20 }}>
                    <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                    <XAxis type="number" tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <YAxis type="category" dataKey="name" width={115} tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    <Bar dataKey="fraud" name="Flagged" fill="#ef4444" radius={[0, 4, 4, 0]} isAnimationActive={false} />
                    <Bar dataKey="total" name="Total" fill="#3b82f6" fillOpacity={0.35} radius={[0, 4, 4, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="sx-card p-4">
              <div className="text-sm font-semibold mb-3">Fraud by Payment Type</div>
              <div className="h-[245px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.by_payment_method.map((x) => ({ ...x, label: x.name.replaceAll("_", " ") }))}>
                    <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="label" tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <YAxis tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    <Bar dataKey="total" name="Total" fill="#2563eb" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="fraud" name="Flagged" fill="#ef4444" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="sx-card p-4">
              <div className="text-sm font-semibold mb-3">Fraud by Device Type</div>
              <div className="h-[225px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.by_device.map((x) => ({ ...x, label: x.name.replaceAll("_", " ") }))}>
                    <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="label" tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <YAxis tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    <Bar dataKey="total" name="Total" fill="#6366f1" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="fraud" name="Flagged" fill="#ef4444" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="sx-card p-4">
              <div className="text-sm font-semibold mb-3">Fraud by Amount Range</div>
              <div className="h-[225px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.by_amount_bucket.map((b) => ({ ...b, bucket: policy.currency_symbol === "INR" ? b.bucket.replaceAll("$", "₹") : b.bucket }))}>
                    <CartesianGrid stroke="var(--sx-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="bucket" tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <YAxis tick={{ fill: "var(--sx-muted)", fontSize: 10.5 }} />
                    <Tooltip contentStyle={{ backgroundColor: "var(--sx-surface)", border: "1px solid var(--sx-border)", borderRadius: 10, fontSize: 12 }} />
                    <Bar dataKey="total" name="Total" fill="#10b981" fillOpacity={0.65} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="fraud" name="Flagged" fill="#ef4444" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="sx-card p-4 overflow-x-auto">
            <div className="text-sm font-semibold mb-2">Highest-Risk Customers</div>
            <table className="w-full text-xs text-left">
              <thead className="text-[var(--sx-muted)] border-b border-[var(--sx-border)]">
                <tr>
                  <th className="py-2 pr-3 font-medium">Customer</th>
                  <th className="py-2 pr-3 font-medium">Transactions</th>
                  <th className="py-2 pr-3 font-medium">Flagged</th>
                  <th className="py-2 pr-3 font-medium">Total Volume</th>
                  <th className="py-2 pr-3 font-medium">Avg Score</th>
                  <th className="py-2 font-medium">Risk Tier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--sx-border)]">
                {data.high_risk_customers.map((c) => (
                  <tr
                    key={c.customer_id}
                    className="cursor-pointer hover:bg-[var(--sx-surface-alt)]/50"
                    onClick={() => onSelectCustomer(c.customer_id)}
                  >
                    <td className="py-2 pr-3 font-mono text-blue-400">{c.customer_id}</td>
                    <td className="py-2 pr-3">{c.transactions}</td>
                    <td className="py-2 pr-3 text-red-400 font-medium">{c.flagged}</td>
                    <td className="py-2 pr-3 tabular-nums">{formatMoney(c.total_amount, policy.currency_symbol)}</td>
                    <td className="py-2 pr-3 tabular-nums font-semibold">{c.avg_risk_score}</td>
                    <td className="py-2"><FiveTierBadge score={c.avg_risk_score} policy={policy} /></td>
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
