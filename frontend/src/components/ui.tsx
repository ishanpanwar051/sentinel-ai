import React from "react";
import { AlertTriangle, Info, Loader2 } from "lucide-react";

export function RiskBadge({ category }: { category?: string | null }) {
  const label = category || "Unknown";
  const cls =
    label === "High Risk"
      ? "bg-red-500/15 text-red-600 dark:text-red-400 border-red-500/30"
      : label === "Medium Risk"
        ? "bg-amber-500/15 text-amber-700 dark:text-amber-400 border-amber-500/30"
        : label === "Low Risk"
          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border-emerald-500/30"
          : "bg-slate-500/15 text-slate-600 dark:text-slate-400 border-slate-500/30";
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border ${cls}`}>
      {label}
    </span>
  );
}

export function StatusPill({ status }: { status?: string | null }) {
  const s = status || "open";
  const cls =
    s === "simulated_blocked" || s === "escalated"
      ? "bg-red-500/15 text-red-600 dark:text-red-400 border-red-500/30"
      : s === "approved_genuine" || s === "approved_active" || s === "completed"
        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border-emerald-500/30"
        : s === "pending_approval" || s === "open"
          ? "bg-amber-500/15 text-amber-700 dark:text-amber-400 border-amber-500/30"
          : "bg-slate-500/15 text-slate-600 dark:text-slate-400 border-slate-500/30";
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-medium border capitalize ${cls}`}>
      {s.replaceAll("_", " ")}
    </span>
  );
}

export function KpiCard({
  label,
  value,
  sub,
  tone = "accent",
  icon,
}: {
  label: string;
  value: string;
  sub?: string;
  tone?: "accent" | "low" | "medium" | "high";
  icon?: React.ReactNode;
}) {
  const dot =
    tone === "high" ? "bg-red-500" : tone === "medium" ? "bg-amber-500" : tone === "low" ? "bg-emerald-500" : "bg-blue-500";
  return (
    <div className="sx-card p-4 flex flex-col gap-1.5">
      <div className="flex items-center justify-between text-xs font-medium text-[var(--sx-muted)]">
        <span className="flex items-center gap-2">
          <span className={`w-1.5 h-1.5 rounded-full ${dot}`} />
          {label}
        </span>
        {icon}
      </div>
      <div className="text-2xl font-semibold tracking-tight tabular-nums">{value}</div>
      {sub && <div className="text-xs text-[var(--sx-muted)]">{sub}</div>}
    </div>
  );
}

export function SimulationNotice() {
  return (
    <div className="flex items-center gap-2.5 px-3.5 py-2 rounded-xl border border-amber-500/30 bg-amber-500/10 text-xs text-amber-800 dark:text-amber-300">
      <Info className="w-4 h-4 shrink-0 text-amber-600 dark:text-amber-400" />
      <span>
        <strong>Demo Mode:</strong> Using sample payments only — no real money or bank accounts are affected.
      </span>
    </div>
  );
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="flex items-start justify-between gap-3 px-4 py-3 rounded-xl border border-red-500/30 bg-red-500/10 text-sm text-red-700 dark:text-red-300">
      <div className="flex items-start gap-2.5">
        <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-red-600 dark:text-red-400" />
        <span>{message}</span>
      </div>
      {onRetry && (
        <button className="sx-btn-ghost text-xs shrink-0" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function LoadingBlock({ label = "Loading..." }: { label?: string }) {
  return (
    <div className="sx-card p-10 flex items-center justify-center gap-2.5 text-sm text-[var(--sx-muted)]">
      <Loader2 className="w-4 h-4 animate-spin text-blue-500" />
      <span>{label}</span>
    </div>
  );
}

export function EmptyBlock({ title, detail }: { title: string; detail: string }) {
  return (
    <div className="sx-card p-8 text-center">
      <div className="font-semibold text-sm">{title}</div>
      <div className="text-xs text-[var(--sx-muted)] mt-1">{detail}</div>
    </div>
  );
}

export function generateSimBatch(count: number): Array<Record<string, unknown>> {
  const customers = ["CUST-1000", "CUST-1001", "CUST-1002", "CUST-1003", "CUST-1004", "CUST-1005"];
  const methods = ["credit_card", "debit_card", "digital_wallet", "wire_transfer", "crypto_gateway"];
  const normalLocs = ["New York, US", "Chicago, US", "Austin, US", "Seattle, US"];
  const riskLocs = ["Lagos, NG", "Bucharest, RO", "Moscow, RU"];
  const out: Array<Record<string, unknown>> = [];
  const baseTs = Date.now() - count * 60_000;
  for (let i = 0; i < count; i++) {
    const suspicious = i % 3 === 0;
    const cust = customers[i % customers.length];
    const idSuffix = `${Date.now().toString(36).toUpperCase()}-${i}`;
    out.push({
      transaction_id: `TXN-WEB-${idSuffix}`,
      customer_id: cust,
      amount: suspicious ? Number((1250 + Math.random() * 4800).toFixed(2)) : Number((18 + Math.random() * 145).toFixed(2)),
      timestamp: new Date(baseTs + i * 60_000).toISOString(),
      merchant_id: suspicious ? "MRC-CRYPTO-99" : `MRC-RET-0${(i % 4) + 1}`,
      merchant_category: suspicious ? "crypto_exchange" : "groceries",
      payment_method: suspicious ? methods[4 - (i % 2)] : methods[i % 3],
      device_info: suspicious ? "Headless Chromium / Automated" : "iPhone 15 Pro / iOS 18",
      location: suspicious ? riskLocs[i % riskLocs.length] : normalLocs[i % normalLocs.length],
      ip_address: suspicious ? `198.19.${20 + i}.${10 + i}` : `198.51.${10 + (i % 4)}.22`,
      failed_attempts_last_24h: suspicious ? 2 + (i % 4) : 0,
      is_synthetic_demo: true,
    });
  }
  return out;
}
