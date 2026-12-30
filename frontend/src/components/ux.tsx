import React, { createContext, useCallback, useContext, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, Info, X } from "lucide-react";
import type { RiskPolicy } from "../types";

export const DEFAULT_POLICY: RiskPolicy = {
  very_low_max: 20,
  low_max: 40,
  medium_max: 60,
  high_max: 80,
  currency_symbol: "USD",
  human_approval_required_for_block: true,
};

export function classify5Tier(score: number, policy: RiskPolicy = DEFAULT_POLICY) {
  const s = Math.max(0, Math.min(100, Math.round(score)));
  if (s <= policy.very_low_max) {
    return { tier: "Very Low", action: "Approve", badgeCls: "bg-emerald-500/15 text-emerald-400 border-emerald-500/30", bannerCls: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300" };
  }
  if (s <= policy.low_max) {
    return { tier: "Low", action: "Approve", badgeCls: "bg-teal-500/15 text-teal-400 border-teal-500/30", bannerCls: "border-teal-500/40 bg-teal-500/10 text-teal-300" };
  }
  if (s <= policy.medium_max) {
    return { tier: "Medium", action: "Additional Verification", badgeCls: "bg-amber-500/15 text-amber-400 border-amber-500/30", bannerCls: "border-amber-500/40 bg-amber-500/10 text-amber-300" };
  }
  if (s <= policy.high_max) {
    return { tier: "High", action: "Manual Review", badgeCls: "bg-orange-500/15 text-orange-400 border-orange-500/30", bannerCls: "border-orange-500/40 bg-orange-500/10 text-orange-300" };
  }
  return { tier: "Critical", action: "Hold / Block", badgeCls: "bg-red-500/15 text-red-400 border-red-500/30", bannerCls: "border-red-500/40 bg-red-500/10 text-red-300" };
}

export function FiveTierBadge({ score, policy }: { score?: number | null; policy?: RiskPolicy }) {
  const info = classify5Tier(score ?? 0, policy);
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border whitespace-nowrap ${info.badgeCls}`}>
      {info.tier}
    </span>
  );
}

/** Display helper (symbol toggle only — never fabricates live FX rates). */
export function formatMoney(amount: number, currency: "USD" | "INR" = "USD") {
  const sym = currency === "INR" ? "₹" : "$";
  return `${sym}${Number(amount || 0).toLocaleString(currency === "INR" ? "en-IN" : "en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

/** XSS-safe inline Markdown renderer (no dangerouslySetInnerHTML). */
function renderInline(line: string, keyPrefix: string): React.ReactNode[] {
  const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
  return parts.map((part, idx) => {
    const k = `${keyPrefix}-${idx}`;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={k} className="font-semibold">{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code key={k} className="px-1.5 py-0.5 rounded bg-black/15 dark:bg-white/10 font-mono text-[11px]">
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length > 2) {
      return <em key={k}>{part.slice(1, -1)}</em>;
    }
    return <React.Fragment key={k}>{part}</React.Fragment>;
  });
}

export function MarkdownText({ text }: { text: string }) {
  const lines = (text || "").split("\n");
  return (
    <div className="space-y-1 leading-relaxed">
      {lines.map((raw, i) => {
        const line = raw.trimEnd();
        if (!line.trim()) return <div key={i} className="h-1" />;
        if (line.startsWith("### ")) {
          return <div key={i} className="font-semibold text-[13px] pt-1">{renderInline(line.slice(4), `h3-${i}`)}</div>;
        }
        if (line.startsWith("## ")) {
          return <div key={i} className="font-semibold text-sm pt-1">{renderInline(line.slice(3), `h2-${i}`)}</div>;
        }
        if (line.startsWith("- ")) {
          return (
            <div key={i} className="flex gap-1.5 pl-1">
              <span className="opacity-60">•</span>
              <span className="flex-1">{renderInline(line.slice(2), `li-${i}`)}</span>
            </div>
          );
        }
        return <p key={i}>{renderInline(line, `p-${i}`)}</p>;
      })}
    </div>
  );
}

export function SkeletonCards({ count = 4 }: { count?: number }) {
  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
      {Array.from({ length: count }).map((_, i) => (
        <div key={i} className="sx-card p-4 space-y-2.5">
          <div className="sx-skeleton h-3 w-24" />
          <div className="sx-skeleton h-7 w-28" />
          <div className="sx-skeleton h-2.5 w-36" />
        </div>
      ))}
    </div>
  );
}

export function SkeletonTable({ rows = 6 }: { rows?: number }) {
  return (
    <div className="sx-card p-4 space-y-3">
      <div className="sx-skeleton h-4 w-44" />
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="sx-skeleton h-8 w-full" />
      ))}
    </div>
  );
}

export function ConfirmDialog({
  open,
  title,
  message,
  confirmLabel = "Confirm",
  danger = false,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  danger?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-[1px] flex items-center justify-center p-4" onClick={onCancel}>
      <div
        className="sx-card w-full max-w-md p-5 space-y-4 sx-fade-in"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <AlertTriangle className={`w-5 h-5 shrink-0 ${danger ? "text-red-400" : "text-amber-400"}`} />
            <h3 className="font-semibold text-sm">{title}</h3>
          </div>
          <button type="button" className="text-[var(--sx-muted)] hover:text-[var(--sx-text)]" onClick={onCancel}>
            <X className="w-4 h-4" />
          </button>
        </div>
        <p className="text-xs text-[var(--sx-muted)] leading-relaxed">{message}</p>
        <div className="flex justify-end gap-2">
          <button type="button" className="sx-btn-ghost text-xs" onClick={onCancel}>
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            className={
              danger
                ? "px-3.5 py-2 rounded-lg text-xs font-medium bg-red-600 hover:bg-red-500 text-white cursor-pointer"
                : "sx-btn-primary text-xs"
            }
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

export function ShortcutsModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  if (!open) return null;
  const rows = [
    ["1 – 8", "Switch between Dashboard, Analysis, Live, Cases, Behaviour, Analytics, AI Assistant, Settings"],
    ["B", "Collapse or expand sidebar"],
    ["/", "Focus search box on current screen"],
    ["?", "Open or close keyboard shortcuts"],
    ["Esc", "Close modals & drawers"],
  ];
  return (
    <div className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4" onClick={onClose}>
      <div className="sx-card w-full max-w-md p-5 space-y-3 sx-fade-in" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-sm">Keyboard Shortcuts</h3>
          <button type="button" className="text-[var(--sx-muted)]" onClick={onClose}>
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="divide-y divide-[var(--sx-border)] text-xs">
          {rows.map(([k, desc]) => (
            <div key={k} className="py-2 flex items-center justify-between gap-3">
              <span className="text-[var(--sx-muted)]">{desc}</span>
              <kbd className="px-2 py-0.5 rounded bg-[var(--sx-surface-alt)] border border-[var(--sx-border)] font-mono text-[11px] shrink-0">
                {k}
              </kbd>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

interface ToastItem {
  id: number;
  tone: "success" | "error" | "warning" | "info";
  title: string;
  detail?: string;
}

interface ToastContextValue {
  push: (tone: ToastItem["tone"], title: string, detail?: string) => void;
}

const ToastContext = createContext<ToastContextValue>({ push: () => {} });

export function useToast() {
  return useContext(ToastContext);
}

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);

  const push = useCallback((tone: ToastItem["tone"], title: string, detail?: string) => {
    const id = Date.now() + Math.floor(Math.random() * 1000);
    setItems((prev) => [...prev.slice(-3), { id, tone, title, detail }]);
    window.setTimeout(() => {
      setItems((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  }, []);

  const value = useMemo(() => ({ push }), [push]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="fixed bottom-4 right-4 z-[60] flex flex-col gap-2 w-[320px] max-w-[calc(100vw-2rem)] pointer-events-none">
        {items.map((t) => {
          const Icon = t.tone === "success" ? CheckCircle2 : t.tone === "info" ? Info : AlertTriangle;
          const cls =
            t.tone === "success"
              ? "border-emerald-500/40 bg-[#0b1f1a]/95 text-emerald-200"
              : t.tone === "error"
                ? "border-red-500/40 bg-[#230e13]/95 text-red-200"
                : t.tone === "warning"
                  ? "border-amber-500/40 bg-[#221a09]/95 text-amber-200"
                  : "border-blue-500/40 bg-[#0e192d]/95 text-blue-200";
          return (
            <div
              key={t.id}
              className={`pointer-events-auto rounded-xl border p-3 shadow-xl backdrop-blur text-xs flex items-start gap-2.5 sx-fade-in ${cls}`}
            >
              <Icon className="w-4 h-4 shrink-0 mt-0.5" />
              <div className="min-w-0 flex-1">
                <div className="font-semibold">{t.title}</div>
                {t.detail && <div className="opacity-85 mt-0.5 leading-snug">{t.detail}</div>}
              </div>
              <button
                type="button"
                className="opacity-60 hover:opacity-100"
                onClick={() => setItems((prev) => prev.filter((x) => x.id !== t.id))}
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}
