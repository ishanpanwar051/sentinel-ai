import { useState } from "react";
import { Bot, Loader2, Send, Sparkles } from "lucide-react";
import { api } from "../api";
import { FiveTierBadge, formatMoney, MarkdownText } from "../components/ux";
import type { AssistantChatResponse, RiskPolicy } from "../types";

interface ChatMessage {
  id: number;
  sender: "user" | "assistant";
  text: string;
  meta?: AssistantChatResponse;
}

const SUGGESTIONS = [
  "Summarize open alerts and current status",
  "Why was the latest high-risk transaction flagged?",
  "Show similar suspicious transactions",
  "Which customers have the highest risk?",
];

export default function AssistantPage({
  baseUrl,
  token,
  role,
  policy,
  onInspectTx,
  onSelectCustomer,
}: {
  baseUrl: string;
  token: string;
  role: string;
  policy: RiskPolicy;
  onInspectTx: (txId: string) => void;
  onSelectCustomer: (customerId: string) => void;
}) {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 1,
      sender: "assistant",
      text: "Ask me about any payment, suspicious pattern, or high-risk customer in your database. I only use real stored records and never block payments automatically.",
    },
  ]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);

  const canChat = role === "admin" || role === "analyst";

  const sendMessage = async (textOverride?: string) => {
    const q = (textOverride ?? input).trim();
    if (!q || busy || !canChat) return;
    setInput("");
    setMessages((prev) => [...prev, { id: Date.now(), sender: "user", text: q }]);
    setBusy(true);
    try {
      const res = await api.assistantChat(baseUrl, token, q);
      setMessages((prev) => [
        ...prev,
        { id: Date.now() + 1, sender: "assistant", text: res.reply, meta: res },
      ]);
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          sender: "assistant",
          text: `Could not complete lookup: ${e instanceof Error ? e.message : String(e)}`,
        },
      ]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4 sx-fade-in">
      <div>
        <h1 className="text-xl font-semibold tracking-tight flex items-center gap-2">
          <Sparkles className="w-5 h-5 text-blue-400" />
          AI Investigation Assistant
        </h1>
        <p className="text-xs text-[var(--sx-muted)] mt-0.5">
          Connected directly to your live database of transactions, alerts, and customer profiles.
        </p>
      </div>

      {!canChat && (
        <div className="sx-card p-4 text-xs text-amber-300 border-amber-500/30 bg-amber-500/10">
          Viewer role is read-only. Sign in as <strong>Analyst</strong> or <strong>Admin</strong> to chat with the investigation assistant.
        </div>
      )}

      <div className="flex flex-wrap gap-2">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            type="button"
            disabled={!canChat || busy}
            onClick={() => void sendMessage(s)}
            className="px-3 py-1.5 rounded-full text-xs border border-[var(--sx-border)] bg-[var(--sx-surface)] hover:border-blue-500/50 transition cursor-pointer disabled:opacity-50"
          >
            {s}
          </button>
        ))}
      </div>

      <div className="sx-card flex flex-col h-[540px] overflow-hidden">
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {messages.map((m) => (
            <div key={m.id} className={`flex ${m.sender === "user" ? "justify-end" : "justify-start"}`}>
              <div
                className={`max-w-[85%] rounded-2xl px-4 py-3 text-xs leading-relaxed space-y-2.5 ${
                  m.sender === "user"
                    ? "bg-blue-600 text-white"
                    : "bg-[var(--sx-surface-alt)] border border-[var(--sx-border)] text-[var(--sx-text)]"
                }`}
              >
                {m.sender === "assistant" && (
                  <div className="flex items-center gap-1.5 text-[10.5px] font-semibold text-blue-400">
                    <Bot className="w-3.5 h-3.5" /> Investigation Assistant
                  </div>
                )}
                <MarkdownText text={m.text} />

                {m.meta?.matches && m.meta.matches.length > 0 && (
                  <div className="space-y-1.5 pt-2 border-t border-[var(--sx-border)]">
                    {m.meta.matches.map((row, idx) => (
                      <div
                        key={idx}
                        className="rounded-xl bg-[var(--sx-surface)] border border-[var(--sx-border)] p-2.5 flex flex-wrap items-center justify-between gap-2"
                      >
                        <div className="min-w-0">
                          {row.transaction_id ? (
                            <button
                              type="button"
                              className="font-mono text-blue-400 hover:underline font-medium"
                              onClick={() => onInspectTx(String(row.transaction_id))}
                            >
                              {String(row.transaction_id)}
                            </button>
                          ) : (
                            <button
                              type="button"
                              className="font-mono text-blue-400 hover:underline font-medium"
                              onClick={() => onSelectCustomer(String(row.customer_id))}
                            >
                              {String(row.customer_id)}
                            </button>
                          )}
                          <div className="text-[11px] text-[var(--sx-muted)]">
                            {row.customer_id && row.transaction_id ? `${String(row.customer_id)} · ` : ""}
                            {row.amount !== undefined ? `${formatMoney(Number(row.amount), policy.currency_symbol)} · ` : ""}
                            {row.total_amount !== undefined ? `${formatMoney(Number(row.total_amount), policy.currency_symbol)} · ` : ""}
                            {row.location ? `${String(row.location)}` : ""}
                            {row.matched_on ? ` · ${Array.isArray(row.matched_on) ? row.matched_on.join(", ") : ""}` : ""}
                          </div>
                        </div>
                        <FiveTierBadge
                          score={Number(row.risk_score ?? row.avg_risk_score ?? 0)}
                          policy={policy}
                        />
                      </div>
                    ))}
                  </div>
                )}

                {m.meta?.citations && m.meta.citations.length > 0 && (
                  <div className="text-[10px] text-[var(--sx-muted)] pt-1">
                    Sources: {m.meta.citations.join(" · ")} · No automatic blocking
                  </div>
                )}
              </div>
            </div>
          ))}
          {busy && (
            <div className="flex items-center gap-2 text-xs text-[var(--sx-muted)]">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-blue-400" />
              Checking database records...
            </div>
          )}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void sendMessage();
          }}
          className="p-3 border-t border-[var(--sx-border)] flex items-center gap-2 bg-[var(--sx-surface)]"
        >
          <input
            className="sx-input flex-1"
            placeholder='Ask e.g. "Why was TXN-LIVE-091038-FRD flagged?"'
            value={input}
            disabled={!canChat || busy}
            onChange={(e) => setInput(e.target.value)}
          />
          <button type="submit" className="sx-btn-primary flex items-center gap-1.5 text-xs" disabled={!canChat || busy || !input.trim()}>
            <Send className="w-3.5 h-3.5" /> Ask
          </button>
        </form>
      </div>
    </div>
  );
}
