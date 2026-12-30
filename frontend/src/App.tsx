import { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  Cpu,
  Keyboard,
  LayoutDashboard,
  Lock,
  LogOut,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Radio,
  Settings,
  Shield,
  ShieldAlert,
  Sparkles,
  Sun,
  Users,
  X,
} from "lucide-react";
import {
  api,
  clearSession,
  getDefaultApiUrl,
  getStoredSession,
  saveApiUrl,
  saveSession,
} from "./api";
import { ErrorBanner } from "./components/ui";
import { DEFAULT_POLICY, ShortcutsModal, ToastProvider } from "./components/ux";
import AlertsPage from "./pages/AlertsPage";
import AnalyticsPage from "./pages/AnalyticsPage";
import AnalyzePage from "./pages/AnalyzePage";
import AssistantPage from "./pages/AssistantPage";
import CustomersPage from "./pages/CustomersPage";
import LiveMonitoringPage from "./pages/LiveMonitoringPage";
import OverviewPage from "./pages/OverviewPage";
import SystemModelsPage from "./pages/SystemModelsPage";
import type { RiskPolicy, User } from "./types";

const NAV_ITEMS = [
  { id: "overview", label: "Dashboard", icon: LayoutDashboard, key: "1" },
  { id: "analyze", label: "Transaction Analysis", icon: Shield, key: "2" },
  { id: "live", label: "Live Monitoring", icon: Radio, key: "3" },
  { id: "alerts", label: "Investigation Center", icon: ShieldAlert, key: "4" },
  { id: "customers", label: "User Behaviour", icon: Users, key: "5" },
  { id: "analytics", label: "Fraud Analytics", icon: BarChart3, key: "6" },
  { id: "assistant", label: "AI Assistant", icon: Sparkles, key: "7" },
  { id: "system", label: "Settings & Models", icon: Cpu, key: "8" },
] as const;

function SentinelAppShell() {
  const [dark, setDark] = useState(true);
  const [collapsed, setCollapsed] = useState(false);
  const [showShortcuts, setShowShortcuts] = useState(false);
  const [apiUrl, setApiUrl] = useState(getDefaultApiUrl);
  const [draftApiUrl, setDraftApiUrl] = useState(apiUrl);
  const [showSettings, setShowSettings] = useState(false);

  const initialSession = getStoredSession();
  const [token, setToken] = useState<string | null>(initialSession?.token ?? null);
  const [user, setUser] = useState<User | null>(initialSession?.user ?? null);
  const [activeNav, setActiveNav] = useState<string>("overview");
  const [focusTxId, setFocusTxId] = useState<string | null>(null);
  const [focusCustomerId, setFocusCustomerId] = useState<string | null>(null);
  const [policy, setPolicy] = useState<RiskPolicy>(DEFAULT_POLICY);
  const [apiStatus, setApiStatus] = useState<"checking" | "ok" | "offline" | "unset">("unset");

  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("admin@sentinelai.dev");
  const [password, setPassword] = useState("SentinelAdmin!2026");
  const [loginBusy, setLoginBusy] = useState(false);
  const [loginErr, setLoginErr] = useState<string | null>(null);
  const [regOkMsg, setRegOkMsg] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  const checkHealth = useCallback(async (url: string) => {
    if (!url) {
      setApiStatus("unset");
      return;
    }
    setApiStatus("checking");
    try {
      const h = await api.health(url);
      setApiStatus(h.status === "healthy" ? "ok" : "offline");
    } catch {
      setApiStatus("offline");
    }
  }, []);

  useEffect(() => {
    void checkHealth(apiUrl);
  }, [apiUrl, checkHealth]);

  useEffect(() => {
    if (!token || !apiUrl) return;
    api.getPolicy(apiUrl, token).then(setPolicy).catch(() => {});
  }, [apiUrl, token]);

  // Keyboard shortcuts: 1-8 navigate, B collapse sidebar, / focus search, ? help, Esc close modal
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isInput = target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT" || target.isContentEditable);
      if (e.key === "Escape") {
        setShowSettings(false);
        setShowShortcuts(false);
        return;
      }
      if (isInput) return;
      if (e.key === "?") {
        e.preventDefault();
        setShowShortcuts((v) => !v);
        return;
      }
      if (e.key.toLowerCase() === "b") {
        setCollapsed((v) => !v);
        return;
      }
      if (e.key === "/") {
        const searchEl = document.querySelector<HTMLInputElement>("[data-global-search]");
        if (searchEl) {
          e.preventDefault();
          searchEl.focus();
        }
        return;
      }
      const match = NAV_ITEMS.find((n) => n.key === e.key);
      if (match && token) {
        setActiveNav(match.id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [token]);

  const inspectTx = (txId: string) => {
    setFocusTxId(txId);
    setActiveNav("alerts");
  };

  const selectCustomer = (customerId: string) => {
    setFocusCustomerId(customerId);
    setActiveNav("customers");
  };

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoginBusy(true);
    setLoginErr(null);
    setRegOkMsg(null);
    try {
      if (authMode === "register") {
        if (fullName.trim().length < 2) {
          setLoginErr("Full name must be at least 2 characters.");
          return;
        }
        if (password.length < 8) {
          setLoginErr("Password must be at least 8 characters.");
          return;
        }
        const created = await api.register(apiUrl, email.trim(), fullName.trim(), password);
        setAuthMode("login");
        setRegOkMsg(`Account created for ${created.email} with read-only ${created.role} access. Sign in below.`);
        setFullName("");
        return;
      }
      const res = await api.login(apiUrl, email.trim(), password);
      saveSession(res.access_token, res.user);
      setToken(res.access_token);
      setUser(res.user);
      setActiveNav("overview");
    } catch (ex) {
      setLoginErr(ex instanceof Error ? ex.message : String(ex));
    } finally {
      setLoginBusy(false);
    }
  };

  const handleSaveApi = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = saveApiUrl(draftApiUrl);
    setApiUrl(cleaned);
    setShowSettings(false);
  };

  const statusColor =
    apiStatus === "ok"
      ? "bg-emerald-500"
      : apiStatus === "checking"
        ? "bg-amber-400 animate-pulse"
        : apiStatus === "unset"
          ? "bg-blue-400"
          : "bg-red-500";
  const statusLabel =
    apiStatus === "ok"
      ? "Online"
      : apiStatus === "checking"
        ? "Connecting..."
        : apiStatus === "unset"
          ? "Preview Mode"
          : "Offline";

  return (
    <div className="min-h-screen flex bg-[var(--sx-bg)] text-[var(--sx-text)]">
      {/* Fixed Collapsible Sidebar */}
      <aside
        className={`hidden md:flex shrink-0 flex-col border-r border-[var(--sx-border)] bg-[var(--sx-surface)] p-3 sticky top-0 h-screen transition-all duration-200 ${
          collapsed ? "w-[68px]" : "w-64"
        }`}
      >
        <div className={`flex items-center ${collapsed ? "justify-center" : "justify-between"} px-1.5 pb-4 border-b border-[var(--sx-border)]`}>
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center text-white shrink-0">
              <Shield className="w-4 h-4" />
            </div>
            {!collapsed && (
              <div className="min-w-0">
                <div className="font-semibold text-sm tracking-tight truncate">SentinelAI</div>
                <div className="text-[11px] text-[var(--sx-muted)] truncate">Fraud Security</div>
              </div>
            )}
          </div>
          {!collapsed && (
            <button type="button" className="p-1 rounded-md text-[var(--sx-muted)] hover:bg-[var(--sx-surface-alt)]" title="Collapse sidebar (B)" onClick={() => setCollapsed(true)}>
              <PanelLeftClose className="w-4 h-4" />
            </button>
          )}
        </div>

        <nav className="mt-3 space-y-1 flex-1 overflow-y-auto">
          {NAV_ITEMS.map(({ id, label, icon: Icon, key }) => {
            const active = token && activeNav === id;
            return (
              <button
                key={id}
                type="button"
                disabled={!token}
                title={token ? `${label} (${key})` : `Sign in to open ${label}`}
                onClick={() => {
                  if (token) setActiveNav(id);
                }}
                className={`w-full flex items-center ${collapsed ? "justify-center" : "justify-between"} px-2.5 py-2 rounded-xl text-xs font-medium transition ${
                  !token
                    ? "opacity-45 cursor-not-allowed text-[var(--sx-muted)] border border-transparent"
                    : active
                      ? "bg-blue-600/15 text-blue-500 dark:text-blue-400 border border-blue-500/25 cursor-pointer"
                      : "text-[var(--sx-muted)] hover:bg-[var(--sx-surface-alt)] hover:text-[var(--sx-text)] border border-transparent cursor-pointer"
                }`}
              >
                <span className="flex items-center gap-2.5 min-w-0">
                  <Icon className="w-4 h-4 shrink-0" />
                  {!collapsed && <span className="truncate">{label}</span>}
                </span>
                {!collapsed && <span className="text-[10px] opacity-40 font-mono">{key}</span>}
              </button>
            );
          })}
        </nav>

        <div className="space-y-2.5 pt-3 border-t border-[var(--sx-border)]">
          {collapsed && (
            <button type="button" className="w-full flex justify-center p-2 rounded-lg text-[var(--sx-muted)] hover:bg-[var(--sx-surface-alt)]" title="Expand sidebar (B)" onClick={() => setCollapsed(false)}>
              <PanelLeftOpen className="w-4 h-4" />
            </button>
          )}
          {user && !collapsed && (
            <div className="p-2.5 rounded-xl bg-[var(--sx-surface-alt)] flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-xs font-semibold truncate">{user.full_name}</div>
                <span className="inline-block mt-0.5 px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-300 text-[10px] font-semibold uppercase">
                  {user.role}
                </span>
              </div>
              <button
                type="button"
                className="p-1.5 rounded-lg hover:bg-[var(--sx-border)] text-[var(--sx-muted)] cursor-pointer"
                title="Sign out"
                onClick={() => {
                  clearSession();
                  setToken(null);
                  setUser(null);
                  setActiveNav("overview");
                }}
              >
                <LogOut className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
          {!collapsed && (
            <div className="text-[10.5px] text-[var(--sx-muted)] px-1.5 leading-relaxed flex gap-1.5">
              <Lock className="w-3.5 h-3.5 shrink-0 text-amber-400 mt-0.5" />
              <span>Demo mode — no real bank accounts connected.</span>
            </div>
          )}
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-14 border-b border-[var(--sx-border)] bg-[var(--sx-surface)]/90 backdrop-blur px-4 md:px-6 flex items-center justify-between gap-3 sticky top-0 z-30">
          <div className="flex items-center gap-2 text-xs min-w-0">
            <span className="font-semibold">SentinelAI</span>
            <span className="text-[var(--sx-muted)]">/</span>
            <span className="text-[var(--sx-muted)] truncate">
              {NAV_ITEMS.find((n) => n.id === activeNav)?.label}
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <span className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium border border-amber-500/30 bg-amber-500/10 text-amber-300">
              <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
              Demo Mode
            </span>
            <button
              type="button"
              onClick={() => {
                setDraftApiUrl(apiUrl);
                setShowSettings(true);
              }}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium border border-[var(--sx-border)] bg-[var(--sx-surface-alt)] hover:border-blue-500/50 transition cursor-pointer"
            >
              <span className={`w-1.5 h-1.5 rounded-full ${statusColor}`} />
              <span>{statusLabel}</span>
              <Settings className="w-3 h-3 text-[var(--sx-muted)]" />
            </button>
            <button
              type="button"
              onClick={() => setShowShortcuts(true)}
              className="hidden sm:inline-flex p-1.5 rounded-lg border border-[var(--sx-border)] bg-[var(--sx-surface-alt)] hover:border-blue-500/50 cursor-pointer"
              title="Keyboard shortcuts (?)"
            >
              <Keyboard className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              className="p-1.5 rounded-lg border border-[var(--sx-border)] bg-[var(--sx-surface-alt)] hover:border-blue-500/50 cursor-pointer"
              title="Toggle Dark / Light mode"
            >
              {dark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
            </button>
            {user && (
              <button
                type="button"
                onClick={() => {
                  clearSession();
                  setToken(null);
                  setUser(null);
                  setActiveNav("overview");
                }}
                className="inline-flex md:hidden p-1.5 rounded-lg border border-[var(--sx-border)] bg-[var(--sx-surface-alt)] text-[var(--sx-muted)] cursor-pointer"
                title="Sign out"
              >
                <LogOut className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </header>

        {/* Mobile Nav */}
        {token && (
          <div className="flex md:hidden overflow-x-auto gap-1.5 px-4 py-2 border-b border-[var(--sx-border)] bg-[var(--sx-surface)]">
            {NAV_ITEMS.map(({ id, label }) => (
              <button
                key={id}
                type="button"
                onClick={() => setActiveNav(id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap ${
                  activeNav === id ? "bg-blue-600 text-white" : "bg-[var(--sx-surface-alt)] text-[var(--sx-muted)]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        )}

        <main className="flex-1 p-4 md:p-6 max-w-[1440px] w-full mx-auto">
          {!token || !user ? (
            <div className="max-w-4xl mx-auto grid grid-cols-1 md:grid-cols-12 gap-6 items-center py-6 sx-fade-in">
              <div className="md:col-span-7 space-y-4">
                <span className="inline-block px-2.5 py-1 rounded-full text-[11px] font-semibold bg-blue-500/15 text-blue-400 border border-blue-500/25">
                  FRAUD PROTECTION
                </span>
                <h1 className="text-3xl font-bold tracking-tight leading-tight">
                  Catch Suspicious Payments Before They Slip Through
                </h1>
                <p className="text-sm text-[var(--sx-muted)] leading-relaxed">
                  Monitor live payments automatically, spot unusual spending in seconds, see clear reasons
                  for every alert, and stay in full control before anything is blocked.
                </p>
                <div className="grid grid-cols-2 gap-3 text-xs pt-2">
                  {[
                    ["Real-Time Screening", "Checks every incoming payment automatically."],
                    ["Smart Behavior Checks", "Spots unusual amounts, new devices, and locations."],
                    ["Clear Flag Reasons", "Plain-English explanations for every alert."],
                    ["Human Final Call", "Suspicious payments wait for your approval."],
                  ].map(([t, d]) => (
                    <div key={t} className="sx-card p-3">
                      <div className="font-semibold text-[var(--sx-text)]">{t}</div>
                      <div className="text-[11px] text-[var(--sx-muted)] mt-0.5">{d}</div>
                    </div>
                  ))}
                </div>
              </div>

              <form onSubmit={handleLogin} className="md:col-span-5 sx-card p-6 space-y-4">
                <div className="flex gap-1 p-1 rounded-xl bg-[var(--sx-surface-alt)] border border-[var(--sx-border)] text-xs">
                  <button
                    type="button"
                    onClick={() => {
                      setAuthMode("login");
                      setLoginErr(null);
                    }}
                    className={`flex-1 py-1.5 rounded-lg font-medium transition cursor-pointer ${
                      authMode === "login" ? "bg-blue-600 text-white" : "text-[var(--sx-muted)] hover:text-[var(--sx-text)]"
                    }`}
                  >
                    Sign In
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setAuthMode("register");
                      setLoginErr(null);
                      setRegOkMsg(null);
                      setEmail("");
                      setPassword("");
                    }}
                    className={`flex-1 py-1.5 rounded-lg font-medium transition cursor-pointer ${
                      authMode === "register" ? "bg-blue-600 text-white" : "text-[var(--sx-muted)] hover:text-[var(--sx-text)]"
                    }`}
                  >
                    Create Account
                  </button>
                </div>
                <div>
                  <h2 className="text-base font-semibold">{authMode === "register" ? "Create Viewer Account" : "Sign In"}</h2>
                  <p className="text-[11px] text-[var(--sx-muted)]">
                    {authMode === "register"
                      ? "Self-registered accounts receive read-only Viewer access."
                      : "Choose a demo role below or sign in with your account."}
                  </p>
                </div>
                {regOkMsg && (
                  <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-300">
                    {regOkMsg}
                  </div>
                )}
                {!apiUrl && (
                  <div className="rounded-xl border border-blue-500/30 bg-blue-500/10 px-3 py-2.5 text-[11.5px] leading-relaxed text-blue-700 dark:text-blue-200">
                    <div className="font-semibold">Frontend Preview — Connect API for Live Scoring</div>
                    <p className="mt-0.5 opacity-90">
                      Calibrated XGBoost (<span className="font-mono">0.981 PR-AUC</span>,{" "}
                      <span className="font-mono">0.952 F1</span> on 20k simulated rows). Run locally via Docker or
                      deploy <span className="font-mono">render.yaml</span>, then click{" "}
                      <button
                        type="button"
                        className="underline font-medium cursor-pointer"
                        onClick={() => {
                          setDraftApiUrl(apiUrl);
                          setShowSettings(true);
                        }}
                      >
                        Preview Mode
                      </button>{" "}
                      above to connect.{" "}
                      <a
                        href="https://github.com/ishanpanwar051/sentinel-ai"
                        target="_blank"
                        rel="noreferrer"
                        className="underline font-medium"
                      >
                        GitHub Setup
                      </a>
                    </p>
                  </div>
                )}
                {loginErr && <ErrorBanner message={loginErr} />}
                {authMode === "register" && (
                  <div>
                    <label className="block text-xs text-[var(--sx-muted)] mb-1">Full Name</label>
                    <input className="sx-input" type="text" value={fullName} minLength={2} maxLength={120} onChange={(e) => setFullName(e.target.value)} placeholder="Alex Sharma" required />
                  </div>
                )}
                <div>
                  <label className="block text-xs text-[var(--sx-muted)] mb-1">Email</label>
                  <input className="sx-input" type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@company.com" required />
                </div>
                <div>
                  <label className="block text-xs text-[var(--sx-muted)] mb-1">Password</label>
                  <input className="sx-input" type="password" value={password} minLength={authMode === "register" ? 8 : 1} maxLength={72} onChange={(e) => setPassword(e.target.value)} placeholder={authMode === "register" ? "Minimum 8 characters" : ""} required />
                </div>
                <button type="submit" className="sx-btn-primary w-full" disabled={loginBusy || !apiUrl}>
                  {loginBusy ? (authMode === "register" ? "Creating account..." : "Signing in...") : (authMode === "register" ? "Create Account" : "Sign In")}
                </button>
                {authMode === "login" && (
                  <div className="border-t border-[var(--sx-border)] pt-3 space-y-1.5">
                    <div className="text-[10.5px] font-medium text-[var(--sx-muted)]">Quick-fill Demo Role:</div>
                    <div className="flex gap-1.5">
                      {[
                        ["Admin", "admin@sentinelai.dev", "SentinelAdmin!2026"],
                        ["Analyst", "analyst@sentinelai.dev", "SentinelAnalyst!2026"],
                        ["Viewer", "viewer@sentinelai.dev", "SentinelViewer!2026"],
                      ].map(([label, em, pw]) => (
                        <button
                          key={label}
                          type="button"
                          className="sx-btn-ghost flex-1 text-[11px] !py-1.5"
                          onClick={() => {
                            setEmail(em);
                            setPassword(pw);
                          }}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </form>
            </div>
          ) : (
            <>
              {activeNav === "overview" && (
                <OverviewPage baseUrl={apiUrl} token={token} role={user.role} policy={policy} onNavigate={setActiveNav} onInspectTx={inspectTx} />
              )}
              {activeNav === "analyze" && (
                <AnalyzePage baseUrl={apiUrl} token={token} role={user.role} policy={policy} onInvestigateTx={inspectTx} />
              )}
              {activeNav === "live" && (
                <LiveMonitoringPage baseUrl={apiUrl} token={token} role={user.role} policy={policy} onInspectTx={inspectTx} />
              )}
              {activeNav === "alerts" && (
                <AlertsPage baseUrl={apiUrl} token={token} role={user.role} policy={policy} focusTxId={focusTxId} />
              )}
              {activeNav === "customers" && (
                <CustomersPage baseUrl={apiUrl} token={token} policy={policy} focusCustomerId={focusCustomerId} />
              )}
              {activeNav === "analytics" && (
                <AnalyticsPage baseUrl={apiUrl} token={token} policy={policy} onSelectCustomer={selectCustomer} />
              )}
              {activeNav === "assistant" && (
                <AssistantPage baseUrl={apiUrl} token={token} role={user.role} policy={policy} onInspectTx={inspectTx} onSelectCustomer={selectCustomer} />
              )}
              {activeNav === "system" && (
                <SystemModelsPage baseUrl={apiUrl} token={token} role={user.role} policy={policy} onPolicyChange={setPolicy} />
              )}
            </>
          )}
        </main>
      </div>

      <ShortcutsModal open={showShortcuts} onClose={() => setShowShortcuts(false)} />

      {showSettings && (
        <div className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4" onClick={() => setShowSettings(false)}>
          <form onSubmit={handleSaveApi} className="sx-card w-full max-w-md p-5 space-y-4 sx-fade-in" onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <div className="text-sm font-semibold">Server Connection</div>
              <button type="button" className="p-1 text-[var(--sx-muted)]" onClick={() => setShowSettings(false)}>
                <X className="w-4 h-4" />
              </button>
            </div>
            <input className="sx-input" placeholder="http://127.0.0.1:8001" value={draftApiUrl} onChange={(e) => setDraftApiUrl(e.target.value)} />
            <div className="flex justify-end gap-2">
              <button type="button" className="sx-btn-ghost" onClick={() => setShowSettings(false)}>Cancel</button>
              <button type="submit" className="sx-btn-primary text-xs">Save &amp; Check</button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

export default function App() {
  return (
    <ToastProvider>
      <SentinelAppShell />
    </ToastProvider>
  );
}
