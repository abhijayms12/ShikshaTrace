import React, { useState, useEffect, useCallback, useRef } from "react";
import {
  evaluatePrompt,
  evaluateImage,
  fetchTutorReply,
  getStudentProfile,
  resetStudent,
  getAuthStatus,
  getAuthMe,
  getGoogleLoginUrl,
  getAuthToken,
  setAuthToken,
  clearAuthToken,
  logoutUser,
  ApiError,
} from "./api/client.js";
import Overview from "./components/Overview.jsx";
import Icon from "./components/Icons.jsx";
import MasteryHUD from "./components/MasteryHud.jsx";
import PrereqGraph from "./components/PrereqGraph.jsx";
import HistoryTable from "./components/HistoryTable.jsx";
import ChatPanel from "./components/ChatPanel.jsx";
import { CONCEPTS, masteryColor } from "./components/concepts.js";
import mockProfile from "./mockProfile.js";

const DEFAULT_STUDENT_ID = "stu_101";
const POLL_INTERVAL_MS = 3000;

const TABS = [
  { id: "overview", label: "Home", title: "Overview", icon: "home" },
  { id: "mastery", label: "Mastery", title: "Mastery", icon: "chart" },
  { id: "graph", label: "Prerequisites", title: "Prerequisites", icon: "graph" },
  { id: "tutor", label: "Tutor", title: "Tutor", icon: "chat" },
  { id: "history", label: "History", title: "History", icon: "history" },
];

// Open the dashboard with ?demo to see it filled with the sample profile (no backend needed).
const DEMO = new URLSearchParams(window.location.search).has("demo");

// Cold start initial profile matching shared/schemas.py
const COLD_START_PROFILE = {
  student_id: DEFAULT_STUDENT_ID,
  total_xp: 0,
  error_streak: 0,
  mastery_vector: new Array(15).fill(0.5),
  current_level: 1,
  bottleneck_concept_id: null,
  bottleneck_concept_name: null,
  affect_state: "confident",
  history: [],
};

const INITIAL_MESSAGES = [
  {
    role: "assistant",
    content:
      "Namaste! I am your Socratic CBSE Class 10 Maths tutor.\n\nAsk me a math question or share your step-by-step reasoning. I will guide you with targeted questions rather than just handing you the answers.\n\n*Tip: Try asking about quadratic equations, arithmetic progressions, or coordinate geometry!*",
  },
];

function hasProfileChanged(prev, next) {
  if (!prev || !next) return prev !== next;
  if (
    prev.student_id !== next.student_id ||
    prev.total_xp !== next.total_xp ||
    prev.error_streak !== next.error_streak ||
    prev.current_level !== next.current_level ||
    prev.bottleneck_concept_id !== next.bottleneck_concept_id ||
    prev.affect_state !== next.affect_state ||
    (prev.history?.length || 0) !== (next.history?.length || 0)
  ) {
    return true;
  }
  const pm = prev.mastery_vector || [];
  const nm = next.mastery_vector || [];
  if (pm.length !== nm.length) return true;
  for (let i = 0; i < nm.length; i += 1) {
    if (pm[i] !== nm[i]) return true;
  }
  return false;
}

export default function App() {
  const [activeTab, setActiveTab] = useState(() => window.location.hash.slice(1).match(/^(mastery|graph|tutor|history)$/)?.[0] || "overview");
  const [studentId, setStudentId] = useState(
    () => localStorage.getItem("shiksha_student_id") || DEFAULT_STUDENT_ID
  );
  const [profile, setProfile] = useState(DEMO ? mockProfile : COLD_START_PROFILE);
  const [messages, setMessages] = useState(INITIAL_MESSAGES);
  const [lastEvaluation, setLastEvaluation] = useState(null);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [isResetting, setIsResetting] = useState(false);
  const [isBackendOnline, setIsBackendOnline] = useState(true);
  const [errorMessage, setErrorMessage] = useState(null);
  const [authStatus, setAuthStatus] = useState({ oauth_configured: false, oauth_required: false });
  const [authUser, setAuthUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [theme, setTheme] = useState(() => localStorage.getItem("shiksha_theme") || "light");
  const [query, setQuery] = useState("");
  const [showSettings, setShowSettings] = useState(false);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("shiksha_theme", theme);
  }, [theme]);

  // Close the settings popup on an outside click or Escape
  useEffect(() => {
    if (!showSettings) return;
    const close = (e) => {
      if (e.type === "keydown" ? e.key === "Escape" : !e.target.closest(".profile")) setShowSettings(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, [showSettings]);

  // Keep a ref to the latest studentId to prevent stale polling closures
  const studentIdRef = useRef(studentId);
  useEffect(() => {
    studentIdRef.current = studentId;
  }, [studentId]);

  // Handle OAuth callback fragment (#token=... or #auth_error=...) and restore session on load
  useEffect(() => {
    let active = true;

    async function initAuth() {
      const hash = window.location.hash || "";
      if (hash.includes("token=")) {
        const params = new URLSearchParams(hash.slice(1));
        const token = params.get("token");
        if (token) {
          setAuthToken(token);
        }
        window.history.replaceState(null, "", window.location.pathname + window.location.search);
      } else if (hash.includes("auth_error=")) {
        const params = new URLSearchParams(hash.slice(1));
        setErrorMessage(`Google Sign-In failed: ${params.get("auth_error")}`);
        window.history.replaceState(null, "", window.location.pathname + window.location.search);
      }

      const statusData = await getAuthStatus();
      if (!active) return;
      setAuthStatus(statusData);

      if (getAuthToken()) {
        try {
          const me = await getAuthMe();
          if (!active) return;
          if (me?.authenticated && me.student_id) {
            setAuthUser(me);
            setStudentId(me.student_id);
            localStorage.setItem("shiksha_student_id", me.student_id);
          } else {
            clearAuthToken();
            setAuthUser(null);
          }
        } catch {
          clearAuthToken();
          if (active) setAuthUser(null);
        }
      }
      if (active) setAuthLoading(false);
    }

    initAuth();
    return () => {
      active = false;
    };
  }, []);

  const handleLogout = async () => {
    await logoutUser();
    setAuthUser(null);
    setStudentId(DEFAULT_STUDENT_ID);
    localStorage.setItem("shiksha_student_id", DEFAULT_STUDENT_ID);
    setMessages(INITIAL_MESSAGES);
    setLastEvaluation(null);
  };

  // Fetch student profile from FastAPI backend
  const fetchProfile = useCallback(async (id = studentIdRef.current) => {
    try {
      const data = await getStudentProfile(id);
      setProfile((prev) => (hasProfileChanged(prev, data) ? data : prev));
      setIsBackendOnline((prev) => (prev ? prev : true));
      setErrorMessage((prev) => (prev === null ? prev : null));
    } catch (err) {
      setIsBackendOnline((prev) => (prev ? false : prev));
      if (err instanceof ApiError && err.status !== 404) {
        // keep old profile or cold start
      }
    }
  }, []);

  // Poll GET /api/v1/student/{id}/profile every 3 seconds when tab is visible
  useEffect(() => {
    if (DEMO || authLoading) return;
    if (authStatus.oauth_required && !authUser) return;
    fetchProfile(studentId);
    const interval = setInterval(() => {
      if (!document.hidden) {
        fetchProfile(studentIdRef.current);
      }
    }, POLL_INTERVAL_MS);
    const onVisibility = () => {
      if (!document.hidden) {
        fetchProfile(studentIdRef.current);
      }
    };
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      clearInterval(interval);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [studentId, fetchProfile, authLoading, authStatus.oauth_required, authUser]);

  // Update student ID handler
  const handleStudentIdChange = (newId) => {
    setStudentId(newId);
    localStorage.setItem("shiksha_student_id", newId);
    setErrorMessage(null);
  };

  // Reset student session handler
  const handleReset = async () => {
    setIsResetting(true);
    setErrorMessage(null);
    try {
      const resetProfile = await resetStudent(studentId);
      setProfile(resetProfile);
      setLastEvaluation(null);
      setMessages([
        ...INITIAL_MESSAGES,
        {
          role: "assistant",
          content: `Session for **${studentId}** has been reset to cold-start defaults (Mastery 0.50, XP 0). Let's start fresh!`,
        },
      ]);
    } catch (err) {
      setErrorMessage(
        err instanceof ApiError
          ? `Reset failed: ${err.message}`
          : "Failed to reset session. Is backend running at http://localhost:8000?"
      );
    } finally {
      setIsResetting(false);
    }
  };

  // Build a concise rolling chat history summary (previous 2 turns only)
  const buildHistorySummary = (chatMessages) => {
    const prior = chatMessages.slice(0, -1).slice(-2);
    return prior
      .map((m) => `${m.role === "user" ? "Student" : "Tutor"}: ${m.content.slice(0, 160)}`)
      .join("\n");
  };

  // Send message (text and/or math photo) handler
  const handleSendMessage = async (userPrompt, imageDataUrl = null) => {
    const trimmedPrompt = (userPrompt || "").trim();
    if ((!trimmedPrompt && !imageDataUrl) || isEvaluating) return;

    const userMsg = {
      role: "user",
      content: trimmedPrompt || (imageDataUrl ? "Uploaded a photo of my math work." : ""),
      imageUrl: imageDataUrl || null,
      timestamp: new Date().toISOString(),
    };
    const updatedMessages = [...messages, userMsg];
    setMessages(updatedMessages);
    setIsEvaluating(true);
    setErrorMessage(null);

    const historySummary = buildHistorySummary(updatedMessages);

    try {
      const evalResponse = imageDataUrl
        ? await evaluateImage(studentId, imageDataUrl, trimmedPrompt, historySummary)
        : await evaluatePrompt(studentId, trimmedPrompt, historySummary);
      setLastEvaluation(evalResponse);

      if (evalResponse.updated_mastery_vector) {
        setProfile((prev) => ({
          ...(prev || COLD_START_PROFILE),
          student_id: evalResponse.student_id || studentId,
          total_xp: evalResponse.total_xp,
          mastery_vector: evalResponse.updated_mastery_vector,
          bottleneck_concept_id: evalResponse.bottleneck_concept_id,
          bottleneck_concept_name: evalResponse.bottleneck_concept_name,
          current_level: evalResponse.prompt_level,
          affect_state: evalResponse.affect_state,
        }));
      }

      fetchProfile(studentId);

      const effectivePrompt = evalResponse.extracted_text
        ? `${trimmedPrompt ? `${trimmedPrompt}\n` : ""}[From photo]: ${evalResponse.extracted_text}`
        : trimmedPrompt;

      // Synthesize natural student-facing Socratic reply following pedagogical_instruction
      const replyData = await fetchTutorReply({
        current_prompt: effectivePrompt,
        pedagogical_instruction: evalResponse.pedagogical_instruction,
        chat_history_summary: historySummary,
        affect_state: evalResponse.affect_state,
        concept_name: evalResponse.identified_concept_name ?? "",
        prompt_level: evalResponse.prompt_level,
        rl_action_type: evalResponse.rl_action_type,
      });

      const assistantMsg = {
        role: "assistant",
        content: replyData?.reply || evalResponse.pedagogical_instruction,
        timestamp: new Date().toISOString(),
        metadata: {
          concept_id: evalResponse.identified_concept_id ?? evalResponse.concept_id,
          concept_name: evalResponse.identified_concept_name ?? evalResponse.concept_name,
          prompt_level: evalResponse.prompt_level,
          csi_score: evalResponse.csi_score,
          lis_score: evalResponse.lis_score,
          xp_awarded: evalResponse.xp_awarded,
          rl_action_type: evalResponse.rl_action_type,
          bottleneck_concept_name: evalResponse.bottleneck_concept_name,
          pedagogical_instruction: evalResponse.pedagogical_instruction,
          extracted_text: evalResponse.extracted_text || null,
          vision_provider: evalResponse.vision_provider || null,
        },
      };

      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      const errorMsg =
        err instanceof ApiError
          ? err.message
          : "Backend evaluation error. Ensure FastAPI is running on http://localhost:8000.";

      setErrorMessage(errorMsg);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `⚠️ *Error connecting to tutor engine:* ${errorMsg}`,
        },
      ]);
    } finally {
      setIsEvaluating(false);
    }
  };

  const gated = !authLoading && authStatus.oauth_required && !authUser;
  const current = TABS.find((t) => t.id === activeTab) || TABS[0];
  const name = authUser?.name || authUser?.email || studentId;
  const matches = query.trim()
    ? CONCEPTS.filter((c) => `${c.name} ${c.description}`.toLowerCase().replaceAll("_", " ").includes(query.trim().toLowerCase())).slice(0, 5)
    : [];

  if (gated) {
    return (
      <main className="oauth-gate-container">
        <div className="card oauth-gate-card">
          <h2>Sign in to ShikshaTrace</h2>
          <p>
            Sign in with your Google account to track your personal 15-concept CBSE Class 10
            mastery, XP progression, and sync seamlessly with ChatGPT.
          </p>
          {authStatus.oauth_configured ? (
            <a href={getGoogleLoginUrl()} className="btn-google-signin btn-google-large">
              Continue with Google
            </a>
          ) : (
            <p className="oauth-warning">
              Google OAuth credentials are not configured on the backend yet. Set{" "}
              <code>GOOGLE_CLIENT_ID</code> and <code>GOOGLE_CLIENT_SECRET</code> in{" "}
              <code>.env</code>.
            </p>
          )}
        </div>
      </main>
    );
  }

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="logo"><span className="logo-mark" aria-hidden="true" />ShikshaTrace</div>

        <nav aria-label="Dashboard sections" role="tablist">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              className={`nav-item ${activeTab === tab.id ? "active" : ""}`}
              onClick={() => setActiveTab(tab.id)}
              title={tab.label}
            >
              <Icon name={tab.icon} />
              <span>{tab.label}</span>
            </button>
          ))}
        </nav>

        <div className="profile">
          <button
            type="button"
            className="profile-trigger"
            onClick={() => setShowSettings((v) => !v)}
            aria-expanded={showSettings}
            aria-label="Account and session settings"
            title="Account & session settings"
          >
            {authUser?.picture ? (
              <img src={authUser.picture} alt="" className="avatar" referrerPolicy="no-referrer" />
            ) : (
              <span className="avatar">{name.slice(0, 2).toUpperCase()}</span>
            )}
            <span className="profile-name">{name}</span>
          </button>
          <button
            type="button"
            className="icon-btn theme-toggle"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          >
            <Icon name={theme === "dark" ? "sun" : "moon"} size={18} />
          </button>

          {showSettings && (
            <div className="settings-pop">
              <label htmlFor="student-id-input">Student ID</label>
              <input
                id="student-id-input"
                type="text"
                value={studentId}
                maxLength={64}
                readOnly={Boolean(authUser)}
                onChange={(e) => handleStudentIdChange(e.target.value.replace(/[^A-Za-z0-9_-]/g, ""))}
              />
              <button type="button" id="reset-session-btn" className="pill-btn" onClick={handleReset} disabled={isResetting}>
                {isResetting ? "Resetting..." : "Reset session"}
              </button>
              {authUser ? (
                <button type="button" className="pill-btn dark" onClick={handleLogout}>Sign out</button>
              ) : (
                authStatus.oauth_configured && <a className="pill-btn dark" href={getGoogleLoginUrl()}>Sign in with Google</a>
              )}
            </div>
          )}
        </div>
      </aside>

      <div className="content">
        <header className="topbar">
          <h1>{current.title}</h1>

          <button type="button" className="action-pill" onClick={() => setActiveTab("tutor")}>
            <span className="circle"><Icon name="chat" /></span>
            Ask tutor
          </button>

          <div className="info-pill">
            <span><Icon name="bolt" size={18} /><b>{profile?.total_xp ?? 0}</b><small>XP</small></span>
            <span className={isBackendOnline ? "live" : "live off"}>
              <i /><small>{DEMO ? "sample data" : isBackendOnline ? "live" : "backend offline"}</small>
            </span>
          </div>

          <div className="search-pill">
            <span className="circle"><Icon name="search" /></span>
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search a concept..." aria-label="Search concepts" />
            {matches.length > 0 && (
              <ul className="search-results">
                {matches.map((c) => (
                  <li key={c.id}>
                    <button type="button" onClick={() => { setActiveTab("mastery"); setQuery(""); }}>
                      <span>{c.name.replaceAll("_", " ")}</span>
                      <b style={{ color: masteryColor(profile?.mastery_vector?.[c.id] ?? 0.5) }}>
                        {Math.round((profile?.mastery_vector?.[c.id] ?? 0.5) * 100)}%
                      </b>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </header>

        {errorMessage && (
          <aside className="global-error-banner" role="alert">
            <span>{errorMessage}</span>
            <button type="button" className="btn-dismiss" onClick={() => setErrorMessage(null)} aria-label="Dismiss alert">
              &times;
            </button>
          </aside>
        )}

        <main key={activeTab} className="tab-panel-animate" role="tabpanel">
          {activeTab === "overview" && <Overview profile={profile} onSeeHistory={() => setActiveTab("history")} />}
          {activeTab === "mastery" && <MasteryHUD profile={profile} />}
          {activeTab === "graph" && <PrereqGraph profile={profile} />}
          {activeTab === "history" && <HistoryTable history={profile?.history || []} />}
          {activeTab === "tutor" && (
            <ChatPanel messages={messages} onSendMessage={handleSendMessage} isLoading={isEvaluating} lastEvaluation={lastEvaluation} />
          )}
        </main>
      </div>
    </div>
  );
}
