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
import KPICards from "./components/KPICards.jsx";
import MasteryHUD from "./components/MasteryHUD.jsx";
import PrereqGraph from "./components/PrereqGraph.jsx";
import HistoryTable from "./components/HistoryTable.jsx";
import ChatPanel from "./components/ChatPanel.jsx";

const DEFAULT_STUDENT_ID = "stu_101";
const POLL_INTERVAL_MS = 3000;

const TABS = [
  { id: "tutor", label: "Socratic Tutor & Telemetry", icon: "💬" },
  { id: "mastery", label: "15-Concept Mastery HUD", icon: "📊" },
  { id: "graph", label: "Prerequisite Knowledge Graph", icon: "🕸️" },
];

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

export default function App() {
  const [activeTab, setActiveTab] = useState("tutor");
  const [studentId, setStudentId] = useState(
    () => localStorage.getItem("shiksha_student_id") || DEFAULT_STUDENT_ID
  );
  const [profile, setProfile] = useState(COLD_START_PROFILE);
  const [messages, setMessages] = useState(INITIAL_MESSAGES);
  const [lastEvaluation, setLastEvaluation] = useState(null);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [isResetting, setIsResetting] = useState(false);
  const [isBackendOnline, setIsBackendOnline] = useState(true);
  const [errorMessage, setErrorMessage] = useState(null);
  const [authStatus, setAuthStatus] = useState({ oauth_configured: false, oauth_required: false });
  const [authUser, setAuthUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [copiedId, setCopiedId] = useState(false);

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

  const handleCopyStudentId = () => {
    if (!authUser?.student_id) return;
    navigator.clipboard?.writeText(authUser.student_id);
    setCopiedId(true);
    setTimeout(() => setCopiedId(false), 1800);
  };

  // Fetch student profile from FastAPI backend
  const fetchProfile = useCallback(async (id = studentIdRef.current) => {
    try {
      const data = await getStudentProfile(id);
      setProfile(data);
      setIsBackendOnline(true);
      setErrorMessage(null);
    } catch (err) {
      setIsBackendOnline(false);
      if (err instanceof ApiError && err.status !== 404) {
        // keep old profile or cold start
      }
    }
  }, []);

  // Poll GET /api/v1/student/{id}/profile every 3 seconds
  useEffect(() => {
    if (authLoading) return;
    if (authStatus.oauth_required && !authUser) return;
    fetchProfile(studentId);
    const interval = setInterval(() => {
      fetchProfile(studentIdRef.current);
    }, POLL_INTERVAL_MS);

    return () => clearInterval(interval);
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

  return (
    <div className="shiksha-app">
      {/* Centered Forest-Canopy Hero Header (no ST logo, no Active Student badge) */}
      <header className="app-topbar">
        <div className="topbar-left-spacer" />

        <div className="branding-center">
          <h1 className="brand-title">ShikshaTrace</h1>
          <p className="brand-subtitle">
            Socratic CBSE Class 10 Math Reasoning &amp; Knowledge Tracing Platform
          </p>
        </div>

        <div className="topbar-status">
          {!isBackendOnline && (
            <div className="status-pill status-offline" role="status">
              <span className="dot" />
              <span>Backend Offline</span>
            </div>
          )}
          {authUser ? (
            <div className="auth-user-pill">
              {authUser.picture && (
                <img
                  src={authUser.picture}
                  alt={authUser.name || "User"}
                  className="auth-avatar"
                  referrerPolicy="no-referrer"
                />
              )}
              <div className="auth-user-meta">
                <span className="auth-user-name">{authUser.name || authUser.email}</span>
                <button
                  type="button"
                  className="auth-sync-id"
                  onClick={handleCopyStudentId}
                  title="Copy your Student ID to sync with ChatGPT MCP"
                >
                  {copiedId ? "Copied ID!" : `ID: ${authUser.student_id}`}
                </button>
              </div>
              <button type="button" className="btn-auth-logout" onClick={handleLogout}>
                Sign out
              </button>
            </div>
          ) : (
            authStatus.oauth_configured && (
              <a href={getGoogleLoginUrl()} className="btn-google-signin">
                Sign in with Google
              </a>
            )
          )}
        </div>
      </header>

      {/* Mandatory OAuth Gate (shown only when OAUTH_REQUIRED=true and not signed in) */}
      {!authLoading && authStatus.oauth_required && !authUser ? (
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
      ) : (
      <>

      {/* Smooth Animated Tab Navigation Bar */}
      <nav className="tabs-nav" aria-label="Dashboard Sections" role="tablist">
        {TABS.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={`tab-btn ${isActive ? "tab-active" : ""}`}
              onClick={() => setActiveTab(tab.id)}
            >
              <span className="tab-icon" aria-hidden="true">{tab.icon}</span>
              <span>{tab.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Global Connection / System Error Banner */}
      {errorMessage && (
        <aside className="global-error-banner" role="alert">
          <div className="error-content">
            <span className="error-icon">⚠️</span>
            <span>{errorMessage}</span>
          </div>
          <button
            type="button"
            className="btn-dismiss"
            onClick={() => setErrorMessage(null)}
            aria-label="Dismiss alert"
          >
            &times;
          </button>
        </aside>
      )}

      {/* Tab Content Area with Smooth Keyed Entrance Animation */}
      <main key={activeTab} className="tab-panel-animate" role="tabpanel">
        {activeTab === "tutor" && (
          <div className="split-screen-layout">
            {/* Left Column: Socratic Chat Panel */}
            <section className="column-left" aria-label="Socratic Chat Interface">
              <ChatPanel
                messages={messages}
                onSendMessage={handleSendMessage}
                isLoading={isEvaluating}
                lastEvaluation={lastEvaluation}
              />
            </section>

            {/* Right Column: KPI Cards & Turn History */}
            <section className="column-right" aria-label="Live Telemetry & Turn History">
              <KPICards
                studentId={studentId}
                onStudentIdChange={handleStudentIdChange}
                onReset={handleReset}
                profile={profile}
                isResetting={isResetting}
                isAuthenticated={Boolean(authUser)}
              />
              <HistoryTable history={profile?.history || []} />
            </section>
          </div>
        )}

        {activeTab === "mastery" && (
          <section className="full-tab-layout" aria-label="15-Concept Mastery HUD">
            <MasteryHUD profile={profile} />
          </section>
        )}

        {activeTab === "graph" && (
          <section className="full-tab-layout" aria-label="Prerequisite Knowledge Graph">
            <PrereqGraph profile={profile} />
          </section>
        )}
      </main>
      </>
      )}
    </div>
  );
}
