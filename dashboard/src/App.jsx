import React, { useState, useEffect, useCallback, useRef } from "react";
import { evaluatePrompt, getStudentProfile, resetStudent, ApiError } from "./api/client.js";
import KPICards from "./components/KPICards.jsx";
import MasteryHUD from "./components/MasteryHUD.jsx";
import PrereqGraph from "./components/PrereqGraph.jsx";
import HistoryTable from "./components/HistoryTable.jsx";
import ChatPanel from "./components/ChatPanel.jsx";

const DEFAULT_STUDENT_ID = "stu_101";
const POLL_INTERVAL_MS = 3000;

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
      "Namaste! I am your Socratic CBSE Class 10 Maths tutor.\n\nAsk me a math question or share your step-by-step reasoning. I will guide you with targeted questions rather than just handing you the answers.\n\n*Tip: Try asking about quadratic equations, triangles, or arithmetic progressions!*",
  },
];

export default function App() {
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

  // Keep a ref to the latest studentId to prevent stale polling closures
  const studentIdRef = useRef(studentId);
  useEffect(() => {
    studentIdRef.current = studentId;
  }, [studentId]);

  // Fetch student profile from FastAPI backend
  const fetchProfile = useCallback(async (id = studentIdRef.current) => {
    try {
      const data = await getStudentProfile(id);
      setProfile(data);
      setIsBackendOnline(true);
      setErrorMessage(null);
    } catch (err) {
      setIsBackendOnline(false);
      // Only set error message if it's not a normal cold start or background poll failure
      if (err instanceof ApiError && err.status !== 404) {
        // keep old profile or cold start
      }
    }
  }, []);

  // Poll GET /api/v1/student/{id}/profile every 3 seconds
  useEffect(() => {
    fetchProfile(studentId);
    const interval = setInterval(() => {
      fetchProfile(studentIdRef.current);
    }, POLL_INTERVAL_MS);

    return () => clearInterval(interval);
  }, [studentId, fetchProfile]);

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

  // Build a concise rolling chat history summary for the pipeline
  const buildHistorySummary = (chatMessages) => {
    return chatMessages
      .slice(-6)
      .map((m) => `${m.role === "user" ? "Student" : "Tutor"}: ${m.content}`)
      .join("\n");
  };

  // Send message / evaluate prompt handler
  const handleSendMessage = async (userPrompt) => {
    if (!userPrompt || isEvaluating) return;

    // Append user message immediately
    const userMsg = {
      role: "user",
      content: userPrompt,
      timestamp: new Date().toISOString(),
    };
    const updatedMessages = [...messages, userMsg];
    setMessages(updatedMessages);
    setIsEvaluating(true);
    setErrorMessage(null);

    const historySummary = buildHistorySummary(updatedMessages);

    try {
      const evalResponse = await evaluatePrompt(studentId, userPrompt, historySummary);
      setLastEvaluation(evalResponse);

      // Append assistant response
      const assistantMsg = {
        role: "assistant",
        content: evalResponse.pedagogical_instruction,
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
        },
      };

      setMessages((prev) => [...prev, assistantMsg]);

      // Immediate profile update from response data or fetch
      if (evalResponse.updated_mastery_vector) {
        setProfile((prev) => ({
          ...(prev || COLD_START_PROFILE),
          student_id: evalResponse.student_id,
          total_xp: evalResponse.total_xp,
          mastery_vector: evalResponse.updated_mastery_vector,
          bottleneck_concept_id: evalResponse.bottleneck_concept_id,
          bottleneck_concept_name: evalResponse.bottleneck_concept_name,
          current_level: evalResponse.prompt_level,
          affect_state: evalResponse.affect_state,
        }));
      }

      // Re-fetch profile to ensure history log synchronization
      fetchProfile(studentId);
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
      {/* Top Navigation Bar */}
      <header className="app-topbar">
        <div className="branding">
          <div className="logo-badge">ST</div>
          <div>
            <h1 className="brand-title">ShikshaTrace</h1>
            <p className="brand-subtitle">
              Socratic CBSE Class 10 Math Reasoning &amp; Knowledge Tracing Platform
            </p>
          </div>
        </div>

        <div className="topbar-status">
          <div className={`status-pill ${isBackendOnline ? "status-online" : "status-offline"}`}>
            <span className="dot" />
            <span>{isBackendOnline ? "Backend Live (3s polling)" : "Backend Offline"}</span>
          </div>
          <div className="student-badge">
            <span className="label">Active:</span>
            <span className="value">{studentId}</span>
          </div>
        </div>
      </header>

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

      {/* Split-Screen 2-Column Interface */}
      <main className="split-screen-layout">
        {/* Left Column: Socratic Chat Panel */}
        <section className="column-left" aria-label="Socratic Chat Interface">
          <ChatPanel
            messages={messages}
            onSendMessage={handleSendMessage}
            isLoading={isEvaluating}
            lastEvaluation={lastEvaluation}
          />
        </section>

        {/* Right Column: Mastery HUD, KPI Cards & Diagnostics */}
        <section className="column-right" aria-label="Live Analytics & Knowledge State">
          <KPICards
            studentId={studentId}
            onStudentIdChange={handleStudentIdChange}
            onReset={handleReset}
            profile={profile}
            isResetting={isResetting}
          />

          <MasteryHUD profile={profile} />

          <PrereqGraph profile={profile} />

          <HistoryTable history={profile?.history || []} />
        </section>
      </main>
    </div>
  );
}
