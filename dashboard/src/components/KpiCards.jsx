import React from "react";
import { AFFECT_EMOJI, LEVEL_NAMES } from "./concepts.js";

export default function KPICards({
  studentId,
  onStudentIdChange,
  onReset,
  profile,
  isResetting = false,
  isAuthenticated = false,
}) {
  const totalXp = profile?.total_xp ?? 0;
  const currentLevel = profile?.current_level;
  const affect = profile?.affect_state;
  const streak = profile?.error_streak ?? 0;

  // XP progress calculation (progress towards next 100 XP milestone)
  const xpTarget = Math.max(100, Math.ceil((totalXp + 1) / 100) * 100);
  const xpPercent = Math.min(100, Math.round((totalXp / xpTarget) * 100));

  return (
    <section className="kpi-wrapper" aria-label="Session Controls & Key Performance Indicators">
      {/* Compact Session Bar */}
      <div className="card session-strip">
        <div className="session-strip-left">
          <span className="strip-label">Student Session</span>
          <span className="strip-sub">CBSE Class 10</span>
        </div>
        <div className="session-controls">
          <input
            id="student-id-input"
            type="text"
            value={studentId}
            onChange={(e) => onStudentIdChange(e.target.value.replace(/[^A-Za-z0-9_-]/g, ""))}
            placeholder="e.g. stu_101"
            maxLength={64}
            readOnly={isAuthenticated}
            className={`student-input ${isAuthenticated ? "student-input-locked" : ""}`}
            title={isAuthenticated ? "Locked to your signed-in Google account" : "Student ID"}
            aria-label="Student ID"
          />
          <span className="streak-badge" title="Consecutive verified wrong turns">
            Error Streak: <strong>{streak}</strong>
          </span>
          <button
            id="reset-session-btn"
            type="button"
            onClick={onReset}
            disabled={isResetting}
            className="btn-reset"
            title="Reset student mastery vector and XP to cold-start defaults"
          >
            {isResetting ? "Resetting..." : "Reset Session"}
          </button>
        </div>
      </div>

      {/* Three Centered Hero KPI Cards */}
      <div className="kpis-container">
        {/* 1. Total Prompt XP */}
        <div className="card kpi-card xp-kpi">
          <span className="kpi-title">Total Prompt XP</span>
          <div className="kpi-hero">
            <span className="kpi-huge-number">+{totalXp}</span>
            <span className="kpi-huge-unit">XP</span>
          </div>
          <div className="kpi-footer">
            <div
              className="progress-bar-bg"
              role="progressbar"
              aria-valuenow={xpPercent}
              aria-valuemin="0"
              aria-valuemax="100"
            >
              <div className="progress-bar-fill" style={{ width: `${xpPercent}%` }} />
            </div>
            <span className="xp-target-label">
              {totalXp} / {xpTarget} XP milestone
            </span>
          </div>
        </div>

        {/* 2. Prompt Level Tier */}
        <div className="card kpi-card level-kpi">
          <span className="kpi-title">Prompt Level Tier</span>
          <div className="kpi-hero">
            <span className={`kpi-huge-number ${currentLevel ? `level-text-${currentLevel}` : "level-text-neutral"}`}>
              {currentLevel ? `L${currentLevel}` : "L1"}
            </span>
          </div>
          <div className="kpi-footer">
            <span className={`level-pill ${currentLevel ? `level-${currentLevel}` : "level-neutral"}`}>
              {currentLevel ? LEVEL_NAMES[currentLevel] || "Step Clarifier" : "Cold Start"}
            </span>
          </div>
        </div>

        {/* 3. Affective Emotion */}
        <div className="card kpi-card affect-kpi">
          <span className="kpi-title">Affective Emotion</span>
          <div className="kpi-hero">
            <span className="kpi-huge-emoji" role="img" aria-label={affect || "confident"}>
              {affect ? AFFECT_EMOJI[affect] || "🤔" : "🌟"}
            </span>
          </div>
          <div className="kpi-footer">
            <span className={`affect-pill affect-${affect || "confident"}`}>
              {(affect || "CONFIDENT").toUpperCase()}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
