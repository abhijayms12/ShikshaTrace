import React from "react";
import { AFFECT_EMOJI, LEVEL_NAMES } from "./concepts.js";

export default function KPICards({
  studentId,
  onStudentIdChange,
  onReset,
  profile,
  isResetting = false,
}) {
  const totalXp = profile?.total_xp ?? 0;
  const currentLevel = profile?.current_level;
  const affect = profile?.affect_state;
  const streak = profile?.error_streak ?? 0;

  // XP progress calculation (progress towards next 100 XP milestone)
  const xpTarget = Math.max(100, Math.ceil((totalXp + 1) / 100) * 100);
  const xpPercent = Math.min(100, Math.round((totalXp / xpTarget) * 100));

  return (
    <section className="kpis-container" aria-label="Key Performance Indicators">
      {/* 1. Student Session & Reset */}
      <div className="card kpi-card session-kpi">
        <div className="kpi-header">
          <span className="label">Student Session</span>
          <span className="sublabel">CBSE Class 10</span>
        </div>
        <div className="session-controls">
          <input
            id="student-id-input"
            type="text"
            value={studentId}
            onChange={(e) => onStudentIdChange(e.target.value.replace(/[^A-Za-z0-9_-]/g, ""))}
            placeholder="e.g. stu_101"
            maxLength={64}
            className="student-input"
            aria-label="Student ID"
          />
          <button
            id="reset-session-btn"
            onClick={onReset}
            disabled={isResetting}
            className="btn-reset"
            title="Reset student mastery vector and XP to cold-start defaults"
          >
            {isResetting ? "Resetting..." : "Reset Session"}
          </button>
        </div>
      </div>

      {/* 2. Total XP Progress Bar */}
      <div className="card kpi-card xp-kpi">
        <div className="kpi-header">
          <span className="label">Total Prompt XP</span>
          <span className="xp-target-label">{totalXp} / {xpTarget} XP</span>
        </div>
        <div className="xp-value-row">
          <span className="xp-number">+{totalXp} <span className="xp-unit">XP</span></span>
          <span className="streak-badge" title="Consecutive verified wrong turns">
            Streak: {streak}
          </span>
        </div>
        <div className="progress-bar-bg" role="progressbar" aria-valuenow={xpPercent} aria-valuemin="0" aria-valuemax="100">
          <div className="progress-bar-fill" style={{ width: `${xpPercent}%` }} />
        </div>
      </div>

      {/* 3. Current Prompt Level Badge */}
      <div className="card kpi-card level-kpi">
        <div className="kpi-header">
          <span className="label">Prompt Level Tier</span>
        </div>
        <div className="kpi-content">
          {currentLevel ? (
            <div className={`level-badge level-${currentLevel}`}>
              <span className="level-num">L{currentLevel}</span>
              <span className="level-desc">{LEVEL_NAMES[currentLevel] || "Step Clarifier"}</span>
            </div>
          ) : (
            <div className="level-badge level-neutral">
              <span className="level-desc">Cold Start (Awaiting First Prompt)</span>
            </div>
          )}
        </div>
      </div>

      {/* 4. Live Affect State Badge */}
      <div className="card kpi-card affect-kpi">
        <div className="kpi-header">
          <span className="label">Affective Emotion</span>
        </div>
        <div className="kpi-content">
          {affect ? (
            <div className={`affect-badge affect-${affect}`}>
              <span className="affect-emoji" role="img" aria-label={affect}>
                {AFFECT_EMOJI[affect] || "🤔"}
              </span>
              <span className="affect-text">{affect.toUpperCase()}</span>
            </div>
          ) : (
            <div className="affect-badge affect-neutral">
              <span className="affect-emoji">⏳</span>
              <span className="affect-text">INITIALIZING</span>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
