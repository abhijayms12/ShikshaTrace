import React from "react";
import { LEVEL_NAMES } from "./concepts.js";

/**
 * Format ISO timestamp into a readable localized time string.
 */
function formatTime(isoString) {
  if (!isoString) return "-";
  try {
    const d = new Date(isoString);
    if (isNaN(d.getTime())) return isoString;
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  } catch {
    return isoString;
  }
}

/**
 * Responsive turn history table displaying evaluation diagnostics and XP.
 */
const HistoryTable = React.memo(function HistoryTable({ history = [] }) {
  if (!history || history.length === 0) {
    return (
      <div className="card history-card" id="history-section">
        <div className="history-header">
          <h2>Turn History & Diagnostics</h2>
          <span className="badge badge-neutral">0 Turns</span>
        </div>
        <div className="history-empty">
          <p>No interaction history yet for this student.</p>
          <small>Ask the tutor a question to see live evaluation diagnostics, LIS/CSI metrics, and earned XP.</small>
        </div>
      </div>
    );
  }

  // Display most recent turns first
  const reversed = [...history].reverse();

  return (
    <div className="card history-card" id="history-section">
      <div className="history-header">
        <div>
          <h2>Turn History & Diagnostics</h2>
          <p className="history-subtitle">Detailed evaluation breakdown per student turn</p>
        </div>
        <span className="badge badge-accent">{history.length} {history.length === 1 ? "Turn" : "Turns"}</span>
      </div>

      <div className="table-wrapper">
        <table className="history-table" aria-label="Turn History">
          <thead>
            <tr>
              <th>Time</th>
              <th>Raw Prompt Snippet</th>
              <th>Concept Tag</th>
              <th title="Cognitive Specificity Index">CSI</th>
              <th title="Leakage-Inducing Score">LIS</th>
              <th>Level</th>
              <th>XP</th>
            </tr>
          </thead>
          <tbody>
            {reversed.map((entry, idx) => {
              const levelName = LEVEL_NAMES[entry.prompt_level]?.title || `Level ${entry.prompt_level}`;
              const promptSnippet = entry.prompt
                ? entry.prompt.length > 55
                  ? entry.prompt.substring(0, 52) + "..."
                  : entry.prompt
                : "-";

              // Correctness pill styling
              const isCorrectClass =
                entry.is_step_correct === 1
                  ? "status-pill status-correct"
                  : entry.is_step_correct === 0
                  ? "status-pill status-wrong"
                  : "status-pill status-unknown";

              return (
                <tr key={idx} className="history-row">
                  <td className="col-time">{formatTime(entry.timestamp)}</td>
                  <td className="col-prompt" title={entry.prompt}>
                    <div className="prompt-cell">
                      <span className={isCorrectClass} title={`Step correctness: ${entry.is_step_correct}`}>
                        {entry.is_step_correct === 1 ? "✓" : entry.is_step_correct === 0 ? "✗" : "?"}
                      </span>
                      <span className="prompt-text">{promptSnippet}</span>
                    </div>
                  </td>
                  <td className="col-concept">
                    <span className="concept-tag" title={`Concept ID: ${entry.concept_id}`}>
                      {entry.concept_name || `Concept #${entry.concept_id}`}
                    </span>
                  </td>
                  <td className="col-metric">
                    <span className="metric-score" style={{ color: entry.csi_score >= 0.7 ? "#0b0b0b" : "#6b6b6b" }}>
                      {(entry.csi_score ?? 0).toFixed(2)}
                    </span>
                  </td>
                  <td className="col-metric">
                    <span
                      className="metric-score"
                      style={{
                        color:
                          entry.lis_score > 0.85
                            ? "#B91C1C"
                            : entry.lis_score > 0.5
                            ? "#b45309"
                            : "#0b0b0b",
                        fontWeight: entry.lis_score > 0.85 ? "700" : "400",
                      }}
                    >
                      {(entry.lis_score ?? 0).toFixed(2)}
                    </span>
                  </td>
                  <td className="col-level">
                    <span className={`level-badge level-${entry.prompt_level}`} title={levelName}>
                      L{entry.prompt_level}
                    </span>
                  </td>
                  <td className="col-xp">
                    <span className="xp-awarded">+{entry.xp_awarded ?? 0}</span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
});

export default HistoryTable;

