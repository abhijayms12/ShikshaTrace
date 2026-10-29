import qMatrix from "../../../data/q_matrix.json";

// Single source of truth: data/q_matrix.json
export const CONCEPTS = qMatrix.concepts;
export const CHAPTERS = [...new Set(CONCEPTS.map((c) => c.chapter))];

// Prompt 3 exact emojis: frustrated ⚠️, confused 🤔, rushed ⏳, confident 🌟
export const AFFECT_EMOJI = {
  frustrated: "⚠️",
  confused: "🤔",
  rushed: "⏳",
  confident: "🌟",
};

export const LEVEL_NAMES = {
  1: "Answer Seeker",
  2: "Step Clarifier",
  3: "Concept Explorer",
  4: "Socratic Master",
};

// Dynamic color fills per Prompt 3:
// Green (#22c55e) for mastery >= 0.85
// Amber (#f59e0b) for 0.50 <= mastery < 0.85
// Red (#ef4444) for mastery < 0.50
export function masteryColor(m) {
  if (m >= 0.85) return "#22c55e";
  if (m >= 0.5) return "#f59e0b";
  return "#ef4444";
}
