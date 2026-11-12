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

// Dynamic high-contrast color fills for light mode:
// Green (#16a34a) for mastery >= 0.85
// Amber (#d97706) for 0.50 <= mastery < 0.85
// Red (#dc2626) for mastery < 0.50
export function masteryColor(m) {
  if (m >= 0.85) return "#16a34a";
  if (m >= 0.5) return "#d97706";
  return "#dc2626";
}
