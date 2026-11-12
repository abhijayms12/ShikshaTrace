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

// Dynamic color fills aligned with Forest Green & Sand Beige palette:
// Forest Emerald (#1F6E43) for mastery >= 0.85
// Warm Ochre (#C27803) for 0.50 <= mastery < 0.85
// Terracotta Red (#B91C1C) for mastery < 0.50
export function masteryColor(m) {
  if (m >= 0.85) return "#1F6E43";
  if (m >= 0.5) return "#C27803";
  return "#B91C1C";
}
