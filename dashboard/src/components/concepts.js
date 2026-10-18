import qMatrix from "../../../data/q_matrix.json";

// Single source of truth: data/q_matrix.json (owned by Member 3).
export const CONCEPTS = qMatrix.concepts;
export const CHAPTERS = [...new Set(CONCEPTS.map((c) => c.chapter))];

export const AFFECT_EMOJI = { frustrated: "😤", confused: "🤔", rushed: "⏱️", confident: "😎" };

export function masteryColor(m) {
  if (m >= 0.85) return "#34d399"; // green
  if (m >= 0.5) return "#fbbf24"; // amber
  return "#f87171"; // red
}
