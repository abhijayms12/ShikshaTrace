import { AFFECT_EMOJI } from "./concepts.js";

const LEVELS = { 1: "Answer Seeker", 2: "Step Clarifier", 3: "Concept Explorer", 4: "Socratic Master" };

export default function KpiCards({ profile }) {
  const level = profile.current_level;
  const affect = profile.affect_state;
  return (
    <section className="kpis" aria-label="Key figures">
      <div className="card kpi">
        <span className="label">Student</span>
        <strong>{profile.student_id}</strong>
      </div>
      <div className="card kpi">
        <span className="label">Total XP</span>
        <strong className="xp">{profile.total_xp}</strong>
      </div>
      <div className="card kpi">
        <span className="label">Prompt tier</span>
        <strong>{level ? `L${level} · ${LEVELS[level]}` : "No prompts yet"}</strong>
      </div>
      <div className="card kpi">
        <span className="label">Affect</span>
        <strong>{affect ? `${AFFECT_EMOJI[affect]} ${affect}` : "-"}</strong>
      </div>
    </section>
  );
}
