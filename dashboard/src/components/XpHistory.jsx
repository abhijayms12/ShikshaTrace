import { AFFECT_EMOJI } from "./concepts.js";

const STEP = { 1: "✔ correct", 0: "✘ wrong", "-1": "? unverified" };

export default function XpHistory({ history }) {
  const rows = [...history].reverse();
  return (
    <div className="card" id="xp-history">
      <h2>Prompt XP history</h2>
      {rows.length === 0 ? (
        <p className="hint">No prompts yet. Ask the Custom GPT a maths doubt.</p>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Time</th><th>Prompt</th><th>Concept</th><th>Step</th>
                <th>CSI</th><th>LIS</th><th>Level</th><th>Affect</th><th>XP</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((h, i) => (
                <tr key={`${h.timestamp}-${i}`}>
                  <td>{new Date(h.timestamp).toLocaleTimeString()}</td>
                  <td className="prompt">{h.prompt}</td>
                  <td><span className="tag">{h.concept_name}</span></td>
                  <td>{STEP[h.is_step_correct]}</td>
                  <td>{h.csi_score.toFixed(2)}</td>
                  <td>{h.lis_score.toFixed(2)}</td>
                  <td>L{h.prompt_level}</td>
                  <td>{AFFECT_EMOJI[h.affect_state]}</td>
                  <td className="xp">+{h.xp_awarded}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
