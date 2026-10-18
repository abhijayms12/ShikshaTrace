import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { CONCEPTS, masteryColor } from "./concepts.js";

export default function MasteryHud({ profile }) {
  const data = CONCEPTS.map((c) => ({
    id: c.id,
    name: c.name,
    mastery: profile.mastery_vector[c.id],
    bottleneck: c.id === profile.bottleneck_concept_id,
  }));

  return (
    <div className="card" id="mastery-hud">
      <h2>15-concept mastery</h2>
      <p className="hint">
        <span className="dot" style={{ background: "#34d399" }} /> ≥ 0.85
        <span className="dot" style={{ background: "#fbbf24" }} /> 0.50 - 0.84
        <span className="dot" style={{ background: "#f87171" }} /> &lt; 0.50
        <span className="bottleneck-tag">outlined = bottleneck</span>
      </p>
      <ResponsiveContainer width="100%" height={460}>
        <BarChart data={data} layout="vertical" margin={{ left: 40, right: 20 }}>
          <XAxis type="number" domain={[0, 1]} stroke="#8b93a7" />
          <YAxis type="category" dataKey="name" width={170} stroke="#8b93a7" tick={{ fontSize: 12 }} />
          <Tooltip
            cursor={{ fill: "rgba(255,255,255,0.05)" }}
            contentStyle={{ background: "#14172a", border: "1px solid #2b3050", borderRadius: 8 }}
            formatter={(v) => v.toFixed(2)}
          />
          <ReferenceLine x={0.85} stroke="#34d399" strokeDasharray="4 4" />
          <Bar dataKey="mastery" radius={[0, 6, 6, 0]} isAnimationActive>
            {data.map((d) => (
              <Cell key={d.id} fill={masteryColor(d.mastery)} stroke={d.bottleneck ? "#fff" : "none"} strokeWidth={2} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
