import { CHAPTERS, CONCEPTS, masteryColor } from "./concepts.js";

// Simple SVG graph: one column per chapter, arrows from prerequisite to concept.
const COL_W = 210;
const ROW_H = 78;
const NODE_W = 170;
const NODE_H = 42;

export default function PrereqGraph({ profile }) {
  const pos = {};
  CHAPTERS.forEach((ch, col) => {
    CONCEPTS.filter((c) => c.chapter === ch).forEach((c, row) => {
      pos[c.id] = { x: 20 + col * COL_W, y: 40 + row * ROW_H };
    });
  });
  const blocking = new Set();
  const b = CONCEPTS.find((c) => c.id === profile.bottleneck_concept_id);
  if (b) blocking.add(b.id);

  return (
    <div className="card" id="prereq-graph">
      <h2>Prerequisite graph</h2>
      <p className="hint">Arrows point from a prerequisite to the concept that needs it. The white ring marks the blocking node.</p>
      <svg viewBox={`0 0 ${CHAPTERS.length * COL_W + 20} ${5 * ROW_H + 30}`} className="graph">
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" fill="#5a628a" />
          </marker>
        </defs>
        {CHAPTERS.map((ch, col) => (
          <text key={ch} x={20 + col * COL_W} y={20} className="chapter-label">{ch}</text>
        ))}
        {CONCEPTS.flatMap((c) =>
          c.prerequisites.map((p) => (
            <line
              key={`${p}-${c.id}`}
              x1={pos[p].x + NODE_W / 2} y1={pos[p].y + NODE_H}
              x2={pos[c.id].x + NODE_W / 2} y2={pos[c.id].y}
              stroke="#5a628a" strokeWidth="1.4" markerEnd="url(#arrow)"
            />
          ))
        )}
        {CONCEPTS.map((c) => {
          const m = profile.mastery_vector[c.id];
          return (
            <g key={c.id} transform={`translate(${pos[c.id].x},${pos[c.id].y})`}>
              <rect
                width={NODE_W} height={NODE_H} rx="10" fill="#14172a"
                stroke={blocking.has(c.id) ? "#fff" : masteryColor(m)} strokeWidth={blocking.has(c.id) ? 3 : 1.5}
              />
              <text x="10" y="18" className="node-name">{c.name}</text>
              <text x="10" y="34" className="node-val" fill={masteryColor(m)}>{m.toFixed(2)}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
