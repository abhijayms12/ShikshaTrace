import React from "react";
import { CHAPTERS, CONCEPTS, masteryColor } from "./concepts.js";

// Layout constants for the 3-column SVG dependency graph
const COL_W = 210;
const ROW_H = 76;
const NODE_W = 180;
const NODE_H = 44;

export default function PrereqGraph({ profile }) {
  const masteryVector = profile?.mastery_vector || new Array(15).fill(0.5);
  const bottleneckId = profile?.bottleneck_concept_id;

  // Calculate grid positions for each concept grouped by chapter
  const pos = {};
  CHAPTERS.forEach((ch, col) => {
    CONCEPTS.filter((c) => c.chapter === ch).forEach((c, row) => {
      pos[c.id] = { x: 20 + col * COL_W, y: 44 + row * ROW_H };
    });
  });

  const isBlocking = (conceptId) => conceptId === bottleneckId;

  return (
    <div className="card prereq-card" id="prereq-graph">
      <div className="hud-header">
        <div>
          <h2>Prerequisite Knowledge Graph</h2>
          <p className="card-subtitle">
            CBSE 3-Chapter Concept Dependencies. Directed arrows indicate prerequisites; glowing white halo highlights the diagnosed bottleneck (c*).
          </p>
        </div>
        {profile?.bottleneck_concept_name && (
          <div className="bottleneck-pill">
            <span className="dot" />
            <span>Bottleneck: <strong>{profile.bottleneck_concept_name}</strong></span>
          </div>
        )}
      </div>

      <div className="graph-container">
        <svg
          viewBox={`0 0 ${CHAPTERS.length * COL_W + 30} ${5 * ROW_H + 40}`}
          className="graph-svg"
          aria-label="Prerequisite concept dependency graph"
        >
          <defs>
            <marker
              id="arrow"
              viewBox="0 0 10 10"
              refX="9"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto"
            >
              <path d="M0,1 L8,5 L0,9 z" fill="#64748b" />
            </marker>
            <filter id="halo" x="-20%" y="-20%" width="140%" height="140%">
              <feDropShadow dx="0" dy="0" stdDeviation="4" floodColor="#ffffff" floodOpacity="0.8" />
            </filter>
          </defs>

          {/* Chapter Column Headers */}
          {CHAPTERS.map((ch, col) => {
            const shortName = ch.replace("Chapter ", "Ch ");
            return (
              <text key={ch} x={20 + col * COL_W} y={24} className="chapter-label">
                {shortName}
              </text>
            );
          })}

          {/* Directed Prerequisite Edges */}
          {CONCEPTS.flatMap((c) =>
            (c.prerequisites || []).map((p) => {
              const src = pos[p];
              const dst = pos[c.id];
              if (!src || !dst) return null;

              return (
                <line
                  key={`${p}->${c.id}`}
                  x1={src.x + NODE_W / 2}
                  y1={src.y + NODE_H}
                  x2={dst.x + NODE_W / 2}
                  y2={dst.y}
                  stroke="#475569"
                  strokeWidth="1.6"
                  strokeDasharray={p === bottleneckId ? "4,3" : "none"}
                  markerEnd="url(#arrow)"
                />
              );
            })
          )}

          {/* Concept Nodes */}
          {CONCEPTS.map((c) => {
            const nodePos = pos[c.id];
            if (!nodePos) return null;
            const m = masteryVector[c.id] ?? 0.5;
            const blocking = isBlocking(c.id);
            const color = masteryColor(m);

            return (
              <g
                key={c.id}
                transform={`translate(${nodePos.x},${nodePos.y})`}
                className={`graph-node ${blocking ? "node-blocking" : ""}`}
              >
                <rect
                  width={NODE_W}
                  height={NODE_H}
                  rx="8"
                  fill="#121629"
                  stroke={blocking ? "#ffffff" : color}
                  strokeWidth={blocking ? 3 : 1.5}
                  filter={blocking ? "url(#halo)" : undefined}
                />
                <text x="10" y="20" className="node-name">
                  {c.id}. {c.name}
                </text>
                <text x="10" y="36" className="node-val" fill={color}>
                  Mastery: {m.toFixed(2)}
                </text>
                {blocking && (
                  <text x={NODE_W - 12} y="36" textAnchor="end" className="node-badge" fill="#fbbf24">
                    [c*]
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
