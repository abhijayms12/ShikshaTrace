import React from "react";
import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CONCEPTS, masteryColor } from "./concepts.js";

export default function MasteryHUD({ profile }) {
  const masteryVector = profile?.mastery_vector || new Array(15).fill(0.5);
  const bottleneckId = profile?.bottleneck_concept_id;
  const bottleneckName = profile?.bottleneck_concept_name;

  const data = CONCEPTS.map((c) => {
    const val = typeof masteryVector[c.id] === "number" ? masteryVector[c.id] : 0.5;
    const isBottleneck = c.id === bottleneckId;
    return {
      id: c.id,
      name: c.name,
      chapter: c.chapter,
      mastery: val,
      isBottleneck,
      displayName: isBottleneck ? `★ ${c.name}` : c.name,
    };
  });

  const bottleneckConcept = CONCEPTS.find((c) => c.id === bottleneckId);

  return (
    <div className="card mastery-hud-card" id="mastery-hud">
      <div className="hud-header">
        <div>
          <h2>15-Concept Mastery HUD</h2>
          <p className="hud-subtitle">
            GlassKT Knowledge Tracing Vector across CBSE Class 10 Micro-Concepts
          </p>
        </div>

        {/* Legend */}
        <div className="hud-legend">
          <span className="legend-item">
            <span className="legend-dot" style={{ background: "#10B981" }} />
            <span>&ge; 0.85 Mastered</span>
          </span>
          <span className="legend-item">
            <span className="legend-dot" style={{ background: "#D97706" }} />
            <span>0.50 - 0.84 Reinforce</span>
          </span>
          <span className="legend-item">
            <span className="legend-dot" style={{ background: "#E11D48" }} />
            <span>&lt; 0.50 Critical</span>
          </span>
        </div>
      </div>

      {/* Prominent Bottleneck Alert Badge */}
      {bottleneckId !== null && bottleneckId !== undefined && bottleneckConcept && (
        <div className="bottleneck-alert-banner">
          <div className="bottleneck-alert-icon">⚠️</div>
          <div className="bottleneck-alert-text">
            <strong>Active Prerequisite Bottleneck (c*): Concept {bottleneckId} — {bottleneckConcept.name}</strong>
            <p className="bottleneck-subtext">
              {bottleneckConcept.common_misconception}
            </p>
          </div>
          <div className="bottleneck-value-pill" style={{ color: masteryColor(masteryVector[bottleneckId]) }}>
            Mastery: {(masteryVector[bottleneckId] * 100).toFixed(0)}%
          </div>
        </div>
      )}

      {/* Recharts Horizontal Bar Chart */}
      <div className="hud-chart-container">
        <ResponsiveContainer width="100%" height={520}>
          <BarChart
            data={data}
            layout="vertical"
            margin={{ top: 10, right: 36, left: 20, bottom: 10 }}
          >
            <XAxis
              type="number"
              domain={[0, 1]}
              stroke="#94A3B8"
              tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
              tick={{ fontSize: 11, fill: "#475569", fontFamily: "'Plus Jakarta Sans', system-ui, sans-serif" }}
            />
            <YAxis
              type="category"
              dataKey="displayName"
              width={210}
              stroke="#94A3B8"
              tick={({ x, y, payload }) => {
                const item = data.find((d) => d.displayName === payload.value);
                const isBtn = item?.isBottleneck;
                return (
                  <text
                    x={x}
                    y={y}
                    dy={4}
                    textAnchor="end"
                    fill={isBtn ? "#92400e" : "#1F3D2B"}
                    fontWeight={isBtn ? "700" : "400"}
                    fontSize={11}
                    fontFamily="Merriweather, Georgia, serif"
                  >
                    {payload.value}
                  </text>
                );
              }}
            />
            <Tooltip
              cursor={{ fill: "rgba(31, 61, 43, 0.06)" }}
              contentStyle={{
                background: "#EFE5D1",
                border: "1px solid #C4B598",
                borderRadius: "10px",
                color: "#1F3D2B",
                fontSize: "12px",
                fontFamily: "Merriweather, Georgia, serif",
                boxShadow: "0 10px 25px rgba(31, 61, 43, 0.16)",
              }}
              formatter={(value, name, props) => [
                `${(value * 100).toFixed(1)}% (${value.toFixed(3)})`,
                props.payload.isBottleneck ? "Mastery (Active Bottleneck c*)" : "Knowledge Mastery",
              ]}
              labelFormatter={(label, payload) => {
                const item = payload?.[0]?.payload;
                return item ? `Concept ${item.id}: ${item.name} (${item.chapter})` : label;
              }}
            />
            <ReferenceLine
              x={0.85}
              stroke="#1F6E43"
              strokeDasharray="4 4"
              label={{
                value: "85% Target",
                position: "insideTopRight",
                fill: "#1F6E43",
                fontSize: 10,
                fontFamily: "Merriweather, Georgia, serif",
              }}
            />
            <Bar dataKey="mastery" radius={[0, 6, 6, 0]} isAnimationActive={true} animationDuration={700}>
              {data.map((d) => (
                <Cell
                  key={d.id}
                  fill={masteryColor(d.mastery)}
                  stroke={d.isBottleneck ? "#1F3D2B" : "none"}
                  strokeWidth={d.isBottleneck ? 2.5 : 0}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
