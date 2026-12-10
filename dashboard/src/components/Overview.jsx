import React, { useState } from "react";
import { CHAPTERS, CONCEPTS, LEVEL_NAMES, masteryColor } from "./concepts.js";

const shortChapter = (c) => c.replace(/^Chapter \d+:\s*/, "");
const pct = (v) => Math.round(v * 100);

/** Timeline-style panel: one black pill per concept, as long as its mastery. */
function ConceptTimeline({ mastery, bottleneckId }) {
  const [chapter, setChapter] = useState(CHAPTERS[0]);
  const rows = CONCEPTS.filter((c) => c.chapter === chapter);
  return (
    <section className="timeline" aria-label="Concept mastery by chapter">
      <div className="timeline-head">
        <span className="timeline-title">Concept mastery</span>
        <div className="segmented" role="tablist" aria-label="Chapter">
          {CHAPTERS.map((c) => (
            <button key={c} type="button" role="tab" aria-selected={c === chapter}
              className={c === chapter ? "on" : ""} onClick={() => setChapter(c)}>
              {shortChapter(c).split(" ")[0]}
            </button>
          ))}
        </div>
      </div>

      <div className="timeline-body">
        {rows.map((c) => {
          const m = mastery[c.id] ?? 0.5;
          return (
            <div className="timeline-row" key={c.id}>
              <span className="timeline-label" title={c.description}>{c.name.replace(/^(QUAD|AP|COORD)_/, "").replaceAll("_", " ").toLowerCase()}</span>
              <div className="timeline-track">
                <div className="timeline-bar" style={{ width: `${Math.max(pct(m), 16)}%` }}>
                  <span>{pct(m)}%</span>
                  <i className="status-dot" style={{ background: masteryColor(m) }} />
                </div>
                {c.id === bottleneckId && <span className="timeline-flag" title="Active bottleneck">c*</span>}
              </div>
            </div>
          );
        })}
      </div>
      <div className="timeline-axis" aria-hidden="true">
        {[0, 25, 50, 75, 100].map((v) => <span key={v}>{v}%</span>)}
      </div>
    </section>
  );
}

function sparkPath(values, w, h, max) {
  if (values.length === 0) return `M0 ${h / 2} L${w} ${h / 2}`;
  const pts = values.length === 1 ? [values[0], values[0]] : values;
  const xy = pts.map((v, i) => [(i / (pts.length - 1)) * w, h - 4 - (v / (max || 1)) * (h - 8)]);
  return xy.reduce((d, [x, y], i) => {
    if (i === 0) return `M${x} ${y}`;
    const [px, py] = xy[i - 1];
    return `${d} C${(px + x) / 2} ${py} ${(px + x) / 2} ${y} ${x} ${y}`;
  }, "");
}

function ProgressCard({ history, totalXp }) {
  const csi = history.map((h) => h.csi_score ?? 0);
  const lis = history.map((h) => h.lis_score ?? 0);
  const avg = (a) => (a.length ? `${pct(a.reduce((s, v) => s + v, 0) / a.length)}%` : "-");
  const verified = history.filter((h) => h.is_step_correct !== -1);
  return (
    <section className="panel progress-card" aria-label="Session progress">
      <h2>Session progress</h2>
      <p className="muted">Prompt XP earned</p>
      <p className="big-number">{totalXp}</p>
      <p className="muted">across {history.length} {history.length === 1 ? "turn" : "turns"}</p>
      <svg viewBox="0 0 260 80" className="spark" role="img" aria-label="Specificity (dark) and leakage intent (light) per turn">
        <path d={sparkPath(lis, 260, 80, 1)} fill="none" stroke="#b9b9b9" strokeWidth="1.2" />
        <path d={sparkPath(csi, 260, 80, 1)} fill="none" stroke="#0b0b0b" strokeWidth="1.8" />
      </svg>
      <ul className="legend-list">
        <li><span>Specificity (CSI)</span><b>{avg(csi)}</b></li>
        <li className="light"><span>Leakage intent (LIS)</span><b>{avg(lis)}</b></li>
        <li><span>Verified steps correct</span><b>{verified.length ? `${verified.filter((h) => h.is_step_correct === 1).length}/${verified.length}` : "-"}</b></li>
      </ul>
    </section>
  );
}

function BottleneckCard({ mastery, bottleneckId }) {
  const c = CONCEPTS.find((x) => x.id === bottleneckId);
  return (
    <section className="panel dark bottleneck-card" aria-label="Active bottleneck concept">
      <h2>Bottleneck c*</h2>
      <div key={bottleneckId ?? "none"} className="bottleneck-swap" style={{ display: "flex", flexDirection: "column", flex: 1 }}>
        <div className="orb" aria-hidden="true">
          <span>{c ? `${pct(mastery[c.id] ?? 0.5)}%` : ""}</span>
        </div>
        {c ? (
          <>
            <p className="bn-name">{c.name.replaceAll("_", " ")}</p>
            <p className="bn-sub">{shortChapter(c.chapter)} · concept {c.id}</p>
            <p className="bn-question">{c.socratic_guiding_question}</p>
          </>
        ) : (
          <>
            <p className="bn-name">No bottleneck yet</p>
            <p className="bn-sub">It appears after the first verified step.</p>
          </>
        )}
      </div>
    </section>
  );
}

function RecentTurns({ history, onSeeAll }) {
  const recent = [...history].reverse().slice(0, 4);
  return (
    <section className="panel turns-card" aria-label="Recent turns">
      <div className="turns-head">
        <h2>Recent turns</h2>
        <button type="button" className="link-btn" onClick={onSeeAll}>All</button>
      </div>
      {recent.length === 0 && <p className="muted">No turns yet. Ask the tutor a question.</p>}
      {recent.map((h, i) => (
        <div className="turn-pill" key={i} title={h.prompt}>
          <span className="turn-icon">L{h.prompt_level}</span>
          <span className="turn-text">{h.prompt}</span>
          <span className="turn-xp">+{h.xp_awarded ?? 0}</span>
        </div>
      ))}
    </section>
  );
}

function Chapters({ mastery, profile, turns }) {
  const level = profile?.current_level || 1;
  const stats = [
    ["Prompt level", `L${level}`, LEVEL_NAMES[level]],
    ["Mood", profile?.affect_state || "confident", "from your last prompt"],
    ["Error streak", profile?.error_streak ?? 0, `${turns} turns`],
  ];
  return (
    <section className="panel chapters" aria-label="Chapter summary">
      <div className="chapters-head">
        <h2>Chapters</h2>
        {stats.map(([label, value, sub]) => (
          <div className="stat" key={label}>
            <span className="muted">{label}</span>
            <b>{value}</b>
            <small className="muted">{sub}</small>
          </div>
        ))}
      </div>
      <div className="chapters-dark">
        {CHAPTERS.map((ch) => {
          const items = CONCEPTS.filter((c) => c.chapter === ch);
          const avg = items.reduce((s, c) => s + (mastery[c.id] ?? 0.5), 0) / items.length;
          const weak = items.filter((c) => (mastery[c.id] ?? 0.5) < 0.5).length;
          return (
            <div className="chapter-col" key={ch}>
              <h3>{shortChapter(ch)}</h3>
              <p>{items.length} concepts · {weak} below 50%</p>
              <div className="equalizer" aria-hidden="true">
                {items.map((c) => <i key={c.id} style={{ height: `${Math.max(8, pct(mastery[c.id] ?? 0.5))}%` }} />)}
              </div>
              <div className="chapter-progress"><span>MASTERY</span><span>{pct(avg)}%</span></div>
              <div className="rail"><i style={{ width: `${pct(avg)}%` }} /></div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

const Overview = React.memo(function Overview({ profile, onSeeHistory }) {
  const mastery = profile?.mastery_vector || new Array(15).fill(0.5);
  const history = profile?.history || [];
  const bottleneckId = profile?.bottleneck_concept_id;
  return (
    <div className="overview">
      <ConceptTimeline mastery={mastery} bottleneckId={bottleneckId} />
      <ProgressCard history={history} totalXp={profile?.total_xp ?? 0} />
      <BottleneckCard mastery={mastery} bottleneckId={bottleneckId} />
      <RecentTurns history={history} onSeeAll={onSeeHistory} />
      <Chapters mastery={mastery} profile={profile} turns={history.length} />
    </div>
  );
});

export default Overview;
