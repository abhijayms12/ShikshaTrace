import { useCallback, useEffect, useState } from "react";
import mockProfile from "./mockProfile.js";
import KpiCards from "./components/KpiCards.jsx";
import MasteryHud from "./components/MasteryHud.jsx";
import PrereqGraph from "./components/PrereqGraph.jsx";
import XpHistory from "./components/XpHistory.jsx";

const API = import.meta.env.VITE_API_URL || "";
const REFRESH_MS = 3000;

export default function App() {
  const [studentId, setStudentId] = useState(localStorage.getItem("studentId") || "stu_101");
  const [profile, setProfile] = useState(null);
  const [offline, setOffline] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/v1/student/${encodeURIComponent(studentId)}/profile`);
      if (!res.ok) throw new Error(res.status);
      setProfile(await res.json());
      setOffline(false);
    } catch {
      setProfile(mockProfile); // TODO(member-5): keep offline fallback for demos only
      setOffline(true);
    }
  }, [studentId]);

  useEffect(() => {
    load();
    const t = setInterval(load, REFRESH_MS);
    return () => clearInterval(t);
  }, [load]);

  const changeStudent = (e) => {
    const v = e.target.value.replace(/[^A-Za-z0-9_-]/g, "");
    setStudentId(v);
    localStorage.setItem("studentId", v);
  };

  const reset = async () => {
    await fetch(`${API}/api/v1/student/${encodeURIComponent(studentId)}/reset`, { method: "POST" }).catch(() => {});
    load();
  };

  return (
    <main className="app">
      <header className="topbar">
        <div>
          <h1>ShikshaTrace</h1>
          <p className="subtitle">Live mastery dashboard · CBSE Class 10 Maths</p>
        </div>
        <div className="controls">
          <span className={`status ${offline ? "off" : "on"}`}>
            <i /> {offline ? "Offline sample data" : "Live · refreshing every 3s"}
          </span>
          <label htmlFor="student-id">Student ID</label>
          <input id="student-id" value={studentId} onChange={changeStudent} maxLength={64} />
          <button id="reset-btn" onClick={reset}>Reset</button>
        </div>
      </header>

      {profile && (
        <>
          <KpiCards profile={profile} />
          <section className="grid">
            <MasteryHud profile={profile} />
            <PrereqGraph profile={profile} />
          </section>
          <XpHistory history={profile.history} />
        </>
      )}
    </main>
  );
}
