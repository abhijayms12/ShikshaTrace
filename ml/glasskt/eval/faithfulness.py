"""Explainability faithfulness of GlassKT's bottleneck c* (handbook, Member 1).

    python eval/faithfulness.py [--fold 0] [--n-boot 2000]

The handbook asks for the average rise in predicted pass probability when c* is set to 1.0, versus
setting a random concept to 1.0. The structured head only reads the REQUIRED concepts R of the item,
so setting a concept outside R changes P by exactly 0, and the deployed rule almost always blames the
asked concept (which is in R). So "c* beats a random concept" is true by construction. This script
reports the literal number AND the controls that make it meaningful, plus a generator-side check that
uses the simulator's true state (not the model).

Definitions (every wrong, verified test-fold answer is one item; both rules are scored on the same items):
  model P      sigmoid(logit(clamp(softmin_tau over R of m_c)) - beta * d), with m the ENGINE's returned
               (blended) mastery after the wrong answer and d the logged difficulty. P is for the item
               just answered wrong. delta_c = P(m with m_c := 1.0) - P(m).
  true P       synth.p_correct_fn(min effective mastery over R in the TRUE state at answer time, true
               difficulty). The CSV's true_mastery column is the state AFTER the answer; true_bottleneck is
               defined on the state BEFORE it. The pre-answer state is the previous row's true_mastery
               (unverifiable rows leave the state unchanged), and for the first row it is regenerated
               from the generator's seed (checked: every item reproduces its true_bottleneck).
               true delta_c = P_true(true with true[c] := 1.0, then effective mastery) - P_true.
Random baselines are exact expectations (the mean over every admissible concept), which is the limit of
the seeded random draws. Bootstrap: seed 42, paired per-item differences.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from glasskt import GlassKTEngine
from glasskt.constants import N_CONCEPTS, SEED
from glasskt.inference import gated_attribution
from glasskt.model import GlassKT
from glasskt.synth import GROUPS, SynthConfig, SynthResult, p_correct_fn, prereq_index, required_state  # noqa: F401

PKG = Path(__file__).resolve().parents[1]
N_BOOT = 2000
TIE_TOL = 1e-9
BLEND_STEPS = 5   # engine mastery is blended with 0.5 below this many verified steps


# ---------------------------------------------------------------------------------------------
# model side
# ---------------------------------------------------------------------------------------------
def model_p(model: GlassKT, m: np.ndarray, required: list[int], difficulty: float) -> float:
    """Predicted P(correct) of an item (required set, logged difficulty) from the mastery vector m."""
    return float(model_p_batch(model, m[None, :], required, difficulty)[0])


def model_p_batch(model: GlassKT, m: np.ndarray, required: list[int], difficulty: float) -> np.ndarray:
    """P(correct) for each row of m (K, 15), same item. Uses the model's own softmin and beta."""
    q = torch.zeros(m.shape[0], N_CONCEPTS)
    q[:, required] = 1.0
    d = torch.full((m.shape[0],), float(difficulty))
    with torch.no_grad():
        mt = torch.tensor(m, dtype=torch.float32)
        return torch.sigmoid(model.next_logits(None, mt, q, d)).numpy().astype(np.float64)


def delta_all(model: GlassKT, m: np.ndarray, required: list[int], difficulty: float) -> np.ndarray:
    """(15,) delta_c = P(m_c := 1.0) - P(m) for every concept c."""
    batch = np.tile(m, (N_CONCEPTS, 1))
    batch[np.arange(N_CONCEPTS), np.arange(N_CONCEPTS)] = 1.0
    p = model_p_batch(model, np.vstack([m[None, :], batch]), required, difficulty)
    return p[1:] - p[0]


# ---------------------------------------------------------------------------------------------
# generator side
# ---------------------------------------------------------------------------------------------
def true_delta_all(true: np.ndarray, required: list[int], difficulty: float, index, cfg: SynthConfig) -> np.ndarray:
    """(15,) rise in the TRUE P(correct) when true[c] := 1.0, prerequisite effects included."""
    base = p_correct_fn(required_state(true, required, index, cfg.prereq_offset)[0], difficulty, cfg)
    out = np.zeros(N_CONCEPTS)
    for c in range(N_CONCEPTS):
        t = true.copy()
        t[c] = 1.0
        out[c] = p_correct_fn(required_state(t, required, index, cfg.prereq_offset)[0], difficulty, cfg) - base
    return out


def pre_answer_states(df: pd.DataFrame, cfg: SynthConfig, data_seed: int = SEED) -> list[np.ndarray]:
    """The true state BEFORE each row of `df` (one student's rows, in order).

    true_mastery in the CSV is the state after the row. Unverifiable rows leave it untouched, so the
    state before row i is the CSV state of row i-1; before the first row it is the generator's initial
    draw, regenerated from its seed.
    """
    sid = int(df.student_id.iloc[0])
    a, b = cfg.beta_low if df.group.iloc[0] == GROUPS[0] else cfg.beta_high
    state = np.random.default_rng([data_seed, 1, sid]).beta(a, b, size=N_CONCEPTS)
    states = []
    for tm in df.true_mastery:
        states.append(state)
        state = np.array(json.loads(tm) if isinstance(tm, str) else tm, dtype=float)
    return states


# ---------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------
def bootstrap_ci(x, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """(mean, lo, hi): mean and percentile 95% bootstrap CI of the mean. NaN-free input expected."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def win_tie_loss(diff, tol: float = TIE_TOL) -> tuple[float, float, float]:
    d = np.asarray(diff, dtype=float)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    return float((d > tol).mean()), float((np.abs(d) <= tol).mean()), float((d < -tol).mean())


# ---------------------------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------------------------
def rules_from_config(config: dict) -> dict[str, dict]:
    a = config.get("attribution", {})
    return {
        "gated": {"delta": float(a.get("delta", 0.0)), "min_attempts": int(a.get("min_attempts", 2)),
                  "enabled": bool(a.get("prereq_blame_enabled", True))},
        "margin": {"delta": 0.0, "min_attempts": 0, "enabled": True},
    }


def collect_items(engine: GlassKTEngine, df: pd.DataFrame, students: set[int], rules: dict[str, dict], cfg: SynthConfig) -> list[dict]:
    """One record per (wrong verified answer, rule). Replays each student through the engine."""
    model = engine.model
    index = prereq_index(engine.qmatrix)
    items: list[dict] = []
    for sid, rows in df[df.student_id.isin(students)].groupby("student_id", sort=True):
        rows = rows.sort_values("step")
        pre = pre_answer_states(rows, cfg)
        history: list[dict] = []
        for r, true_pre in zip(rows.itertuples(), pre):
            if r.correct == -1:
                continue
            required = json.loads(r.required_concept_ids) if isinstance(r.required_concept_ids, str) else list(r.required_concept_ids)
            step = {"concept_id": int(r.concept_id), "required_concept_ids": required, "correct": int(r.correct),
                    "difficulty": float(r.difficulty_logged)}
            out = engine.update_and_diagnose(history, step)
            history = out["history"]
            if r.correct != 0:
                continue
            m = np.array(out["mastery_vector"], dtype=float)
            d_model = float(r.difficulty_logged)
            d_all = delta_all(model, m, required, d_model)
            t_all = true_delta_all(true_pre, required, float(r.difficulty_true), index, cfg)
            cands = engine.candidates(step)
            truth = int(r.true_bottleneck)
            label = required_state(true_pre, required, index, cfg.prereq_offset)[1]
            for rule, rc in rules.items():
                cstar = gated_attribution(out["mastery_vector"], step["concept_id"], cands, out["concept_evidence"],
                                          rc["delta"], rc["min_attempts"], rc["enabled"])[0]
                items.append({
                    "student_id": int(sid), "step": int(r.step), "rule": rule, "n_verified": len(history),
                    "asked": step["concept_id"], "required": required, "candidates": cands, "cstar": int(cstar),
                    "true_bottleneck": truth, "label_reproduced": int(label == truth),
                    "d_all": d_all, "t_all": t_all,
                })
    return items


def summarise_item(it: dict) -> dict:
    """All per-item quantities. Random baselines are exact means over the admissible concepts."""
    c, R, cands = it["cstar"], it["required"], it["candidates"]
    d, t = it["d_all"], it["t_all"]
    others = [k for k in range(N_CONCEPTS) if k != c]
    cand_o = [k for k in cands if k != c]
    req_o = [k for k in R if k != c]
    use_req = len(R) >= 2
    tb = it["true_bottleneck"]
    return {
        "student_id": it["student_id"], "step": it["step"], "rule": it["rule"], "n_verified": it["n_verified"],
        "blend_group": "n_verified>=5" if it["n_verified"] >= BLEND_STEPS else "n_verified<5",
        "n_required": len(R), "required": json.dumps(R), "cstar_in_R": int(c in R),
        "cstar": c, "asked": it["asked"], "true_bottleneck": tb,
        "cstar_is_asked": int(c == it["asked"]), "cstar_eq_true_bottleneck": int(c == tb),
        "true_bn_is_asked": int(tb == it["asked"]),
        "delta_cstar": float(d[c]),
        "delta_rand_concept": float(d[others].mean()),
        "delta_rand_candidate": float(d[cand_o].mean()) if cand_o else np.nan,
        "delta_rand_required": float(d[req_o].mean()) if use_req and req_o else np.nan,
        "delta_oracle": float(d[cands].max()),
        "true_delta_cstar": float(t[c]),
        "true_delta_rand_concept": float(t[others].mean()),
        "true_delta_rand_candidate": float(t[cand_o].mean()) if cand_o else np.nan,
        "true_delta_true_bottleneck": float(t[tb]),
        "true_delta_oracle_all": float(t.max()),
        "label_reproduced": it["label_reproduced"],
    }


# ---------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------
STRATA = [
    ("all items", lambda d: np.ones(len(d), bool)),
    ("size(R) = 1", lambda d: d.n_required.to_numpy() == 1),
    ("size(R) >= 2", lambda d: d.n_required.to_numpy() >= 2),
    ("c* in R", lambda d: d.cstar_in_R.to_numpy() == 1),
    ("c* outside R", lambda d: d.cstar_in_R.to_numpy() == 0),
    ("size(R) >= 2 and c* in R", lambda d: (d.n_required.to_numpy() >= 2) & (d.cstar_in_R.to_numpy() == 1)),
]


def _fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _cmp(df: pd.DataFrame, a: str, b: str, n_boot: int) -> dict:
    """Paired comparison a - b over the rows where both exist."""
    ok = df[a].notna() & df[b].notna()
    diff = (df.loc[ok, a] - df.loc[ok, b]).to_numpy()
    mean, lo, hi = bootstrap_ci(diff, n_boot)
    w, t, l = win_tie_loss(diff)
    return {"n": int(ok.sum()), "mean_a": float(df.loc[ok, a].mean()) if ok.any() else np.nan,
            "mean_b": float(df.loc[ok, b].mean()) if ok.any() else np.nan, "mean": mean, "lo": lo, "hi": hi, "w": w, "t": t, "l": l}


def _row_cmp(label: str, c: dict) -> str:
    if c["n"] == 0:
        return f"| {label} | 0 | n/a | n/a | n/a | n/a |"
    return (f"| {label} | {c['n']} | {_fmt(c['mean_a'])} | {_fmt(c['mean_b'])} | {_fmt(c['mean'])} [{_fmt(c['lo'])}, {_fmt(c['hi'])}] "
            f"| {c['w']:.2f} / {c['t']:.2f} / {c['l']:.2f} |")


CMP_HEAD = ("| stratum | n | mean A | mean B | A - B [95% CI] | win / tie / loss |\n|---|---|---|---|---|---|")


def comparison_table(df: pd.DataFrame, a: str, b: str, n_boot: int, strata=STRATA) -> str:
    lines = [CMP_HEAD]
    for name, fn in strata:
        lines.append(_row_cmp(name, _cmp(df[fn(df)], a, b, n_boot)))
    return "\n".join(lines)


def oracle_table(df: pd.DataFrame) -> str:
    lines = ["| stratum | n | mean delta c* | mean delta oracle | ratio of means | items with delta c* = oracle |\n|---|---|---|---|---|---|"]
    for name, fn in STRATA:
        s = df[fn(df)]
        if len(s) == 0:
            lines.append(f"| {name} | 0 | n/a | n/a | n/a | n/a |")
            continue
        mc, mo = s.delta_cstar.mean(), s.delta_oracle.mean()
        eq = float((np.abs(s.delta_cstar - s.delta_oracle) <= TIE_TOL).mean())
        lines.append(f"| {name} | {len(s)} | {_fmt(mc)} | {_fmt(mo)} | {_fmt(mc / mo) if mo > 0 else 'n/a'} | {eq:.2f} |")
    return "\n".join(lines)


def blame_table(df: pd.DataFrame) -> str:
    n = len(df)
    asked = int(df.cstar_is_asked.sum())
    in_r = int(df.cstar_in_R.sum())
    r1 = int((df.n_required == 1).sum())
    eq = int(df.cstar_eq_true_bottleneck.sum())
    tb_asked = df.true_bn_is_asked == 1
    lines = ["| quantity | count | share |\n|---|---|---|",
             f"| items | {n} | 1.00 |",
             f"| rule blames the asked concept | {asked} | {asked / n:.3f} |",
             f"| rule blames a prerequisite or other concept | {n - asked} | {(n - asked) / n:.3f} |",
             f"| size(R) = 1 (random-required control impossible, comparison uninformative) | {r1} | {r1 / n:.3f} |",
             f"| c* outside R (delta is 0 by construction) | {n - in_r} | {(n - in_r) / n:.3f} |",
             f"| c* equals the generator's true bottleneck | {eq} | {eq / n:.3f} |",
             f"| true bottleneck is the asked concept | {int(tb_asked.sum())} | {tb_asked.mean():.3f} |",
             f"| c* equals true bottleneck, among items whose truth is a prerequisite | {int(df.cstar_eq_true_bottleneck[~tb_asked].sum())} / {int((~tb_asked).sum())} "
             f"| {_fmt(df.cstar_eq_true_bottleneck[~tb_asked].mean(), 3)} |"]
    return "\n".join(lines)


def true_table(df: pd.DataFrame, n_boot: int) -> str:
    lines = ["| comparison (A vs B), TRUE pass-probability rise | n | mean A | mean B | A - B [95% CI] | win / tie / loss |\n|---|---|---|---|---|---|"]
    for a, b, label in (("true_delta_cstar", "true_delta_rand_concept", "model c* vs random concept"),
                        ("true_delta_cstar", "true_delta_rand_candidate", "model c* vs random candidate"),
                        ("true_delta_true_bottleneck", "true_delta_cstar", "true bottleneck vs model c*"),
                        ("true_delta_true_bottleneck", "true_delta_rand_concept", "true bottleneck vs random concept")):
        lines.append(_row_cmp(label, _cmp(df, a, b, n_boot)))
    return "\n".join(lines)


def true_by_truth_table(df: pd.DataFrame, n_boot: int) -> str:
    """Generator-side, split by whether the truth is the asked concept or a prerequisite."""
    lines = ["| subset | comparison | n | mean A | mean B | A - B [95% CI] | win / tie / loss |\n|---|---|---|---|---|---|---|"]
    for name, mask in (("truth is the asked concept", df.true_bn_is_asked == 1), ("truth is a prerequisite", df.true_bn_is_asked == 0)):
        s = df[mask]
        for a, b, label in (("true_delta_cstar", "true_delta_rand_concept", "c* vs random concept"),
                            ("true_delta_true_bottleneck", "true_delta_cstar", "true bottleneck vs c*")):
            c = _cmp(s, a, b, n_boot)
            if c["n"] == 0:
                lines.append(f"| {name} | {label} | 0 | n/a | n/a | n/a | n/a |")
            else:
                lines.append(f"| {name} | {label} | {c['n']} | {_fmt(c['mean_a'])} | {_fmt(c['mean_b'])} | {_fmt(c['mean'])} "
                             f"[{_fmt(c['lo'])}, {_fmt(c['hi'])}] | {c['w']:.2f} / {c['t']:.2f} / {c['l']:.2f} |")
    return "\n".join(lines)


def headline_table(prim: pd.DataFrame, rules: dict[str, dict], n_boot: int) -> str:
    """One line per rule: the literal number and the numbers that make it meaningful (n_verified >= 5)."""
    lines = ["| rule | n | delta c* | delta random concept | literal gap [95% CI] | gap vs random required (size(R)>=2, n) | oracle ratio "
             "| true delta: c* / random concept / true bottleneck | c* = true bottleneck | rule blames asked |\n|---|---|---|---|---|---|---|---|---|---|"]
    for rule in rules:
        s = prim[prim.rule == rule]
        lit = _cmp(s, "delta_cstar", "delta_rand_concept", n_boot)
        req = _cmp(s[s.n_required >= 2], "delta_cstar", "delta_rand_required", n_boot)
        ratio = s.delta_cstar.mean() / s.delta_oracle.mean()
        lines.append(
            f"| {rule} | {len(s)} | {_fmt(lit['mean_a'])} | {_fmt(lit['mean_b'])} | {_fmt(lit['mean'])} [{_fmt(lit['lo'])}, {_fmt(lit['hi'])}] "
            f"| {_fmt(req['mean'])} [{_fmt(req['lo'])}, {_fmt(req['hi'])}] (n={req['n']}) | {_fmt(ratio, 3)} "
            f"| {_fmt(s.true_delta_cstar.mean())} / {_fmt(s.true_delta_rand_concept.mean())} / {_fmt(s.true_delta_true_bottleneck.mean())} "
            f"| {s.cstar_eq_true_bottleneck.mean():.3f} | {s.cstar_is_asked.mean():.3f} |")
    return "\n".join(lines)


def build_report(df: pd.DataFrame, rules: dict[str, dict], n_boot: int, fold: int, label_ok: float) -> str:
    prim = df[df.blend_group == "n_verified>=5"]
    low = df[df.blend_group == "n_verified<5"]
    n_items = {r: (int((prim.rule == r).sum()), int((low.rule == r).sum())) for r in rules}
    out = [f"# Faithfulness of the GlassKT bottleneck c* (test fold {fold})", "",
           "Generated by `python eval/faithfulness.py` (seed 42, bootstrap resamples per CI: "
           f"{n_boot}). Do not edit by hand.", "",
           "## Setup", "",
           f"- Items: every verified wrong answer of the test fold's students. Both rules are scored on the same items "
           f"(per rule, n with n_verified >= 5: {n_items['gated'][0]}; n with n_verified < 5: {n_items['gated'][1]}).",
           "- Engine blend: below 5 verified steps the engine mastery is blended with 0.5. The PRIMARY analysis restricts to "
           "n_verified >= 5 (no blend). The n_verified < 5 items are reported separately in the last section, never pooled in.",
           f"- Rules: gated = deployed (delta {rules['gated']['delta']}, min_attempts {rules['gated']['min_attempts']}, "
           f"prerequisite blame enabled = {rules['gated']['enabled']}); margin = plain (delta 0, min_attempts 0).",
           "- Model P: structured head P(correct) of the item just answered wrong, from the engine's returned mastery after the "
           "wrong answer, with the logged difficulty. delta_X = P with mastery of X set to 1.0 minus P. "
           "Random baselines are exact means over every admissible concept (the limit of seeded draws).",
           "- True P: the generator's `p_correct_fn` on the true state at answer time (the state BEFORE the answer, which is "
           "what defines `true_bottleneck`; the CSV `true_mastery` column is the state AFTER the answer, so the previous row "
           "is used, and the first row is regenerated from the data seed). The concept is set to 1.0 in the true state, so "
           f"prerequisite effects count. `true_bottleneck` was reproduced exactly on {label_ok:.4f} of all items.",
           "- Comparisons are paired per item, A - B. CI: percentile bootstrap of the mean. Win / tie / loss: A greater than, "
           "equal to (within 1e-9), or less than B.", ""]
    out += ["## Headline (n_verified >= 5)", "", headline_table(prim, rules, n_boot), ""]
    for rule in rules:
        s = prim[prim.rule == rule]
        out += [f"## Rule: {rule} (n = {len(s)}, n_verified >= 5)", "",
                "### Who gets blamed", "", blame_table(s), "",
                "### Literal handbook number: A = delta c*, B = delta of a random concept (any of the 14 others)", "",
                comparison_table(s, "delta_cstar", "delta_rand_concept", n_boot), "",
                "### Control (a): A = delta c*, B = delta of a random candidate other than c*", "",
                comparison_table(s, "delta_cstar", "delta_rand_candidate", n_boot), "",
                "### Control (b): A = delta c*, B = delta of a random required concept other than c* (items with |R| >= 2 only)", "",
                comparison_table(s[s.n_required >= 2], "delta_cstar", "delta_rand_required", n_boot,
                                 [x for x in STRATA if x[0] in ("size(R) >= 2", "c* in R", "c* outside R")]), "",
                "### Control (c): oracle (best delta over all candidates)", "", oracle_table(s), "",
                "### Generator-side check: TRUE pass-probability rise", "", true_table(s, n_boot), "",
                true_by_truth_table(s, n_boot), ""]
    out += ["## Items with n_verified < 5 (blended mastery), reported separately", ""]
    for rule in rules:
        s = low[low.rule == rule]
        out += [f"### Rule: {rule} (n = {len(s)})", ""]
        if len(s) == 0:
            out += ["No items.", ""]
            continue
        # (the stratum table below has one row per stratum with at least one item)
        out += [comparison_table(s, "delta_cstar", "delta_rand_concept", n_boot, STRATA[:1] + STRATA[3:5]), "",
                f"c* equals true bottleneck: {s.cstar_eq_true_bottleneck.mean():.3f}; "
                f"mean true delta c* {_fmt(s.true_delta_cstar.mean())} vs true bottleneck {_fmt(s.true_delta_true_bottleneck.mean())}.", ""]
    return "\n".join(out)


READING = """## Plain-English reading

**By construction, not evidence of faithfulness.**
The structured head reads only the required concepts R. Setting a concept outside R to 1.0 changes P by exactly 0.
Setting a concept inside R to 1.0 can only raise P (the softmin is monotone in every m_c). So whenever c* is in R,
delta c* is at least 0 and a random concept (which is outside R for most draws) scores close to 0: when c* is in R
the literal "c* vs a random concept" comparison is won (100% win rate in the tables) and the gap is mostly a statement
about |R| and where c* sits. It says nothing about whether c* is the RIGHT concept. The rule almost always blames the
asked concept, which is in R, so the literal comparison is won by construction. The only losses in the literal
comparison are the items where c* is a concept outside R. Where |R| = 1 the asked concept is the only required concept, so
no other required concept exists to compare against; and where c* is outside R delta c* is exactly 0 (a tie, not a win).

**Controls that are informative.**
Control (a) and (b) ask whether c* beats other concepts the head can actually see. Control (b) (|R| >= 2) is the cleanest
model-side test: a random required concept is also inside R, so it is a fair competitor. The oracle ratio says how close c*
gets to the best candidate: a ratio near 1 means the rule picks (nearly) the concept with the largest model-side lift. The
rule ranks candidates by their mastery gap to the asked concept, which is close to, but not the same as, the P lift.
These are still model-side numbers: they measure internal consistency between the rule and the head, not truth.

**Real, non-circular evidence.**
The generator-side check uses the simulator's true state and `p_correct_fn`, never the model, and sets the concept to 1.0
in the true state so prerequisites count. Read the "TRUE pass-probability rise" tables: they say whether blaming c*
would, in the true world, lift the pass probability more than a random concept, and how much of the gap to the true
bottleneck remains. How often c* equals the true bottleneck (blame table) and the split by "truth is the asked concept"
versus "truth is a prerequisite" show where the model is right (mostly the asked concept, which is the easy majority
case) and where it is not (naming a prerequisite).

**Caveat.**
At this model quality the per-concept resolution of the mastery estimate is low (see CLAUDE.md, recovery section), so a
non-asked c* is a hint. The synthetic data and the model share the same softmin structure, so even the generator-side
check holds only for this simulator, not for real students.
"""


# ---------------------------------------------------------------------------------------------
def run(fold: int = 0, n_boot: int = N_BOOT, data: Path | None = None, out_dir: Path | None = None,
        max_students: int | None = None) -> pd.DataFrame:
    data = data or PKG / "data" / "synth_15c.csv"
    out_dir = out_dir or PKG / "results"
    config_path = PKG / "artifacts" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    folds = json.loads((PKG / "data" / "folds.json").read_text(encoding="utf-8"))["folds"]
    assert config["train"]["fold"] == fold, "config.json is for another fold"
    students = set(folds[fold])
    if max_students:
        students = set(sorted(students)[:max_students])
    cfg = SynthConfig()
    engine = GlassKTEngine(weights_path=PKG / "artifacts" / "glasskt_weights.pt")
    rules = rules_from_config(config)
    df_in = pd.read_csv(data, usecols=["student_id", "group", "step", "concept_id", "required_concept_ids", "correct",
                                       "difficulty_true", "difficulty_logged", "true_bottleneck", "true_mastery"])
    items = collect_items(engine, df_in, students, rules, cfg)
    df = pd.DataFrame([summarise_item(i) for i in items]).sort_values(["rule", "student_id", "step"], kind="stable").reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    float_cols = [c for c in df.columns if df[c].dtype == float]
    df.round({c: 6 for c in float_cols}).to_csv(out_dir / f"faithfulness_fold{fold}.csv", index=False)
    report = build_report(df, rules, n_boot, fold, float(df.label_reproduced.mean())) + "\n" + READING
    (out_dir / f"faithfulness_fold{fold}.md").write_text(report, encoding="utf-8")
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args(argv)
    df = run(args.fold, args.n_boot)
    print(f"{len(df)} item-rule rows written to results/faithfulness_fold{args.fold}.csv and .md")


if __name__ == "__main__":
    sys.exit(main())
