"""Prerequisite-aware synthetic student generator (15 concepts).

    python -m glasskt.synth --n 1000 --seed 42 [--qmatrix PATH] [--out-dir data] [--sanity-dir DIR]

Each student has a true latent mastery per concept. What they can actually do on a
concept is capped by their weakest prerequisite, so a wrong answer is often really
a prerequisite problem. That is the signal GlassKT's bottleneck attribution has to
recover; `true_bottleneck` is the ground truth for it.

Deterministic for a given (n, seed, Q-Matrix, config). Student i uses its own RNG
stream, so student i is the same whatever n is. Needs numpy only; the sanity plots
need matplotlib (the [eval] extra).
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .constants import N_CONCEPTS, PREREQ_DEPTH, SEED
from .qmatrix import QMatrix, load_qmatrix

COLUMNS = [
    "student_id", "group", "step", "concept_id", "required_concept_ids", "correct",
    "difficulty_true", "difficulty_logged", "steps_since_last", "true_bottleneck", "true_mastery",
]
GROUPS = ("low", "high")  # Beta(2,5) and Beta(5,2) latent mastery
N_FOLDS = 5


@dataclass(frozen=True)
class SynthConfig:
    # effective mastery = min(true, min prereq true + offset). The spec started at +0.15, which gave only
    # ~14% of wrong answers traced to a prerequisite (target 25-50%): curriculum students have usually
    # mastered the prerequisites before they reach a concept, so a +0.15 cap rarely binds. 0.00 gave ~21%,
    # -0.05 ~32%, -0.10 ~39%, -0.15 ~43% (n=1000, stable across seeds). -0.10 is mid-range: a concept
    # cannot be used better than 0.10 below its weakest prerequisite.
    prereq_offset: float = -0.10
    mastery_gate: float = 0.7        # advance the curriculum when effective mastery reaches this
    p_curriculum: float = 0.7        # else a random review concept
    p_extra_prereq: float = 0.3      # chance a step also requires one direct prerequisite
    floor: float = 0.1               # P(correct) = floor + span * sigmoid(slope * (min eff - 0.5) - difficulty)
    span: float = 0.8
    slope: float = 6.0
    lr_correct: float = 0.08
    lr_wrong: float = 0.04
    forget: float = 0.995            # per step, for concepts not practised that step
    p_difficulty_hidden: float = 0.2  # logged difficulty is set to 0
    p_unverifiable: float = 0.1      # row logged as correct=-1; latent state untouched
    len_min: int = 30
    len_max: int = 80
    beta_low: tuple[float, float] = (2.0, 5.0)
    beta_high: tuple[float, float] = (5.0, 2.0)


@dataclass
class SynthResult:
    rows: list[dict]
    groups: list[str]          # group label per student id
    seed: int
    config: SynthConfig
    placeholder_qmatrix: bool
    p_correct: list[float]     # model P(correct) per row, for the sanity plots
    mean_eff_required: list[float]  # mean effective mastery over the required concepts, per row


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def assign_groups(n: int, seed: int) -> list[str]:
    """Exactly half low, half high (low gets the extra one when n is odd), shuffled."""
    labels = np.array([GROUPS[0]] * ((n + 1) // 2) + [GROUPS[1]] * (n // 2))
    return np.random.default_rng([seed, 0]).permutation(labels).tolist()


def _simulate_student(sid: int, group: str, seed: int, qm: QMatrix, cfg: SynthConfig):
    rng = np.random.default_rng([seed, 1, sid])
    a, b = cfg.beta_low if group == GROUPS[0] else cfg.beta_high
    true = rng.beta(a, b, size=N_CONCEPTS)

    direct = {c: list(qm.prerequisites[c]) for c in range(N_CONCEPTS)}
    deep = {c: np.array(qm.prereqs_up_to(c, PREREQ_DEPTH), dtype=int) for c in range(N_CONCEPTS)}

    def eff(c: int) -> float:
        if len(deep[c]) == 0:
            return float(true[c])
        return float(min(true[c], true[deep[c]].min() + cfg.prereq_offset))

    rows, p_correct, mean_eff = [], [], []
    cur = 0
    n_verified, last_pos = 0, {}
    for step in range(int(rng.integers(cfg.len_min, cfg.len_max + 1))):
        while cur < N_CONCEPTS - 1 and eff(cur) >= cfg.mastery_gate:
            cur += 1
        concept = cur if rng.random() < cfg.p_curriculum else int(rng.integers(N_CONCEPTS))
        required = [concept]
        extra, pick = rng.random(), rng.random()
        if extra < cfg.p_extra_prereq and direct[concept]:
            required.append(int(direct[concept][int(pick * len(direct[concept]))]))
        difficulty = float(rng.uniform(-1.0, 1.0))
        effs = [eff(c) for c in required]
        p = cfg.floor + cfg.span * _sigmoid(cfg.slope * (min(effs) - 0.5) - difficulty)
        is_right = rng.random() < p
        unverifiable = rng.random() < cfg.p_unverifiable
        hidden = rng.random() < cfg.p_difficulty_hidden
        steps_since_last = n_verified - last_pos[concept] if concept in last_pos else 0

        bottleneck = -1
        if unverifiable:
            correct = -1  # nothing about the student changes
        else:
            correct = int(is_right)
            if not is_right:
                cands = qm.candidate_ids(concept, required, PREREQ_DEPTH)
                bottleneck = min(cands, key=lambda c: true[c])  # state at answer time; ties to the asked concept
            practised = np.zeros(N_CONCEPTS, dtype=bool)
            practised[required] = True
            true = np.where(practised, true, true * cfg.forget)
            lr = cfg.lr_correct if is_right else cfg.lr_wrong
            for c in required:
                true[c] += lr * (1.0 - true[c])
            last_pos[concept] = n_verified
            n_verified += 1

        rows.append({
            "student_id": sid,
            "group": group,
            "step": step,
            "concept_id": concept,
            "required_concept_ids": required,
            "correct": correct,
            "difficulty_true": round(difficulty, 6),
            "difficulty_logged": 0.0 if hidden else round(difficulty, 6),
            "steps_since_last": steps_since_last,
            "true_bottleneck": bottleneck,
            "true_mastery": [round(float(m), 6) for m in true],  # after this step
        })
        p_correct.append(float(p))
        mean_eff.append(float(np.mean(effs)))
    return rows, p_correct, mean_eff


def generate(n: int = 1000, seed: int = SEED, qmatrix: QMatrix | None = None, config: SynthConfig | None = None) -> SynthResult:
    qm = qmatrix if qmatrix is not None else load_qmatrix()
    cfg = config or SynthConfig()
    groups = assign_groups(n, seed)
    rows, p_correct, mean_eff = [], [], []
    for sid in range(n):
        r, p, m = _simulate_student(sid, groups[sid], seed, qm, cfg)
        rows += r
        p_correct += p
        mean_eff += m
    return SynthResult(rows, groups, seed, cfg, qm.placeholder, p_correct, mean_eff)


def make_folds(groups: list[str], seed: int = SEED, k: int = N_FOLDS) -> list[list[int]]:
    """Student-level folds, stratified by group. Sorted ids; disjoint and covering."""
    rng = np.random.default_rng([seed, 2])
    folds: list[list[int]] = [[] for _ in range(k)]
    for g in GROUPS:
        ids = rng.permutation([i for i, label in enumerate(groups) if label == g])
        for fold, part in zip(folds, np.array_split(ids, k)):
            fold.extend(int(i) for i in part)
    return [sorted(f) for f in folds]


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dump = lambda x: json.dumps(x, separators=(",", ":"))  # noqa: E731
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "required_concept_ids": dump(r["required_concept_ids"]), "true_mastery": dump(r["true_mastery"])})


def write_folds(groups: list[str], seed: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"seed": seed, "n_students": len(groups), "n_folds": N_FOLDS, "stratified_by": "group",
           "folds": make_folds(groups, seed)}
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def sanity_stats(result: SynthResult) -> dict:
    """The numbers behind the sanity plots. `prereq_bottleneck_fraction` is the one to watch."""
    rows = result.rows
    wrong = [r for r in rows if r["correct"] == 0]
    verified = [r for r in rows if r["correct"] in (0, 1)]
    off_asked = [r for r in wrong if r["true_bottleneck"] != r["concept_id"]]

    def frac(group: str) -> float:
        w = [r for r in wrong if r["group"] == group]
        return round(sum(r["true_bottleneck"] != r["concept_id"] for r in w) / max(1, len(w)), 4)

    return {
        "n_students": len(result.groups),
        "seed": result.seed,
        "n_rows": len(rows),
        "n_wrong": len(wrong),
        "accuracy_verified": round(sum(r["correct"] for r in verified) / max(1, len(verified)), 4),
        "unverifiable_fraction": round(sum(r["correct"] == -1 for r in rows) / max(1, len(rows)), 4),
        "prereq_bottleneck_fraction": round(len(off_asked) / max(1, len(wrong)), 4),
        "prereq_bottleneck_fraction_by_group": {g: frac(g) for g in GROUPS},
        "prereq_offset": result.config.prereq_offset,
        "qmatrix_placeholder": result.placeholder_qmatrix,
        "config": asdict(result.config),
    }


# Palette slots 1-3 of the reference palette (validated together, also under all-pairs use).
_BLUE, _ORANGE, _AQUA = "#2a78d6", "#eb6834", "#1baf7a"
_INK, _MUTED, _GRID, _SURFACE = "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb"
_FAMILY_COLOUR = {"Quadratic (0-4)": _BLUE, "Arithmetic progression (5-9)": _ORANGE, "Coordinate geometry (10-14)": _AQUA}


def _style(ax) -> None:
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=_MUTED)
    ax.xaxis.label.set_color(_INK)
    ax.yaxis.label.set_color(_INK)
    ax.title.set_color(_INK)


def write_sanity(result: SynthResult, out_dir: Path) -> dict:
    """Write the sanity PNGs and summary.json to `out_dir`. Needs matplotlib. Returns the stats."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("sanity plots need matplotlib: pip install -e './ml/glasskt[eval]'") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    stats = sanity_stats(result)
    rows = result.rows

    # 1. Observed accuracy vs mean effective mastery of the required concepts, with the model's P(correct).
    x = np.array(result.mean_eff_required)
    verified = np.array([r["correct"] in (0, 1) for r in rows])
    right = np.array([r["correct"] == 1 for r in rows], dtype=float)
    p = np.array(result.p_correct)
    edges = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(x, edges) - 1, 0, 9)
    centres = (edges[:-1] + edges[1:]) / 2
    obs = [right[verified & (which == b)].mean() if (verified & (which == b)).any() else np.nan for b in range(10)]
    exp = [p[verified & (which == b)].mean() if (verified & (which == b)).any() else np.nan for b in range(10)]
    fig, ax = plt.subplots(figsize=(6.4, 4), facecolor=_SURFACE)
    _style(ax)
    ax.plot(centres, exp, color=_ORANGE, linewidth=2, linestyle="--", label="Model P(correct)")
    ax.plot(centres, obs, color=_BLUE, linewidth=2, marker="o", markersize=6, markeredgecolor=_SURFACE, markeredgewidth=2, label="Observed accuracy")
    ax.set_xlabel("Mean effective mastery of the required concepts (decile bins)")
    ax.set_ylabel("Share of verified answers correct")
    ax.set_title("Accuracy rises with effective mastery", loc="left", fontsize=11)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, labelcolor=_INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_vs_effective_mastery.png", dpi=110, facecolor=_SURFACE)
    plt.close(fig)

    # 2. Where wrong answers really come from, next to the concept that was asked.
    wrong = [r for r in rows if r["correct"] == 0]
    bott = np.bincount([r["true_bottleneck"] for r in wrong], minlength=N_CONCEPTS)
    asked = np.bincount([r["concept_id"] for r in wrong], minlength=N_CONCEPTS)
    idx = np.arange(N_CONCEPTS)
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=_SURFACE)
    _style(ax)
    ax.bar(idx - 0.2, asked, width=0.38, color=_ORANGE, label="Concept asked", edgecolor=_SURFACE, linewidth=2)
    ax.bar(idx + 0.2, bott, width=0.38, color=_BLUE, label="True bottleneck", edgecolor=_SURFACE, linewidth=2)
    ax.set_xticks(idx)
    ax.set_xlabel("Concept id")
    ax.set_ylabel("Wrong answers")
    ax.set_title(
        f"True bottleneck vs concept asked ({stats['prereq_bottleneck_fraction']:.0%} of wrong answers "
        "trace to another concept)", loc="left", fontsize=11)
    ax.legend(frameon=False, labelcolor=_INK)
    fig.tight_layout()
    fig.savefig(out_dir / "true_bottleneck_hist.png", dpi=110, facecolor=_SURFACE)
    plt.close(fig)

    # 3. True mastery trajectories for 5 students (2 low-group, 3 high-group), one line per concept.
    by_group = {g: [i for i, label in enumerate(result.groups) if label == g] for g in GROUPS}
    picks = by_group[GROUPS[0]][:2] + by_group[GROUPS[1]][:3]
    fig, axes = plt.subplots(len(picks), 1, figsize=(7.5, 1.9 * len(picks)), sharex=True, facecolor=_SURFACE)
    axes = np.atleast_1d(axes)
    families = list(_FAMILY_COLOUR)
    for ax, sid in zip(axes, picks):
        _style(ax)
        sr = [r for r in rows if r["student_id"] == sid]
        traj = np.array([r["true_mastery"] for r in sr])
        for c in range(N_CONCEPTS):
            ax.plot(range(len(sr)), traj[:, c], color=_FAMILY_COLOUR[families[c // 5]], linewidth=1.2, alpha=0.9)
        ax.set_ylim(0, 1)
        ax.set_ylabel("True mastery", fontsize=8)
        ax.set_title(f"Student {sid} ({result.groups[sid]} group)", loc="left", fontsize=9)
    axes[-1].set_xlabel("Step")
    handles = [plt.Line2D([], [], color=c, linewidth=2) for c in _FAMILY_COLOUR.values()]
    fig.legend(handles, families, loc="upper right", frameon=False, labelcolor=_INK, fontsize=8, ncol=1)
    fig.tight_layout()
    fig.savefig(out_dir / "mastery_trajectories.png", dpi=110, facecolor=_SURFACE)
    plt.close(fig)

    (out_dir / "summary.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Generate prerequisite-aware synthetic students.")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--qmatrix", default=None, help="Q-Matrix JSON (else env SHIKSHA_QMATRIX, else the bundled placeholder)")
    ap.add_argument("--out-dir", default="data", help="where synth_15c.csv and folds.json go")
    ap.add_argument("--sanity-dir", default=None, help="also write sanity PNGs and summary.json here (needs matplotlib)")
    args = ap.parse_args(argv)

    result = generate(args.n, args.seed, load_qmatrix(args.qmatrix))
    out = Path(args.out_dir)
    write_csv(result.rows, out / "synth_15c.csv")
    write_folds(result.groups, args.seed, out / "folds.json")
    stats = write_sanity(result, Path(args.sanity_dir)) if args.sanity_dir else sanity_stats(result)
    print(f"wrote {len(result.rows)} rows for {args.n} students to {out}/synth_15c.csv and {out}/folds.json")
    print(f"accuracy (verified): {stats['accuracy_verified']:.3f}   unverifiable rows: {stats['unverifiable_fraction']:.3f}")
    print(f"wrong answers whose true bottleneck is not the asked concept: {stats['prereq_bottleneck_fraction']:.3f} "
          f"(by group: {stats['prereq_bottleneck_fraction_by_group']}, prereq_offset={stats['prereq_offset']})")


if __name__ == "__main__":
    main()
