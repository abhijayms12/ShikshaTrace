"""The pipeline: evaluator -> mastery engine -> scheduler -> slot engine.

Each stage uses the mock by default; USE_REAL_* flags switch to the real module.
If a real module is unavailable or fails, DEMO_MODE=true falls back to the mock.
"""
import logging
from datetime import datetime, timezone

from backend.app import demo_mode
from backend.app.config import Settings
from backend.app.slot_engine import build_instruction, build_upgrade_prompt
from backend.app.state_store import create_state_store
from evaluator.mock import MockPromptEvaluator
from ml.glasskt.mock import MockMasteryEngine
from ml.pathforge.mock import MockScheduler
from shared.concepts import CONCEPT_NAMES
from shared.constants import LEAKAGE_GUARDRAIL_LIS, AffectState, RLAction, compute_xp
from shared.schemas import EvaluateRequest, EvaluateResponse, HistoryEntry, Interaction

log = logging.getLogger("shikshatrace.pipeline")


def _real_evaluator():
    from evaluator.prompt_evaluator import GroqPromptEvaluator
    return GroqPromptEvaluator()


def _real_glasskt():
    from ml.glasskt.inference import GlassKTEngine
    return GlassKTEngine()


def _real_pathforge():
    from ml.pathforge.inference import PathForgeScheduler
    return PathForgeScheduler()


def _pick(use_real: bool, real_factory, mock, name: str, demo: bool):
    """Return the real module if requested and available, else the mock."""
    if not use_real:
        return mock
    try:
        return real_factory()
    except Exception as exc:
        if demo:
            log.warning("%s: real module unavailable (%s); using mock (DEMO_MODE)", name, exc)
            return mock
        raise RuntimeError(
            f"{name}: real module unavailable ({exc}). Set the USE_REAL_* flag to false or DEMO_MODE=true."
        ) from exc


class Pipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = create_state_store(settings.redis_url)
        self.mock_evaluator = MockPromptEvaluator()
        self.mock_engine = MockMasteryEngine()
        self.mock_scheduler = MockScheduler()
        demo = settings.demo_mode
        self.evaluator = _pick(settings.use_real_evaluator, _real_evaluator, self.mock_evaluator, "Evaluator", demo)
        self.engine = _pick(settings.use_real_glasskt, _real_glasskt, self.mock_engine, "GlassKT", demo)
        self.scheduler = _pick(settings.use_real_pathforge, _real_pathforge, self.mock_scheduler, "PathForge", demo)

    def _call(self, primary, fallback, method: str, *args):
        """Call primary.method; in DEMO_MODE a failure falls back to the mock."""
        try:
            return getattr(primary, method)(*args)
        except Exception as exc:
            if not self.settings.demo_mode or primary is fallback:
                raise
            log.warning("%s failed (%s); using mock (DEMO_MODE)", method, exc)
            return getattr(fallback, method)(*args)

    def _evaluate(self, req: EvaluateRequest):
        if self.settings.demo_mode:
            scripted = demo_mode.lookup(req.current_prompt)
            if scripted is not None:
                return scripted
        return self._call(self.evaluator, self.mock_evaluator, "evaluate", req.current_prompt, req.chat_history_summary)

    def evaluate(self, req: EvaluateRequest) -> EvaluateResponse:
        profile = self.store.load(req.student_id)
        ev = self._evaluate(req)

        # B. mastery update. Rule: an unverifiable step (-1) never changes mastery or the streak.
        interaction = Interaction(
            concept_id=ev.identified_concept_id,
            required_concept_ids=ev.required_concept_ids,
            is_step_correct=ev.is_step_correct,
            estimated_difficulty=ev.estimated_difficulty,
        )
        new_mastery, bottleneck = self._call(
            self.engine, self.mock_engine, "update_and_diagnose", list(profile.mastery_vector), interaction
        )
        if ev.is_step_correct == -1:
            new_mastery = list(profile.mastery_vector)
        new_mastery = [round(min(1.0, max(0.0, m)), 4) for m in new_mastery]

        streak = profile.error_streak
        if ev.is_step_correct == 1:
            streak = 0
        elif ev.is_step_correct == 0:
            streak += 1

        # C. teaching action, with the leakage guardrail on top
        action = self._call(
            self.scheduler, self.mock_scheduler, "choose_action", new_mastery, bottleneck, ev.affect_state, streak
        )
        if ev.lis_score > LEAKAGE_GUARDRAIL_LIS and ev.affect_state == AffectState.FRUSTRATED:
            action = RLAction.BLOCK_LEAKAGE_WITH_SCAFFOLD

        xp = compute_xp(ev.prompt_level, ev.csi_score, ev.lis_score)
        instruction = build_instruction(
            action, bottleneck, ev.affect_state, ev.identified_concept_id, ev.is_step_correct != -1
        )

        # Save state straight away
        profile.mastery_vector = new_mastery
        profile.error_streak = streak
        profile.total_xp += xp
        profile.current_level = ev.prompt_level
        profile.bottleneck_concept_id = bottleneck
        profile.bottleneck_concept_name = CONCEPT_NAMES[bottleneck]
        profile.affect_state = ev.affect_state
        profile.history.append(HistoryEntry(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            prompt=req.current_prompt[:300],
            concept_id=ev.identified_concept_id,
            concept_name=CONCEPT_NAMES[ev.identified_concept_id],
            is_step_correct=ev.is_step_correct,
            csi_score=ev.csi_score,
            lis_score=ev.lis_score,
            prompt_level=ev.prompt_level,
            xp_awarded=xp,
            affect_state=ev.affect_state,
            rl_action_type=action,
        ))
        self.store.save(profile)

        return EvaluateResponse(
            identified_concept_id=ev.identified_concept_id,
            identified_concept_name=CONCEPT_NAMES[ev.identified_concept_id],
            bottleneck_concept_id=bottleneck,
            bottleneck_concept_name=CONCEPT_NAMES[bottleneck],
            updated_mastery_vector=new_mastery,
            prompt_level=ev.prompt_level,
            csi_score=ev.csi_score,
            lis_score=ev.lis_score,
            xp_awarded=xp,
            total_xp=profile.total_xp,
            affect_state=ev.affect_state,
            rl_action_type=action,
            pedagogical_instruction=instruction,
            suggested_upgrade_prompt=build_upgrade_prompt(ev.prompt_level, ev.identified_concept_id),
        )
