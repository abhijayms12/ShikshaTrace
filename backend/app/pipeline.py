"""The pipeline orchestration layer: Evaluator -> GlassKT -> PathForge -> Slot Engine -> State Store.

Orchestrates Phase A Part 4 pipeline with deterministic mocks or real modules behind USE_REAL_* flags,
supporting DEMO_MODE fallback.
"""
import logging
from datetime import datetime, timezone

from backend.app import demo_mode
from backend.app.config import Settings
from backend.app.slot_engine import SlotEngine, build_instruction, build_upgrade_prompt
from backend.app.state_store import create_state_store
from evaluator.mock import MockPromptEvaluator
from glasskt import MockGlassKTEngine
from ml.pathforge.mock import MockScheduler
from shared.concepts import CONCEPT_NAMES
from shared.constants import LEAKAGE_GUARDRAIL_LIS, AffectState, RLAction, compute_xp
from shared.schemas import (
    EvaluateRequest,
    EvaluateResponse,
    HistoryEntry,
    Interaction,
    PromptEvaluationRequest,
    PromptEvaluationResponse,
)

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
    """Return real module if requested and available; otherwise fallback to mock."""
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


class OrchestrationPipeline:
    """End-to-end orchestration pipeline for ShikshaTrace."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = create_state_store(
            settings.redis_url,
            supabase_url=settings.supabase_url,
            supabase_key=settings.supabase_key,
        )
        self.slot_engine = SlotEngine()
        self.mock_evaluator = MockPromptEvaluator()
        self.mock_engine = MockGlassKTEngine(q_matrix_path="data/q_matrix.json")
        self.mock_scheduler = MockScheduler()
        demo = settings.demo_mode
        self.evaluator = _pick(
            settings.use_real_evaluator, _real_evaluator, self.mock_evaluator, "Evaluator", demo
        )
        self.engine = _pick(settings.use_real_glasskt, _real_glasskt, self.mock_engine, "GlassKT", demo)
        self.scheduler = _pick(
            settings.use_real_pathforge, _real_pathforge, self.mock_scheduler, "PathForge", demo
        )

    def _call(self, primary, fallback, method: str, *args):
        """Call primary.method with fallback in DEMO_MODE if primary fails."""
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
        return self._call(
            self.evaluator,
            self.mock_evaluator,
            "evaluate",
            req.current_prompt,
            req.chat_history_summary,
        )

    def evaluate(self, req: EvaluateRequest | PromptEvaluationRequest) -> PromptEvaluationResponse:
        """Execute full evaluation turn:

        1. Evaluator Step
        2. XP Calculation
        3. GlassKT Step
        4. PathForge Step
        5. Guardrail Rule
        6. Slot Engine Step
        7. State Store Commit
        8. Return validated PromptEvaluationResponse
        """
        # Step 1: Load student profile & evaluate prompt
        profile = self.store.get_student_state(req.student_id)
        ev = self._evaluate(req)

        # Step 2: Calculate XP
        xp = compute_xp(ev.prompt_level, ev.csi_score, ev.lis_score)

        # Step 3: GlassKT Step
        engine_history = self.store.get_engine_history(req.student_id)
        new_interaction = {
            "concept_id": ev.identified_concept_id,
            "required_concept_ids": list(ev.required_concept_ids),
            "correct": ev.is_step_correct,
            "difficulty": ev.estimated_difficulty,
        }
        out = self._call(
            self.engine,
            self.mock_engine,
            "update_and_diagnose",
            engine_history,
            new_interaction,
        )
        new_mastery = out["mastery_vector"]
        bottleneck = out["bottleneck_concept_id"]
        if ev.is_step_correct != -1:
            self.store.set_engine_history(req.student_id, out.get("history", []))

        # Update error streak logic
        streak = profile.error_streak
        if ev.is_step_correct == 1:
            streak = 0
        elif ev.is_step_correct == 0:
            streak += 1

        # Step 4: PathForge Step
        action = self._call(
            self.scheduler,
            self.mock_scheduler,
            "choose_action",
            new_mastery,
            bottleneck,
            ev.affect_state,
            streak,
        )

        # Step 5: Guardrail Rule (LIS > 0.85 & frustrated/rushed, or LIS >= 0.90 -> BLOCK_LEAKAGE_WITH_SCAFFOLD)
        if (
            ev.lis_score > LEAKAGE_GUARDRAIL_LIS
            and ev.affect_state in (AffectState.FRUSTRATED, AffectState.RUSHED)
        ) or ev.lis_score >= 0.90:
            action = RLAction.BLOCK_LEAKAGE_WITH_SCAFFOLD

        # Step 6: Slot Engine Step
        instruction, upgrade_prompt = self.slot_engine.generate(
            action=action,
            bottleneck_id=bottleneck,
            affect=ev.affect_state,
            prompt_level=ev.prompt_level,
            concept_id=ev.identified_concept_id,
            step_verified=(ev.is_step_correct != -1),
        )

        # Step 7: Commit updated mastery and total_xp to StateStore
        profile.mastery_vector = new_mastery
        profile.error_streak = streak
        profile.total_xp += xp
        profile.current_level = ev.prompt_level
        profile.bottleneck_concept_id = bottleneck
        profile.bottleneck_concept_name = CONCEPT_NAMES[bottleneck]
        profile.affect_state = ev.affect_state
        profile.history.append(
            HistoryEntry(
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
            )
        )
        self.store.update_student_state(profile)

        # Step 8: Return validated PromptEvaluationResponse instance
        return PromptEvaluationResponse(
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
            suggested_upgrade_prompt=upgrade_prompt,
        )


Pipeline = OrchestrationPipeline
