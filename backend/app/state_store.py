"""Student state store: in-memory dict by default, Redis when REDIS_URL is set.

Redis layout: `student:{id}:mastery` holds the 15-number vector (JSON list);
`student:{id}:meta` holds the rest of the profile (XP, streak, history).
"""
import json
import logging

from shared.constants import mastery_key
from shared.schemas import StudentProfile

log = logging.getLogger("shikshatrace.state")
MAX_HISTORY = 200


class InMemoryStateStore:
    def __init__(self):
        self._data: dict[str, str] = {}

    def load(self, student_id: str) -> StudentProfile:
        raw = self._data.get(student_id)
        if raw is None:
            return StudentProfile(student_id=student_id)  # cold start
        return StudentProfile.model_validate_json(raw)

    def save(self, profile: StudentProfile) -> None:
        profile.history = profile.history[-MAX_HISTORY:]
        self._data[profile.student_id] = profile.model_dump_json()

    def reset(self, student_id: str) -> StudentProfile:
        self._data.pop(student_id, None)
        return StudentProfile(student_id=student_id)


class RedisStateStore:
    def __init__(self, redis_url: str):
        import redis  # imported lazily so the in-memory default needs no Redis

        self._r = redis.Redis.from_url(redis_url, decode_responses=True)
        self._r.ping()

    @staticmethod
    def _meta_key(student_id: str) -> str:
        return f"student:{student_id}:meta"

    def load(self, student_id: str) -> StudentProfile:
        mastery_raw = self._r.get(mastery_key(student_id))
        if mastery_raw is None:
            return StudentProfile(student_id=student_id)  # cold start
        meta = json.loads(self._r.get(self._meta_key(student_id)) or "{}")
        return StudentProfile(student_id=student_id, mastery_vector=json.loads(mastery_raw), **meta)

    def save(self, profile: StudentProfile) -> None:
        profile.history = profile.history[-MAX_HISTORY:]
        self._r.set(mastery_key(profile.student_id), json.dumps(profile.mastery_vector))
        meta = profile.model_dump(mode="json", exclude={"student_id", "mastery_vector"})
        self._r.set(self._meta_key(profile.student_id), json.dumps(meta))

    def reset(self, student_id: str) -> StudentProfile:
        self._r.delete(mastery_key(student_id), self._meta_key(student_id))
        return StudentProfile(student_id=student_id)


def create_state_store(redis_url: str = ""):
    if redis_url:
        try:
            return RedisStateStore(redis_url)
        except Exception as exc:  # DEMO_MODE-style resilience: never block the demo on Redis
            log.warning("Redis unavailable (%s); falling back to in-memory store", exc)
    return InMemoryStateStore()
