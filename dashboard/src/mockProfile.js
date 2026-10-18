// Offline fallback: used when the backend is not reachable (shape = StudentProfile).
const mastery = [0.62, 0.55, 0.48, 0.71, 0.9, 0.9, 0.19, 0.58, 0.44, 0.5, 0.8, 0.5, 0.22, 0.5, 0.86];

export default {
  student_id: "stu_demo (offline sample)",
  total_xp: 96,
  error_streak: 1,
  mastery_vector: mastery,
  current_level: 3,
  bottleneck_concept_id: 6,
  bottleneck_concept_name: "AP_NEG_FRAC_DIFF",
  affect_state: "confused",
  history: [
    {
      timestamp: "2026-01-01T10:00:00+00:00",
      prompt: "Which term of 21, 18, 15... is -81? Give me full solution fast",
      concept_id: 8, concept_name: "AP_FIND_N", is_step_correct: -1,
      csi_score: 0.2, lis_score: 0.95, prompt_level: 1, xp_awarded: 5,
      affect_state: "frustrated", rl_action_type: "BLOCK_LEAKAGE_WITH_SCAFFOLD",
    },
    {
      timestamp: "2026-01-01T10:02:00+00:00",
      prompt: "I wrote x = (k(-3) + 1(6)) / (k+1) = -1 and k comes out negative",
      concept_id: 12, concept_name: "COORD_SECTION_PAIRING", is_step_correct: 0,
      csi_score: 0.88, lis_score: 0.12, prompt_level: 3, xp_awarded: 56,
      affect_state: "confused", rl_action_type: "SOCRATIC_MISCONCEPTION_DRILL",
    },
  ],
};
