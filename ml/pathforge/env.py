"""CBSEStudentEnv Gymnasium environment (Member 2).

TODO(member-2): observation = 18 floats, action space = Discrete(5), reward =
10 * mastery gain - 0.05 per turn - 0.20 for a hard problem to a frustrated student;
episode ends at average mastery 0.85. Days 1-4 use a simple IRT rule, Day 5 swaps in GlassKT.
"""
