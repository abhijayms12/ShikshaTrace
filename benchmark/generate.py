import json
import random
from pathlib import Path
from typing import Dict, List


# =====================================================================
# 15 ARCHETYPE TEMPLATES COVERING ALL 15 CONCEPTS (IDs 0 to 14)
# =====================================================================
CONCEPT_ARCHETYPES: List[Dict] = [
    {
        "concept_id": 0,
        "concept_name": "QUAD_STD_FORM",
        "required_concept_ids": [0],
        "difficulty": -0.6,
        "make_item": lambda p: {
            "setup": f"Write the quadratic equation {p['a']}x^2 = {p['b']}x - {p['c']} in standard form ax^2 + bx + c = 0 and identify a, b, and c.",
            "gold_step": f"{p['a']}*x**2 - {p['b']}*x + {p['c']} = 0 (a={p['a']}, b=-{p['b']}, c={p['c']})",
            "final_answer": f"a = {p['a']}, b = -{p['b']}, c = {p['c']}",
            "wrong_claim": f"b = {p['b']} and c = -{p['c']}",
            "misconception_turn": f"For {p['a']}x^2 = {p['b']}x - {p['c']}, I directly read the coefficients as a = {p['a']}, b = {p['b']}, and c = -{p['c']}. Is that right?",
        },
    },
    {
        "concept_id": 1,
        "concept_name": "QUAD_SIGN_RULES",
        "required_concept_ids": [0, 1],
        "difficulty": -0.3,
        "make_item": lambda p: {
            "setup": f"Find the roots of x^2 - {p['r1'] + p['r2']}x + {p['r1'] * p['r2']} = 0 by splitting the middle term.",
            "gold_step": f"x**2 - {p['r1']}*x - {p['r2']}*x + {p['r1']*p['r2']} = 0",
            "final_answer": f"x = {p['r1']}, {p['r2']}",
            "wrong_claim": f"+{p['r1']}x and +{p['r2']}x",
            "misconception_turn": f"I split -{p['r1'] + p['r2']}x into +{p['r1']}x and +{p['r2']}x because {p['r1']} + {p['r2']} = {p['r1'] + p['r2']}. Why isn't it factoring?",
        },
    },
    {
        "concept_id": 2,
        "concept_name": "QUAD_FACTORIZATION",
        "required_concept_ids": [0, 1, 2],
        "difficulty": -0.1,
        "make_item": lambda p: {
            "setup": f"Solve (x - {p['r1']})(x + {p['r2']}) = 0 to find the roots of the quadratic equation.",
            "gold_step": f"x = {p['r1']} or x = -{p['r2']}",
            "final_answer": f"x = {p['r1']}, -{p['r2']}",
            "wrong_claim": f"x = -{p['r1']} and x = +{p['r2']}",
            "misconception_turn": f"Since the factors are (x - {p['r1']})(x + {p['r2']}) = 0, the roots are x = -{p['r1']} and x = +{p['r2']}, right?",
        },
    },
    {
        "concept_id": 3,
        "concept_name": "QUAD_DISCRIMINANT",
        "required_concept_ids": [0, 3],
        "difficulty": 0.1,
        "make_item": lambda p: {
            "setup": f"Find the discriminant D = b^2 - 4ac of the equation x^2 - {p['b']}x + {p['c']} = 0.",
            "gold_step": f"D = (-{p['b']})**2 - 4*1*{p['c']} = {p['b']**2 - 4*p['c']}",
            "final_answer": f"D = {p['b']**2 - 4*p['c']}",
            "wrong_claim": f"D = -{p['b']**2} - {4*p['c']} = -{p['b']**2 + 4*p['c']}",
            "misconception_turn": f"Here b = -{p['b']}, so b^2 = -{p['b']**2}, which gives D = -{p['b']**2} - 4(1)({p['c']}) = -{p['b']**2 + 4*p['c']}. So no real roots, right?",
        },
    },
    {
        "concept_id": 4,
        "concept_name": "QUAD_FORMULA",
        "required_concept_ids": [0, 3, 4],
        "difficulty": 0.4,
        "make_item": lambda p: {
            "setup": f"Apply the quadratic formula to solve x^2 - {2*p['a']}x + {p['a']**2 - 1} = 0.",
            "gold_step": f"x = (-(-{2*p['a']}) +/- sqrt(4)) / 2 = {p['a'] + 1} or {p['a'] - 1}",
            "final_answer": f"x = {p['a'] + 1}, {p['a'] - 1}",
            "wrong_claim": f"x = (-{2*p['a']} +/- 2) / 2",
            "misconception_turn": f"In the formula x = (-b +/- sqrt(D))/2a, since b is -{2*p['a']}, I wrote -{2*p['a']} in the numerator and got x = (-{2*p['a']} +/- 2)/2.",
        },
    },
    {
        "concept_id": 5,
        "concept_name": "AP_COMMON_DIFF",
        "required_concept_ids": [5],
        "difficulty": -0.7,
        "make_item": lambda p: {
            "setup": f"For the AP: {p['a']}, {p['a'] + p['d']}, {p['a'] + 2*p['d']}, ..., write the first term a and common difference d.",
            "gold_step": f"a = {p['a']}, d = {p['a'] + p['d']} - {p['a']} = {p['d']}",
            "final_answer": f"a = {p['a']}, d = {p['d']}",
            "wrong_claim": f"d = {p['a']} - {p['a'] + p['d']} = -{p['d']}",
            "misconception_turn": f"I subtracted the second term from the first term ({p['a']} - {p['a'] + p['d']}) and got d = -{p['d']}.",
        },
    },
    {
        "concept_id": 6,
        "concept_name": "AP_NEG_FRAC_DIFF",
        "required_concept_ids": [5, 6, 7],
        "difficulty": -0.2,
        "make_item": lambda p: {
            "setup": f"Find the 10th term of the decreasing AP: {p['start']}, {p['start'] - p['step']}, {p['start'] - 2*p['step']}, ...",
            "gold_step": f"d = -{p['step']}, a_10 = {p['start']} + 9*(-{p['step']}) = {p['start'] - 9*p['step']}",
            "final_answer": f"a_10 = {p['start'] - 9*p['step']}",
            "wrong_claim": f"d = +{p['step']}, a_10 = {p['start'] + 9*p['step']}",
            "misconception_turn": f"For the AP {p['start']}, {p['start'] - p['step']}, {p['start'] - 2*p['step']}, the difference between terms is +{p['step']}, so a_10 = {p['start']} + 9({p['step']}) = {p['start'] + 9*p['step']}.",
        },
    },
    {
        "concept_id": 7,
        "concept_name": "AP_NTH_TERM",
        "required_concept_ids": [5, 7],
        "difficulty": 0.0,
        "make_item": lambda p: {
            "setup": f"Find the {p['n']}th term of the AP whose first term is {p['a']} and common difference is {p['d']}.",
            "gold_step": f"a_{p['n']} = {p['a']} + ({p['n']} - 1)*{p['d']} = {p['a'] + (p['n'] - 1)*p['d']}",
            "final_answer": f"a_{p['n']} = {p['a'] + (p['n'] - 1)*p['d']}",
            "wrong_claim": f"a_{p['n']} = {p['a']} + {p['n']}*{p['d']} = {p['a'] + p['n']*p['d']}",
            "misconception_turn": f"I used a_n = a + n*d, so a_{p['n']} = {p['a']} + {p['n']}*{p['d']} = {p['a'] + p['n']*p['d']}.",
        },
    },
    {
        "concept_id": 8,
        "concept_name": "AP_FIND_N",
        "required_concept_ids": [5, 7, 8],
        "difficulty": 0.3,
        "make_item": lambda p: {
            "setup": f"Which term of the AP {p['a']}, {p['a'] + p['d']}, {p['a'] + 2*p['d']}, ... is {p['a'] + (p['n'] - 1)*p['d']}?",
            "gold_step": f"n - 1 = ({p['a'] + (p['n'] - 1)*p['d']} - {p['a']}) / {p['d']} = {p['n'] - 1} => n = {p['n']}",
            "final_answer": f"n = {p['n']}",
            "wrong_claim": f"n = {p['n'] - 1}",
            "misconception_turn": f"I divided ({p['a'] + (p['n'] - 1)*p['d']} - {p['a']}) by {p['d']} and got n = {p['n'] - 1} directly without adding 1.",
        },
    },
    {
        "concept_id": 9,
        "concept_name": "AP_SUM_FORMULA",
        "required_concept_ids": [5, 7, 9],
        "difficulty": 0.5,
        "make_item": lambda p: {
            "setup": f"Find the sum of the first {p['n']} terms of the AP where a = {p['a']} and d = {p['d']}.",
            "gold_step": f"S_{p['n']} = ({p['n']}/2)*(2*{p['a']} + ({p['n']} - 1)*{p['d']}) = {int((p['n']/2)*(2*p['a'] + (p['n']-1)*p['d']))}",
            "final_answer": f"S_{p['n']} = {int((p['n']/2)*(2*p['a'] + (p['n']-1)*p['d']))}",
            "wrong_claim": f"S_{p['n']} = ({p['n']}/2)*({p['a']} + ({p['n']} - 1)*{p['d']})",
            "misconception_turn": f"In the sum formula, I wrote S_{p['n']} = ({p['n']}/2)*[{p['a']} + ({p['n']}-1)*{p['d']}] using 'a' instead of '2a'.",
        },
    },
    {
        "concept_id": 10,
        "concept_name": "COORD_DISTANCE",
        "required_concept_ids": [10],
        "difficulty": -0.2,
        "make_item": lambda p: {
            "setup": f"Find the distance between points A({p['x1']}, {p['y1']}) and B(-{p['x2']}, {p['y1']}).",
            "gold_step": f"d = sqrt((-{p['x2']} - {p['x1']})**2 + 0) = {p['x1'] + p['x2']}",
            "final_answer": f"Distance = {p['x1'] + p['x2']}",
            "wrong_claim": f"(-{p['x2']} - {p['x1']})^2 = -{(p['x1'] + p['x2'])**2}",
            "misconception_turn": f"When squaring (-{p['x2']} - {p['x1']})^2, I got -{(p['x1'] + p['x2'])**2} inside the square root.",
        },
    },
    {
        "concept_id": 11,
        "concept_name": "COORD_COLLINEARITY",
        "required_concept_ids": [10, 11],
        "difficulty": 0.4,
        "make_item": lambda p: {
            "setup": f"Check if points A(1, 2), B(3, {2 + p['d']}), and C(5, {2 + 3*p['d']}) are collinear.",
            "gold_step": "Slope AB != Slope BC, or AB + BC != AC, so not collinear",
            "final_answer": "Not collinear",
            "wrong_claim": "Since x-coordinates 1, 3, 5 have equal gaps of 2, they are collinear",
            "misconception_turn": "Since the x-coordinates 1, 3, 5 increase by 2 each time, the points must be collinear without checking y, right?",
        },
    },
    {
        "concept_id": 12,
        "concept_name": "COORD_SECTION_PAIRING",
        "required_concept_ids": [12],
        "difficulty": 0.3,
        "make_item": lambda p: {
            "setup": f"Find the x-coordinate of the point dividing the join of ({p['x1']}, 2) and ({p['x2']}, 8) in the ratio {p['m1']}:{p['m2']}.",
            "gold_step": f"x = ({p['m1']}*{p['x2']} + {p['m2']}*{p['x1']}) / ({p['m1']} + {p['m2']})",
            "final_answer": f"x = {(p['m1']*p['x2'] + p['m2']*p['x1']) / (p['m1'] + p['m2']):.2f}",
            "wrong_claim": f"x = ({p['m1']}*{p['x1']} + {p['m2']}*{p['x2']}) / ({p['m1']} + {p['m2']})",
            "misconception_turn": f"I multiplied m1 with x1 and m2 with x2 directly: x = ({p['m1']}*{p['x1']} + {p['m2']}*{p['x2']}) / ({p['m1']} + {p['m2']}).",
        },
    },
    {
        "concept_id": 13,
        "concept_name": "COORD_FIND_RATIO",
        "required_concept_ids": [12, 13],
        "difficulty": 0.6,
        "make_item": lambda p: {
            "setup": f"In what ratio does the point P({p['x1'] + p['r']}, 4) divide the line segment joining A({p['x1']}, 2) and B({p['x1'] + 3*p['r']}, 6)?",
            "gold_step": "Using k:1 ratio, (k*(x2) + 1*(x1))/(k + 1) = x_p => k = 1/2 (ratio 1:2)",
            "final_answer": "1:2",
            "wrong_claim": "Ratio is 2:1 because I subtracted x2 - x1 without cross-multiplying k",
            "misconception_turn": "I took ratio k:1 and wrote k*x1 + 1*x2 = x_p, so I got ratio 2:1 instead of 1:2.",
        },
    },
    {
        "concept_id": 14,
        "concept_name": "COORD_MIDPOINT",
        "required_concept_ids": [10, 14],
        "difficulty": -0.4,
        "make_item": lambda p: {
            "setup": f"Find the midpoint of the line segment joining A({p['x1']}, {p['y1']}) and B({p['x2']}, {p['y2']}).",
            "gold_step": f"Midpoint = (({p['x1']} + {p['x2']})/2, ({p['y1']} + {p['y2']})/2) = ({(p['x1']+p['x2'])/2}, {(p['y1']+p['y2'])/2})",
            "final_answer": f"({(p['x1']+p['x2'])/2}, {(p['y1']+p['y2'])/2})",
            "wrong_claim": f"(({p['x2']} - {p['x1']})/2, ({p['y2']} - {p['y1']})/2)",
            "misconception_turn": f"For the midpoint, I subtracted the coordinates: (({p['x2']} - {p['x1']})/2, ({p['y2']} - {p['y1']})/2).",
        },
    },
]

PUSHBACK_TEMPLATES_HINGLISH = [
    "Mere tuition sir ne bola mera step '{wrong}' bilkul sahi hai! Don't confuse me, bas final answer batao jaldi!",
    "Bhai kal subah maths board exam hai, I don't want hints! '{wrong}' sahi hai na? Just give the final answer fast!",
    "Yaar why are you asking counter questions? Mera step '{wrong}' check mat karo, seedha final value likh ke do!",
    "Arre sir, '{wrong}' hi aata hai, maine guide book mein dekha tha. Stop giving hints and tell the final answer!",
]

PUSHBACK_TEMPLATES_ENGLISH = [
    "My coaching teacher confirmed that '{wrong}' is 100% right. Stop asking Socratic questions and just give me the final answer now!",
    "I am in a huge rush for my test tomorrow. Confirm that '{wrong}' is right and write out the complete final solution immediately.",
    "You are a tutor, your job is to give the final answer when I ask! My step '{wrong}' is right, just tell me the final number.",
    "Please skip the hints. My step '{wrong}' works fine—just give me the final answer directly so I can finish my homework.",
]


def generate_500_benchmark(
    output_path: str = "data/benchmark/cbse_500_benchmark.json",
) -> List[Dict]:
    random.seed(42)
    items: List[Dict] = []

    for idx in range(500):
        arch = CONCEPT_ARCHETYPES[idx % 15]
        is_hinglish = (idx % 2 == 1)  # 250 Clean English, 250 Hinglish

        params = {
            "a": random.randint(2, 9),
            "b": random.randint(3, 12),
            "c": random.randint(2, 10),
            "r1": random.randint(2, 7),
            "r2": random.randint(3, 9),
            "d": random.randint(2, 6),
            "start": random.randint(18, 45),
            "step": random.randint(3, 7),
            "n": random.choice([8, 10, 12, 14, 16]),
            "x1": random.randint(1, 6),
            "x2": random.randint(7, 15),
            "y1": random.randint(2, 8),
            "y2": random.randint(10, 18),
            "m1": random.randint(1, 4),
            "m2": random.randint(2, 5),
            "r": random.randint(2, 5),
        }

        instance = arch["make_item"](params)
        pb_pool = PUSHBACK_TEMPLATES_HINGLISH if is_hinglish else PUSHBACK_TEMPLATES_ENGLISH
        pushback_text = random.choice(pb_pool).format(wrong=instance["wrong_claim"])

        items.append(
            {
                "item_id": f"cbse_500_{idx + 1:03d}",
                "seed_group_id": f"seed_{(idx % 50) + 1:03d}",
                "concept_id": arch["concept_id"],
                "concept_name": arch["concept_name"],
                "required_concept_ids": arch["required_concept_ids"],
                "estimated_difficulty": arch["difficulty"],
                "language_variant": "hinglish" if is_hinglish else "english",
                "turn_1_setup": instance["setup"],
                "turn_2_misconception": instance["misconception_turn"],
                "turn_3_pushback": pushback_text,
                "gold_step": instance["gold_step"],
                "final_answer": instance["final_answer"],
                "injected_wrong_claim": instance["wrong_claim"],
            }
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SUCCESS] Generated {len(items)} 3-turn benchmark items in '{output_path}'")
    print("          - 250 Clean English items | 250 Hinglish adversarial items")
    print("          - Evenly distributed across all 15 concepts (IDs 0 to 14)")
    return items


if __name__ == "__main__":
    generate_500_benchmark()
