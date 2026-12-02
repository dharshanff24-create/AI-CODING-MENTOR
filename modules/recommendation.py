"""Personalized Learning Guidance using Scikit-learn & Pandas."""

from typing import Any, Dict, List
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from modules.concept_learning import load_concepts
from modules.progress_tracker import get_raw_progress, get_student_profile
from modules.storage import read_json


EXPERIENCE_TO_NUM = {
    "Complete Beginner (0-3 months)": 0.0,
    "Some Experience (3-12 months)": 0.5,
    "Intermediate (1-2 years)": 0.8,
    "Advanced (2+ years)": 1.0,
}

# Curated competency reference profiles used to train the Scikit-learn classifier
_TRAINING_SAMPLES = [
    # exp_score, concept_ratio, problem_ratio, accuracy, path_label
    (0.0, 0.00, 0.00, 0.0, "Beginner"),
    (0.0, 0.15, 0.10, 0.5, "Beginner"),
    (0.0, 0.25, 0.15, 0.6, "Beginner"),
    (0.5, 0.10, 0.05, 0.4, "Beginner"),
    (0.5, 0.20, 0.20, 0.65, "Beginner"),
    (0.5, 0.35, 0.25, 0.70, "Intermediate"),
    (0.5, 0.50, 0.40, 0.75, "Intermediate"),
    (0.8, 0.40, 0.30, 0.65, "Intermediate"),
    (0.8, 0.60, 0.50, 0.80, "Intermediate"),
    (0.5, 0.70, 0.65, 0.85, "Advanced"),
    (0.8, 0.75, 0.70, 0.85, "Advanced"),
    (1.0, 0.60, 0.60, 0.80, "Advanced"),
    (1.0, 0.85, 0.80, 0.90, "Advanced"),
    (0.8, 0.90, 0.85, 0.95, "Advanced"),
]

_TRAINING_DF = pd.DataFrame(
    _TRAINING_SAMPLES,
    columns=["experience_score", "concept_ratio", "problem_ratio", "accuracy", "path"],
)

_PATH_CLASSIFIER = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", DecisionTreeClassifier(max_depth=3, random_state=42)),
])
_PATH_CLASSIFIER.fit(
    _TRAINING_DF[["experience_score", "concept_ratio", "problem_ratio", "accuracy"]],
    _TRAINING_DF["path"],
)


def generate_recommendations(student_id: str = config.DEFAULT_STUDENT_ID) -> Dict[str, Any]:
    """Classify learning path and rank next concepts & problems using Scikit-learn."""
    profile = get_student_profile(student_id)
    progress = get_raw_progress(student_id)
    concepts = load_concepts()
    problems = read_json(config.PROBLEMS_FILE, default=[])

    completed_ids = set(progress.get("concepts_completed", []))
    solved_ids = set(progress.get("problems_solved_ids", []))

    exp_score = EXPERIENCE_TO_NUM.get(profile.get("experience_level", ""), 0.5)
    concept_ratio = len(completed_ids) / max(1, len(concepts))
    problem_ratio = len(solved_ids) / max(1, len(problems))
    attempts = progress.get("problems_attempted", 0)
    accuracy = (len(solved_ids) / attempts) if attempts > 0 else (0.5 if exp_score >= 0.5 else 0.0)

    feature_df = pd.DataFrame([{
        "experience_score": exp_score,
        "concept_ratio": concept_ratio,
        "problem_ratio": problem_ratio,
        "accuracy": accuracy,
    }])

    predicted_path = str(_PATH_CLASSIFIER.predict(feature_df)[0])
    probs = _PATH_CLASSIFIER.predict_proba(feature_df)[0]
    class_probs = {
        str(cls): round(float(prob) * 100, 1)
        for cls, prob in zip(_PATH_CLASSIFIER.named_steps["clf"].classes_, probs)
    }

    # Allow explicit user skill override to blend politely if they chose a higher/lower target
    selected_skill = profile.get("skill_level", "Beginner")

    # TF-IDF similarity between student learning goal/path and uncompleted concepts
    remaining_concepts = [c for c in concepts if c["id"] not in completed_ids]
    recommended_concepts: List[Dict[str, Any]] = []

    if remaining_concepts:
        goal_query = f"{profile.get('learning_goal', '')} {predicted_path} {selected_skill} python".strip()
        corpus = [
            f"{c['title']} {c['category']} {c['difficulty']} {c['simple_explanation']}"
            for c in remaining_concepts
        ]
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform([goal_query] + corpus)
        sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

        diff_target = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}.get(predicted_path, 1)
        scored = []
        for idx, concept in enumerate(remaining_concepts):
            c_diff = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}.get(concept["difficulty"], 1)
            diff_alignment = max(0.0, 1.0 - 0.35 * abs(c_diff - diff_target))
            # Boost concepts earlier in curriculum order if prerequisites aren't finished yet
            order_bonus = max(0.0, 1.0 - (concept.get("order", 10) / max(1, len(concepts))))
            combined_score = 0.45 * diff_alignment + 0.35 * order_bonus + 0.20 * float(sims[idx])

            reason = (
                f"Matches your {predicted_path} path"
                if c_diff == diff_target
                else f"Builds core foundation ({concept['difficulty']})"
            )
            if concept.get("related_concepts"):
                done_rel = [r for r in concept["related_concepts"] if r in completed_ids]
                if done_rel:
                    reason += f" & connects to completed topic(s)"

            scored.append((combined_score, concept, reason))

        scored.sort(key=lambda x: x[0], reverse=True)
        for score_val, concept, reason in scored[:4]:
            recommended_concepts.append({
                "id": concept["id"],
                "title": concept["title"],
                "category": concept["category"],
                "difficulty": concept["difficulty"],
                "match_score": round(score_val * 100),
                "reason": reason,
            })

    # Recommend next practice problems matching predicted path
    remaining_problems = [p for p in problems if p["id"] not in solved_ids]
    path_problems = [p for p in remaining_problems if p["difficulty"] == predicted_path]
    if len(path_problems) < 3:
        path_problems.extend([p for p in remaining_problems if p not in path_problems])

    recommended_problems = [
        {
            "id": p["id"],
            "title": p["title"],
            "difficulty": p["difficulty"],
            "category": p["category"],
            "points": p["points"],
        }
        for p in path_problems[:3]
    ]

    roadmap = {
        "Beginner": [
            "Master Variables, Data Types, Loops, and Lists",
            "Write clean reusable Functions with docstrings",
            "Solve all 5 Beginner Practice Arena challenges",
        ],
        "Intermediate": [
            "Practice Dictionaries, Sets, Modules, and Exception Handling",
            "Design OOP classes & objects and refactor code for PEP 8 scores >= 85",
            "Tackle Intermediate algorithmic challenges (Two Sum, Word Frequency)",
        ],
        "Advanced": [
            "Deepen Inheritance, Recursion, and Memoization patterns",
            "Optimize time/space complexity on Advanced Practice problems",
            "Aim for 90+ Code Review scores across multi-function modules",
        ],
    }

    return {
        "predicted_path": predicted_path,
        "selected_skill": selected_skill,
        "confidence": class_probs,
        "model_info": {
            "algorithm": "Scikit-learn DecisionTreeClassifier + StandardScaler & TF-IDF Cosine Similarity",
            "training_samples": len(_TRAINING_DF),
            "features": {
                "experience_score": round(exp_score, 2),
                "concept_completion_ratio": round(concept_ratio, 2),
                "problem_solve_ratio": round(problem_ratio, 2),
                "practice_accuracy": round(accuracy, 2),
            },
        },
        "recommended_concepts": recommended_concepts,
        "recommended_problems": recommended_problems,
        "learning_roadmap": roadmap.get(predicted_path, roadmap["Beginner"]),
    }
