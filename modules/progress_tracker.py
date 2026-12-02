"""Student progress tracking, Pandas analytics, and gamification engine."""

from datetime import datetime, date
from typing import Any, Dict, List
import pandas as pd

import config
from modules.concept_learning import load_concepts
from modules.storage import read_json, write_json


LEVEL_THRESHOLDS = [
    (0, "Level 1: Syntax Explorer"),
    (100, "Level 2: Python Apprentice"),
    (250, "Level 3: Logic Builder"),
    (450, "Level 4: Algorithm Crafter"),
    (700, "Level 5: Python Architect"),
]

BADGE_DEFINITIONS = [
    {
        "id": "first-program",
        "title": "First Program",
        "description": "Completed your first code analysis or solved your first problem.",
        "icon": "rocket",
        "points_bonus": 15,
    },
    {
        "id": "python-beginner",
        "title": "Python Beginner",
        "description": "Completed at least 3 foundational Python concepts.",
        "icon": "book",
        "points_bonus": 25,
    },
    {
        "id": "concept-collector",
        "title": "Concept Collector",
        "description": "Mastered 8 or more core Python concepts.",
        "icon": "layers",
        "points_bonus": 50,
    },
    {
        "id": "debugging-expert",
        "title": "Debugging Expert",
        "description": "Ran 3 or more error detections or interactive debugging sessions.",
        "icon": "bug",
        "points_bonus": 30,
    },
    {
        "id": "clean-code-advocate",
        "title": "Clean Code Advocate",
        "description": "Achieved a Code Review quality score of 85 or higher.",
        "icon": "sparkles",
        "points_bonus": 35,
    },
    {
        "id": "five-problems-solved",
        "title": "Problem Solver (5+)",
        "description": "Solved 5 Python coding challenges in the Practice Arena.",
        "icon": "trophy",
        "points_bonus": 40,
    },
    {
        "id": "ten-problems-solved",
        "title": "10 Problems Solved",
        "description": "Solved 10 Python coding challenges across difficulty levels.",
        "icon": "award",
        "points_bonus": 75,
    },
    {
        "id": "coding-champion",
        "title": "Coding Champion",
        "description": "Reached 500+ total learning points.",
        "icon": "crown",
        "points_bonus": 100,
    },
]


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _today_str() -> str:
    return date.today().isoformat()


def _default_student(student_id: str) -> Dict[str, Any]:
    return {
        "student_id": student_id,
        "name": "Dharshan M",
        "company": "Data Alcott Systems",
        "task_id": "AI-LT-005",
        "role": "Data Science & AI Intern",
        "skill_level": "Beginner",
        "experience_level": "Some Experience (3-12 months)",
        "learning_goal": "Data Science & Python Mastery",
        "preferred_pace": "Balanced",
        "daily_target_minutes": 45,
        "joined_at": _today_str(),
        "preferences": {
            "show_hints": True,
            "beginner_friendly_explanations": True,
            "auto_format_suggestions": True,
        },
    }


def _default_progress(student_id: str) -> Dict[str, Any]:
    return {
        "student_id": student_id,
        "total_sessions": 1,
        "concepts_completed": [],
        "problems_attempted": 0,
        "problems_solved_ids": [],
        "problem_attempts_by_id": {},
        "total_score": 0,
        "streak_days": 1,
        "last_active_date": _today_str(),
        "code_analyses_count": 0,
        "errors_fixed_count": 0,
        "reviews_completed_count": 0,
        "last_review_score": None,
        "badges": [],
        "recent_activities": [
            {
                "timestamp": _now_str(),
                "module": "System",
                "action": "Initialized AI Coding Mentor Guide workspace",
                "points": 0,
            }
        ],
        "daily_activity": [
            {"date": _today_str(), "sessions": 1, "points": 0, "actions": 1}
        ],
        "chat_history": [],
    }


def get_student_profile(student_id: str = config.DEFAULT_STUDENT_ID) -> Dict[str, Any]:
    """Load the student profile, creating defaults if missing."""
    students = read_json(config.STUDENTS_FILE, default={})
    if student_id not in students:
        students[student_id] = _default_student(student_id)
        write_json(config.STUDENTS_FILE, students)
    return students[student_id]


def update_student_profile(
    updates: Dict[str, Any], student_id: str = config.DEFAULT_STUDENT_ID
) -> Dict[str, Any]:
    """Update profile fields and persist to students.json."""
    students = read_json(config.STUDENTS_FILE, default={})
    profile = students.get(student_id, _default_student(student_id))

    allowed_fields = {
        "name",
        "skill_level",
        "experience_level",
        "learning_goal",
        "preferred_pace",
        "daily_target_minutes",
    }
    for key in allowed_fields:
        if key in updates and updates[key] not in (None, ""):
            profile[key] = updates[key]

    if isinstance(updates.get("preferences"), dict):
        prefs = profile.setdefault("preferences", {})
        for k, v in updates["preferences"].items():
            prefs[k] = bool(v)

    students[student_id] = profile
    write_json(config.STUDENTS_FILE, students)
    record_activity("Profile", "Updated learning preferences and student profile", 0, student_id)
    return profile


def get_raw_progress(student_id: str = config.DEFAULT_STUDENT_ID) -> Dict[str, Any]:
    """Load raw student progress dict from progress.json."""
    all_progress = read_json(config.PROGRESS_FILE, default={})
    if student_id not in all_progress:
        all_progress[student_id] = _default_progress(student_id)
        write_json(config.PROGRESS_FILE, all_progress)
    return all_progress[student_id]


def _save_raw_progress(progress: Dict[str, Any], student_id: str) -> None:
    all_progress = read_json(config.PROGRESS_FILE, default={})
    all_progress[student_id] = progress
    write_json(config.PROGRESS_FILE, all_progress)


def _update_streak_and_daily(progress: Dict[str, Any], points_added: int) -> None:
    today = _today_str()
    last_date = progress.get("last_active_date")
    if last_date and last_date != today:
        try:
            delta = (date.fromisoformat(today) - date.fromisoformat(last_date)).days
            if delta == 1:
                progress["streak_days"] = progress.get("streak_days", 1) + 1
            elif delta > 1:
                progress["streak_days"] = 1
        except ValueError:
            progress["streak_days"] = max(1, progress.get("streak_days", 1))
    progress["last_active_date"] = today

    daily = progress.setdefault("daily_activity", [])
    today_entry = next((d for d in daily if d.get("date") == today), None)
    if today_entry is None:
        today_entry = {"date": today, "sessions": 1, "points": 0, "actions": 0}
        daily.append(today_entry)
    today_entry["points"] = today_entry.get("points", 0) + max(0, points_added)
    today_entry["actions"] = today_entry.get("actions", 0) + 1
    progress["daily_activity"] = daily[-14:]


def _evaluate_badges(progress: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Unlock any newly earned badges based on real progress counters."""
    unlocked = {b["id"]: b for b in progress.get("badges", [])}
    solved_count = len(progress.get("problems_solved_ids", []))
    concepts_count = len(progress.get("concepts_completed", []))
    analyses_count = progress.get("code_analyses_count", 0)
    errors_count = progress.get("errors_fixed_count", 0)
    last_review = progress.get("last_review_score") or 0
    total_score = progress.get("total_score", 0)

    checks = {
        "first-program": (analyses_count >= 1 or solved_count >= 1),
        "python-beginner": concepts_count >= 3,
        "concept-collector": concepts_count >= 8,
        "debugging-expert": errors_count >= 3,
        "clean-code-advocate": last_review >= 85,
        "five-problems-solved": solved_count >= 5,
        "ten-problems-solved": solved_count >= 10,
        "coding-champion": total_score >= 500,
    }

    newly_unlocked = []
    for badge_def in BADGE_DEFINITIONS:
        bid = badge_def["id"]
        if checks.get(bid) and bid not in unlocked:
            entry = {
                "id": bid,
                "title": badge_def["title"],
                "description": badge_def["description"],
                "icon": badge_def["icon"],
                "unlocked_at": _now_str(),
            }
            unlocked[bid] = entry
            newly_unlocked.append(entry)

    progress["badges"] = list(unlocked.values())
    return newly_unlocked


def compute_level(score: int) -> Dict[str, Any]:
    """Return current level label and XP progress toward next level."""
    current_title = LEVEL_THRESHOLDS[0][1]
    current_floor = 0
    next_threshold = LEVEL_THRESHOLDS[1][0]

    for idx, (threshold, title) in enumerate(LEVEL_THRESHOLDS):
        if score >= threshold:
            current_title = title
            current_floor = threshold
            if idx + 1 < len(LEVEL_THRESHOLDS):
                next_threshold = LEVEL_THRESHOLDS[idx + 1][0]
            else:
                next_threshold = threshold + 300

    span = max(1, next_threshold - current_floor)
    pct = min(100, round(((score - current_floor) / span) * 100))
    return {
        "level_title": current_title,
        "current_score": score,
        "next_threshold": next_threshold,
        "progress_pct": pct,
    }


def record_activity(
    module: str,
    action: str,
    points: int = 0,
    student_id: str = config.DEFAULT_STUDENT_ID,
    counter_field: str = "",
) -> Dict[str, Any]:
    """Append an activity log item, increment counters/score, and evaluate badges."""
    progress = get_raw_progress(student_id)
    if counter_field:
        progress[counter_field] = progress.get(counter_field, 0) + 1
    if points > 0:
        progress["total_score"] = progress.get("total_score", 0) + points

    _update_streak_and_daily(progress, points)
    activities = progress.setdefault("recent_activities", [])
    activities.insert(
        0,
        {
            "timestamp": _now_str(),
            "module": module,
            "action": action,
            "points": points,
        },
    )
    progress["recent_activities"] = activities[:25]
    new_badges = _evaluate_badges(progress)
    _save_raw_progress(progress, student_id)
    return {"progress": progress, "new_badges": new_badges}


def start_new_session(student_id: str = config.DEFAULT_STUDENT_ID) -> Dict[str, Any]:
    """Increment total session count when starting a fresh session."""
    progress = get_raw_progress(student_id)
    progress["total_sessions"] = progress.get("total_sessions", 0) + 1
    today = _today_str()
    daily = progress.setdefault("daily_activity", [])
    today_entry = next((d for d in daily if d.get("date") == today), None)
    if today_entry is None:
        daily.append({"date": today, "sessions": 1, "points": 0, "actions": 1})
    else:
        today_entry["sessions"] = today_entry.get("sessions", 0) + 1
    _save_raw_progress(progress, student_id)
    return progress


def mark_concept_completed(
    concept_id: str, concept_title: str, student_id: str = config.DEFAULT_STUDENT_ID
) -> Dict[str, Any]:
    """Toggle/mark a concept completed and award 15 XP on first completion."""
    progress = get_raw_progress(student_id)
    completed = progress.setdefault("concepts_completed", [])
    points_awarded = 0
    already_done = concept_id in completed
    if not already_done:
        completed.append(concept_id)
        points_awarded = 15
        progress["total_score"] = progress.get("total_score", 0) + points_awarded
        _update_streak_and_daily(progress, points_awarded)
        progress.setdefault("recent_activities", []).insert(
            0,
            {
                "timestamp": _now_str(),
                "module": "Concept Library",
                "action": f"Completed concept: {concept_title}",
                "points": points_awarded,
            },
        )
        progress["recent_activities"] = progress["recent_activities"][:25]
    new_badges = _evaluate_badges(progress)
    _save_raw_progress(progress, student_id)
    return {
        "already_completed": already_done,
        "points_awarded": points_awarded,
        "concepts_completed": completed,
        "new_badges": new_badges,
        "total_score": progress["total_score"],
    }


def record_practice_submission(
    problem: Dict[str, Any],
    passed: bool,
    student_id: str = config.DEFAULT_STUDENT_ID,
) -> Dict[str, Any]:
    """Record a practice submission, award points once per problem, and update badges."""
    progress = get_raw_progress(student_id)
    prob_id = problem["id"]
    progress["problems_attempted"] = progress.get("problems_attempted", 0) + 1

    attempts_map = progress.setdefault("problem_attempts_by_id", {})
    attempts_map[prob_id] = attempts_map.get(prob_id, 0) + 1

    solved_ids = progress.setdefault("problems_solved_ids", [])
    points_awarded = 0
    if passed and prob_id not in solved_ids:
        solved_ids.append(prob_id)
        points_awarded = int(problem.get("points", 20))
        progress["total_score"] = progress.get("total_score", 0) + points_awarded

    _update_streak_and_daily(progress, points_awarded)
    status_label = "Solved" if passed else "Attempted"
    progress.setdefault("recent_activities", []).insert(
        0,
        {
            "timestamp": _now_str(),
            "module": "Practice Arena",
            "action": f"{status_label}: {problem['title']} ({problem['difficulty']})",
            "points": points_awarded,
        },
    )
    progress["recent_activities"] = progress["recent_activities"][:25]
    new_badges = _evaluate_badges(progress)
    _save_raw_progress(progress, student_id)
    return {
        "points_awarded": points_awarded,
        "new_badges": new_badges,
        "total_score": progress["total_score"],
        "problems_solved": len(solved_ids),
    }


def record_code_review(score: int, student_id: str = config.DEFAULT_STUDENT_ID) -> Dict[str, Any]:
    """Record a completed code review and update highest/latest review metrics."""
    progress = get_raw_progress(student_id)
    progress["reviews_completed_count"] = progress.get("reviews_completed_count", 0) + 1
    progress["last_review_score"] = score
    points_awarded = 10 if score >= 80 else 5
    progress["total_score"] = progress.get("total_score", 0) + points_awarded
    _update_streak_and_daily(progress, points_awarded)
    progress.setdefault("recent_activities", []).insert(
        0,
        {
            "timestamp": _now_str(),
            "module": "Code Review",
            "action": f"Reviewed Python code (Quality Score: {score}/100)",
            "points": points_awarded,
        },
    )
    progress["recent_activities"] = progress["recent_activities"][:25]
    new_badges = _evaluate_badges(progress)
    _save_raw_progress(progress, student_id)
    return {"points_awarded": points_awarded, "new_badges": new_badges}


def append_chat_turn(
    user_msg: str, mentor_reply: str, mode: str, student_id: str = config.DEFAULT_STUDENT_ID
) -> None:
    """Persist chatbot conversation turns inside progress.json."""
    progress = get_raw_progress(student_id)
    history = progress.setdefault("chat_history", [])
    history.append(
        {
            "timestamp": _now_str(),
            "user": user_msg,
            "mentor": mentor_reply,
            "mode": mode,
        }
    )
    progress["chat_history"] = history[-30:]
    _save_raw_progress(progress, student_id)


def clear_chat_history(student_id: str = config.DEFAULT_STUDENT_ID) -> None:
    """Clear stored chatbot history for the student."""
    progress = get_raw_progress(student_id)
    progress["chat_history"] = []
    _save_raw_progress(progress, student_id)


def get_analytics_summary(student_id: str = config.DEFAULT_STUDENT_ID) -> Dict[str, Any]:
    """Compute Pandas-backed summary statistics and Chart.js series."""
    profile = get_student_profile(student_id)
    progress = get_raw_progress(student_id)
    concepts = load_concepts()
    problems = read_json(config.PROBLEMS_FILE, default=[])

    completed_set = set(progress.get("concepts_completed", []))
    solved_set = set(progress.get("problems_solved_ids", []))

    # Use Pandas DataFrame to summarize concept completion by category & difficulty
    concepts_df = pd.DataFrame(concepts)
    if not concepts_df.empty:
        concepts_df["completed"] = concepts_df["id"].isin(completed_set)
        cat_stats = (
            concepts_df.groupby("category")["completed"]
            .agg(["sum", "count"])
            .reset_index()
            .rename(columns={"sum": "completed", "count": "total"})
            .to_dict(orient="records")
        )
    else:
        cat_stats = []

    # Problems breakdown by difficulty using Pandas
    problems_df = pd.DataFrame(problems)
    if not problems_df.empty:
        problems_df["solved"] = problems_df["id"].isin(solved_set)
        diff_order = ["Beginner", "Intermediate", "Advanced"]
        diff_grouped = (
            problems_df.groupby("difficulty")["solved"]
            .agg(["sum", "count"])
            .reindex(diff_order, fill_value=0)
            .reset_index()
        )
        problem_stats = [
            {
                "difficulty": row["difficulty"],
                "solved": int(row["sum"]),
                "total": int(row["count"]),
            }
            for _, row in diff_grouped.iterrows()
        ]
    else:
        problem_stats = []

    daily = progress.get("daily_activity", [])
    daily_df = pd.DataFrame(daily) if daily else pd.DataFrame(columns=["date", "sessions", "points", "actions"])
    chart_daily = {
        "labels": daily_df["date"].tolist(),
        "points": [int(x) for x in daily_df["points"].tolist()],
        "actions": [int(x) for x in daily_df["actions"].tolist()],
    }

    total_concepts = len(concepts)
    completed_concepts = len(completed_set)
    total_problems = len(problems)
    solved_problems = len(solved_set)
    attempts = progress.get("problems_attempted", 0)
    accuracy = round((solved_problems / attempts) * 100, 1) if attempts > 0 else 0.0

    level_info = compute_level(progress.get("total_score", 0))
    unlocked_ids = {b["id"] for b in progress.get("badges", [])}
    all_badges = [
        {
            **b,
            "unlocked": b["id"] in unlocked_ids,
            "unlocked_at": next(
                (ub.get("unlocked_at") for ub in progress.get("badges", []) if ub["id"] == b["id"]),
                None,
            ),
        }
        for b in BADGE_DEFINITIONS
    ]

    return {
        "profile": profile,
        "metrics": {
            "total_sessions": progress.get("total_sessions", 1),
            "concepts_completed": completed_concepts,
            "total_concepts": total_concepts,
            "concept_completion_pct": round((completed_concepts / max(1, total_concepts)) * 100),
            "problems_attempted": attempts,
            "problems_solved": solved_problems,
            "total_problems": total_problems,
            "accuracy_pct": accuracy,
            "total_score": progress.get("total_score", 0),
            "streak_days": progress.get("streak_days", 1),
            "code_analyses_count": progress.get("code_analyses_count", 0),
            "errors_fixed_count": progress.get("errors_fixed_count", 0),
            "reviews_completed_count": progress.get("reviews_completed_count", 0),
            "last_review_score": progress.get("last_review_score"),
        },
        "level": level_info,
        "badges": all_badges,
        "unlocked_badges_count": len(unlocked_ids),
        "recent_activities": progress.get("recent_activities", []),
        "completed_concept_ids": list(completed_set),
        "solved_problem_ids": list(solved_set),
        "charts": {
            "daily": chart_daily,
            "concept_categories": cat_stats,
            "problem_difficulty": problem_stats,
        },
    }
