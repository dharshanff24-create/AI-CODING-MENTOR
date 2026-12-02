"""Main Flask application for AI Coding Mentor Guide (Internship Task AI-LT-005)."""

from flask import Flask, jsonify, render_template, request

import config
from modules.chatbot import ask_mentor, get_chatbot_mode
from modules.code_explainer import explain_code
from modules.code_improver import suggest_improvements
from modules.code_reviewer import review_code
from modules.concept_learning import (
    filter_concepts,
    get_concept_by_id,
    get_concept_metadata,
)
from modules.error_detector import detect_errors, trace_code_safely
from modules.practice_runner import (
    evaluate_submission,
    get_problem_by_id,
    load_problems,
)
from modules.progress_tracker import (
    append_chat_turn,
    clear_chat_history,
    get_analytics_summary,
    get_raw_progress,
    get_student_profile,
    mark_concept_completed,
    record_activity,
    record_code_review,
    record_practice_submission,
    start_new_session,
    update_student_profile,
)
from modules.recommendation import generate_recommendations


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY

    @app.context_processor
    def inject_globals():
        profile = get_student_profile()
        summary = get_analytics_summary()
        return {
            "internship": config.INTERNSHIP_INFO,
            "student": profile,
            "nav_score": summary["metrics"]["total_score"],
            "nav_level": summary["level"]["level_title"],
        }

    # -------------------- PAGE ROUTES --------------------

    @app.route("/")
    @app.route("/dashboard")
    def dashboard_page():
        summary = get_analytics_summary()
        recs = generate_recommendations()
        return render_template("dashboard.html", active_page="dashboard", summary=summary, recs=recs)

    @app.route("/explain")
    def explain_page():
        return render_template("explain.html", active_page="explain")

    @app.route("/errors")
    def errors_page():
        return render_template("errors.html", active_page="errors")

    @app.route("/debug")
    def debug_page():
        return render_template("debug.html", active_page="debug")

    @app.route("/review")
    def review_page():
        return render_template("review.html", active_page="review")

    @app.route("/concepts")
    def concepts_page():
        meta = get_concept_metadata()
        summary = get_analytics_summary()
        return render_template(
            "concepts.html",
            active_page="concepts",
            categories=meta["categories"],
            difficulties=meta["difficulties"],
            completed_ids=summary["completed_concept_ids"],
        )

    @app.route("/guidance")
    def guidance_page():
        profile = get_student_profile()
        recs = generate_recommendations()
        return render_template("guidance.html", active_page="guidance", profile=profile, recs=recs)

    @app.route("/practice")
    def practice_page():
        problems = load_problems()
        summary = get_analytics_summary()
        return render_template(
            "practice.html",
            active_page="practice",
            problems=problems,
            solved_ids=summary["solved_problem_ids"],
        )

    @app.route("/chatbot")
    def chatbot_page():
        progress = get_raw_progress()
        return render_template(
            "chatbot.html",
            active_page="chatbot",
            chatbot_mode=get_chatbot_mode(),
            chat_history=progress.get("chat_history", []),
        )

    @app.route("/progress")
    def progress_page():
        summary = get_analytics_summary()
        return render_template("progress.html", active_page="progress", summary=summary)

    @app.route("/profile")
    def profile_page():
        summary = get_analytics_summary()
        return render_template("profile.html", active_page="profile", summary=summary)

    # -------------------- API ROUTES --------------------

    @app.route("/api/health")
    def api_health():
        return jsonify({"status": "ok", "project": config.INTERNSHIP_INFO["project"], "task_id": config.INTERNSHIP_INFO["task_id"]})

    @app.route("/api/dashboard")
    def api_dashboard():
        return jsonify({
            "ok": True,
            "summary": get_analytics_summary(),
            "recommendations": generate_recommendations(),
        })

    @app.route("/api/explain", methods=["POST"])
    def api_explain():
        data = request.get_json(silent=True) or {}
        code = data.get("code", "")
        language = data.get("language", "python")
        result = explain_code(code, language)
        if result.get("ok"):
            act = record_activity(
                "Code Explainer",
                f"Analyzed {language.title()} code ({len(code.splitlines())} lines)",
                points=5,
                counter_field="code_analyses_count",
            )
            result["new_badges"] = act["new_badges"]
            result["total_score"] = act["progress"]["total_score"]
        return jsonify(result), (200 if result.get("ok") else 400)

    @app.route("/api/detect-errors", methods=["POST"])
    def api_detect_errors():
        data = request.get_json(silent=True) or {}
        code = data.get("code", "")
        result = detect_errors(code)
        if result.get("ok"):
            act = record_activity(
                "Error Detector",
                f"Scanned Python code ({result['issue_count']} issue(s) found)",
                points=5,
                counter_field="errors_fixed_count",
            )
            result["new_badges"] = act["new_badges"]
            result["total_score"] = act["progress"]["total_score"]
        return jsonify(result), (200 if result.get("ok") else 400)

    @app.route("/api/debug-trace", methods=["POST"])
    def api_debug_trace():
        data = request.get_json(silent=True) or {}
        code = data.get("code", "")
        diag = detect_errors(code)
        if not diag.get("ok"):
            return jsonify(diag), 400

        trace = trace_code_safely(code) if diag.get("syntax_valid") else {"ok": False, "error": "Fix syntax errors before stepping through runtime trace."}
        act = record_activity(
            "Interactive Debugger",
            "Ran interactive debugging inspection & trace",
            points=5,
            counter_field="errors_fixed_count",
        )
        return jsonify({
            "ok": True,
            "diagnosis": diag,
            "trace": trace,
            "new_badges": act["new_badges"],
            "total_score": act["progress"]["total_score"],
        })

    @app.route("/api/suggest", methods=["POST"])
    def api_suggest():
        data = request.get_json(silent=True) or {}
        code = data.get("code", "")
        result = suggest_improvements(code)
        if result.get("ok"):
            record_activity("Code Suggestions", f"Generated {result['suggestion_count']} code improvement(s)", points=5)
        return jsonify(result), (200 if result.get("ok") else 400)

    @app.route("/api/review", methods=["POST"])
    def api_review():
        data = request.get_json(silent=True) or {}
        code = data.get("code", "")
        result = review_code(code)
        if result.get("ok"):
            rev = record_code_review(result["total_score"])
            result["points_awarded"] = rev["points_awarded"]
            result["new_badges"] = rev["new_badges"]
        return jsonify(result), (200 if result.get("ok") else 400)

    @app.route("/api/concepts")
    def api_concepts():
        q = request.args.get("q", "")
        category = request.args.get("category", "All")
        difficulty = request.args.get("difficulty", "All")
        items = filter_concepts(query=q, category=category, difficulty=difficulty)
        completed = get_raw_progress().get("concepts_completed", [])
        return jsonify({"ok": True, "concepts": items, "completed_ids": completed})

    @app.route("/api/concepts/<concept_id>/complete", methods=["POST"])
    def api_complete_concept(concept_id: str):
        concept = get_concept_by_id(concept_id)
        if concept is None:
            return jsonify({"ok": False, "error": "Concept not found."}), 404
        res = mark_concept_completed(concept_id, concept["title"])
        return jsonify({"ok": True, **res})

    @app.route("/api/recommendations", methods=["GET", "POST"])
    def api_recommendations():
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            update_student_profile(data)
        recs = generate_recommendations()
        profile = get_student_profile()
        return jsonify({"ok": True, "profile": profile, "recommendations": recs})

    @app.route("/api/problems")
    def api_problems():
        difficulty = request.args.get("difficulty", "All")
        problems = load_problems()
        if difficulty != "All":
            problems = [p for p in problems if p.get("difficulty") == difficulty]
        solved = set(get_raw_progress().get("problems_solved_ids", []))
        sanitized = []
        for p in problems:
            sanitized.append({
                "id": p["id"],
                "title": p["title"],
                "difficulty": p["difficulty"],
                "category": p["category"],
                "points": p["points"],
                "description": p["description"],
                "function_name": p["function_name"],
                "starter_code": p["starter_code"],
                "hint": p["hint"],
                "sample_input": p["sample_input"],
                "sample_output": p["sample_output"],
                "solved": p["id"] in solved,
            })
        return jsonify({"ok": True, "problems": sanitized})

    @app.route("/api/practice/submit", methods=["POST"])
    def api_practice_submit():
        data = request.get_json(silent=True) or {}
        problem_id = data.get("problem_id", "")
        code = data.get("code", "")
        problem = get_problem_by_id(problem_id)
        if problem is None:
            return jsonify({"ok": False, "error": "Problem not found."}), 404

        eval_res = evaluate_submission(problem_id, code)
        if not eval_res.get("ok") and not eval_res.get("results"):
            # Validation / timeout failure still counts as an attempt if code was provided
            if (code or "").strip():
                record_practice_submission(problem, passed=False)
            return jsonify(eval_res), 400

        tracking = record_practice_submission(problem, passed=bool(eval_res.get("passed")))
        return jsonify({
            **eval_res,
            "points_awarded": tracking["points_awarded"],
            "new_badges": tracking["new_badges"],
            "total_score": tracking["total_score"],
            "problems_solved": tracking["problems_solved"],
        })

    @app.route("/api/progress")
    def api_progress():
        return jsonify({"ok": True, **get_analytics_summary()})

    @app.route("/api/progress/session", methods=["POST"])
    def api_new_session():
        prog = start_new_session()
        return jsonify({"ok": True, "total_sessions": prog["total_sessions"]})

    @app.route("/api/progress/export")
    def api_export_progress():
        return jsonify(get_analytics_summary())

    @app.route("/api/chatbot/ask", methods=["POST"])
    def api_chatbot_ask():
        data = request.get_json(silent=True) or {}
        question = data.get("message", "")
        res = ask_mentor(question)
        if not res.get("ok"):
            return jsonify(res), 400
        append_chat_turn(question, res["reply"], res["mode"])
        record_activity("AI Mentor Chat", f"Asked mentor about: {res.get('matched_topic', 'Python')}", points=2)
        return jsonify(res)

    @app.route("/api/chatbot/clear", methods=["POST"])
    def api_chatbot_clear():
        clear_chat_history()
        return jsonify({"ok": True})

    @app.route("/api/profile", methods=["GET", "POST"])
    def api_profile():
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            if not (data.get("name") or "").strip():
                return jsonify({"ok": False, "error": "Student name cannot be empty."}), 400
            updated = update_student_profile(data)
            return jsonify({"ok": True, "profile": updated})
        return jsonify({"ok": True, "profile": get_student_profile()})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
