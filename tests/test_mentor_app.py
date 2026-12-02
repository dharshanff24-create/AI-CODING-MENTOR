"""Comprehensive automated tests for AI Coding Mentor Guide (AI-LT-005)."""

import json
import pytest

import config
from app import create_app


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    """Create a Flask test client backed by temporary student/progress JSON files."""
    students_tmp = tmp_path / "students.json"
    progress_tmp = tmp_path / "progress.json"
    students_tmp.write_text("{}", encoding="utf-8")
    progress_tmp.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(config, "STUDENTS_FILE", students_tmp)
    monkeypatch.setattr(config, "PROGRESS_FILE", progress_tmp)

    flask_app = create_app()
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        yield client, students_tmp, progress_tmp


def test_all_page_routes_render(isolated_client):
    client, _, _ = isolated_client
    routes = [
        "/", "/dashboard", "/explain", "/errors", "/debug",
        "/review", "/concepts", "/guidance", "/practice",
        "/chatbot", "/progress", "/profile",
    ]
    for route in routes:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} returned {resp.status_code}"
        body = resp.get_data(as_text=True)
        assert "DAS015035" in body
        assert "AI-LT-005" in body


def test_code_explainer_ast_and_empty_validation(isolated_client):
    client, _, _ = isolated_client

    bad = client.post("/api/explain", json={"code": "   ", "language": "python"})
    assert bad.status_code == 400

    sample = (
        "import math\n"
        "def area(r):\n"
        "    return math.pi * r * r\n"
        "vals = [1, 2]\n"
        "for v in vals:\n"
        "    if v > 0:\n"
        "        print(area(v))\n"
    )
    resp = client.post("/api/explain", json={"code": sample, "language": "python"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert len(data["elements"]["imports"]) == 1
    assert len(data["elements"]["functions"]) == 1
    assert len(data["elements"]["loops"]) == 1
    assert len(data["elements"]["conditions"]) == 1
    assert len(data["line_by_line"]) >= 6


def test_error_detector_and_auto_repair(isolated_client):
    client, _, _ = isolated_client

    buggy = "if x = 5\n    print(y)\n"
    resp = client.post("/api/detect-errors", json={"code": buggy})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["syntax_valid"] is False
    assert data["error_count"] >= 1
    assert "if x == 5:" in data["after_code"]

    undef = "total = count + 1\n"
    resp2 = client.post("/api/detect-errors", json={"code": undef})
    d2 = resp2.get_json()
    assert any("NameError" in issue["type"] for issue in d2["issues"])


def test_interactive_debugger_trace(isolated_client):
    client, _, _ = isolated_client
    code = "s = 0\nfor i in range(3):\n    s += i\nprint(s)\n"
    resp = client.post("/api/debug-trace", json={"code": code})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["trace"]["ok"] is True
    assert data["trace"]["stdout"].strip() == "3"
    assert len(data["trace"]["steps"]) >= 3


def test_code_review_and_suggestions(isolated_client):
    client, _, _ = isolated_client
    code = "def BadFunc(a):\n    x = True\n    if x == True:\n        return a\n"
    rev = client.post("/api/review", json={"code": code}).get_json()
    assert rev["ok"] is True
    assert 0 <= rev["total_score"] <= 100
    assert len(rev["breakdown"]) == 5

    sug = client.post("/api/suggest", json={"code": code}).get_json()
    assert sug["ok"] is True
    assert sug["suggestion_count"] >= 2
    assert "if x:" in sug["improved_code"]


def test_concepts_and_persistence_across_restart(isolated_client):
    client, _, progress_tmp = isolated_client
    all_c = client.get("/api/concepts").get_json()
    assert all_c["ok"] is True
    assert len(all_c["concepts"]) >= 15

    comp = client.post("/api/concepts/variables/complete").get_json()
    assert comp["ok"] is True
    assert comp["points_awarded"] == 15

    # Simulate app restart by creating a new Flask app instance reading same JSON
    restarted = create_app().test_client()
    prog = restarted.get("/api/progress").get_json()
    assert prog["metrics"]["concepts_completed"] == 1
    assert prog["metrics"]["total_score"] >= 15
    persisted = json.loads(progress_tmp.read_text(encoding="utf-8"))
    assert "variables" in persisted["DAS015035"]["concepts_completed"]


def test_practice_runner_pass_and_security_sandbox(isolated_client):
    client, _, _ = isolated_client

    # Passing solution
    ok_code = "def sum_even(numbers):\n    return sum(n for n in numbers if n % 2 == 0)\n"
    resp = client.post("/api/practice/submit", json={"problem_id": "prob-sum-even", "code": ok_code})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["passed"] is True
    assert data["points_awarded"] == 20

    # Security policy blocks os import
    unsafe_code = "import os\ndef sum_even(numbers):\n    return 0\n"
    resp_bad = client.post("/api/practice/submit", json={"problem_id": "prob-sum-even", "code": unsafe_code})
    assert resp_bad.status_code == 400
    assert "Security policy" in resp_bad.get_json()["error"]


def test_recommendations_and_chatbot(isolated_client):
    client, _, _ = isolated_client
    rec_resp = client.post(
        "/api/recommendations",
        json={"experience_level": "Intermediate (1-2 years)", "skill_level": "Intermediate"},
    )
    assert rec_resp.status_code == 200
    rec_data = rec_resp.get_json()
    assert rec_data["recommendations"]["predicted_path"] in {"Beginner", "Intermediate", "Advanced"}
    assert "Scikit-learn" in rec_data["recommendations"]["model_info"]["algorithm"]

    chat_resp = client.post("/api/chatbot/ask", json={"message": "How do dictionaries work in Python?"})
    assert chat_resp.status_code == 200
    chat_data = chat_resp.get_json()
    assert chat_data["ok"] is True
    assert "NLTK" in chat_data["mode"]
    assert "key" in chat_data["reply"].lower()
