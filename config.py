"""Configuration settings for AI Coding Mentor Guide (Task ID: AI-LT-005)."""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

CONCEPTS_FILE = DATA_DIR / "concepts.json"
PROBLEMS_FILE = DATA_DIR / "problems.json"
STUDENTS_FILE = DATA_DIR / "students.json"
PROGRESS_FILE = DATA_DIR / "progress.json"

DEFAULT_STUDENT_ID = "DAS015035"

INTERNSHIP_INFO = {
    "project": "AI Coding Mentor Guide",
    "task_id": "AI-LT-005",
    "student_name": "Dharshan M",
    "student_code": "DAS015035",
    "company": "Data Alcott Systems",
}

SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "das015035-ai-lt-005-mentor-secret")
HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
PORT = int(os.environ.get("FLASK_PORT", "5000"))
DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

PRACTICE_TIMEOUT_SECONDS = 3
MAX_CODE_CHARS = 25000

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
