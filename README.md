# AI Coding Mentor Guide

**Internship Project Reference**
- **Project:** AI Coding Mentor Guide
- **Task ID:** AI-LT-005
- **Student Name:** Dharshan M
- **Student Code:** DAS015035
- **Company:** Data Alcott Systems

An interactive, full-stack Python & Flask educational platform that acts as an intelligent Python coding mentor. It combines Python AST static analysis, compiler & tokenizer error detection, an isolated subprocess practice evaluator, Scikit-learn learning path classification, Pandas progress analytics, Chart.js visualizations, and a local NLTK + TF-IDF Q&A chatbot (with optional environment-configured LLM API support).

---

## Key Features Implemented

1. **Executive Learning Dashboard (`/`, `/dashboard`)**: Personalized greeting (`Dharshan M`, `DAS015035`), live session/concept/problem/XP metrics, Chart.js learning trend graph, Scikit-learn recommended next topics, recent activity log, and quick links to every module.
2. **Code Explanation Module (`/explain`)**: Python `ast`-driven structural analysis identifying imports, classes, functions, loops, conditionals, variables, recursion, and comprehensions, paired with beginner-friendly line-by-line explanations and Concept Library links.
3. **Error Detection Module (`/errors`)**: Combines `compile()`, `ast.parse()`, `tokenize`, and a custom lexical scope visitor to detect `SyntaxError`, `IndentationError`, `TabError`, missing colons, `=` inside conditions, unclosed brackets, undefined names (`NameError` with typo suggestions), mutable defaults, bare `except:`, and division by literal zero—plus safe auto-corrected code.
4. **Interactive Debugging Workbench (`/debug`)**: Step-by-step debugging checklist, static issue breakdown, isolated `sys.settrace` runtime variable tracing, and before/after code comparison.
5. **Code Review & Improvement Studio (`/review`)**:
   - **Code Suggestions**: Detects repetition, poor variable names, long functions (>20 lines), `range(len(...))`, `== True`, and displays original vs. refactored code side-by-side.
   - **Real-Time Code Review**: Transparent 100-point rubric across Readability & PEP 8 (25), Naming Conventions (20), Complexity & Structure (20), Documentation (15), and Cleanliness & Safety (20).
6. **Concept Learning Library (`/concepts`)**: 16 Python concepts (Variables, Data Types, Loops, Lists, Tuples, Dictionaries, Sets, Functions, Modules, Exception Handling, File Handling, Classes, Objects, Inheritance, Recursion, List Comprehensions) with simple explanations, real-world analogies, syntax, examples, expected outputs, related concepts, exercises, search, and filters.
7. **Personalized Learning Guidance (`/guidance`)**: Uses `Scikit-learn` (`DecisionTreeClassifier` + `StandardScaler` trained on competency profiles + `TfidfVectorizer` cosine similarity) and `Pandas` to classify Beginner/Intermediate/Advanced tracks and rank next concepts & practice challenges.
8. **Interactive Practice Arena (`/practice`)**: 15 Python coding challenges across Beginner, Intermediate, and Advanced tiers evaluated against test cases in an isolated Python subprocess (`python -I`, 3s timeout, AST import/builtin allowlist) — never running `exec()` inside the Flask process.
9. **AI Coding Mentor Chatbot (`/chatbot`)**: Runs locally with **NLTK** lemmatization + **Scikit-learn TF-IDF** over the Concept Library and debugging Q&A (plus live AST diagnostics for pasted snippets). Optionally connects to OpenAI or Gemini only when `OPENAI_API_KEY` or `GEMINI_API_KEY` is exported in the environment.
10. **Student Progress & Gamification (`/progress`)**: Persistent JSON tracking (`data/progress.json`, `data/students.json`), XP levels, 8 unlockable achievement badges (`First Program`, `Python Beginner`, `Concept Collector`, `Debugging Expert`, `Clean Code Advocate`, `Problem Solver (5+)`, `10 Problems Solved`, `Coding Champion`), Pandas aggregations, Chart.js charts, and JSON export.
11. **Student Profile & Settings (`/profile`)**: Manage student name, skill level, pace, learning goals, study target, completed concepts, and badge history.

---

## Project Folder Architecture

```text
TASK 3/
├── app.py                      # Flask application factory, page routes & REST APIs
├── config.py                   # Paths, internship metadata, sandbox & optional LLM config
├── requirements.txt            # Python package dependencies
├── pytest.ini                  # Pytest configuration
├── README.md                   # Complete project & internship documentation
├── docs/
│   └── PROJECT_REPORT.md       # Formal 1-2 page internship project report
├── modules/
│   ├── __init__.py
│   ├── storage.py              # Thread-safe atomic JSON read/write helpers
│   ├── code_explainer.py       # Python AST structural & line-by-line explainer
│   ├── error_detector.py       # Compiler/AST/tokenize error detector + safe tracer
│   ├── code_improver.py        # Repetition, naming & Pythonic refactoring suggester
│   ├── code_reviewer.py        # 100-point transparent PEP 8 & complexity reviewer
│   ├── concept_learning.py     # Concept search, category & difficulty filtering
│   ├── recommendation.py       # Scikit-learn DecisionTree + TF-IDF path recommender
│   ├── practice_runner.py      # Subprocess-isolated test-case evaluator
│   ├── chatbot.py              # NLTK + TF-IDF local mentor & optional env LLM client
│   └── progress_tracker.py     # Pandas analytics, XP levels, badges & JSON persistence
├── data/
│   ├── concepts.json           # 16 structured Python programming concepts
│   ├── problems.json           # 15 multi-tier Python challenges with test cases
│   ├── students.json           # Student profile & preferences (DAS015035)
│   └── progress.json           # Persistent sessions, scores, badges & chat history
├── templates/
│   ├── base.html               # Dark navy & purple SaaS shell + sidebar navigation
│   ├── dashboard.html          # Main overview dashboard & Chart.js trend
│   ├── explain.html            # Code Explanation workbench
│   ├── errors.html             # Error Detection scanner
│   ├── debug.html              # Interactive Debugging & variable trace
│   ├── review.html             # Code Review score & side-by-side suggestions
│   ├── concepts.html           # Searchable Concept Library
│   ├── guidance.html           # Personalized Learning Path & ML model details
│   ├── practice.html           # Interactive Practice Arena
│   ├── chatbot.html            # AI Coding Mentor Q&A interface
│   ├── progress.html           # Analytics charts & badge gallery
│   └── profile.html            # Student profile & preferences
├── static/
│   ├── css/style.css           # Responsive dark navy/purple SaaS stylesheet
│   └── js/
│       ├── main.js             # API helpers, toast alerts & markdown formatter
│       └── chart.umd.min.js    # Bundled Chart.js v4 for offline-safe charts
└── tests/
    └── test_mentor_app.py      # Automated pytest suite across routes & modules
```

---

## Installation & Local Setup

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   ```
2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Download required NLTK corpora (one-time):**
   ```bash
   python -c "import nltk; [nltk.download(p, quiet=True) for p in ('punkt','punkt_tab','stopwords','wordnet')]"
   ```
4. **Run the Flask application:**
   ```bash
   python app.py
   ```
5. **Open in browser:**
   Visit `http://127.0.0.1:5000`

*(Optional)* To enable external LLM replies in the AI Mentor Chatbot, set `OPENAI_API_KEY` or `GEMINI_API_KEY` as an environment variable before running `python app.py`. Without an API key, the chatbot transparently runs in **Local Knowledge NLP (NLTK + TF-IDF)** mode.

---

## Testing & Verification

Run the automated test suite:
```bash
pytest -v
```
Every route (`/`, `/explain`, `/errors`, `/debug`, `/review`, `/concepts`, `/guidance`, `/practice`, `/chatbot`, `/progress`, `/profile`), AST analyzer, error auto-fixer, subprocess security sandbox, Scikit-learn recommender, NLTK chatbot, and JSON persistence across simulated app restarts is verified via automated tests.

---

## Screenshots Checklist (For Internship Submission)

Capture screenshots of at least 5 core modules running on `http://127.0.0.1:5000`:
1. **Dashboard (`/`)**: Welcome banner for Dharshan M (`DAS015035`), KPI cards, Chart.js progress chart, and Recommended Next Topics.
2. **Code Explainer (`/explain`)**: Python snippet analyzed with detected elements, concept pills, and line-by-line explanations.
3. **Error Detector (`/errors`) & Interactive Debugger (`/debug`)**: Buggy Python snippet showing line numbers, error explanations, variable trace, and Before/After fix comparison.
4. **Code Review & Suggestions (`/review`)**: 100-point quality rubric breakdown alongside Original vs. Refactored code.
5. **Concept Library (`/concepts`) & Practice Arena (`/practice`)**: Filtered concept card + passing test-case results with XP earned.
6. **AI Mentor Chatbot (`/chatbot`) & Progress Badges (`/progress`)**: Q&A conversation bubbles and Chart.js mastery charts + unlocked badges.

---

## GitHub Upload Instructions

```bash
git init
git add .
git commit -m "AI Coding Mentor Guide - Internship Project AI-LT-005 (DAS015035)"
git branch -M main
git remote add origin https://github.com/<your-username>/ai-coding-mentor-guide.git
git push -u origin main
```

---

## YouTube Demonstration Script (3–4 Minutes)

1. **Intro (0:00–0:25)**: Introduce yourself (*Dharshan M, Student ID DAS015035, Data Science & AI Intern at Data Alcott Systems*) and present **AI Coding Mentor Guide (Task AI-LT-005)**.
2. **Dashboard & Architecture (0:25–0:55)**: Show the dark navy/purple SaaS dashboard, live metrics stored in JSON, and Chart.js progress trend.
3. **Code Explainer & Error Detector (0:55–1:45)**: Paste a Python function into `/explain` to show AST line-by-line breakdown; switch to `/errors` and `/debug` to catch a missing colon/`=` typo, show why it failed, and run the safe execution trace.
4. **Code Review & Personalized Guidance (1:45–2:25)**: Show the 100-point PEP 8 review & side-by-side refactoring on `/review`, then show the Scikit-learn path classifier on `/guidance`.
5. **Practice Arena, Concept Library & Chatbot (2:25–3:20)**: Mark a concept completed on `/concepts`, pass test cases safely in `/practice`, ask a question in `/chatbot`, and show updated XP & unlocked badges on `/progress` persisting after server restart.
