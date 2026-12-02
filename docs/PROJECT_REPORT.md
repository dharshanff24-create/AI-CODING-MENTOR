# Internship Project Report: AI Coding Mentor Guide

**Submitted By:** Dharshan M (`DAS015035`)  
**Internship Task ID:** `AI-LT-005`  
**Organization:** Data Alcott Systems  
**Role:** Data Science & AI Intern  
**Date:** December 2, 2026  

---

## 1. Executive Summary
Learning Python effectively requires immediate, understandable feedback on syntax mistakes, code quality, conceptual gaps, and problem-solving logic. **AI Coding Mentor Guide** is a full-stack web platform built with Python, Flask, Python AST, NLTK, Pandas, Scikit-learn, and Chart.js that unifies code explanation, automated error detection, interactive debugging, real-time PEP 8 review, personalized ML learning guidance, sandboxed practice challenges, and a local NLP Q&A mentor into one cohesive SaaS application backed by persistent JSON storage.

## 2. Problem Statement & Objectives
Beginners transitioning into Python and Data Science frequently struggle with cryptic tracebacks (`SyntaxError`, `IndentationError`, `NameError`), inconsistent coding style, and knowing which concept to study next. The objectives of Task `AI-LT-005` were:
- Provide deterministic, AST-backed structural code explanations and error diagnostics rather than brittle string matching.
- Score code quality transparently out of 100 and demonstrate cleaner Pythonic refactors side-by-side.
- Execute user practice submissions safely outside the Flask web process.
- Apply Pandas and Scikit-learn for genuine competency classification and progress analytics.
- Persist all student sessions, scores, badges, and conversation history locally in JSON files without external databases.

## 3. System Architecture
The system follows a modular Model-Service-View architecture:
- **Presentation Layer (`templates/`, `static/`)**: Responsive HTML5/CSS3 dark navy & purple SaaS interface with bundled Chart.js v4 and vanilla ES6 fetch client (`static/js/main.js`).
- **Application Controller (`app.py`, `config.py`)**: Flask server exposing 11 dedicated UI pages and 16 REST JSON endpoints.
- **Core Intelligence Modules (`modules/`)**:
  - `code_explainer.py`: Traverses `ast.Module` to extract imports, classes, functions, loops, conditionals, variables, and generate line-by-line explanations.
  - `error_detector.py`: Combines `compile()`, `ast.parse()`, `tokenize`, a custom lexical scope visitor (`_ScopeAnalyzer`), and `difflib` fuzzy matching to pinpoint syntax, indentation, bracket, and undefined-name errors, generate safe corrections, and trace variables in an isolated subprocess (`sys.settrace`).
  - `code_improver.py` & `code_reviewer.py`: Detect duplicated AST statements, poor naming, long functions, and non-Pythonic loops while computing a transparent 100-point score across Readability, Naming, Complexity, Documentation, and Cleanliness.
  - `recommendation.py`: Uses a `StandardScaler` + `DecisionTreeClassifier` pipeline trained on learner competency vectors alongside `TfidfVectorizer` cosine similarity over concept descriptions to recommend Beginner/Intermediate/Advanced paths.
  - `chatbot.py`: Implements NLTK tokenization, stopword filtering, and `WordNetLemmatizer` + TF-IDF retrieval over `concepts.json` and curated debugging Q&As, with optional env-configured LLM API integration (`OPENAI_API_KEY` / `GEMINI_API_KEY`).
  - `practice_runner.py`: Enforces an AST security allowlist and executes test cases inside a separate `python -I` subprocess with a 3-second timeout.
  - `progress_tracker.py` & `storage.py`: Thread-safe atomic JSON persistence (`students.json`, `progress.json`), Pandas category/difficulty aggregations, XP level computation, and automatic achievement badge evaluation.

## 4. Security & Engineering Safeguards
- **Subprocess Isolation**: User practice code and trace snippets never run via `exec()` inside Flask. Both undergo AST inspection blocking dangerous modules (`os`, `sys`, `subprocess`, `socket`, etc.) and builtins (`open`, `eval`, `exec`, `__import__`) before running in an isolated temporary directory with strict timeouts.
- **Honest AI & Analytics Disclosure**: All dashboard metrics reflect real actions stored in JSON; the recommendation classifier explicitly surfaces its Scikit-learn model and training profile count; the chatbot explicitly displays whether it is running in Local Knowledge NLP mode or an environment-configured external LLM API.

## 5. Verification & Results
Automated testing via `pytest` verified all 12 page routes, AST code analysis, error repair suggestions, isolated runtime tracing, code review scoring, subprocess security policy enforcement, Scikit-learn path classification, NLTK chatbot retrieval, and persistence across simulated application restarts. Live server verification confirmed responsive UI rendering and end-to-end API connectivity on `http://127.0.0.1:5000`.

## 6. Conclusion & Future Enhancements
The **AI Coding Mentor Guide** successfully delivers a complete, production-structured educational workbench tailored to Data Science and Python learners. Future enhancements could include multi-file project upload analysis, timed coding assessments, and Docker-containerized execution for extended Data Science libraries (NumPy/Pandas) in the Practice Arena.
