"""AI Coding Mentor Q&A Chatbot using NLTK + TF-IDF (or optional env LLM API)."""

import re
from typing import Any, Dict, List
import requests
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from modules.concept_learning import load_concepts
from modules.error_detector import detect_errors

_LEMMATIZER = WordNetLemmatizer()
_STEMMER = PorterStemmer()
try:
    _STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    _STOP_WORDS = {"a", "an", "the", "is", "are", "in", "on", "to", "for", "of", "and", "or", "how", "what", "why"}

_CURATED_QA = [
    {
        "id": "qa-syntax-error",
        "title": "Fixing SyntaxError & Missing Colons",
        "keywords": "syntaxerror syntax error missing colon invalid syntax parentheses bracket",
        "answer": (
            "A **SyntaxError** means Python could not parse your code's grammar before running it. "
            "Common causes include a missing colon `:` after `if`/`for`/`def`, an unclosed quote or bracket, "
            "or writing `=` instead of `==` inside an `if` condition."
        ),
        "example": "if score >= 80:  # Note the colon ':'\n    print('Passed!')",
    },
    {
        "id": "qa-indentation-error",
        "title": "Fixing IndentationError",
        "keywords": "indentationerror indentation tabs spaces expected an indented block unexpected indent",
        "answer": (
            "An **IndentationError** occurs when leading whitespace does not match Python's block structure. "
            "Always use **4 spaces per indentation level** inside `if`, `for`, `while`, `def`, and `class`, and never mix tabs and spaces."
        ),
        "example": "def greet(name):\n    print(f'Hello, {name}')  # 4 spaces inside def",
    },
    {
        "id": "qa-name-error",
        "title": "Fixing NameError (Undefined Variable)",
        "keywords": "nameerror undefined variable is not defined spelling scope",
        "answer": (
            "A **NameError** happens when Python encounters a variable or function name that has not been assigned, imported, or passed as a parameter in the current scope—often due to a typo or using a variable before defining it."
        ),
        "example": "count = 0\ncount += 1  # Defined before updating\nprint(count)",
    },
    {
        "id": "qa-type-error",
        "title": "Fixing TypeError & ValueError",
        "keywords": "typeerror valueerror concatenate str int unsupported operand type cast convert",
        "answer": (
            "**TypeError** occurs when an operation combines incompatible types (like `'Age: ' + 21`). "
            "**ValueError** occurs when the type is right, but the value cannot be parsed (like `int('abc')`). "
            "Use f-strings (`f'Age: {age}'`) or explicit casting (`int()`, `str()`) with `try/except ValueError`."
        ),
        "example": "age = 21\nprint(f'Age: {age}')  # Safe string formatting",
    },
    {
        "id": "qa-index-key-error",
        "title": "Fixing IndexError & KeyError",
        "keywords": "indexerror keyerror list index out of range dictionary missing key get",
        "answer": (
            "**IndexError** means you accessed a list index beyond `len(items) - 1`. "
            "**KeyError** means a dictionary key does not exist. Use `dict.get(key, default)` for safe lookups and check `if index < len(items):` before indexing."
        ),
        "example": "student = {'name': 'Dharshan'}\nprint(student.get('track', 'General'))",
    },
    {
        "id": "qa-list-vs-tuple",
        "title": "List vs Tuple vs Set vs Dictionary",
        "keywords": "difference between list tuple set dictionary mutable immutable compare",
        "answer": (
            "- **List (`[]`)**: Ordered, mutable, allows duplicates.\n"
            "- **Tuple (`()`)**: Ordered, immutable (safe for fixed records).\n"
            "- **Set (`{}` / `set()`)**: Unordered, unique items only, fast membership checks.\n"
            "- **Dictionary (`{k: v}`)**: Key-value mapping for instant lookup by key."
        ),
        "example": "my_list = [1, 2, 2]\nmy_tuple = (1, 2)\nmy_set = {1, 2}\nmy_dict = {'a': 1}",
    },
    {
        "id": "qa-pep8-clean-code",
        "title": "Writing Clean PEP 8 Python Code",
        "keywords": "pep8 clean code best practices naming conventions docstrings readability",
        "answer": (
            "Follow PEP 8 for readable Python: use `snake_case` for variables/functions, `PascalCase` for classes, "
            "4 spaces per indent, keep lines under 88 characters, add concise docstrings to functions, and avoid bare `except:`."
        ),
        "example": "def calculate_average(scores):\n    \"\"\"Return arithmetic mean of scores.\"\"\"\n    return sum(scores) / len(scores) if scores else 0.0",
    },
]


def _normalize_text(text: str) -> str:
    """Tokenize and lemmatize (or Porter-stem fallback) input using NLTK."""
    cleaned = re.sub(r"[^a-zA-Z0-9_\s]", " ", (text or "").lower())
    try:
        tokens = word_tokenize(cleaned)
    except LookupError:
        tokens = cleaned.split()
    normalized: List[str] = []
    for tok in tokens:
        if not tok or tok in _STOP_WORDS:
            continue
        try:
            normalized.append(_LEMMATIZER.lemmatize(tok))
        except LookupError:
            normalized.append(_STEMMER.stem(tok))
    return " ".join(normalized) if normalized else cleaned


def _build_knowledge_base() -> List[Dict[str, str]]:
    """Combine concepts.json and curated debugging Q&A into searchable documents."""
    docs: List[Dict[str, str]] = []
    for c in load_concepts():
        docs.append({
            "id": c["id"],
            "title": c["title"],
            "search_text": f"{c['title']} {c['category']} {c['simple_explanation']} {c['real_world_analogy']} {c['syntax']}",
            "answer": f"**{c['title']}** ({c['difficulty']} · {c['category']}):\n{c['simple_explanation']}\n\n*Analogy:* {c['real_world_analogy']}",
            "example": c["example_code"],
        })
    for qa in _CURATED_QA:
        docs.append({
            "id": qa["id"],
            "title": qa["title"],
            "search_text": f"{qa['title']} {qa['keywords']} {qa['answer']}",
            "answer": qa["answer"],
            "example": qa["example"],
        })
    return docs


def _extract_code_snippet(message: str) -> str | None:
    """Extract fenced or multi-line Python snippet from a chat message if present."""
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", message, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    if "\n" in message and any(kw in message for kw in ("def ", "for ", "while ", "if ", "print(", "class ", "=")):
        return message.strip()
    return None


def _call_configured_llm(question: str) -> Dict[str, Any] | None:
    """Call OpenAI or Gemini API ONLY when explicitly configured via env var."""
    system_prompt = (
        "You are AI Coding Mentor, a concise, beginner-friendly Python programming tutor "
        "for a Data Science intern. Give clear explanations and short Python examples."
    )
    if config.OPENAI_API_KEY:
        try:
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": question},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 450,
                },
                timeout=12,
            )
            if resp.ok:
                data = resp.json()
                text = data["choices"][0]["message"]["content"].strip()
                return {"reply": text, "mode": "OpenAI API (Configured via OPENAI_API_KEY)", "example": ""}
        except requests.RequestException:
            return None

    if config.GEMINI_API_KEY:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={config.GEMINI_API_KEY}"
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": f"{system_prompt}\n\nStudent question: {question}"}]}]},
                timeout=12,
            )
            if resp.ok:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                return {"reply": text, "mode": "Gemini API (Configured via GEMINI_API_KEY)", "example": ""}
        except (requests.RequestException, KeyError, IndexError):
            return None
    return None


def get_chatbot_mode() -> str:
    """Return honest runtime mode label for the AI Coding Mentor chatbot."""
    if config.OPENAI_API_KEY:
        return "External LLM (OpenAI API)"
    if config.GEMINI_API_KEY:
        return "External LLM (Gemini API)"
    return "Local Knowledge NLP (NLTK + TF-IDF)"


def ask_mentor(message: str) -> Dict[str, Any]:
    """Answer a student's Python question using configured LLM or local NLTK+TF-IDF."""
    query = (message or "").strip()
    if not query:
        return {"ok": False, "error": "Please type a Python question or paste code to ask the mentor."}

    # 1. If a genuine external LLM API key is configured, attempt it first
    llm_result = _call_configured_llm(query)
    if llm_result is not None:
        return {
            "ok": True,
            "mode": llm_result["mode"],
            "reply": llm_result["reply"],
            "example": llm_result["example"],
            "matched_topic": "External LLM Response",
        }

    # 2. Check if the student pasted Python code for inline error diagnosis
    snippet = _extract_code_snippet(query)
    if snippet:
        diag = detect_errors(snippet)
        if diag.get("ok") and diag.get("issues"):
            first = diag["issues"][0]
            return {
                "ok": True,
                "mode": "Local Knowledge NLP (NLTK + AST Diagnostics)",
                "matched_topic": first["type"],
                "reply": (
                    f"I inspected your Python snippet and spotted **{first['type']}** on **line {first['line']}**: "
                    f"{first['message']}\n\n**Why this happens:** {first['why']}\n**How to fix:** {first['suggestion']}"
                ),
                "example": diag.get("after_code", ""),
            }
        if diag.get("ok") and diag.get("syntax_valid"):
            return {
                "ok": True,
                "mode": "Local Knowledge NLP (NLTK + AST Diagnostics)",
                "matched_topic": "Code Check Passed",
                "reply": "Your Python snippet has valid syntax and no scope errors detected! Open **Code Explainer** or **Code Review** for a full line-by-line breakdown and PEP 8 quality score.",
                "example": snippet,
            }

    # 3. Greeting / help intent
    lowered = query.lower()
    if lowered in {"hi", "hello", "hey", "help", "start"}:
        return {
            "ok": True,
            "mode": get_chatbot_mode(),
            "matched_topic": "Welcome",
            "reply": (
                "Hello! I'm **AI Coding Mentor** (running locally with NLTK + TF-IDF over our Python Concept Library). "
                "Ask me about Python concepts (`loops`, `dictionaries`, `recursion`, `classes`), common errors (`SyntaxError`, `NameError`), or paste a snippet to debug!"
            ),
            "example": "for idx, topic in enumerate(['Variables', 'Loops', 'Functions'], start=1):\n    print(idx, topic)",
        }

    # 4. NLTK lemmatization + TF-IDF cosine similarity retrieval
    kb = _build_knowledge_base()
    normalized_query = _normalize_text(query)
    normalized_docs = [_normalize_text(item["search_text"]) for item in kb]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([normalized_query] + normalized_docs)
    scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

    best_idx = int(scores.argmax())
    best_score = float(scores[best_idx])

    if best_score < 0.08:
        return {
            "ok": True,
            "mode": get_chatbot_mode(),
            "matched_topic": "General Guidance",
            "reply": (
                "I couldn't find an exact match for that phrasing in my local Python knowledge base. "
                "Try asking about a specific Python topic such as **Variables, Lists, Tuples, Dictionaries, Sets, Functions, Classes, Inheritance, Exception Handling, Recursion, or SyntaxError/IndentationError**, or paste a Python snippet for AST inspection."
            ),
            "example": "# Example: Ask 'How do dictionaries work?' or 'Why do I get IndentationError?'",
        }

    best_doc = kb[best_idx]
    return {
        "ok": True,
        "mode": get_chatbot_mode(),
        "matched_topic": best_doc["title"],
        "confidence": round(best_score * 100, 1),
        "reply": best_doc["answer"],
        "example": best_doc["example"],
    }
