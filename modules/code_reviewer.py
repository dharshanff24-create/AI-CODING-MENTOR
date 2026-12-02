"""Real-Time Code Review Module with transparent 100-point scoring rubric."""

import ast
import re
from typing import Any, Dict, List

SNAKE_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
PASCAL_RE = re.compile(r"^[A-Z][A-Za-z0-9]*$")


def _cyclomatic_complexity(node: ast.AST) -> int:
    """Compute McCabe-style branch complexity for an AST subtree."""
    complexity = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp)):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += max(0, len(child.values) - 1)
    return complexity


def _max_nesting_depth(node: ast.AST, depth: int = 0) -> int:
    """Measure maximum block nesting depth inside AST."""
    branch_nodes = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.Try)
    next_depth = depth + 1 if isinstance(node, branch_nodes) else depth
    children = list(ast.iter_child_nodes(node))
    if not children:
        return next_depth
    return max(_max_nesting_depth(c, next_depth) for c in children)


def review_code(code: str) -> Dict[str, Any]:
    """Evaluate Python code across 5 transparent criteria totaling 100 points."""
    if not (code or "").strip():
        return {"ok": False, "error": "Please enter Python code to review."}

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "ok": False,
            "error": f"SyntaxError on line {exc.lineno}: {exc.msg}. Fix syntax errors before running quality review.",
        }

    lines = code.splitlines()
    deductions: List[Dict[str, Any]] = []
    positives: List[str] = []

    # 1. Readability & PEP 8 Formatting (25 pts)
    readability_score = 25
    long_lines = [idx + 1 for idx, ln in enumerate(lines) if len(ln) > 88]
    if long_lines:
        pen = min(10, len(long_lines) * 3)
        readability_score -= pen
        deductions.append({
            "criterion": "Readability & PEP 8",
            "points": -pen,
            "reason": f"Lines exceeding 88 chars: {', '.join(map(str, long_lines[:5]))}.",
        })
    trailing_ws = [idx + 1 for idx, ln in enumerate(lines) if ln != ln.rstrip()]
    if trailing_ws:
        pen = min(5, len(trailing_ws) * 2)
        readability_score -= pen
        deductions.append({
            "criterion": "Readability & PEP 8",
            "points": -pen,
            "reason": f"Trailing whitespace on line(s): {', '.join(map(str, trailing_ws[:5]))}.",
        })
    if "\t" in code:
        readability_score -= 6
        deductions.append({
            "criterion": "Readability & PEP 8",
            "points": -6,
            "reason": "Tab characters used instead of 4-space indentation.",
        })
    if readability_score == 25:
        positives.append("Clean line lengths and consistent 4-space formatting.")

    # 2. Naming Conventions (20 pts)
    naming_score = 20
    bad_names: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if not SNAKE_RE.match(node.name) and not (node.name.startswith("__") and node.name.endswith("__")):
                bad_names.append(f"def {node.name}")
        elif isinstance(node, ast.ClassDef):
            if not PASCAL_RE.match(node.name):
                bad_names.append(f"class {node.name}")
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and len(t.id) == 1 and t.id not in {"i", "j", "k", "x", "y"}:
                    bad_names.append(f"var `{t.id}`")
    if bad_names:
        pen = min(15, len(bad_names) * 4)
        naming_score -= pen
        deductions.append({
            "criterion": "Naming Conventions",
            "points": -pen,
            "reason": f"Non-standard or overly short names: {', '.join(bad_names[:5])}.",
        })
    else:
        positives.append("Follows PEP 8 snake_case / PascalCase naming conventions.")

    # 3. Complexity & Function Length (20 pts)
    complexity_score = 20
    overall_complexity = _cyclomatic_complexity(tree)
    max_depth = _max_nesting_depth(tree)
    long_funcs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            fn_len = (node.end_lineno or node.lineno) - node.lineno + 1
            fn_comp = _cyclomatic_complexity(node)
            if fn_len > 25:
                long_funcs.append(f"{node.name} ({fn_len} lines)")
            if fn_comp > 8:
                complexity_score -= 5
                deductions.append({
                    "criterion": "Complexity & Structure",
                    "points": -5,
                    "reason": f"Function `{node.name}` has high cyclomatic complexity ({fn_comp}).",
                })
    if long_funcs:
        pen = min(8, len(long_funcs) * 4)
        complexity_score -= pen
        deductions.append({
            "criterion": "Complexity & Structure",
            "points": -pen,
            "reason": f"Long function(s) > 25 lines: {', '.join(long_funcs)}.",
        })
    if max_depth > 3:
        complexity_score -= 5
        deductions.append({
            "criterion": "Complexity & Structure",
            "points": -5,
            "reason": f"Deep control nesting detected (depth {max_depth}); consider early returns.",
        })
    complexity_score = max(0, complexity_score)
    if complexity_score == 20:
        positives.append(f"Low cyclomatic complexity ({overall_complexity}) and shallow nesting (depth {max_depth}).")

    # 4. Documentation (15 pts)
    doc_score = 15
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    missing_docs = [n.name for n in funcs if ast.get_docstring(n) is None]
    comment_lines = sum(1 for ln in lines if ln.strip().startswith("#"))
    if funcs and missing_docs:
        pen = min(10, len(missing_docs) * 4)
        doc_score -= pen
        deductions.append({
            "criterion": "Documentation",
            "points": -pen,
            "reason": f"Missing docstrings on: {', '.join(missing_docs[:4])}.",
        })
    elif not funcs and comment_lines == 0 and len(lines) >= 6:
        doc_score -= 6
        deductions.append({
            "criterion": "Documentation",
            "points": -6,
            "reason": "No docstrings or explanatory comments found.",
        })
    if doc_score >= 13:
        positives.append("Well-documented definitions or explanatory comments.")

    # 5. Cleanliness & Safety (20 pts)
    clean_score = 20
    bare_excepts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and n.type is None]
    if bare_excepts:
        clean_score -= 7
        deductions.append({
            "criterion": "Cleanliness & Safety",
            "points": -7,
            "reason": f"Bare `except:` on line(s) {', '.join(map(str, bare_excepts))}.",
        })
    # Duplicate non-trivial statements
    seen_stmt = {}
    dup_count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.Expr)) and hasattr(node, "lineno"):
            d = ast.dump(node, include_attributes=False)
            if len(d) > 45:
                seen_stmt[d] = seen_stmt.get(d, 0) + 1
    dup_count = sum(1 for c in seen_stmt.values() if c >= 2)
    if dup_count:
        pen = min(8, dup_count * 4)
        clean_score -= pen
        deductions.append({
            "criterion": "Cleanliness & Safety",
            "points": -pen,
            "reason": f"Detected {dup_count} duplicate code pattern(s) that could be factored into helpers.",
        })
    clean_score = max(0, clean_score)
    if clean_score == 20:
        positives.append("No bare except blocks or duplicated logic patterns detected.")

    total_score = max(0, min(100, readability_score + naming_score + complexity_score + doc_score + clean_score))
    if total_score >= 90:
        grade = "A+"
    elif total_score >= 80:
        grade = "A"
    elif total_score >= 70:
        grade = "B"
    elif total_score >= 60:
        grade = "C"
    else:
        grade = "D"

    return {
        "ok": True,
        "total_score": total_score,
        "grade": grade,
        "metrics": {
            "lines_of_code": len(lines),
            "cyclomatic_complexity": overall_complexity,
            "max_nesting_depth": max_depth,
            "function_count": sum(1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)),
            "class_count": sum(1 for n in ast.walk(tree) if isinstance(n, ast.ClassDef)),
        },
        "breakdown": [
            {"label": "Readability & PEP 8", "score": max(0, readability_score), "max": 25},
            {"label": "Naming Conventions", "score": max(0, naming_score), "max": 20},
            {"label": "Complexity & Structure", "score": complexity_score, "max": 20},
            {"label": "Documentation", "score": max(0, doc_score), "max": 15},
            {"label": "Cleanliness & Safety", "score": clean_score, "max": 20},
        ],
        "deductions": deductions,
        "positives": positives,
    }
