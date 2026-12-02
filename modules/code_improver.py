"""Code Suggestion & Refactoring Module (AST + pattern analysis)."""

import ast
import re
from typing import Any, Dict, List

SNAKE_CASE_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
ALLOWED_SHORT_VARS = {"i", "j", "k", "n", "x", "y", "a", "b", "c", "v", "f", "e"}
POOR_VAR_NAMES = {"tmp", "temp", "var", "data1", "val1", "foo", "bar", "stuff", "thing"}


def _detect_repetitions(tree: ast.AST) -> List[Dict[str, Any]]:
    """Find duplicate consecutive or repeated AST statement patterns."""
    suggestions: List[Dict[str, Any]] = []
    seen_dumps: Dict[str, List[int]] = {}

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.Expr)) and hasattr(node, "lineno"):
            dumped = ast.dump(node, include_attributes=False)
            if len(dumped) > 45:
                seen_dumps.setdefault(dumped, []).append(node.lineno)

    for dumped, lines in seen_dumps.items():
        if len(lines) >= 2:
            suggestions.append({
                "category": "Unnecessary Repetition",
                "line": lines[0],
                "title": f"Repeated statement pattern on lines {', '.join(map(str, lines))}",
                "detail": "Repeating nearly identical logic increases maintenance risk. Extract this into a reusable helper function or loop.",
            })
    return suggestions


def _apply_pythonic_refactors(code: str) -> str:
    """Apply safe, readable improvements to produce an improved comparison snippet."""
    lines = code.splitlines()
    out_lines: List[str] = []

    for line in lines:
        updated = line
        # Replace `== True` / `== False`
        updated = re.sub(r"\bif\s+([A-Za-z_][A-Za-z0-9_]*)\s*==\s*True\s*:", r"if \1:", updated)
        updated = re.sub(r"\bif\s+([A-Za-z_][A-Za-z0-9_]*)\s*==\s*False\s*:", r"if not \1:", updated)
        updated = updated.replace("== None", "is None").replace("!= None", "is not None")
        # Replace `range(len(x))` with `enumerate(x)` hint comment if simple loop
        m = re.match(r"^(\s*)for\s+([A-Za-z_]\w*)\s+in\s+range\(len\(([A-Za-z_]\w*)\)\):\s*$", updated)
        if m:
            indent, idx_var, seq_var = m.groups()
            updated = f"{indent}for {idx_var}, item in enumerate({seq_var}):  # Refactored to enumerate()"
        out_lines.append(updated.rstrip())

    return "\n".join(out_lines)


def suggest_improvements(code: str) -> Dict[str, Any]:
    """Analyze Python code and generate improvement suggestions + refactored output."""
    if not (code or "").strip():
        return {"ok": False, "error": "Please enter Python code to generate suggestions."}

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "ok": False,
            "error": f"SyntaxError on line {exc.lineno}: {exc.msg}. Fix syntax errors first so AST refactoring can run.",
        }

    suggestions: List[Dict[str, Any]] = []
    suggestions.extend(_detect_repetitions(tree))

    # Inspect functions, naming, loops, and Pythonic patterns
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            fn_len = (node.end_lineno or node.lineno) - node.lineno + 1
            if fn_len > 20:
                suggestions.append({
                    "category": "Long Function",
                    "line": node.lineno,
                    "title": f"Function `{node.name}` is {fn_len} lines long",
                    "detail": "Break long functions (> 20 lines) into smaller, single-purpose helper functions for clarity and easier unit testing.",
                })
            if not SNAKE_CASE_RE.match(node.name) and not (node.name.startswith("__") and node.name.endswith("__")):
                suggestions.append({
                    "category": "Naming Convention",
                    "line": node.lineno,
                    "title": f"Function `{node.name}` should use snake_case",
                    "detail": "PEP 8 recommends lowercase words separated by underscores for function names (e.g., `calculate_score`).",
                })
            if ast.get_docstring(node) is None:
                suggestions.append({
                    "category": "Reusable Documentation",
                    "line": node.lineno,
                    "title": f"Add a concise docstring to `{node.name}()`",
                    "detail": "A one-line docstring explains parameters and return value to teammates and future you.",
                })

        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    vname = target.id
                    if vname in POOR_VAR_NAMES or (len(vname) == 1 and vname not in {"i", "j", "k", "x", "y"}):
                        suggestions.append({
                            "category": "Better Variable Names",
                            "line": node.lineno,
                            "title": f"Rename non-descriptive variable `{vname}`",
                            "detail": f"Replace `{vname}` with a meaningful name that describes what it stores (e.g., `student_scores`, `total_count`).",
                        })
                    elif not SNAKE_CASE_RE.match(vname) and not vname.isupper():
                        suggestions.append({
                            "category": "Naming Convention",
                            "line": node.lineno,
                            "title": f"Variable `{vname}` is not snake_case",
                            "detail": "Use lowercase `snake_case` for local variables and `UPPER_CASE` only for constants.",
                        })

        elif isinstance(node, ast.For):
            # Detect range(len(seq))
            if (
                isinstance(node.iter, ast.Call)
                and isinstance(node.iter.func, ast.Name)
                and node.iter.func.id == "range"
                and len(node.iter.args) == 1
                and isinstance(node.iter.args[0], ast.Call)
                and isinstance(node.iter.args[0].func, ast.Name)
                and node.iter.args[0].func.id == "len"
            ):
                suggestions.append({
                    "category": "Cleaner Pythonic Practice",
                    "line": node.lineno,
                    "title": "Use `enumerate()` instead of `range(len(...))`",
                    "detail": "`for idx, item in enumerate(items):` is cleaner and avoids manual index lookups.",
                })

            # Detect simple append loop convertible to list comprehension
            if (
                len(node.body) == 1
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Call)
                and isinstance(node.body[0].value.func, ast.Attribute)
                and node.body[0].value.func.attr == "append"
            ):
                suggestions.append({
                    "category": "Cleaner Pythonic Practice",
                    "line": node.lineno,
                    "title": "Consider a list comprehension for single-append loop",
                    "detail": "Single-line `[transform(x) for x in items]` is more concise and faster than initializing an empty list and calling `.append()`.",
                })

        elif isinstance(node, ast.Compare):
            for comp in node.comparators:
                if isinstance(comp, ast.Constant) and isinstance(comp.value, bool):
                    suggestions.append({
                        "category": "Cleaner Pythonic Practice",
                        "line": node.lineno,
                        "title": "Avoid comparing directly to `True` or `False`",
                        "detail": "Write `if flag:` or `if not flag:` instead of `if flag == True:`.",
                    })

        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
            suggestions.append({
                "category": "Resource Safety",
                "line": node.lineno,
                "title": "Ensure `open()` uses a `with` context manager",
                "detail": "Using `with open(...) as f:` guarantees the file handle closes even if an exception occurs.",
            })

    # Detect non-reusable top-level procedural code > 12 lines with no functions
    top_funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not top_funcs and len(code.splitlines()) >= 10:
        suggestions.append({
            "category": "Reusable Functions",
            "line": 1,
            "title": "Wrap script logic into reusable function(s)",
            "detail": "Organizing top-level statements into named functions (plus `if __name__ == '__main__':`) makes your code modular and testable.",
        })

    # Deduplicate
    unique = []
    seen = set()
    for s in suggestions:
        key = (s["line"], s["title"])
        if key not in seen:
            seen.add(key)
            unique.append(s)

    improved_code = _apply_pythonic_refactors(code)
    if not top_funcs and len(code.splitlines()) >= 10 and "def main(" not in improved_code:
        indented = "\n".join("    " + ln if ln.strip() else "" for ln in improved_code.splitlines())
        improved_code = f'def main():\n    """Run main workflow."""\n{indented}\n\n\nif __name__ == "__main__":\n    main()'

    return {
        "ok": True,
        "suggestion_count": len(unique),
        "suggestions": unique,
        "original_code": code,
        "improved_code": improved_code,
        "summary": (
            f"Found {len(unique)} actionable improvement(s)."
            if unique
            else "Great job! Your code already follows clean Pythonic structure and naming practices."
        ),
    }
