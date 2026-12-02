"""Safe isolated subprocess runner for Practice Arena Python submissions."""

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import config
from modules.storage import read_json

DISALLOWED_MODULES = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes",
    "importlib", "urllib", "requests", "http", "ftplib", "pickle", "marshal",
    "threading", "multiprocessing", "signal", "pty", "resource",
}
DISALLOWED_CALLS = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "getattr", "setattr", "delattr"}


def load_problems() -> List[Dict[str, Any]]:
    """Load all practice problems from problems.json."""
    return read_json(config.PROBLEMS_FILE, default=[])


def get_problem_by_id(problem_id: str) -> Dict[str, Any] | None:
    """Return a single practice problem by ID."""
    for prob in load_problems():
        if prob.get("id") == problem_id:
            return prob
    return None


def _validate_submission_ast(code: str, expected_fn: str) -> str | None:
    """Validate syntax and reject unsafe imports/builtins before subprocess execution."""
    if len(code) > config.MAX_CODE_CHARS:
        return "Submitted code exceeds maximum allowed length."

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError on line {exc.lineno}: {exc.msg}"

    defined_fns = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            defined_fns.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in DISALLOWED_MODULES:
                    return f"Security policy: importing `{root}` is not permitted in practice submissions."
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in DISALLOWED_MODULES:
                return f"Security policy: importing from `{root}` is not permitted in practice submissions."
        elif isinstance(node, ast.Name) and node.id in DISALLOWED_CALLS:
            return f"Security policy: `{node.id}()` is not permitted in practice submissions."
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return "Security policy: double-underscore attributes are not permitted in practice submissions."

    if expected_fn not in defined_fns:
        return f"Expected a function named `{expected_fn}` in your solution."
    return None


def evaluate_submission(problem_id: str, user_code: str) -> Dict[str, Any]:
    """Execute user solution against problem test cases in an isolated subprocess."""
    problem = get_problem_by_id(problem_id)
    if problem is None:
        return {"ok": False, "error": f"Unknown problem ID `{problem_id}`."}

    if not (user_code or "").strip():
        return {"ok": False, "error": "Please write your Python solution before submitting."}

    fn_name = problem["function_name"]
    validation_err = _validate_submission_ast(user_code, fn_name)
    if validation_err:
        return {"ok": False, "passed": False, "error": validation_err, "results": []}

    runner_code = '''
import json, sys, io, contextlib

payload = json.loads(sys.stdin.read())
user_code = payload["code"]
fn_name = payload["function_name"]
test_cases = payload["test_cases"]

namespace = {}
try:
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(user_code, "<solution>", "exec"), namespace, namespace)
except Exception as exc:
    print(json.dumps({"fatal_error": f"{type(exc).__name__}: {exc}", "results": []}))
    sys.exit(0)

fn = namespace.get(fn_name)
if not callable(fn):
    print(json.dumps({"fatal_error": f"`{fn_name}` is not callable.", "results": []}))
    sys.exit(0)

results = []
for idx, tc in enumerate(test_cases, start=1):
    args = tc["args"]
    expected = tc["expected"]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            actual = fn(*args)
        passed = (actual == expected)
        results.append({
            "case": idx,
            "input": repr(args[0] if len(args) == 1 else args),
            "expected": repr(expected),
            "actual": repr(actual),
            "passed": passed,
            "error": None,
        })
    except Exception as exc:
        results.append({
            "case": idx,
            "input": repr(args[0] if len(args) == 1 else args),
            "expected": repr(expected),
            "actual": None,
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        })

print(json.dumps({"fatal_error": None, "results": results}))
'''

    payload_json = json.dumps({
        "code": user_code,
        "function_name": fn_name,
        "test_cases": problem["test_cases"],
    })

    with tempfile.TemporaryDirectory() as tmpdir:
        runner_path = Path(tmpdir) / "practice_eval.py"
        runner_path.write_text(runner_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path)],
                input=payload_json,
                capture_output=True,
                text=True,
                timeout=config.PRACTICE_TIMEOUT_SECONDS,
                cwd=tmpdir,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "passed": False,
                "error": f"Execution timed out after {config.PRACTICE_TIMEOUT_SECONDS}s (check for infinite loops or unmemoized recursion).",
                "results": [],
            }

    if proc.returncode != 0:
        return {
            "ok": False,
            "passed": False,
            "error": proc.stderr.strip() or "Practice runner failed unexpectedly.",
            "results": [],
        }

    try:
        outcome = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return {"ok": False, "passed": False, "error": "Failed to parse runner output.", "results": []}

    if outcome.get("fatal_error"):
        return {
            "ok": True,
            "passed": False,
            "error": outcome["fatal_error"],
            "passed_count": 0,
            "total_count": len(problem["test_cases"]),
            "results": [],
        }

    results = outcome["results"]
    passed_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    all_passed = passed_count == total_count and total_count > 0

    return {
        "ok": True,
        "passed": all_passed,
        "passed_count": passed_count,
        "total_count": total_count,
        "results": results,
    }
