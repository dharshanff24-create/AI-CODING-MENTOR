"""Intelligent Python Error Detection, Repair Suggestions, and Safe Debugger."""

import ast
import builtins
import difflib
import io
import json
import re
import subprocess
import sys
import tempfile
import tokenize
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import config

BUILTIN_NAMES: Set[str] = set(dir(builtins))
COLON_HEADER_RE = re.compile(
    r"^(\s*)(if|elif|else|for|while|def|class|try|except|finally|with)\b(.*)$"
)
ASSIGN_IN_COND_RE = re.compile(r"^(\s*(?:if|elif|while)\b.+?)(?<![=!<>])=(?!=)(.+)$")


def _check_brackets_and_tokens(code: str) -> List[Dict[str, Any]]:
    """Use tokenize and a bracket stack to pinpoint unclosed delimiters or strings."""
    issues: List[Dict[str, Any]] = []
    stack: List[Tuple[str, int, int]] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
        for tok in tokens:
            if tok.type == tokenize.OP:
                if tok.string in pairs:
                    stack.append((tok.string, tok.start[0], tok.start[1]))
                elif tok.string in closing:
                    if not stack or stack[-1][0] != closing[tok.string]:
                        issues.append({
                            "type": "BracketMismatchError",
                            "severity": "error",
                            "line": tok.start[0],
                            "column": tok.start[1] + 1,
                            "message": f"Unexpected closing `{tok.string}` without a matching `{closing[tok.string]}`.",
                            "why": "Every closing parenthesis, bracket, or brace must match the most recently opened delimiter.",
                            "suggestion": f"Remove the extra `{tok.string}` or add its opening `{closing[tok.string]}` earlier.",
                        })
                    else:
                        stack.pop()
    except tokenize.TokenError as exc:
        msg, pos = exc.args[0], exc.args[1]
        line_no = pos[0] if isinstance(pos, tuple) else 1
        issues.append({
            "type": "SyntaxError (Unterminated Construct)",
            "severity": "error",
            "line": line_no,
            "column": pos[1] + 1 if isinstance(pos, tuple) else 1,
            "message": msg,
            "why": "A string quote or bracket was opened but never closed before the end of the line/file.",
            "suggestion": "Add the missing closing quote (`\"` or `'`) or closing bracket.",
        })
    except IndentationError as exc:
        issues.append({
            "type": "IndentationError",
            "severity": "error",
            "line": exc.lineno or 1,
            "column": (exc.offset or 0) + 1,
            "message": str(exc.msg),
            "why": "Python relies on consistent leading spaces (4 spaces per level) to define code blocks.",
            "suggestion": "Align indentation with 4 spaces per block and avoid mixing tabs and spaces.",
        })

    for ch, ln, col in stack:
        issues.append({
            "type": "UnclosedBracketError",
            "severity": "error",
            "line": ln,
            "column": col + 1,
            "message": f"Opening `{ch}` on line {ln} was never closed with `{pairs[ch]}`.",
            "why": "Python cannot determine where the expression or collection ends until the matching closing delimiter is added.",
            "suggestion": f"Add `{pairs[ch]}` to close `{ch}` opened on line {ln}.",
        })
    return issues


class _ScopeAnalyzer(ast.NodeVisitor):
    """AST visitor detecting undefined names, unused vars, and runtime hazards."""

    def __init__(self) -> None:
        self.scopes: List[Set[str]] = [set(BUILTIN_NAMES)]
        self.issues: List[Dict[str, Any]] = []
        self.imported_names: Dict[str, int] = {}
        self.used_names: Set[str] = set()

    def _current_defined(self) -> Set[str]:
        defined: Set[str] = set()
        for scope in self.scopes:
            defined |= scope
        return defined

    def _define_target(self, target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            self.scopes[-1].add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._define_target(elt)
        elif isinstance(target, ast.Starred):
            self._define_target(target.value)

    def _precollect_scope_names(self, body: List[ast.AST]) -> Set[str]:
        names: Set[str] = set()
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(stmt.name)
            elif isinstance(stmt, ast.Import):
                for a in stmt.names:
                    names.add(a.asname or a.name.split(".")[0])
            elif isinstance(stmt, ast.ImportFrom):
                for a in stmt.names:
                    if a.name != "*":
                        names.add(a.asname or a.name)
        return names

    def visit_Module(self, node: ast.Module) -> None:
        self.scopes[0] |= self._precollect_scope_names(node.body)
        self.generic_visit(node)
        for imp_name, ln in self.imported_names.items():
            if imp_name not in self.used_names and not imp_name.startswith("_"):
                self.issues.append({
                    "type": "UnusedImportWarning",
                    "severity": "warning",
                    "line": ln,
                    "column": 1,
                    "message": f"Imported name `{imp_name}` is never used.",
                    "why": "Unused imports add clutter and slightly slow down module startup.",
                    "suggestion": f"Remove `{imp_name}` if unnecessary, or reference it in your code.",
                })

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            self.scopes[-1].add(bound)
            self.imported_names[bound] = node.lineno

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            self.scopes[-1].add(bound)
            self.imported_names[bound] = node.lineno

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scopes[-1].add(node.name)
        for base in node.bases:
            self.visit(base)
        self.scopes.append(self._precollect_scope_names(node.body))
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.scopes[-1].add(node.name)
        for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                self.issues.append({
                    "type": "MutableDefaultWarning",
                    "severity": "warning",
                    "line": node.lineno,
                    "column": 1,
                    "message": f"Function `{node.name}` uses a mutable default argument (`{ast.unparse(default)}`).",
                    "why": "Python evaluates default values once at function definition, so mutating a list/dict default leaks state across calls.",
                    "suggestion": "Use `None` as the default and initialize `param = []` inside the function body.",
                })
            self.visit(default)

        local_scope: Set[str] = set()
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            local_scope.add(arg.arg)
        if node.args.vararg:
            local_scope.add(node.args.vararg.arg)
        if node.args.kwarg:
            local_scope.add(node.args.kwarg.arg)
        local_scope |= self._precollect_scope_names(node.body)

        self.scopes.append(local_scope)
        self._check_unreachable(node.body)
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        lam_scope = {arg.arg for arg in node.args.args}
        self.scopes.append(lam_scope)
        self.visit(node.body)
        self.scopes.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node.generators, [node.key, node.value])

    def _visit_comp(self, generators: List[ast.comprehension], outputs: List[ast.AST]) -> None:
        self.scopes.append(set())
        for gen in generators:
            self.visit(gen.iter)
            self._define_target(gen.target)
            for cond in gen.ifs:
                self.visit(cond)
        for out in outputs:
            self.visit(out)
        self.scopes.pop()

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._define_target(node.target)
        self._check_unreachable(node.body)
        for stmt in node.body + node.orelse:
            self.visit(stmt)

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self._check_unreachable(node.body)
        for stmt in node.body + node.orelse:
            self.visit(stmt)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars:
                self._define_target(item.optional_vars)
        for stmt in node.body:
            self.visit(stmt)

    def visit_Try(self, node: ast.Try) -> None:
        for stmt in node.body:
            self.visit(stmt)
        for handler in node.handlers:
            if handler.type is None:
                self.issues.append({
                    "type": "BareExceptWarning",
                    "severity": "warning",
                    "line": handler.lineno,
                    "column": 1,
                    "message": "Bare `except:` catches every exception including `KeyboardInterrupt` and `SystemExit`.",
                    "why": "Swallowing all errors silently hides real bugs and makes debugging much harder.",
                    "suggestion": "Catch a specific exception such as `except ValueError as err:` or `except Exception as err:`.",
                })
            else:
                self.visit(handler.type)
            if handler.name:
                self.scopes[-1].add(handler.name)
            for stmt in handler.body:
                self.visit(stmt)
        for stmt in node.orelse + node.finalbody:
            self.visit(stmt)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.scopes[-1].add(target.id)
            else:
                self._define_target(target)
                self.visit(target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value:
            self.visit(node.value)
        self._define_target(node.target)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name) and node.target.id not in self._current_defined():
            self._report_undefined(node.target.id, node.lineno, node.col_offset + 1)
        self.visit(node.value)

    def visit_Global(self, node: ast.Global) -> None:
        self.scopes[-1].update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.scopes[-1].update(node.names)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if isinstance(node.right, ast.Constant) and node.right.value == 0:
                self.issues.append({
                    "type": "ZeroDivisionError (Potential)",
                    "severity": "error",
                    "line": node.lineno,
                    "column": node.col_offset + 1,
                    "message": "Division or modulo by literal `0` will raise `ZeroDivisionError` at runtime.",
                    "why": "Dividing by zero is mathematically undefined and stops execution unless guarded.",
                    "suggestion": "Check that the divisor is non-zero before dividing or wrap with `try/except ZeroDivisionError`.",
                })
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        for op, comp in zip(node.ops, node.comparators):
            if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comp, ast.Constant) and comp.value is None:
                self.issues.append({
                    "type": "StyleWarning",
                    "severity": "warning",
                    "line": node.lineno,
                    "column": node.col_offset + 1,
                    "message": "Comparison to `None` should use `is None` or `is not None` instead of `==` / `!=`.",
                    "why": "PEP 8 recommends identity checks (`is`) for singletons like `None`.",
                    "suggestion": "Replace `== None` with `is None` (or `!= None` with `is not None`).",
                })
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.used_names.add(node.id)
            if node.id not in self._current_defined():
                self._report_undefined(node.id, node.lineno, node.col_offset + 1)

    def _report_undefined(self, name: str, line: int, col: int) -> None:
        candidates = difflib.get_close_matches(name, sorted(self._current_defined()), n=2, cutoff=0.6)
        hint = f" Did you mean `{candidates[0]}`?" if candidates else ""
        self.issues.append({
            "type": "NameError (Undefined Name)",
            "severity": "error",
            "line": line,
            "column": col,
            "message": f"Name `{name}` is used before it is defined.{hint}",
            "why": f"Python raises `NameError` when `{name}` is referenced without prior assignment, import, or parameter binding in scope.",
            "suggestion": f"Define `{name}` before line {line}, check spelling,{hint or ' or import it if it comes from a module.'}",
        })

    def _check_unreachable(self, body: List[ast.AST]) -> None:
        for idx, stmt in enumerate(body[:-1]):
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                next_stmt = body[idx + 1]
                self.issues.append({
                    "type": "UnreachableCodeWarning",
                    "severity": "warning",
                    "line": next_stmt.lineno,
                    "column": 1,
                    "message": f"Code on line {next_stmt.lineno} is unreachable after `{type(stmt).__name__.lower()}` on line {stmt.lineno}.",
                    "why": "Execution immediately leaves the current function or loop on return/break/continue/raise.",
                    "suggestion": "Move this statement before the `return`/`break`, or remove dead code.",
                })
                break


def _attempt_safe_fixes(code: str) -> Tuple[str, List[str]]:
    """Apply deterministic, safe syntax & style repairs and document changes."""
    lines = code.splitlines()
    applied: List[str] = []
    fixed_lines: List[str] = []

    for idx, raw_line in enumerate(lines, start=1):
        line = raw_line
        if "\t" in line:
            line = line.replace("\t", "    ")
            applied.append(f"Line {idx}: Converted tab indentation to 4 spaces.")

        stripped_comment = line.split("#", 1)[0].rstrip()
        if stripped_comment:
            cond_match = ASSIGN_IN_COND_RE.match(stripped_comment)
            if cond_match and not stripped_comment.lstrip().startswith(("def ", "class ")):
                rebuilt = f"{cond_match.group(1)}=={cond_match.group(2)}"
                comment_part = line[len(stripped_comment):]
                line = rebuilt + comment_part
                stripped_comment = rebuilt
                applied.append(f"Line {idx}: Replaced assignment `=` with equality check `==` in condition.")

            hdr_match = COLON_HEADER_RE.match(stripped_comment)
            if hdr_match and not stripped_comment.endswith(":") and not stripped_comment.endswith(("\\", "(", "[", "{", ",")):
                comment_part = line[len(stripped_comment):]
                line = stripped_comment + ":" + comment_part
                applied.append(f"Line {idx}: Added missing `:` at end of `{hdr_match.group(2)}` header.")

        if "== None" in line:
            line = line.replace("== None", "is None")
            applied.append(f"Line {idx}: Updated `== None` to `is None`.")
        if "!= None" in line:
            line = line.replace("!= None", "is not None")
            applied.append(f"Line {idx}: Updated `!= None` to `is not None`.")

        fixed_lines.append(line)

    candidate = "\n".join(fixed_lines)

    # Check if closing missing trailing brackets fixes syntax
    open_stack: List[str] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(candidate).readline):
            if tok.type == tokenize.OP:
                if tok.string in pairs:
                    open_stack.append(tok.string)
                elif tok.string in closing and open_stack and open_stack[-1] == closing[tok.string]:
                    open_stack.pop()
    except (tokenize.TokenError, IndentationError):
        pass

    if open_stack:
        suffix = "".join(pairs[ch] for ch in reversed(open_stack))
        candidate = candidate.rstrip() + suffix
        applied.append(f"Appended missing closing bracket(s) `{suffix}`.")

    return candidate, applied


def detect_errors(code: str) -> Dict[str, Any]:
    """Analyze Python code for syntax, indentation, scope, and logical errors."""
    if not (code or "").strip():
        return {"ok": False, "error": "Please enter Python code to inspect."}

    issues: List[Dict[str, Any]] = []
    syntax_valid = True

    if "\t" in code:
        for idx, line in enumerate(code.splitlines(), start=1):
            if "\t" in line and " " in line[: len(line) - len(line.lstrip())]:
                issues.append({
                    "type": "TabError (Mixed Indentation)",
                    "severity": "error",
                    "line": idx,
                    "column": 1,
                    "message": "Mixed tabs and spaces in leading indentation.",
                    "why": "Python 3 rejects mixing tabs and spaces in the same block.",
                    "suggestion": "Replace tabs with 4 spaces consistently.",
                })

    issues.extend(_check_brackets_and_tokens(code))

    try:
        compile(code, "<submitted_code>", "exec")
        tree = ast.parse(code)
    except (SyntaxError, IndentationError, TabError) as exc:
        syntax_valid = False
        err_type = type(exc).__name__
        ln = exc.lineno or 1
        col = exc.offset or 1
        line_text = code.splitlines()[ln - 1] if 1 <= ln <= len(code.splitlines()) else ""

        why = "Python could not parse this statement according to its grammar rules."
        suggestion = "Inspect the highlighted line and the preceding line for missing colons, quotes, or brackets."
        if err_type == "IndentationError":
            why = "The indentation level does not match an outer block or an expected indented block after `:`."
            suggestion = "Ensure lines inside `if`, `for`, `def`, or `class` are indented by 4 spaces."
        elif "expected ':'" in (exc.msg or "") or COLON_HEADER_RE.match(line_text.split("#")[0].rstrip()):
            why = "Compound headers (`if`, `for`, `while`, `def`, `class`, `else`, `try`, `except`) must end with a colon `:`."
            suggestion = "Add `:` at the end of the header line."
        elif "=" in line_text and line_text.lstrip().startswith(("if ", "elif ", "while ")):
            why = "Inside conditions, `=` is assignment whereas `==` tests equality."
            suggestion = "Change `=` to `==` in the condition."

        issues.insert(0, {
            "type": err_type,
            "severity": "error",
            "line": ln,
            "column": col,
            "message": exc.msg or str(exc),
            "code_line": line_text,
            "why": why,
            "suggestion": suggestion,
        })
        tree = None

    if tree is not None:
        analyzer = _ScopeAnalyzer()
        analyzer.visit(tree)
        issues.extend(analyzer.issues)

    # Deduplicate issues by (line, type, message)
    seen = set()
    unique_issues = []
    for item in issues:
        key = (item.get("line"), item.get("type"), item.get("message"))
        if key not in seen:
            seen.add(key)
            unique_issues.append(item)

    corrected_code, fixes_applied = _attempt_safe_fixes(code)
    corrected_compiles = False
    try:
        compile(corrected_code, "<corrected>", "exec")
        corrected_compiles = True
    except SyntaxError:
        corrected_compiles = False

    if not fixes_applied and not syntax_valid:
        corrected_code = code

    guidance = []
    if unique_issues:
        first = unique_issues[0]
        guidance.append(f"Step 1 (Locate): Focus first on Line {first['line']} ({first['type']}).")
        guidance.append(f"Step 2 (Understand): {first['why']}")
        guidance.append(f"Step 3 (Fix): {first['suggestion']}")
        guidance.append("Step 4 (Verify): Re-run syntax & unit checks after applying the change.")
    else:
        guidance = [
            "Step 1: Syntax and AST scope checks passed cleanly.",
            "Step 2: Run the code on edge-case inputs (empty lists, zero, negative numbers) to verify runtime logic.",
        ]

    return {
        "ok": True,
        "syntax_valid": syntax_valid,
        "issue_count": len(unique_issues),
        "error_count": sum(1 for i in unique_issues if i.get("severity") == "error"),
        "warning_count": sum(1 for i in unique_issues if i.get("severity") == "warning"),
        "issues": unique_issues,
        "before_code": code,
        "after_code": corrected_code,
        "fixes_applied": fixes_applied,
        "corrected_compiles": corrected_compiles,
        "step_by_step_guidance": guidance,
    }


def trace_code_safely(code: str) -> Dict[str, Any]:
    """Run short pure-Python code in an isolated subprocess with sys.settrace."""
    if not (code or "").strip():
        return {"ok": False, "error": "Enter code to trace."}

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"ok": False, "error": f"Cannot trace until SyntaxError on line {exc.lineno} is fixed: {exc.msg}"}

    blocked_names = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in {"math", "json", "statistics", "random", "datetime"}:
                    return {"ok": False, "error": f"Import `{a.name}` is disabled in the safe tracer sandbox."}
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in {"math", "json", "statistics", "random", "datetime"}:
                return {"ok": False, "error": f"Import from `{node.module}` is disabled in the safe tracer sandbox."}
        elif isinstance(node, ast.Name) and node.id in blocked_names:
            return {"ok": False, "error": f"Built-in `{node.id}` is disabled in the safe tracer sandbox."}
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return {"ok": False, "error": "Dunder attribute access is disabled in the safe tracer sandbox."}

    runner_script = '''
import io, json, sys, contextlib

source = sys.stdin.read()
steps = []
MAX_STEPS = 60

def tracer(frame, event, arg):
    if frame.f_code.co_filename != "<user_trace>":
        return tracer
    if event == "line" and len(steps) < MAX_STEPS:
        locs = {}
        for k, v in frame.f_locals.items():
            if not k.startswith("__"):
                try:
                    r = repr(v)
                    locs[k] = r[:80] + ("..." if len(r) > 80 else "")
                except Exception:
                    locs[k] = "<unprintable>"
        steps.append({"line": frame.f_lineno, "locals": locs})
    return tracer

buf = io.StringIO()
error_msg = None
ns = {"__name__": "__main__"}
compiled = compile(source, "<user_trace>", "exec")
sys.settrace(tracer)
try:
    with contextlib.redirect_stdout(buf):
        exec(compiled, ns, ns)
except Exception as exc:
    error_msg = f"{type(exc).__name__}: {exc}"
finally:
    sys.settrace(None)

print(json.dumps({"steps": steps, "stdout": buf.getvalue()[:2000], "runtime_error": error_msg}))
'''
    with tempfile.TemporaryDirectory() as tmpdir:
        runner_path = Path(tmpdir) / "trace_runner.py"
        runner_path.write_text(runner_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path)],
                input=code,
                capture_output=True,
                text=True,
                timeout=config.PRACTICE_TIMEOUT_SECONDS,
                cwd=tmpdir,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "Execution timed out (possible infinite loop)."}

    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.strip() or "Tracer failed."}

    try:
        payload = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return {"ok": False, "error": "Could not parse trace output."}

    return {"ok": True, **payload}
