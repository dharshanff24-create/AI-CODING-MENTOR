"""AST-based Python Code Explainer module."""

import ast
from typing import Any, Dict, List


def _infer_value_summary(node: ast.AST) -> str:
    """Return a beginner-friendly description of an assigned AST expression."""
    if isinstance(node, ast.Constant):
        val_type = type(node.value).__name__
        return f"a {val_type} literal ({repr(node.value)})"
    if isinstance(node, ast.List):
        return f"a list with {len(node.elts)} item(s)"
    if isinstance(node, ast.Tuple):
        return f"a tuple with {len(node.elts)} item(s)"
    if isinstance(node, ast.Dict):
        return f"a dictionary with {len(node.keys)} key-value pair(s)"
    if isinstance(node, ast.Set):
        return f"a set with {len(node.elts)} unique item(s)"
    if isinstance(node, ast.ListComp):
        return "a list comprehension"
    if isinstance(node, ast.Call):
        return f"the result of calling `{ast.unparse(node.func)}()`"
    if isinstance(node, ast.BinOp):
        return f"the computed expression `{ast.unparse(node)}`"
    if isinstance(node, ast.JoinedStr):
        return "a formatted f-string"
    return f"the expression `{ast.unparse(node)}`"


class _CodeExplainerVisitor(ast.NodeVisitor):
    """Collect structural elements, concepts, and line-level explanations."""

    def __init__(self, source_lines: List[str]) -> None:
        self.source_lines = source_lines
        self.imports: List[Dict[str, Any]] = []
        self.functions: List[Dict[str, Any]] = []
        self.classes: List[Dict[str, Any]] = []
        self.loops: List[Dict[str, Any]] = []
        self.conditions: List[Dict[str, Any]] = []
        self.variables: List[Dict[str, Any]] = []
        self.concepts: Dict[str, str] = {}
        self.line_notes: Dict[int, List[str]] = {}
        self._seen_vars = set()

    def _add_note(self, lineno: int, note: str) -> None:
        self.line_notes.setdefault(lineno, [])
        if note not in self.line_notes[lineno]:
            self.line_notes[lineno].append(note)

    def _tag_concept(self, slug: str, label: str) -> None:
        self.concepts[slug] = label

    def visit_Import(self, node: ast.Import) -> None:
        names = [alias.name + (f" as {alias.asname}" if alias.asname else "") for alias in node.names]
        self.imports.append({"line": node.lineno, "statement": ", ".join(names)})
        self._tag_concept("modules", "Modules")
        self._add_note(node.lineno, f"Imports module(s) `{', '.join(names)}` so you can reuse external functions and classes.")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        names = [alias.name for alias in node.names]
        self.imports.append({"line": node.lineno, "statement": f"from {mod} import {', '.join(names)}"})
        self._tag_concept("modules", "Modules")
        self._add_note(node.lineno, f"Imports `{', '.join(names)}` directly from the `{mod}` module.")
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = [ast.unparse(b) for b in node.bases]
        methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
        self.classes.append({
            "name": node.name,
            "line": node.lineno,
            "bases": bases,
            "methods": methods,
        })
        self._tag_concept("classes", "Classes")
        self._tag_concept("objects", "Objects")
        if bases:
            self._tag_concept("inheritance", "Inheritance")
            self._add_note(
                node.lineno,
                f"Defines class `{node.name}` inheriting from `{', '.join(bases)}` with method(s): {', '.join(methods) or 'none'}.",
            )
        else:
            self._add_note(
                node.lineno,
                f"Defines class blueprint `{node.name}` containing {len(methods)} method(s).",
            )
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        params = [arg.arg for arg in node.args.args]
        is_recursive = any(
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Name)
            and child.func.id == node.name
            for child in ast.walk(node)
        )
        self.functions.append({
            "name": node.name,
            "line": node.lineno,
            "params": params,
            "has_docstring": ast.get_docstring(node) is not None,
            "recursive": is_recursive,
        })
        self._tag_concept("functions", "Functions")
        if is_recursive:
            self._tag_concept("recursion", "Recursion")
            self._add_note(
                node.lineno,
                f"Defines recursive function `{node.name}({', '.join(params)})` that calls itself on smaller inputs.",
            )
        else:
            self._add_note(
                node.lineno,
                f"Defines reusable function `{node.name}` accepting parameter(s): {', '.join(params) or 'none'}.",
            )
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        target = ast.unparse(node.target)
        iterable = ast.unparse(node.iter)
        self.loops.append({"type": "for", "line": node.lineno, "detail": f"for {target} in {iterable}"})
        self._tag_concept("loops", "Loops")
        self._add_note(node.lineno, f"Starts a `for` loop assigning each element of `{iterable}` to `{target}`.")
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        cond = ast.unparse(node.test)
        self.loops.append({"type": "while", "line": node.lineno, "detail": f"while {cond}"})
        self._tag_concept("loops", "Loops")
        self._add_note(node.lineno, f"Starts a `while` loop that repeats as long as `{cond}` evaluates to True.")
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        cond = ast.unparse(node.test)
        self.conditions.append({"line": node.lineno, "condition": cond})
        self._add_note(node.lineno, f"Checks condition `{cond}`; executes the indented block only if it is True.")
        if node.orelse:
            else_line = node.orelse[0].lineno - 1
            if isinstance(node.orelse[0], ast.If):
                self._add_note(node.orelse[0].lineno, "Branches with `elif` when the previous condition was False.")
            elif 1 <= else_line <= len(self.source_lines) and "else" in self.source_lines[else_line - 1]:
                self._add_note(else_line, "Fallback `else` branch executed when prior `if`/`elif` conditions are False.")
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._tag_concept("variables", "Variables")
        self._tag_data_structure(node.value)
        summary = _infer_value_summary(node.value)
        for target in node.targets:
            name = ast.unparse(target)
            if name not in self._seen_vars:
                self._seen_vars.add(name)
                self.variables.append({"name": name, "line": node.lineno, "value_summary": summary})
            self._add_note(node.lineno, f"Assigns `{name}` to {summary}.")
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        name = ast.unparse(node.target)
        val = ast.unparse(node.value)
        self._tag_concept("variables", "Variables")
        self._add_note(node.lineno, f"Updates variable `{name}` in place using `{val}`.")
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        val = ast.unparse(node.value) if node.value else "None"
        self._add_note(node.lineno, f"Exits the function and sends `{val}` back to the caller.")
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        self._tag_concept("exception-handling", "Exception Handling")
        self._add_note(node.lineno, "Starts a `try` block to safely guard code that might raise runtime exceptions.")
        for handler in node.handlers:
            exc = ast.unparse(handler.type) if handler.type else "any exception"
            self._add_note(handler.lineno, f"Catches `{exc}` so the program can recover without crashing.")
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            ctx = ast.unparse(item.context_expr)
            if "open(" in ctx:
                self._tag_concept("file-handling", "File Handling")
        self._add_note(node.lineno, "Opens a context manager (`with`) ensuring automatic cleanup when the block finishes.")
        self.generic_visit(node)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._tag_concept("list-comprehensions", "List Comprehensions")
        self._tag_concept("lists", "Lists")
        self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr) -> None:
        if isinstance(node.value, ast.Call):
            fn = ast.unparse(node.value.func)
            if fn == "print":
                args = ", ".join(ast.unparse(a) for a in node.value.args)
                self._add_note(node.lineno, f"Displays output `{args}` to the console using `print()`.")
            else:
                self._add_note(node.lineno, f"Calls `{fn}()` and runs its logic.")
        self.generic_visit(node)

    def _tag_data_structure(self, value_node: ast.AST) -> None:
        if isinstance(value_node, ast.Constant):
            self._tag_concept("data-types", "Data Types")
        elif isinstance(value_node, ast.List):
            self._tag_concept("lists", "Lists")
        elif isinstance(value_node, ast.Tuple):
            self._tag_concept("tuples", "Tuples")
        elif isinstance(value_node, ast.Dict):
            self._tag_concept("dictionaries", "Dictionaries")
        elif isinstance(value_node, ast.Set):
            self._tag_concept("sets", "Sets")
        elif isinstance(value_node, ast.Call) and isinstance(value_node.func, ast.Name):
            if value_node.func.id == "set":
                self._tag_concept("sets", "Sets")


def explain_code(code: str, language: str = "python") -> Dict[str, Any]:
    """Analyze code and return structural breakdown, concepts, and line-by-line guide."""
    stripped = (code or "").strip()
    if not stripped:
        return {
            "ok": False,
            "error": "Please enter some code to analyze.",
        }

    lang = (language or "python").strip().lower()
    lines = code.splitlines()

    if lang != "python":
        return {
            "ok": True,
            "language": lang,
            "ast_supported": False,
            "summary": (
                f"Full AST analysis currently supports Python. For `{lang}`, "
                f"detected {len(lines)} line(s) and {len(stripped.split())} token(s). "
                "Switch the language selector to Python for deep AST structural explanation."
            ),
            "line_by_line": [
                {"line": idx + 1, "code": line, "explanation": "Non-Python line (AST inspection available for Python)."}
                for idx, line in enumerate(lines)
                if line.strip()
            ],
            "elements": {"imports": [], "functions": [], "classes": [], "loops": [], "conditions": [], "variables": []},
            "detected_concepts": [],
        }

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "ok": False,
            "syntax_error": True,
            "error": f"SyntaxError on line {exc.lineno}: {exc.msg}. Fix the syntax issue or open Error Detector for guided repair.",
            "line": exc.lineno,
        }

    visitor = _CodeExplainerVisitor(lines)
    visitor.visit(tree)

    line_by_line = []
    for idx, raw_line in enumerate(lines, start=1):
        code_text = raw_line.rstrip()
        if not code_text.strip():
            continue
        notes = visitor.line_notes.get(idx, [])
        if not notes:
            stripped_line = code_text.strip()
            if stripped_line.startswith("#"):
                notes = ["Inline comment explaining the code's intent for human readers."]
            elif stripped_line.startswith(('"""', "'''")):
                notes = ["Docstring documenting module, class, or function behavior."]
            else:
                notes = ["Executes part of the surrounding control or expression block."]
        line_by_line.append({
            "line": idx,
            "code": code_text,
            "explanation": " ".join(notes),
        })

    parts = []
    if visitor.imports:
        parts.append(f"imports {len(visitor.imports)} module reference(s)")
    if visitor.classes:
        parts.append(f"defines {len(visitor.classes)} class(es)")
    if visitor.functions:
        parts.append(f"defines {len(visitor.functions)} function(s)")
    if visitor.loops:
        parts.append(f"uses {len(visitor.loops)} loop(s)")
    if visitor.conditions:
        parts.append(f"evaluates {len(visitor.conditions)} conditional branch(es)")
    if visitor.variables:
        parts.append(f"tracks {len(visitor.variables)} variable(s)")

    summary = (
        f"This Python snippet spans {len(lines)} line(s) and "
        + (", ".join(parts) if parts else "executes straightforward expressions")
        + "."
    )

    return {
        "ok": True,
        "language": "python",
        "ast_supported": True,
        "summary": summary,
        "elements": {
            "imports": visitor.imports,
            "functions": visitor.functions,
            "classes": visitor.classes,
            "loops": visitor.loops,
            "conditions": visitor.conditions,
            "variables": visitor.variables,
        },
        "detected_concepts": [
            {"id": slug, "title": label} for slug, label in visitor.concepts.items()
        ],
        "line_by_line": line_by_line,
    }
