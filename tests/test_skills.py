import ast
import inspect
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pertpy as pt
from pertpy._skills.install import main, source_dir

ROOT = Path(__file__).parents[1]
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
INLINE_CODE = re.compile(r"`([^`\n]+)`")
UNKNOWN = object()


def _examples() -> Iterator[tuple[str, list[str], list[str]]]:
    """Yield the code blocks and the inline code of every docstring, docs page and skill file."""
    for path in sorted((ROOT / "src").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef | ast.ClassDef) and ">>>" in (doc := ast.get_docstring(node) or ""):
                lines = [line.strip()[4:] for line in doc.splitlines() if line.strip().startswith((">>> ", "... "))]
                yield f"{path.relative_to(ROOT)}::{node.name}", ["\n".join(lines)], []
    docs = ROOT / "docs"
    pages = [ROOT / "README.md", *docs.glob("*.md"), *docs.glob("api/*.md"), *source_dir().rglob("*.md")]
    for path in pages:
        if path.name != "changelog.md":
            text = path.read_text(encoding="utf-8")
            yield path.name, PYTHON_BLOCK.findall(text), INLINE_CODE.findall(PYTHON_BLOCK.sub("", text))


def _bind(func: Callable[..., object], call: ast.Call) -> None:
    """Raise `TypeError` if the arguments of `call` do not fit the signature of `func`."""
    if any(isinstance(arg, ast.Starred) for arg in call.args) or not all(kw.arg for kw in call.keywords):
        return
    try:
        signature = inspect.signature(func)
    except ValueError:
        return
    parameters = list(signature.parameters.values())
    if parameters and parameters[0].name == "self":
        signature = signature.replace(parameters=parameters[1:])
    signature.bind(*call.args, **{str(kw.arg): kw.value for kw in call.keywords})


def _resolve(node: ast.AST, instances: dict[str, object], *, called: bool = False) -> object:
    """Look up `pt` attribute chains and calls on pertpy objects without running them."""
    resolved: object = UNKNOWN
    if isinstance(node, ast.Name):
        resolved = pt if node.id == "pt" else instances.get(node.id, UNKNOWN)
    elif isinstance(node, ast.Attribute) and (owner := _resolve(node.value, instances)) is not UNKNOWN:
        strict = called or isinstance(owner, ModuleType | type)
        resolved = getattr(owner, node.attr) if strict else getattr(owner, node.attr, UNKNOWN)
    elif isinstance(node, ast.Call) and callable(func := _resolve(node.func, instances, called=True)):
        _bind(func, node)
        if inspect.isclass(func):
            resolved = object.__new__(func)
    return resolved


def _problems(code: str, instances: dict[str, object]) -> dict[str, str]:
    problems: dict[str, str] = {}
    for statement in ast.parse(code).body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Call | ast.Attribute):
                try:
                    _resolve(node, instances)
                except ImportError:
                    continue
                except (AttributeError, TypeError) as error:
                    problems.setdefault(str(error), ast.unparse(node))
        if isinstance(statement, ast.Assign) and isinstance(target := statement.targets[0], ast.Name):
            try:
                instances[target.id] = _resolve(statement.value, instances)
            except (ImportError, AttributeError, TypeError):
                instances.pop(target.id, None)
    return problems


def test_examples_use_existing_api():
    problems = []
    for name, blocks, inline in _examples():
        instances: dict[str, object] = {}
        found: dict[str, str] = {}
        for block in blocks:
            found |= _problems(block, instances)
        for code in inline:
            try:
                found |= _problems(code, dict(instances))
            except SyntaxError:
                continue
        problems += [f"{name}: `{code}`: {error}" for error, code in found.items()]
    assert not problems, "\n".join(problems)


def test_install(tmp_path):
    dest = tmp_path / "pertpy"

    assert main(["--dest", str(dest)]) == 0
    assert (dest / "SKILL.md").read_bytes() == (source_dir() / "SKILL.md").read_bytes()
    (dest / "SKILL.md").write_text("outdated")
    assert main(["--dest", str(dest), "--check"]) == 1
    assert main(["--dest", str(dest), "--force"]) == 0
    assert main(["--dest", str(dest), "--check"]) == 0
