import ast
from pathlib import Path
import sys


def check_module(path: Path) -> list[str]:
    """Check public functions for docstrings and type annotations, and flag bare excepts."""
    issues: list[str] = []
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                if ast.get_docstring(node) is None:
                    issues.append(f"{path}:{node.lineno} missing docstring on public function '{node.name}'")
                missing_hints = [arg.arg for arg in node.args.args if arg.annotation is None and arg.arg != "self"]
                if missing_hints:
                    issues.append(
                        f"{path}:{node.lineno} missing type hints on {node.name} ({', '.join(missing_hints)})"
                    )
                if node.returns is None:
                    issues.append(f"{path}:{node.lineno} missing return annotation on '{node.name}'")
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(f"{path}:{node.lineno} bare 'except:' clause found; catch specific exceptions")

    return issues


def main() -> int:
    src_dir = Path("src")
    py_files = sorted(src_dir.glob("*.py"))
    all_issues: list[str] = []

    for py_file in py_files:
        if py_file.name == "__init__.py":
            continue
        all_issues.extend(check_module(py_file))

    if all_issues:
        print("Code quality check findings:")
        for item in all_issues:
            print(f"  - {item}")
        return 1

    print(f"Code quality check passed across {len(py_files)} files in src/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())