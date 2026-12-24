"""Keep runnable scripts independent of model definitions and optimizer steps."""

import ast
from pathlib import Path


def test_scripts_delegate_models_and_gradient_updates_to_src():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for path in scripts.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    assert ast.unparse(base).split(".")[-1] != "Module", (
                        f"Move {path.name}:{node.lineno} to src/models/"
                    )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {"backward", "zero_grad"}, (
                    f"Move {path.name}:{node.lineno} to src/training/"
                )
