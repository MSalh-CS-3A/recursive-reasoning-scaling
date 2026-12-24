"""Keep runnable scripts independent of model definitions and optimizer steps."""

import ast
import subprocess
from pathlib import Path

import pytest


def check_script(source: str, name: str = "script") -> None:
    """Reject network classes and gradient updates, which belong in src/."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ClassDef):
            if any(ast.unparse(base).split(".")[-1] == "Module" for base in node.bases):
                raise ValueError(f"Move {name}:{node.lineno} to src/models/")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # Optimizer and scheduler steps take no arguments; plotting calls such as ax.step(x, y) do.
            update_step = node.func.attr == "step" and not node.args and not node.keywords
            if update_step or node.func.attr in {"backward", "zero_grad"}:
                raise ValueError(f"Move {name}:{node.lineno} to src/training/")


def test_scripts_delegate_models_and_gradient_updates_to_src():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for path in scripts.rglob("*.py"):
        try:
            check_script(path.read_text(encoding="utf-8"), path.name)
        except ValueError as exc:
            pytest.fail(str(exc))


@pytest.mark.parametrize(
    "code",
    ["class Net(nn.Module): pass", "loss.backward()", "optimizer.zero_grad()", "optimizer.step()", "scheduler.step()"],
)
def test_training_code_in_scripts_is_rejected(code):
    with pytest.raises(ValueError, match="src/"):
        check_script(code)


def test_plotting_step_calls_are_allowed():
    check_script("ax.step(x, y, where='post')")


def test_tracked_files_exclude_saved_models_and_checkpoints():
    root = Path(__file__).resolve().parents[1]
    if (root / ".git").exists():
        names = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
        paths = [Path(name) for name in names if name]
    else:
        paths = [path.relative_to(root) for path in (root / "src").rglob("*") if path.is_file()]

    for path in paths:
        assert not {"checkpoints", "weights"}.intersection(path.parts), path
        assert path.suffix.lower() not in {".pt", ".pth", ".ckpt", ".onnx", ".safetensors"}, path
