"""Keep notebooks small enough to review. Only the synthetic CPU smoke notebook is executed."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
LOOPS = (ast.For, ast.AsyncFor, ast.While, ast.comprehension)


def check_launcher(cell: dict) -> None:
    if cell["cell_type"] != "code":
        return
    if cell["outputs"] or cell["execution_count"] is not None:
        raise ValueError("Clear cell outputs and execution counts before committing")
    code = "".join(cell["source"])
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, DEFINITIONS + LOOPS):
            raise ValueError(f"Move {type(node).__name__} into src/")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [node.module]
                if isinstance(node, ast.ImportFrom)
                else [item.name for item in node.names]
            )
            if any(
                name and name.split(".")[0] in {"torch", "scripts"} for name in modules
            ):
                raise ValueError(
                    "Import model and training functions from src/ instead"
                )
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name.endswith((".backward", ".step", ".zero_grad")) or name in {
                "exec",
                "eval",
            }:
                raise ValueError(f"Move {name} into src/ and import the run function")


def test_notebooks_are_clean_python_launchers():
    if (ROOT / ".git").exists():
        tracked = subprocess.check_output(["git", "ls-files", "-z", "*.ipynb"], cwd=ROOT)
        for filename in tracked.decode().split("\0"):
            if filename:
                assert Path(filename).parts[0] == "notebooks", f"Move {filename} to notebooks/"
    for path in (ROOT / "notebooks").rglob("*.ipynb"):
        if ".ipynb_checkpoints" in path.parts:
            continue
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"], start=1):
            try:
                check_launcher(cell)
            except (SyntaxError, ValueError) as exc:
                pytest.fail(f"{path.name}, cell {index}: {exc}")


def test_smoke_notebook_runs_from_the_notebook_directory():
    """Jupyter and VS Code start the kernel in notebooks/, not at the repository root."""
    notebook = json.loads((ROOT / "notebooks" / "cpu_smoke.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT / "notebooks",
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "`cpu_smoke`" in result.stdout


@pytest.mark.parametrize(
    "code",
    [
        "from torch import nn",
        "import torch.optim as optim",
        "from scripts.benchmark_env import run_benchmark",
        "class Predictor(nn.Module): pass",
        "def fit(x): pass",
        "loss = lambda x: x.mean()",
        "for batch in loader: train(batch)",
        "while True: train()",
        "scores = [evaluate(x) for x in samples]",
        "loss.backward()",
        "optimizer.step()",
        "optimizer.zero_grad()",
        "exec(source)",
    ],
)
def test_inline_implementation_is_rejected(code):
    with pytest.raises(ValueError, match="src/"):
        check_launcher(
            {
                "cell_type": "code",
                "source": code,
                "outputs": [],
                "execution_count": None,
            }
        )


@pytest.mark.parametrize(
    "outputs,count", [([{"output_type": "stream"}], None), ([], 1)]
)
def test_stored_execution_state_is_rejected(outputs, count):
    with pytest.raises(ValueError, match="Clear cell outputs"):
        check_launcher(
            {
                "cell_type": "code",
                "source": "print(report)",
                "outputs": outputs,
                "execution_count": count,
            }
        )
