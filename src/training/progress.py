"""Follow a training run while it trains and after it ends (issue #20).

`train_model` writes `history.json` and `status.json` to the run directory after each
epoch. A notebook passes `LiveProgress(run_dir=...)` as `on_epoch_end` to print one
line per epoch and redraw the curves in place. `show_run` reads the same files, so a
run can be checked after a lost Colab session or from its folder on Google Drive.

Matplotlib and IPython are imported only when a figure is drawn or displayed, so this
module loads without a notebook or a display.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable, Sequence
from pathlib import Path

ETA_WINDOW = 5
"""Number of recent epochs averaged to estimate the time left."""


def estimate_remaining_seconds(
    history: Sequence[dict], max_epochs: int, window: int = ETA_WINDOW
) -> float | None:
    """Estimate seconds left from the mean duration of the last `window` epochs.

    Return 0.0 when the epoch budget is reached and None before the first timed epoch.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    if not history:
        return None
    remaining = max(int(max_epochs) - int(history[-1]["epoch"]), 0)
    if remaining == 0:
        return 0.0
    durations = [float(r["epoch_seconds"]) for r in history[-window:] if r.get("epoch_seconds") is not None]
    if not durations:
        return None
    return remaining * sum(durations) / len(durations)


def format_duration(seconds: float | None) -> str:
    """Format a duration as `42s`, `3m05s` or `1h02m`; None gives `?`."""
    if seconds is None:
        return "?"
    total = int(round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _best_record(history: Sequence[dict]) -> dict | None:
    if not history:
        return None
    best_epoch = history[-1].get("best_epoch")
    return next((r for r in history if r["epoch"] == best_epoch), None)


def format_epoch_line(history: Sequence[dict], max_epochs: int) -> str:
    """One status line for the latest epoch: losses, validation metrics, best epoch and time."""
    if not history:
        raise ValueError("history is empty")
    last = history[-1]
    best = _best_record(history)
    best_text = (
        f"best {best['val_strict_solve_rate']:.3f} @ {best['epoch']}" if best is not None else "best ?"
    )
    epoch_seconds = last.get("epoch_seconds")
    speed = f"{epoch_seconds:.1f} s/epoch" if epoch_seconds is not None else "? s/epoch"
    return (
        f"epoch {last['epoch']:>3}/{max_epochs} | updates {last['optimizer_steps']} | "
        f"train loss {last['train_loss']:.4f} | val loss {last['val_loss']:.4f} | "
        f"val strict {last['val_strict_solve_rate']:.3f} | val IoU {last['val_mean_iou']:.3f} | "
        f"{best_text} | {speed} | elapsed {format_duration(last.get('elapsed_seconds'))} | "
        f"left {format_duration(estimate_remaining_seconds(history, max_epochs))}"
    )


def plot_history(history: Sequence[dict], max_epochs: int | None = None, title: str | None = None):
    """Draw losses and validation metrics per epoch and mark the best epoch.

    Returns a `matplotlib.figure.Figure` that is not attached to pyplot.
    """
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(10, 3.6), layout="constrained")
    ax_loss, ax_val = fig.subplots(1, 2)
    epochs = [r["epoch"] for r in history]
    ax_loss.plot(epochs, [r["train_loss"] for r in history], marker=".", label="train")
    ax_loss.plot(epochs, [r["val_loss"] for r in history], marker=".", label="validation")
    ax_loss.set(xlabel="epoch", ylabel="loss", title="Loss")
    ax_val.plot(epochs, [r["val_strict_solve_rate"] for r in history], marker=".", label="strict solve")
    ax_val.plot(epochs, [r["val_mean_iou"] for r in history], marker=".", label="mean IoU")
    ax_val.set(xlabel="epoch", ylabel="validation @ τ = 0.5", title="Validation", ylim=(0.0, 1.0))
    best = _best_record(history)
    for ax in (ax_loss, ax_val):
        if best is not None:
            ax.axvline(best["epoch"], color="0.6", linestyle="--", linewidth=1, label=f"best epoch {best['epoch']}")
        if max_epochs is not None:
            ax.set_xlim(0.5, max(max_epochs, 1) + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize="small")
    if title:
        fig.suptitle(title)
    return fig


def figure_to_png(fig, dpi: int = 110) -> bytes:
    """Render a figure to PNG bytes."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()


def _notebook_display():
    """Return IPython's `(display, Image)` inside a running kernel, else None."""
    try:
        from IPython import get_ipython
        from IPython.display import Image, display
    except ImportError:
        return None
    if get_ipython() is None:
        return None
    return display, Image


class LiveProgress:
    """Epoch callback for `train_model`: print one line per epoch and redraw the curves.

    In a notebook the figure is shown once and updated in place. With `run_dir`, the
    figure is also saved as `progress.png` there, which can be opened from Google Drive.
    Outside a notebook only the lines are printed.
    """

    def __init__(
        self,
        run_dir: Path | str | None = None,
        plot_every: int = 1,
        title: str | None = None,
        print_fn: Callable[[str], None] = print,
    ) -> None:
        if plot_every < 1:
            raise ValueError("plot_every must be at least 1")
        self.run_dir = None if run_dir is None else Path(run_dir)
        self.plot_every = plot_every
        self.title = title
        self.print_fn = print_fn
        self._handle = None

    def __call__(self, history: list[dict], max_epochs: int) -> None:
        epoch = int(history[-1]["epoch"])
        if epoch % self.plot_every == 0 or epoch >= max_epochs:
            self._show(plot_history(history, max_epochs=max_epochs, title=self.title))
        self.print_fn(format_epoch_line(history, max_epochs))

    def _show(self, fig) -> None:
        png = figure_to_png(fig)
        if self.run_dir is not None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / "progress.png").write_bytes(png)
        notebook = _notebook_display()
        if notebook is None:
            return
        display, image_cls = notebook
        image = image_cls(data=png, format="png")
        if self._handle is None:
            self._handle = display(image, display_id=True)
        else:
            self._handle.update(image)


def load_run(run_dir: Path | str) -> tuple[dict | None, list[dict]]:
    """Read `status.json` (None if missing) and `history.json` (empty if missing) of a run."""
    run_path = Path(run_dir)
    status_path = run_path / "status.json"
    history_path = run_path / "history.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else None
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    return status, history


def format_status(status: dict | None, history: Sequence[dict]) -> str:
    """Summarize a run's saved state in a few lines."""
    if status is None and not history:
        return "No run files yet."
    lines = []
    if status is not None:
        best = status.get("best_val_strict_solve_rate")
        best_text = "?" if best is None else f"{best:.3f}"
        lines.append(
            f"{status['run_id']} | {status['state']} | epoch {status['epoch']}/{status['max_epochs']} | "
            f"best val strict {best_text} @ {status['best_epoch']} | "
            f"elapsed {format_duration(status.get('elapsed_seconds'))} | "
            f"left {format_duration(status.get('eta_seconds'))} | {status['device']} | "
            f"updated {status['updated_utc']}"
        )
        if status["state"] == "finished":
            lines.append(
                f"selected τ = {status['selected_threshold']} | "
                f"val strict {status['val_strict_solve_rate_at_selected']:.3f} | "
                f"val IoU {status['val_mean_iou_at_selected']:.3f}"
            )
    if history:
        max_epochs = status["max_epochs"] if status is not None else history[-1]["epoch"]
        lines.append(format_epoch_line(history, max_epochs))
    return "\n".join(lines)


def show_run(run_dir: Path | str) -> None:
    """Print a run's saved state and display its curves in a notebook.

    Returns None so that a notebook cell ending with this call does not echo the text twice.
    """
    status, history = load_run(run_dir)
    print(format_status(status, history))
    notebook = _notebook_display()
    if history and notebook is not None:
        display, image_cls = notebook
        max_epochs = status["max_epochs"] if status is not None else None
        title = status["run_id"] if status is not None else None
        display(image_cls(data=figure_to_png(plot_history(history, max_epochs, title)), format="png"))


def config_hash(config: dict) -> str:
    """Short SHA-256 of the resolved config, for the run register."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def format_run_summary(metadata: dict) -> str:
    """Markdown table of the final results returned by `train_model`."""
    ev = metadata["evaluation"]
    stats = metadata["training_stats"]
    model = metadata["model_stats"]
    fixed = ev["val_at_fixed_threshold"]
    selected = ev["val_at_selected_threshold"]
    train = ev["train_at_fixed_threshold"]
    device = metadata["device"] + (f" ({metadata['gpu_name']})" if metadata.get("gpu_name") else "")
    rows = [
        ("Run", metadata["run_id"]),
        ("Commit", str(metadata.get("git_commit"))[:12]),
        ("Dataset", str(metadata.get("dataset_id"))[:12]),
        ("Device", device),
        ("Train / validation mazes", f"{metadata['train_samples']} / {metadata['val_samples']}"),
        ("Parameters / MACs per maze", f"{model['params']:,} / {model['estimated_conv_macs_per_sample']:,}"),
        ("Epochs / updates", f"{stats['epochs_completed']} / {stats['optimizer_steps']}"),
        ("Training time", format_duration(stats["training_seconds"])),
        ("Peak GPU memory", "-" if stats["peak_gpu_memory_mb"] is None else f"{stats['peak_gpu_memory_mb']} MB"),
        ("Best epoch", str(stats["best_epoch"])),
        ("Validation @ 0.5: strict / IoU", f"{fixed['strict_solve_rate']:.3f} / {fixed['mean_iou']:.3f}"),
        (
            f"Validation @ τ = {ev['selected_threshold']}: strict / IoU",
            f"{selected['strict_solve_rate']:.3f} / {selected['mean_iou']:.3f}",
        ),
        ("Train @ 0.5 (best checkpoint): strict / IoU", f"{train['strict_solve_rate']:.3f} / {train['mean_iou']:.3f}"),
        ("Init / batch-order hashes", format_hashes(metadata)),
    ]
    return "\n".join(["| Item | Value |", "|---|---|", *(f"| {name} | {value} |" for name, value in rows)])


def format_hashes(metadata: dict) -> str:
    """Short initial-weights and batch-order hashes of a run, or "not recorded" for older runs."""
    hashes = metadata.get("hashes") or {}
    init, orders = hashes.get("init_state_sha256"), hashes.get("epoch_orders_sha256")
    if init is None and orders is None:
        return "not recorded"
    return f"init `{str(init)[:12]}` / order `{str(orders)[:12]}`"


def format_register_row(metadata: dict, runner: str, artifact: str) -> str:
    """Row for the run register of issue #20.

    Paired runs of one phase and seed should show the same init hash (M1 and M2) and the same
    order hash (all four models trained for the same number of epochs).
    """
    stats = metadata["training_stats"]
    commit = str(metadata.get("git_commit"))[:7]
    return (
        f"| {metadata['run_id']} | {runner} | ready for review | `{commit}` / `{config_hash(metadata['config'])}` "
        f"| {format_hashes(metadata)} | {stats['optimizer_steps']} | {stats['best_epoch']} | {artifact} |"
    )
