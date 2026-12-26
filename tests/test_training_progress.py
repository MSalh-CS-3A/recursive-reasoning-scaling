"""Per-epoch progress files, the epoch callback and the notebook display helpers (issue #20)."""

import json

import pytest
from test_baseline_training import _synthetic_maze_dataset

from src.models import build_model
from src.training import LiveProgress, seed_model_init, show_run, train_model
from src.training.progress import (
    config_hash,
    estimate_remaining_seconds,
    figure_to_png,
    format_duration,
    format_epoch_line,
    format_register_row,
    format_run_summary,
    format_status,
    load_run,
    plot_history,
)

CONFIG = {
    "seed": 42,
    "model": {"name": "m0_compute", "hidden_channels": 8, "num_blocks": 2, "train_iterations": 2},
    "training": {"optimizer": "adamw", "learning_rate": 0.01, "batch_size": 4, "max_epochs": 3},
    "loss": {"name": "weighted_free_wall_bce", "lambda_wall": 0.2},
    "compute": {"device": "cpu", "checkpoint_resume": True},
    "evaluation": {"probability_threshold": 0.5},
}


def _record(epoch: int, seconds: float | None = 2.0, best_epoch: int = 1) -> dict:
    return {
        "epoch": epoch,
        "optimizer_steps": 10 * epoch,
        "train_loss": 0.5 / epoch,
        "val_loss": 0.6 / epoch,
        "val_strict_solve_rate": 0.1 * epoch,
        "val_mean_iou": 0.2 * epoch,
        "best_epoch": best_epoch,
        "epoch_seconds": seconds,
        "elapsed_seconds": None if seconds is None else seconds * epoch,
    }


def _train(run_dir, max_epochs: int, callback=None, run_id: str = "test/M0/42/01") -> dict:
    config = json.loads(json.dumps(CONFIG))
    config["training"]["max_epochs"] = max_epochs
    seed_model_init(42)
    model = build_model(config["model"])
    train_ds = _synthetic_maze_dataset(n=8, size=15, seed_offset=600)
    val_ds = _synthetic_maze_dataset(n=4, size=15, seed_offset=700)
    return train_model(model, train_ds, val_ds, config, run_dir, run_id=run_id, on_epoch_end=callback)


def test_files_are_written_before_each_callback_and_resume_continues(tmp_path):
    run_dir = tmp_path / "run"
    seen = []

    def callback(history, max_epochs):
        status, saved = load_run(run_dir)
        seen.append((len(history), max_epochs, status["state"], status["epoch"], len(saved)))
        record = history[-1]
        assert record["epoch_seconds"] >= 0.0
        assert record["elapsed_seconds"] >= record["epoch_seconds"] - 1e-3
        assert 1 <= record["best_epoch"] <= record["epoch"]

    meta = _train(run_dir, max_epochs=2, callback=callback)
    assert seen == [(1, 2, "training", 1, 1), (2, 2, "training", 2, 2)]
    status, history = load_run(run_dir)
    assert status["state"] == "finished"
    assert status["run_id"] == meta["run_id"] == "test/M0/42/01"
    assert status["eta_seconds"] == 0.0
    assert status["best_epoch"] == meta["training_stats"]["best_epoch"]
    assert [r["epoch"] for r in history] == [1, 2]
    assert history[1]["elapsed_seconds"] >= history[0]["elapsed_seconds"]
    assert not list(run_dir.glob("*.tmp"))

    # A longer budget resumes from last.ckpt: the callback sees only the new epoch.
    seen.clear()
    _train(run_dir, max_epochs=3, callback=callback)
    assert seen == [(3, 3, "training", 3, 3)]
    assert load_run(run_dir)[0]["state"] == "finished"


def test_default_run_id_is_kept_in_status_and_metadata(tmp_path):
    meta = _train(tmp_path / "run", max_epochs=1, run_id=None)
    assert meta["run_id"].startswith("m0_compute-seed42-")
    assert load_run(tmp_path / "run")[0]["run_id"] == meta["run_id"]


def test_remaining_time_uses_recent_epochs():
    history = [_record(1, 10.0), _record(2, 2.0), _record(3, 4.0)]
    assert estimate_remaining_seconds(history, max_epochs=5, window=2) == pytest.approx(2 * 3.0)
    assert estimate_remaining_seconds(history, max_epochs=3) == 0.0
    assert estimate_remaining_seconds([], max_epochs=3) is None
    assert estimate_remaining_seconds([_record(1, None)], max_epochs=3) is None
    with pytest.raises(ValueError):
        estimate_remaining_seconds(history, max_epochs=5, window=0)


@pytest.mark.parametrize(
    "seconds,text", [(None, "?"), (0.4, "0s"), (42, "42s"), (185, "3m05s"), (3720, "1h02m")]
)
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text


def test_epoch_line_reports_latest_and_best_epoch():
    history = [_record(1), _record(2, best_epoch=2), _record(3, best_epoch=2)]
    line = format_epoch_line(history, max_epochs=10)
    assert "epoch   3/10" in line
    assert "val strict 0.300" in line
    assert "best 0.200 @ 2" in line
    assert "left 14s" in line
    with pytest.raises(ValueError):
        format_epoch_line([], max_epochs=10)


def test_plot_history_draws_two_panels_and_renders_png():
    fig = plot_history([_record(1)], max_epochs=4, title="run")
    assert len(fig.axes) == 2
    assert fig.axes[1].get_ylim() == (0.0, 1.0)
    assert figure_to_png(fig).startswith(b"\x89PNG")


def test_live_progress_prints_and_saves_figure_outside_notebook(tmp_path):
    lines = []
    progress = LiveProgress(run_dir=tmp_path / "run", plot_every=2, print_fn=lines.append)
    progress([_record(1)], max_epochs=3)
    assert not (tmp_path / "run" / "progress.png").exists()
    progress([_record(1), _record(2)], max_epochs=3)
    assert (tmp_path / "run" / "progress.png").read_bytes().startswith(b"\x89PNG")
    assert len(lines) == 2 and lines[1].startswith("epoch   2/3")
    with pytest.raises(ValueError):
        LiveProgress(plot_every=0)


def test_show_run_reads_saved_files(tmp_path, capsys):
    assert show_run(tmp_path) is None
    assert capsys.readouterr().out == "No run files yet.\n"
    meta = _train(tmp_path / "run", max_epochs=1)
    capsys.readouterr()
    show_run(tmp_path / "run")
    text = capsys.readouterr().out
    assert text.startswith(f"{meta['run_id']} | finished | epoch 1/1")
    assert "selected τ" in text
    assert "epoch   1/1" in format_status(None, load_run(tmp_path / "run")[1])


def test_summary_and_register_row(tmp_path):
    meta = _train(tmp_path / "run", max_epochs=1)
    summary = format_run_summary(meta)
    assert summary.startswith("| Item | Value |")
    assert f"| Run | {meta['run_id']} |" in summary
    row = format_register_row(meta, runner="Salh", artifact="drive/run")
    assert row.startswith(f"| {meta['run_id']} | Salh | ready for review |")
    assert f"`{config_hash(meta['config'])}`" in row
    assert f"| {meta['training_stats']['optimizer_steps']} | {meta['training_stats']['best_epoch']} |" in row
    assert config_hash(meta["config"]) == config_hash(json.loads(json.dumps(meta["config"])))
