"""Run identity for paired runs (issue #20): initial-weight and batch-order hashes, resume guard."""

import json

import pytest
import torch
from test_baseline_training import _synthetic_maze_dataset
from torch.utils.data import Dataset

from src.models import build_model
from src.training import (
    check_resume_compatible,
    epoch_permutation,
    ids_sha256,
    sample_ids,
    seed_model_init,
    state_dict_sha256,
    train_model,
)
from src.training import trainer as trainer_module
from src.training.progress import format_register_row, format_run_summary

CONFIG = {
    "seed": 42,
    "model": {"name": "m0_compute", "hidden_channels": 8, "num_blocks": 2, "train_iterations": 2},
    "training": {"optimizer": "adamw", "learning_rate": 0.01, "batch_size": 4, "max_epochs": 2},
    "loss": {"name": "weighted_free_wall_bce", "lambda_wall": 0.2},
    "compute": {"device": "cpu", "checkpoint_resume": True},
    "evaluation": {"probability_threshold": 0.5},
}


class _NamedMazes(Dataset):
    """Synthetic mazes with manifest rows like MazeDataset; records every index it serves."""

    def __init__(self, n: int, offset: int, prefix: str = "maze") -> None:
        self.data = _synthetic_maze_dataset(n=n, size=15, seed_offset=offset)
        self.rows = [{"id": f"{prefix}-{offset + i}"} for i in range(n)]
        self.dataset_id = "synthetic"
        self.served: list[int] = []

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        self.served.append(int(index))
        return self.data[index]


def _config(**training) -> dict:
    config = json.loads(json.dumps(CONFIG))
    config["training"].update(training)
    return config


def _model(name: str = "m0_compute", seed: int = 42, hidden_channels: int = 8):
    seed_model_init(seed)
    return build_model({**CONFIG["model"], "name": name, "hidden_channels": hidden_channels})


@pytest.fixture
def fixed_commit(monkeypatch):
    monkeypatch.setattr(trainer_module, "git_commit_sha", lambda: "a" * 40)


def test_init_hash_depends_on_seed_and_weights_only():
    reference = state_dict_sha256(_model())
    assert state_dict_sha256(_model()) == reference
    # Same seed and architecture under another config name, as for M1 and M2.
    assert state_dict_sha256(_model("m0_params")) == reference
    assert state_dict_sha256(_model(seed=43)) != reference
    assert state_dict_sha256(_model(hidden_channels=16)) != reference


def test_epoch_permutation_uses_seed_plus_epoch():
    order = epoch_permutation(10, seed=42, epoch=1)
    assert sorted(order) == list(range(10))
    assert order == torch.randperm(10, generator=torch.Generator().manual_seed(43)).tolist()
    assert order == epoch_permutation(10, seed=41, epoch=2)
    assert order != epoch_permutation(10, seed=42, epoch=2)


def test_paired_runs_record_the_same_hashes_and_follow_the_logged_order(tmp_path, fixed_commit):
    val_ds = _NamedMazes(4, 700, prefix="val")
    metas, served = {}, {}
    for name in ("m0_compute", "m0_params"):
        train_ds = _NamedMazes(8, 600)
        metas[name] = train_model(_model(name), train_ds, val_ds, _config(), tmp_path / name, run_id=name)
        served[name] = train_ds.served

    first, second = metas["m0_compute"], metas["m0_params"]
    assert first["hashes"] == second["hashes"]
    assert first["hashes"]["init_state_sha256"] == state_dict_sha256(_model())
    ids = sample_ids(_NamedMazes(8, 600))
    assert ids[0] == "maze-600"
    assert first["hashes"]["train_ids_sha256"] == ids_sha256(ids)
    assert first["hashes"]["val_ids_sha256"] == ids_sha256(sample_ids(val_ds))

    # The loader serves the logged permutation: the class-balance pass reads 0..7 first.
    history = json.loads((tmp_path / "m0_compute" / "history.json").read_text(encoding="utf-8"))
    for epoch, record in enumerate(history, start=1):
        order = epoch_permutation(8, seed=42, epoch=epoch)
        assert served["m0_compute"][8 * epoch : 8 * (epoch + 1)] == order
        assert record["order_sha256"] == ids_sha256([ids[i] for i in order])
    assert history[0]["order_sha256"] != history[1]["order_sha256"]
    assert served["m0_compute"] == served["m0_params"]
    assert first["hashes"]["epoch_orders_sha256"] == ids_sha256([r["order_sha256"] for r in history])

    row = format_register_row(first, runner="Salh", artifact="drive/run")
    assert f"init `{first['hashes']['init_state_sha256'][:12]}`" in row
    assert "not recorded" not in row
    assert "| Init / batch-order hashes | init `" in format_run_summary(first)
    assert "| not recorded |" in format_register_row({**first, "hashes": None}, runner="Salh", artifact="x")


def test_resume_refuses_changed_settings_but_allows_budget_and_location(tmp_path, fixed_commit, monkeypatch):
    train_ds, val_ds = _NamedMazes(8, 600), _NamedMazes(4, 700, prefix="val")
    run_dir = tmp_path / "run"
    train_model(_model(), train_ds, val_ds, _config(max_epochs=1), run_dir, run_id="r")

    # A longer budget, another device setting and another dataset location resume the run.
    longer = _config(max_epochs=2)
    longer["compute"]["device"] = "auto" if not torch.cuda.is_available() else "cpu"
    longer["data"] = {"dataset_root": "/mounted/elsewhere"}
    meta = train_model(_model(), train_ds, val_ds, longer, run_dir, run_id="r")
    assert meta["training_stats"]["epochs_completed"] == 2
    assert meta["hashes"]["init_state_sha256"] == state_dict_sha256(_model())

    saved = (run_dir / "last.ckpt").read_bytes()
    with pytest.raises(ValueError, match=r"training\.learning_rate 0\.01 -> 0\.02"):
        train_model(_model(), train_ds, val_ds, _config(max_epochs=3, learning_rate=0.02), run_dir, run_id="r")
    with pytest.raises(ValueError, match="train_ids_sha256"):
        train_model(_model(), _NamedMazes(8, 800), val_ds, _config(max_epochs=3), run_dir, run_id="r")
    monkeypatch.setattr(trainer_module, "git_commit_sha", lambda: "b" * 40)
    with pytest.raises(ValueError, match="git_commit a{40} -> b{40}"):
        train_model(_model(), train_ds, val_ds, _config(max_epochs=3), run_dir, run_id="r")
    assert (run_dir / "last.ckpt").read_bytes() == saved


def test_checkpoints_without_identity_still_resume(tmp_path, fixed_commit):
    train_ds, val_ds = _NamedMazes(8, 600), _NamedMazes(4, 700, prefix="val")
    run_dir = tmp_path / "run"
    train_model(_model(), train_ds, val_ds, _config(max_epochs=1), run_dir, run_id="r")
    ckpt = torch.load(run_dir / "last.ckpt", weights_only=False)
    for key in ("init_state_sha256", "git_commit", "dataset_id", "train_ids_sha256", "val_ids_sha256"):
        ckpt.pop(key)
    torch.save(ckpt, run_dir / "last.ckpt")

    meta = train_model(_model(), train_ds, val_ds, _config(max_epochs=2), run_dir, run_id="r")
    assert meta["training_stats"]["epochs_completed"] == 2
    # The weights of the first session are unknown, so no initial hash is claimed.
    assert meta["hashes"]["init_state_sha256"] is None


def test_check_resume_compatible_skips_unknown_values():
    config = _config()
    check_resume_compatible({"git_commit": None, "config": config}, {"git_commit": "c" * 40, "config": config}, "x")
    wider = _config()
    wider["model"]["hidden_channels"] = 16
    with pytest.raises(ValueError, match=r"model\.hidden_channels 8 -> 16"):
        check_resume_compatible({"config": config}, {"config": wider}, "x")
