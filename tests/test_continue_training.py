"""`train: {continue: true}`: carry a finished training on for more epochs, from its last epoch."""
import json
import logging
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from mobeval.nn.common import TrainConfig, extending, fit, save_checkpoint


def _problem(seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))
    g = torch.Generator().manual_seed(1)
    x = torch.randn(96, 4, generator=g)
    y = x @ torch.tensor([1.0, -2.0, 0.5, 0.0]) + 0.3 * torch.randn(96, generator=g)

    def loss_fn(idx, training):
        i = torch.as_tensor(np.asarray(idx) + (0 if training else 64))
        return ((model(x[i]).squeeze(-1) - y[i]) ** 2).mean()

    return model, loss_fn


def _saver(model, root: Path):
    """What TorchAdapter.epoch_checkpointer does: the best weights in checkpoints/, snapshots beside."""
    out = root / "checkpoints" / "m.pt"

    def save_best(h):
        save_checkpoint(out, model, "toy", {}, history=h, quiet=True, complete=False)

    def snapshot(h, epoch):
        p = root / "snapshots" / "m" / f"epoch_{epoch:04d}.pt"
        save_checkpoint(p, model, "toy", {}, history=h, quiet=True, complete=True)
        return p

    save_best.snapshot = snapshot
    return out, save_best


def _cfg(**kw):
    return TrainConfig(**{"epochs": 5, "batch_size": 16, "lr": 0.05, "device": "cpu", "scheduler": "none",
                          "patience": 100, "save_every": 2, **kw})


def _same(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def test_a_finished_training_carries_on_from_its_last_epoch(tmp_path, caplog):
    model, loss_fn = _problem()
    out, saver = _saver(model, tmp_path)
    h = fit(model, 64, 32, loss_fn, _cfg(), drop_last=False, on_best=saver)
    save_checkpoint(out, model, "toy", {}, history=h, quiet=True)          # the final checkpoint: best weights
    snaps = tmp_path / "snapshots" / "m"
    assert sorted(p.name for p in snaps.glob("*.pt")) == ["epoch_0002.pt", "epoch_0004.pt", "epoch_0005.pt"]
    last = torch.load(snaps / "epoch_0005.pt", weights_only=False)
    assert last["train_state"]["epoch"] == 5 and last["train_state"]["optimizer"]   # the last one can go on exactly
    assert "train_state" not in torch.load(snaps / "epoch_0004.pt", weights_only=False)
    kept = torch.load(out, weights_only=False)["state_dict"]

    # carry on to epoch 8 with a zero learning rate: the weights cannot improve on the kept ones
    model2, loss_fn2 = _problem(seed=5)
    model2.load_state_dict(last["state_dict"])                             # what init_from does
    out2, saver2 = _saver(model2, tmp_path / "continued")
    caplog.set_level(logging.INFO)
    with extending(snaps / "epoch_0005.pt", out):
        h2 = fit(model2, 64, 32, loss_fn2, _cfg(epochs=8, lr=0.0), drop_last=False, on_best=saver2)
    assert [e["epoch"] for e in h2] == list(range(1, 9))
    assert [e["val_loss"] for e in h2[:5]] == [e["val_loss"] for e in h]   # the history carries on
    assert np.allclose([e["val_loss"] for e in h2[5:]], h[-1]["val_loss"])
    assert _same(model2.state_dict(), kept)                    # still the weights the first run kept
    text = " ".join(r.message for r in caplog.records)
    assert "continuing the finished training at epoch 6 of 8" in text and "optimizer state restored" in text
    assert sorted(p.name for p in (tmp_path / "continued" / "snapshots" / "m").glob("*.pt")) == \
        ["epoch_0006.pt", "epoch_0008.pt"]


def test_kept_weights_newer_than_the_snapshot_are_refused(tmp_path):
    model, loss_fn = _problem()
    out, saver = _saver(model, tmp_path)
    fit(model, 64, 32, loss_fn, _cfg(epochs=2), drop_last=False, on_best=saver)
    hist = [{"epoch": e, "val_loss": v} for e, v in zip(range(1, 5), (3.0, 2.0, 1.5, 1.0))]   # kept: epoch 4
    save_checkpoint(out, model, "toy", {}, history=hist, quiet=True)
    with pytest.raises(ValueError, match="newer than the snapshot"):
        with extending(tmp_path / "snapshots" / "m" / "epoch_0002.pt", out):
            fit(model, 64, 32, loss_fn, _cfg(epochs=6), drop_last=False, on_best=saver)


# ------------------------------------------------------------------ deciding what `mobeval train` does
def _files(root: Path, epochs, kept, snapshots=()):
    ck = root / "out" / "checkpoints" / "M.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    ck.write_bytes(b"w")
    hist = [{"epoch": e, "val_loss": 1.0 if e == kept else 2.0 + e} for e in range(1, epochs + 1)]
    ck.with_suffix(".json").write_text(json.dumps({"history": hist, "complete": True}))
    for e in snapshots:
        p = root / "out" / "snapshots" / "M" / f"epoch_{e:04d}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"w")
    return ck


def _plan(root, epochs, **train):
    from mobeval.cli import _resume_training
    spec = {"name": "M", "type": "trajgpt", "train": {"epochs": epochs, "continue": True, **train}}
    return _resume_training(spec, {"output_dir": str(root / "out")}, only_missing=False)


def test_continue_plan(tmp_path, monkeypatch):
    monkeypatch.delenv("RESULTS_DIR", raising=False)
    _files(tmp_path, 4, kept=2, snapshots=(2, 4))
    go, src, mode = _plan(tmp_path, 8)
    assert go and mode == "extend" and src.endswith("epoch_0004.pt")       # the newest snapshot
    assert _plan(tmp_path, 4) == (False, None, None)                       # already there
    assert _plan(tmp_path, 3) == (False, None, None)


def test_continue_plan_needs_the_last_weights(tmp_path, monkeypatch):
    monkeypatch.delenv("RESULTS_DIR", raising=False)
    _files(tmp_path, 4, kept=2)
    with pytest.raises(SystemExit, match="no snapshot of M"):
        _plan(tmp_path, 8)
    _files(tmp_path, 4, kept=2, snapshots=(1,))
    with pytest.raises(SystemExit, match="older than the weights the training kept"):
        _plan(tmp_path, 8)


def test_continue_plan_uses_the_checkpoint_when_its_best_epoch_is_the_last(tmp_path, monkeypatch):
    monkeypatch.delenv("RESULTS_DIR", raising=False)
    ck = _files(tmp_path, 4, kept=4)
    assert _plan(tmp_path, 8) == (True, str(ck), "extend")


def test_an_interrupted_continuation_carries_on_and_never_restarts(tmp_path, monkeypatch):
    """The walltime ran out during a continued training: its checkpoint is marked incomplete."""
    monkeypatch.delenv("RESULTS_DIR", raising=False)
    ck = _files(tmp_path, 9, kept=5, snapshots=(4,))
    side = json.loads(ck.with_suffix(".json").read_text())
    ck.with_suffix(".json").write_text(json.dumps({**side, "complete": False}))
    assert _plan(tmp_path, 20) == (True, str(ck), "resume")                # no snapshot after the best epoch
    (tmp_path / "out" / "snapshots" / "M" / "epoch_0008.pt").write_bytes(b"w")
    from mobeval.nn.common import checkpoint_status
    assert checkpoint_status(ck) == "partial"
    go, src, mode = _plan(tmp_path, 20)
    assert go and mode == "extend" and src.endswith("epoch_0008.pt")       # fewer epochs trained again


def test_continue_plan_without_a_checkpoint_trains_from_scratch(tmp_path, monkeypatch):
    monkeypatch.delenv("RESULTS_DIR", raising=False)
    assert _plan(tmp_path, 8) == (True, None, None)


def test_continue_plan_finds_snapshots_staged_out_to_results_dir(tmp_path, monkeypatch):
    _files(tmp_path, 4, kept=2)
    staged = tmp_path / "results" / "snapshots" / "M"
    staged.mkdir(parents=True)
    (staged / "epoch_0004.pt").write_bytes(b"w")
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    assert _plan(tmp_path, 8) == (True, str(staged / "epoch_0004.pt"), "extend")


# ------------------------------------------------------------------ end to end, through `mobeval train`
def test_continue_end_to_end(tmp_path, monkeypatch):
    from mobeval.cli import main
    from mobeval.snapshots import kept_epoch, read_history
    monkeypatch.delenv("RESULTS_DIR", raising=False)
    model = {"name": "TrajGPT", "type": "trajgpt", "arch": {"num_layers": 1},
             "train": {"epochs": 4, "batch_size": 32, "save_every": 3, "device": "cpu",
                       "options": {"tokenizer": {"cell_m": 1000}}}}
    cfg = {"output_dir": str(tmp_path / "out"), "title": "continue test",
           "dataset": {"loader": "synthetic", "n_users": 20, "n_days": 8, "seed": 0},
           "eval": {"window_length": 32, "eval_seeds": [0], "n_boot": 50, "max_eval_samples": 150,
                    "visit_context": 4},
           "models": [model]}
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    assert main(["train", "--config", str(path)]) in (0, None)
    ck = tmp_path / "out" / "checkpoints" / "TrajGPT.pt"
    snaps = tmp_path / "out" / "snapshots" / "TrajGPT"
    assert sorted(p.name for p in snaps.glob("epoch_*.pt")) == ["epoch_0003.pt", "epoch_0004.pt"]
    first = read_history(ck)
    k1 = kept_epoch(first)

    model["train"].update(epochs=7, **{"continue": True})
    path.write_text(json.dumps(cfg))
    assert main(["train", "--config", str(path)]) in (0, None)
    hist = read_history(ck)
    assert [int(e["epoch"]) for e in hist] == list(range(1, 8))
    assert [e["val_loss"] for e in hist[:4]] == pytest.approx([e["val_loss"] for e in first])
    names = {p.name for p in snaps.glob("epoch_*.pt")}
    assert {"epoch_0003.pt", "epoch_0004.pt", "epoch_0006.pt", "epoch_0007.pt", f"epoch_{k1:04d}.pt"} <= names
    assert json.loads(ck.with_suffix(".json").read_text())["complete"] is True

    mtime = ck.stat().st_mtime
    assert main(["train", "--config", str(path)]) in (0, None)              # already at 7: nothing to do
    assert ck.stat().st_mtime == mtime
