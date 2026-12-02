"""Several test sets for one training: `mobeval evaluate --test-path FILE` and compare_testsets.py."""
import json
import sys
from pathlib import Path

import pytest

from mobeval.data import synthetic_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """A training file and two test files with different trips (later and latest)."""
    d = tmp_path_factory.mktemp("testsets")
    p = synthetic_dataset(n_users=16, n_days=10, seed=0).points.copy()
    q = p.groupby("traj_id").t.transform("min").rank(pct=True)
    p[q <= 0.6].to_csv(d / "train.csv", index=False)
    p[(q > 0.6) & (q <= 0.8)].to_csv(d / "test_A.csv", index=False)
    p[q > 0.8].to_csv(d / "test_B.csv", index=False)
    return d


def _config(d: Path, models=None) -> dict:
    return {"output_dir": str(d / "out"), "title": "test sets",
            "dataset": {"loader": "csv", "train_path": str(d / "train.csv"), "test_path": str(d / "test_A.csv"),
                        "time_col": "t"},
            "eval": {"split_by": "predefined", "val_by": "time", "window_length": 32, "eval_seeds": [0],
                     "n_boot": 20, "max_eval_samples": 200, "visit_context": 4,
                     "tasks": ["recovery", "next_location"], "given_user": False},
            "models": models or [{"name": "KinematicRef", "type": "kinematic_ref"}]}


def _context(cfg, test_path=None):
    from mobeval.cli import _apply_test_set, _context as build
    cfg = json.loads(json.dumps(cfg))
    if test_path:
        _apply_test_set(cfg, test_path)
    return build(cfg)[1]


def test_the_training_fingerprint_does_not_depend_on_the_test_set(files):
    a, b = _context(_config(files)), _context(_config(files), files / "test_B.csv")
    assert a.fingerprint != b.fingerprint                      # the full one names the test trips
    assert a.train_fingerprint == b.train_fingerprint          # the training side is the same
    assert b.test_set == "test_B" and b.dataset_name == "test_B"
    # an older checkpoint's fingerprint (with test_A) is recognised from the test_B context
    assert a.fingerprint in b.reference_fingerprints()
    # every named test set on the same cells (the plain context's grid also spans its test file)
    assert b.grid.bounds == _context(_config(files), files / "test_A.csv").grid.bounds


def test_every_test_set_is_scored_on_the_training_grid(files):
    plain = _context(_config(files))
    named = _context(_config(files), files / "test_B.csv")
    assert named.cfg.grid_from == "train" and plain.cfg.grid_from == "all"
    tr = named.splits["train"].points
    lat0, lat1, lon0, lon1 = named.grid.bounds
    assert lat0 < tr.lat.min() and lat1 > tr.lat.max() and lon0 < tr.lon.min() and lon1 > tr.lon.max()


def test_named_test_sets_end_to_end(files, tmp_path):
    import torch
    from mobeval.cli import main
    from mobeval.registry import ProvenanceError
    cfg = _config(files, [{"name": "KinematicRef", "type": "kinematic_ref"},
                          {"name": "TrajGPT", "type": "trajgpt", "arch": {"num_layers": 1},
                           "train": {"epochs": 1, "batch_size": 32, "device": "cpu",
                                     "options": {"tokenizer": {"cell_m": 1000}}}}])
    cfg["output_dir"] = str(tmp_path / "out")
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg))
    assert main(["train", "--config", str(path)]) in (0, None)
    for name in ("test_A", "test_B"):
        assert main(["evaluate", "--config", str(path), "--test-path", str(files / f"{name}.csv")]) in (0, None)
    runs = sorted((tmp_path / "out" / "runs").glob("*-test-*"))
    assert [r.name.split("-test-")[1] for r in runs] == ["test_A", "test_B"]
    info = json.loads((runs[1] / "run_info.json").read_text())
    assert info["test_set"]["name"] == "test_B" and info["test_set"]["grid"]
    rec = json.loads((runs[1] / "results.jsonl").read_text().splitlines()[0])
    assert rec["dataset"] == "test_B"

    # a checkpoint written before train_split_fingerprint existed: checked against the original test set
    ck_path = tmp_path / "out" / "checkpoints" / "TrajGPT.pt"
    ck = torch.load(ck_path, weights_only=False)
    ck["meta"]["provenance"].pop("train_split_fingerprint")
    torch.save(ck, ck_path)
    assert main(["evaluate", "--config", str(path), "--test-path", str(files / "test_B.csv"),
                 "--models", "TrajGPT"]) in (0, None)
    # ... one from other training data is evaluated with a warning by default, refused with
    # check_provenance: error
    ck["meta"]["provenance"]["train_fingerprint"] = "0" * 16
    torch.save(ck, ck_path)
    assert main(["evaluate", "--config", str(path), "--test-path", str(files / "test_B.csv"),
                 "--models", "TrajGPT"]) in (0, None)
    strict = tmp_path / "strict.json"
    strict.write_text(json.dumps({**cfg, "check_provenance": "error"}))
    with pytest.raises(ProvenanceError):
        main(["evaluate", "--config", str(strict), "--test-path", str(files / "test_B.csv"), "--models", "TrajGPT"])

    # the comparison: newest run per model and test set, report, tables and figures
    sys.path.insert(0, str(ROOT))
    import compare_testsets
    out = tmp_path / "cmp"
    compare_testsets.main([str(tmp_path / "out"), "--out", str(out)])
    report = (out / "report.md").read_text()
    assert "| test_A |" in report and "| test_B |" in report
    import pandas as pd
    lb = pd.read_csv(out / "testsets_leaderboard.csv")
    assert set(lb.test_set) == {"test_A", "test_B"}
    b = lb[lb.test_set.eq("test_B") & lb.model.eq("KinematicRef")]
    assert len(b) and b.run_id.eq(runs[1].name).all()          # not in the newer TrajGPT-only run
    assert (out / "70_testsets_overview.png").is_file() and (out / "71_testsets_location.png").is_file()


def test_resume_continues_a_runs_own_kind():
    from mobeval.cli import resumable_runs
    runs = ["20260101-000000-1-evaluate", "20260102-000000-2-test-test_A", "20260103-000000-3-test-test_B",
            "20260104-000000-4-snapshots", "20260105-000000-5-test-test_A"]
    assert resumable_runs(runs, "evaluate", "test-test_A") == [runs[1], runs[4]]
    assert resumable_runs(runs, "evaluate", "evaluate") == [runs[0]]
    assert resumable_runs(runs, "snapshots", "snapshots") == [runs[3]]


def test_test_path_is_only_for_evaluate(files, tmp_path):
    from mobeval.cli import main
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(_config(files)))
    with pytest.raises(SystemExit):
        main(["train", "--config", str(path), "--test-path", str(files / "test_B.csv")])
    with pytest.raises(SystemExit):
        main(["evaluate", "--config", str(path), "--test-path", str(files / "missing.csv")])
