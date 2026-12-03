"""Evaluating the epochs a snapshot sweep chose: `mobeval evaluate --from-sweep / --pick / --epoch`."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mobeval import chosen as C
from mobeval import snapshots as S

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ choosing
def _sweep_tables():
    """Epoch 1 is best on location, epoch 3 on continuous; epoch 2 is the kept checkpoint's epoch."""
    snaps = pd.DataFrame([dict(model=f"M-ep000{e}", base="M", kind="snapshot", kept=e == 2, epoch=e,
                               checkpoint=f"/x/M/epoch_000{e}.pt", val_loss=1.0 + abs(e - 2)) for e in (1, 2, 3)])
    rows = []
    for e, acc, crps in ((1, 0.30, 12.0), (2, 0.20, 11.0), (3, 0.10, 10.0)):
        rows.append(dict(family="location", task="next_location", metric="acc@1", protocol="native",
                         model=f"M-ep000{e}", value=acc, ci_low=acc - 0.01, ci_high=acc + 0.01,
                         higher_is_better=True, unit="fraction"))
        rows.append(dict(family="continuous", task="continuous/duration", metric="crps_min", protocol="native",
                         model=f"M-ep000{e}", value=crps, ci_low=crps - 0.1, ci_high=crps + 0.1,
                         higher_is_better=False, unit="min"))
    return pd.DataFrame(rows), snaps


def test_family_positions_and_best_in_family():
    lb, snaps = _sweep_tables()
    summary, overall, fam = S.summarize_full(lb, snaps)
    assert S.best_in_family(fam, "M", "location").epoch == 1
    assert S.best_in_family(fam, "M", "continuous").epoch == 3
    assert S.best_in_family(fam, "M", "recovery") is None
    # overall: every epoch averages to the middle on these two families -> the earliest on a tie
    assert S.best_overall(overall, "M").epoch == 1
    s2, o2 = S.summarize(lb, snaps)                     # the old two-table call is unchanged
    assert s2.equals(summary) and o2.equals(overall)


def _w(epoch, why="sweep: best overall"):
    return C.Weights("M", epoch, "snapshot", f"/x/M/epoch_{epoch:04d}.pt", why, "run-snapshots")


def test_plan_groups_tasks_by_weights_and_runs_efficiency_last():
    sel = C.Selection("sweep:family", {"M": {None: _w(3), "location": _w(1, "sweep: best on location"),
                                             "continuous": _w(3, "sweep: best on continuous")}})
    units = ["recovery", "next_location", "continuous/duration", "continuous/travel_time", "efficiency"]
    plan = sel.plan([{"name": "M", "type": "trajgpt"}, {"name": "Ref", "type": "kinematic_ref"}], units)
    m = [(us, w.epoch) for s, us, w in plan if s["name"] == "M"]
    assert m == [(["recovery", "continuous/duration", "continuous/travel_time"], 3),
                 (["next_location", "efficiency"], 1)]
    assert [(s["name"], us, w) for s, us, w in plan if s["name"] == "Ref"] == [("Ref", None, None)]
    doc = sel.describe(plan, units)
    assert [(r["epoch"], r["families"]) for r in doc["rows"]] == [(3, ["continuous", "recovery"]), (1, ["location"])]
    assert "best on continuous" in doc["rows"][0]["chosen_by"] and "best overall" in doc["rows"][0]["chosen_by"]
    # one set of weights for every family: loaded once, for all tasks
    one = C.Selection("sweep:overall", {"M": {None: _w(3)}}).plan([{"name": "M"}], units)
    assert [(us, w.epoch) for _, us, w in one] == [(None, 3)]
    # a resumed run must keep the same weights for the same tasks, wherever the files are
    other = json.loads(json.dumps(doc))
    other["rows"][0]["file"] = "/scratch/elsewhere.pt"
    assert C.comparable(other) == C.comparable(doc)
    other["rows"][0]["epoch"] = 2
    assert C.comparable(other) != C.comparable(doc)


def test_epoch_arguments():
    assert C.parse_epochs(["A=2000", "B-x=kept", "C=LAST"]) == {"A": "2000", "B-x": "kept", "C": "last"}
    for bad in (["A"], ["A=best"], ["=3"]):
        with pytest.raises(SystemExit):
            C.parse_epochs(bad)


def test_chosen_runs_resume_only_their_own_kind():
    from mobeval.cli import resumable_runs, run_kind
    runs = ["20260101-000000-1-evaluate", "20260102-000000-2-test-test_A", "20260103-000000-3-chosen",
            "20260104-000000-4-chosen-test-test_A", "20260105-000000-5-snapshots"]
    assert run_kind(runs[3]) == "chosen-test-test_A"
    assert resumable_runs(runs, "evaluate", "evaluate") == [runs[0]]
    assert resumable_runs(runs, "evaluate", "test-test_A") == [runs[1]]
    assert resumable_runs(runs, "evaluate", "chosen") == [runs[2]]
    assert resumable_runs(runs, "evaluate", "chosen-test-test_A") == [runs[3]]


# ------------------------------------------------------------------ end to end
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """TrajGPT trained 4 epochs with a snapshot per epoch, on a training file and two test files,
    and a snapshot sweep of it on the validation split."""
    pytest.importorskip("torch")
    from mobeval.cli import main
    from mobeval.data import synthetic_dataset
    d = tmp_path_factory.mktemp("chosen")
    p = synthetic_dataset(n_users=16, n_days=10, seed=0).points.copy()
    q = p.groupby("traj_id").t.transform("min").rank(pct=True)
    p[q <= 0.6].to_csv(d / "train.csv", index=False)
    p[(q > 0.6) & (q <= 0.8)].to_csv(d / "test_A.csv", index=False)
    p[q > 0.8].to_csv(d / "test_B.csv", index=False)
    cfg = {"output_dir": str(d / "out"), "title": "chosen epochs",
           "dataset": {"loader": "csv", "train_path": str(d / "train.csv"), "test_path": str(d / "test_A.csv"),
                       "time_col": "t"},
           "eval": {"split_by": "predefined", "val_by": "time", "window_length": 32, "eval_seeds": [0],
                    "n_boot": 20, "max_eval_samples": 200, "visit_context": 4,
                    "tasks": ["next_location", "continuous", "efficiency"], "given_user": False},
           "models": [{"name": "TrajGPT", "type": "trajgpt", "arch": {"num_layers": 1},
                       "train": {"epochs": 4, "batch_size": 32, "save_every": 1, "device": "cpu",
                                 "options": {"tokenizer": {"cell_m": 1000}}}},
                      {"name": "KinematicRef", "type": "kinematic_ref"}]}
    path = d / "cfg.json"
    path.write_text(json.dumps(cfg))
    assert main(["train", "--config", str(path)]) in (0, None)
    assert main(["snapshots", "--config", str(path), "--models", "TrajGPT", "--max-snapshots", "0",
                 "--tasks", "next_location", "continuous"]) in (0, None)
    return d, path


def _newest(d, kind):
    from mobeval.cli import run_kind
    runs = [r for r in sorted((d / "out" / "runs").iterdir()) if run_kind(r) == kind]
    return runs[-1]


def _values(run, model="TrajGPT", protocol="native"):
    lb = pd.read_csv(run / "leaderboard.csv")
    lb = lb[lb.model.eq(model) & lb.protocol.eq(protocol) & lb.family.ne("efficiency")]    # timings vary
    return lb.set_index(["task", "metric"]).value


def test_from_sweep_overall_end_to_end(trained):
    from mobeval.cli import main
    d, path = trained
    sweep = load = C.load_sweep(_newest(d, "snapshots"))
    best = int(S.best_overall(load.overall, "TrajGPT").epoch)
    assert main(["evaluate", "--config", str(path), "--from-sweep"]) in (0, None)
    run = _newest(d, "chosen")
    doc = json.loads((run / "weights.json").read_text())
    assert doc["mode"] == "sweep:overall" and doc["sweeps"] == {"TrajGPT": sweep.name}
    assert [(r["model"], r["epoch"]) for r in doc["rows"]] == [("TrajGPT", best)]
    assert set(doc["rows"][0]["tasks"]) == {"next_location", "continuous/duration", "continuous/travel_time",
                                            "efficiency"}
    info = json.loads((run / "run_info.json").read_text())
    assert info["weights"]["mode"] == "sweep:overall"
    report = (run / "report.md").read_text()
    assert report.startswith("## Weights") and f"epoch {best}" in report
    lb = pd.read_csv(run / "leaderboard.csv")
    assert {"TrajGPT", "KinematicRef"} <= set(lb.model)          # the model keeps its own name
    # the same as naming that epoch by hand
    assert main(["evaluate", "--config", str(path), "--epoch", f"TrajGPT={best}"]) in (0, None)
    by_hand = _newest(d, "chosen")
    a, b = _values(run), _values(by_hand)
    assert len(a) and np.allclose(a.loc[b.index], b)


def test_per_family_weights_score_their_own_tasks(trained, monkeypatch):
    """Two epochs for one model: location from one, continuous from the other. Each family's numbers
    must be those of its own epoch evaluated alone."""
    from mobeval.cli import main
    d, path = trained
    found = S.find_snapshots("TrajGPT", [d / "out" / "snapshots"])
    e1, e2 = min(found), max(found)
    runs = {}
    for e in (e1, e2):
        assert main(["evaluate", "--config", str(path), "--models", "TrajGPT", "--epoch", f"TrajGPT={e}"]) in (0, None)
        runs[e] = _newest(d, "chosen")
    w = lambda e, why: C.Weights("TrajGPT", e, "snapshot", str(found[e]), why, "")
    sel = C.Selection("sweep:family", {"TrajGPT": {None: w(e2, "sweep: best overall"),
                                                   "location": w(e1, "sweep: best on location"),
                                                   "continuous": w(e2, "sweep: best on continuous")}})
    monkeypatch.setattr(C, "select", lambda *a, **k: sel)
    assert main(["evaluate", "--config", str(path), "--from-sweep", "--pick", "family"]) in (0, None)
    run = _newest(d, "chosen")
    doc = json.loads((run / "weights.json").read_text())
    assert [(r["epoch"], r["families"]) for r in doc["rows"]] == [(e1, ["location"]), (e2, ["continuous"])]
    got = _values(run)
    loc = [i for i in got.index if i[0].startswith("next_location")]
    cont = [i for i in got.index if i[0].startswith("continuous")]
    assert loc and cont
    assert np.allclose(got.loc[loc], _values(runs[e1]).loc[loc])
    assert np.allclose(got.loc[cont], _values(runs[e2]).loc[cont])
    eff = pd.read_csv(run / "leaderboard.csv")
    assert eff[eff.model.eq("TrajGPT") & eff.metric.eq("latency_ms_per_sample")].task.nunique() >= 2   # both groups timed
    assert "KinematicRef" in set(eff.model)
    # resuming with another choice is refused; with the same one it carries on
    monkeypatch.setattr(C, "select", lambda *a, **k: C.Selection("sweep:family", {"TrajGPT": {None: w(e1, "x")}}))
    with pytest.raises(SystemExit, match="other weights"):
        main(["evaluate", "--config", str(path), "--from-sweep", "--resume", "latest"])
    monkeypatch.setattr(C, "select", lambda *a, **k: sel)
    n = len((run / "results.jsonl").read_text().splitlines())
    assert main(["evaluate", "--config", str(path), "--from-sweep", "--pick", "family", "--resume", "latest"]) in (0, None)
    assert _newest(d, "chosen") == run and len((run / "results.jsonl").read_text().splitlines()) == n


def test_chosen_epochs_on_test_sets_and_their_comparison(trained):
    from mobeval.cli import main
    d, path = trained
    for name in ("test_A", "test_B"):
        assert main(["evaluate", "--config", str(path), "--test-path", str(d / f"{name}.csv")]) in (0, None)
        assert main(["evaluate", "--config", str(path), "--test-path", str(d / f"{name}.csv"),
                     "--from-sweep", "--pick", "family"]) in (0, None)
    chosen_runs = sorted((d / "out" / "runs").glob("*-chosen-test-*"))
    assert [r.name.split("-chosen-test-")[1] for r in chosen_runs] == ["test_A", "test_B"]
    info = json.loads((chosen_runs[1] / "run_info.json").read_text())
    assert info["test_set"]["name"] == "test_B" and info["weights"]["mode"] == "sweep:family"
    sys.path.insert(0, str(ROOT))
    import compare_testsets
    out = d / "cmp_chosen"
    compare_testsets.main([str(d / "out"), "--out", str(out), "--weights", "chosen"])
    report = (out / "report.md").read_text()
    assert "## Chosen epochs" in report and "sweep:family" in report
    ep = pd.read_csv(out / "testsets_epochs.csv")
    assert set(ep.test_set) == {"test_A", "test_B"} and set(ep.model) == {"TrajGPT"}
    lb = pd.read_csv(out / "testsets_leaderboard.csv")
    assert set(lb.run_id) <= {r.name for r in chosen_runs}
    kept = d / "cmp_kept"
    compare_testsets.main([str(d / "out"), "--out", str(kept), "--weights", "kept"])
    assert not (set(pd.read_csv(kept / "testsets_leaderboard.csv").run_id) & {r.name for r in chosen_runs})


def test_choices_that_cannot_be_served(trained, tmp_path):
    from mobeval.cli import main
    d, path = trained
    with pytest.raises(SystemExit, match="no snapshot run of that name"):
        main(["evaluate", "--config", str(path), "--from-sweep", "20990101-000000-1-snapshots"])
    with pytest.raises(SystemExit, match="no snapshot of that epoch"):
        main(["evaluate", "--config", str(path), "--epoch", "TrajGPT=999"])
    with pytest.raises(SystemExit, match="no weights to choose"):
        main(["evaluate", "--config", str(path), "--epoch", "KinematicRef=2"])
    with pytest.raises(SystemExit):
        main(["train", "--config", str(path), "--from-sweep"])
    with pytest.raises(SystemExit):
        main(["evaluate", "--config", str(path), "--pick", "family"])
    # a folder without any sweep
    cfg = json.loads(path.read_text())
    cfg["output_dir"] = str(tmp_path / "empty")
    p2 = tmp_path / "cfg.json"
    p2.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="no snapshot run"):
        main(["evaluate", "--config", str(p2), "--from-sweep", "--snapshot-dir", str(d / "out" / "snapshots")])
