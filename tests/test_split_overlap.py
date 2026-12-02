"""Trajectory ids shared by the split files (on_split_overlap)."""
import logging

import pandas as pd
import pytest

from mobeval.loaders import from_csv


def _write(tmp_path):
    """u1/a: one trip cut at midnight (train 23:50-23:59, test 00:00-00:30, same id);
    u2/b: the same trip in both files; u3/c, u4/d: trips of one file only."""
    def pts(uid, tid, t0, n, lat0=45.0):
        return [{"uid": uid, "trip": tid, "t": t0 + 60 * i, "lat": lat0 + 1e-3 * i, "lon": 9.0} for i in range(n)]
    midnight = 1_572_566_400                                       # 2019-11-01 00:00:00
    train = pts("u1", "a", midnight - 600, 10) + pts("u2", "b", midnight - 7200, 20) + pts("u3", "c", midnight - 9000, 20)
    test = pts("u1", "a", midnight + 30, 30) + pts("u2", "b", midnight - 7200, 20) + pts("u4", "d", midnight + 600, 20)
    pd.DataFrame(train).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(test).to_csv(tmp_path / "test.csv", index=False)
    return dict(train_path=str(tmp_path / "train.csv"), test_path=str(tmp_path / "test.csv"),
                user_id="uid", traj_id="trip")


def test_shared_ids_warn_and_carry_on_by_default(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    ds = from_csv(**_write(tmp_path))
    p = ds.points
    train, test = set(p[p.split.eq("train")].traj_id), set(p[p.split.eq("test")].traj_id)
    assert train == {"u1:a", "u2:b", "u3:c"}                 # training ids never change
    assert test == {"test/u1:a", "u4:d"}                      # the cut trip kept under its own id
    assert not (p.split.eq("test") & p.traj_id.str.endswith("u2:b")).any()   # the duplicate left test
    text = caplog.text
    assert "occur in more than one split file" in text and "carrying on" in text


def test_shared_ids_can_still_stop_the_run(tmp_path):
    with pytest.raises(ValueError, match="more than one split file"):
        from_csv(**_write(tmp_path), on_split_overlap="error")


def test_the_other_modes_are_unchanged(tmp_path):
    p = from_csv(**_write(tmp_path), on_split_overlap="drop_from_eval").points
    assert set(p[p.split.eq("test")].traj_id) == {"u4:d"}
    p = from_csv(**_write(tmp_path), on_split_overlap="separate").points
    assert set(p.traj_id) == {"train/u1:a", "train/u2:b", "train/u3:c", "test/u1:a", "test/u2:b", "test/u4:d"}


def test_a_trip_labelled_both_train_and_test_is_scored_nowhere(caplog):
    """Datasets that bring their own `split` column: the trip stays in train, leaves test, with a warning."""
    from mobeval.data import MobilityDataset
    rows = [{"user_id": u, "traj_id": t, "t": 60 * i + k, "lat": 45 + 1e-3 * i, "lon": 9.0, "split": s}
            for k, (u, t, s) in enumerate([("u1", "a", "train"), ("u1", "a", "test"), ("u2", "b", "train"),
                                           ("u3", "c", "test")]) for i in range(5)]
    caplog.set_level(logging.WARNING)
    sp = MobilityDataset(pd.DataFrame(rows), "x").split(by="predefined")
    assert set(sp["train"].points.traj_id) >= {"a"} and set(sp["test"].points.traj_id) == {"c"}
    assert "appear in both train and test" in caplog.text


def test_checkpoints_from_another_split_are_warned_about_by_default():
    from mobeval.config import apply_defaults
    assert apply_defaults({"dataset": {"loader": "synthetic"}, "models": []})["check_provenance"] == "warn"
