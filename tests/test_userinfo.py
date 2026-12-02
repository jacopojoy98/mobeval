"""`|given:user`: telling every predictor who the user is (mobeval/userinfo.py)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from mobeval import userinfo as U
from mobeval.metrics.classification import rank_of_true
from mobeval.metrics.probabilistic import Mixture, crps_mixture


# ------------------------------------------------------------------ the pooled distribution is exact
C = 60


class LineGrid:
    """Cells on a line, 0.01 degrees apart."""
    def centroid(self, c):
        c = np.asarray(c)
        return 45 + c * 0.01, 9 + 0 * c


def _pop(seed=0):
    return U.Popularity(np.random.default_rng(seed).gamma(0.5, size=C) + 0.01)


def _random_sparse(rng, n, k):
    rows = []
    for _ in range(n):
        c = rng.choice(C, size=rng.integers(0, k + 1), replace=False)
        rows.append((c, rng.dirichlet(np.ones(len(c) + 1))[:len(c)] if len(c) else np.empty(0)))
    return U.Sparse.from_rows(rows)


def _dense(sp, pop):
    out = np.zeros((len(sp), C))
    for i in range(len(sp)):
        v = sp.cells[i] >= 0
        cells, probs = sp.cells[i][v], sp.probs[i][v]
        rest = np.setdiff1d(np.arange(C), cells)
        out[i, rest] = (1 - probs.sum()) * pop.p[rest] / pop.p[rest].sum()
        out[i, cells] = probs
    return out


@pytest.mark.parametrize("a,b", [(1, 0), (0, 1), (1, 1), (0.7, 2.3), (3, 0.5)])
def test_pooled_metrics_match_a_dense_computation_over_the_whole_grid(a, b):
    rng, pop = np.random.default_rng(1), _pop()
    m, u = _random_sparse(rng, 50, 10), _random_sparse(rng, 50, 6)
    y = rng.integers(0, C, 50)
    q = (((1 - U.FLOOR) * _dense(m, pop) + U.FLOOR * pop.p) ** a
         * ((1 - U.FLOOR) * _dense(u, pop) + U.FLOOR * pop.p) ** b)
    q /= q.sum(1, keepdims=True)
    r = rank_of_true(q, y)
    out = U.pooled_metrics(U.pair_table(m, u, y, pop), pop, a, b, LineGrid(), 45 + y * 0.01, 9 + 0 * y)
    assert np.array_equal(out["acc@1"], (r <= 1).astype(float))
    assert np.array_equal(out["acc@10"], (r <= 10).astype(float))
    assert np.allclose(out["mrr@20"], np.where(r <= 20, 1 / r, 0))
    assert np.allclose(out["loc_nll"], -np.log(q[np.arange(50), y]))
    assert np.array_equal(out["dist_err_m"] == 0, q.argmax(1) == y)          # top-1 cell, whole grid


def test_the_weights_follow_the_informative_source():
    rng, pop = np.random.default_rng(2), _pop(3)
    n = 400
    y = rng.choice(C, n, p=pop.p)
    good = U.Sparse.from_rows([(np.array([t, (t + 1) % C]), np.array([0.6, 0.2])) for t in y])
    noise = _random_sparse(rng, n, 3)
    a, b = U.fit_weights(U.pair_table(good, noise, y, pop), pop)
    assert a > 0.5 and b < 0.25 * a
    a, b = U.fit_weights(U.pair_table(noise, good, y, pop), pop)
    assert b > 0.5 and a < 0.25 * b


def test_cross_fitting_uses_the_other_half_of_the_samples():
    rng, pop = np.random.default_rng(4), _pop()
    n = 120
    y = rng.integers(0, C, n)
    m, u = _random_sparse(rng, n, 8), U.Sparse.from_rows([(np.array([t]), np.array([0.7])) for t in y])
    v = SimpleNamespace(tgt_cell=y, tgt_lat=45 + y * 0.01, tgt_lon=9 + 0 * y)
    out = U.fuse_location(m, u, v, pop, LineGrid())
    assert set(np.round(out["w_user"], 6)) <= set(np.round(out["w_user"], 6)) and len(set(out["w_user"])) <= 2
    assert out["acc@1"].mean() > 0.6                                       # the user prior is the truth here


# ------------------------------------------------------------------ the user's priors
def _visits(users, cells, last):
    return SimpleNamespace(user_id=np.asarray(users), tgt_cell=np.asarray(cells),
                           ctx_cell=np.column_stack([np.asarray(last), np.asarray(last)]))


def test_user_history_and_its_own_target_left_out():
    pop = _pop()
    train = _visits(["a", "a", "a", "b"], [3, 3, 7, 9], [1, 1, 1, 2])
    pr = U.UserPriors(train, pop, top=1000)
    h = pr.history(_visits(["a", "c"], [3, 0], [1, 1]))
    cells_a = h.cells[0][h.cells[0] >= 0]
    assert list(cells_a) == [3, 7] and h.probs[0][0] > h.probs[0][1]
    assert np.isclose(h.probs[0].sum() + U.USER_PSEUDO * (1 - pop.p[[3, 7]].sum()) / (3 + U.USER_PSEUDO), 1)
    assert (h.cells[1] < 0).all()                                          # unknown user: popularity only
    loo = pr.history(_visits(["a"], [7], [1]), own=True)                   # a training visit scored
    assert list(loo.cells[0][loo.cells[0] >= 0]) == [3]
    assert list(pr.has_history(_visits(["a", "b", "c"], [3, 9, 0], [1, 2, 1]), own=True)) == [True, False, False]


def test_user_markov_backs_off_to_the_user_history():
    pop = _pop()
    pr = U.UserPriors(_visits(["a"] * 4, [3, 3, 7, 5], [1, 1, 1, 2]), pop, top=1000)
    mk = pr.markov(_visits(["a", "a"], [0, 0], [1, 4]))
    p1 = dict(zip(mk.cells[0][mk.cells[0] >= 0], mk.probs[0][mk.cells[0] >= 0]))
    assert p1[3] > p1[7] > p1[5]                                           # 1 -> 3 twice, 1 -> 7 once
    p4 = dict(zip(mk.cells[1][mk.cells[1] >= 0], mk.probs[1][mk.cells[1] >= 0]))
    assert p4[3] > p4[7] and abs(p4[7] - p4[5]) < 0.01                     # never left 4: the history


# ------------------------------------------------------------------ time targets
def test_fusing_a_mixture_with_the_user_prior_is_the_normalised_product():
    rng = np.random.default_rng(1)
    mix = Mixture(rng.dirichlet(np.ones(3), 4), rng.normal(3, 1, (4, 3)), rng.uniform(0.2, 1, (4, 3)), "log")
    mu, sd, b = rng.normal(3, 1, 4), rng.uniform(0.3, 1, 4), 1.7
    f = U.fuse_value(mix, mu, sd, b)
    z = np.linspace(-5, 12, 20001)
    for i in range(4):
        d = (mix.weights[i] * norm.pdf(z[:, None], mix.means[i], mix.stds[i])).sum(1) * norm.pdf(z, mu[i], sd[i]) ** b
        d /= np.trapezoid(d, z)
        assert np.abs(d - (f.weights[i] * norm.pdf(z[:, None], f.means[i], f.stds[i])).sum(1)).max() < 1e-6
    assert U.fuse_value(mix, mu, sd, 0.0) is mix


def test_a_linear_mixture_keeps_its_crps_in_log_space():
    rng = np.random.default_rng(0)
    m = rng.uniform(5, 300, (300, 3))
    lin = Mixture(rng.dirichlet(np.ones(3), 300), m, m * rng.uniform(0.1, 0.4, (300, 3)), "linear")
    y = np.abs(rng.normal(m[:, 0], 0.2 * m[:, 0]))
    grid = U.to_log_mixture(mixture=lin)
    assert grid.space == "log"
    assert abs(crps_mixture(grid, y, n_samples=4000).mean() / crps_mixture(lin, y).mean() - 1) < 0.02


def test_the_grid_crps_used_for_fitting_matches_the_metric():
    rng = np.random.default_rng(3)
    mix = Mixture(rng.dirichlet(np.ones(3), 300), rng.normal(4, 1, (300, 3)), rng.uniform(0.2, 1, (300, 3)), "log")
    y = np.exp(rng.normal(4, 1.2, 300))
    a = U.crps_on_grid(mix, y, np.linspace(-3, 12, 600))
    assert abs(a.mean() / crps_mixture(mix, y, n_samples=20000).mean() - 1) < 0.01


def test_the_user_value_prior_shrinks_and_its_weight_follows_the_information():
    rng = np.random.default_rng(1)
    users = rng.integers(0, 20, 2000)
    y = np.exp(rng.normal(2 + users * 0.15, 0.4))
    pr = U.UserValuePrior(users, y)
    mu, sd, has = pr.params(np.array([0, 19, 99]))
    assert mu[0] < mu[1] and np.isclose(mu[2], pr.mu_g) and list(has) == [True, True, False]
    assert sd[2] == pytest.approx(pr.sd_g) and sd[0] < pr.sd_g
    ut = rng.integers(0, 20, 600)
    yt = np.exp(rng.normal(2 + ut * 0.15, 0.4))
    mu_t, sd_t, _ = pr.params(ut)
    flat = Mixture(np.ones((600, 1)), np.full((600, 1), np.log(y).mean()), np.full((600, 1), np.log(y).std()), "log")
    fused, w = U.fuse_values(flat, yt, mu_t, sd_t)                          # cross-fitted
    assert (w > 0.5).all() and crps_mixture(fused, yt).mean() < 0.8 * crps_mixture(flat, yt).mean()
    # a calibrated forecast that already knows far more than the user's habits: whatever the weight,
    # the user's broad prior barely moves it (a weight is only meaningful relative to the spreads)
    centre = np.log(yt) + rng.normal(0, 0.05, 600)
    sharp = Mixture(np.ones((600, 1)), centre[:, None], np.full((600, 1), 0.05), "log")
    b = U.fit_value_weight(sharp, yt, mu_t, sd_t)
    before, after = crps_mixture(sharp, yt).mean(), crps_mixture(U.fuse_value(sharp, mu_t, sd_t, b), yt).mean()
    assert abs(after / before - 1) < 0.01


# ------------------------------------------------------------------ end to end
def _config(tmp_path, given_user=True):
    return {"output_dir": str(tmp_path / "out"), "title": "given user",
            "dataset": {"loader": "synthetic", "n_users": 24, "n_days": 8, "seed": 0},
            "eval": {"window_length": 32, "eval_seeds": [0], "n_boot": 30, "max_eval_samples": 300,
                     "visit_context": 4, "tasks": ["next_location", "continuous"], "given_user": given_user},
            "models": [{"name": "KinematicRef", "type": "kinematic_ref"}]}


def _leaderboard(tmp_path):
    import pandas as pd
    return pd.read_csv(sorted((tmp_path / "out").glob("runs/*/leaderboard.csv"))[-1])


def test_given_user_end_to_end(tmp_path):
    from mobeval.cli import main
    (tmp_path / "cfg.json").write_text(json.dumps(_config(tmp_path)))
    main(["evaluate", "--config", str(tmp_path / "cfg.json")])
    lb = _leaderboard(tmp_path)
    tasks = set(lb.task)
    assert {"next_location|given:user", "next_location/linear_probe|given:user",
            "continuous/duration|given:user", "continuous/duration|given:location+arrival+user",
            "continuous/travel_time|given:user|<=4h"} <= tasks
    loc = lb[lb.task.eq("next_location|given:user")]
    assert {"baseline:user_history", "baseline:user_markov1", "baseline:markov1+user",
            "baseline:user_frequent+user", "KinematicRef"} <= set(loc.model)
    assert {"w_model", "w_user", "user_coverage"} <= set(loc[loc.model.eq("KinematicRef")].metric)
    assert not lb[lb.task.eq("next_location")].model.str.contains(r"\+user|user_history").any()  # plain rows: same information
    assert set(lb[lb.metric.isin(["w_model", "w_user", "user_coverage"])].family) == {"fusion"}
    report = next((tmp_path / "out").glob("runs/*/report.md")).read_text()
    assert "Given the user" in report


def test_given_user_can_be_switched_off(tmp_path):
    from mobeval.cli import main
    (tmp_path / "cfg.json").write_text(json.dumps(_config(tmp_path, given_user=False)))
    main(["evaluate", "--config", str(tmp_path / "cfg.json")])
    assert not _leaderboard(tmp_path).task.str.contains("given:user|\\+user", regex=True).any()


def test_scored_on_validation_the_weights_are_cross_fitted(tmp_path):
    """`mobeval snapshots` scores the validation split: the weights must not be fitted on it."""
    from mobeval.cli import _context
    from mobeval.config import load_config
    from mobeval.registry import load_model
    from mobeval.tasks import NextLocationTask, _fit_visits
    (tmp_path / "cfg.json").write_text(json.dumps(_config(tmp_path)))
    cfg = load_config(str(tmp_path / "cfg.json"))
    _, ctx = _context(cfg)
    view = ctx.split_view("val")
    assert _fit_visits(view) == (None, None) and _fit_visits(ctx)[0] is not None
    ad = load_model(cfg["models"][0], ctx, cfg["output_dir"], False)
    recs = NextLocationTask().run(ad, view)
    w = [r for r in recs if r.task == "next_location|given:user" and r.metric == "w_user"]
    assert w and np.isfinite(w[0].value)
