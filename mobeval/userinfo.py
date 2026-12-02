"""Telling the models who the user is: the `|given:user` variants of next location and of the
time targets.

Why. A model sees the C visits before the target and nothing else. Classical predictors that know
the user's identity - that user's own visits in the training split - are among the strongest there
are for next location (the user's habitual places, the user's own transitions), and no foundation
model here is given that identity. Comparing them would mix two questions: is the model good, and
does it have the information. So the user-aware baselines are never reported next to the plain
models; they appear only in `|given:user` tasks, where every predictor - model or baseline - is
told the user too.

How a model is told. No model takes a user id, and retraining each one with a user embedding would
measure that change more than the model. Instead the user's information enters every predictor in
the same way, after the fact: the predictive distribution is pooled with the user's prior,

    location   q(cell) proportional to  p_model(cell)^a  *  p_user(cell)^b
    time       q(z)    proportional to  p_model(z)       *  N(z; mu_user, sd_user)^b      (z = log minutes)

with the weights fitted on the VALIDATION split and then fixed for the scored samples: for location,
the trade-off a:b (which alone decides the ranking) is chosen for mean reciprocal rank and the common
scale for log-likelihood; for time, b is chosen for CRPS, the headline metric. When the scored split is the validation split itself (`mobeval snapshots`), the weights are
cross-fitted instead: fitted on one half of the samples, applied to the other, and vice versa.
The same pooling is applied to classical predictors (`markov1+user`, `user_frequent+user`,
`train_marginal+user`), which are the like-for-like yardsticks: same information, same fusion,
only the component being fused differs. The fitted weights are reported (`w_model`, `w_user`): a
model whose weight goes to zero adds nothing to what the user's history already says.

Distributions over the grid are handled in a sparse form that scales to region-wide grids: exact on
each sample's most likely cells (`top`, 1000 by default), with the remaining mass spread in
proportion to the training popularity over all other cells. Ranks, likelihoods and the top-1 cell of
the pooled distribution are computed exactly for that form, over the whole grid.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from .geo import haversine_m

log = logging.getLogger("mobeval.userinfo")

FLOOR = 1e-3            # every distribution is mixed with this much training popularity before pooling
USER_PSEUDO = 1.0       # popularity pseudo-visits in a user's history distribution (Dirichlet smoothing)
MARKOV_PSEUDO = 1.0     # pseudo-transitions drawn from the user's history in the user's Markov row
VALUE_PSEUDO = 3.0      # pseudo-observations of the population in a user's time prior
MAX_WEIGHT = 8.0
CHUNK = 1000


# ============================================================================ the sparse form
@dataclass
class Sparse:
    """Per-sample distributions over the grid: exact on a few "head" cells per sample; the remaining
    mass, 1 - sum(probs), spread over every other cell in proportion to the training popularity."""
    cells: np.ndarray       # (N, H) int64, -1 = padding
    probs: np.ndarray       # (N, H) float64, 0 at padding

    def __len__(self):
        return len(self.cells)

    def take(self, idx) -> "Sparse":
        return Sparse(self.cells[idx], self.probs[idx])

    @staticmethod
    def from_rows(rows, top: Optional[int] = None) -> "Sparse":
        """rows: (cells, probs) per sample, cells unique, probs summing to at most 1."""
        if top:
            rows = [_top(c, p, top) for c, p in rows]
        width = max([len(c) for c, _ in rows] + [1])
        cells = np.full((len(rows), width), -1, np.int64)
        probs = np.zeros((len(rows), width))
        for i, (c, p) in enumerate(rows):
            cells[i, :len(c)] = c
            probs[i, :len(c)] = p
        return Sparse(cells, probs)

    @staticmethod
    def from_dense(p: np.ndarray, top: int, columns: Optional[np.ndarray] = None) -> "Sparse":
        """The `top` most likely columns of each row of a dense (N, K) probability matrix; `columns`
        maps the K columns to grid cells (default: column k is cell k)."""
        p = np.asarray(p, float)
        k = min(top, p.shape[1])
        idx = np.argpartition(-p, k - 1, axis=1)[:, :k] if k < p.shape[1] else np.tile(np.arange(p.shape[1]), (len(p), 1))
        probs = np.take_along_axis(p, idx, 1)
        cells = idx if columns is None else np.asarray(columns)[idx]
        return Sparse(cells.astype(np.int64), probs)

    @staticmethod
    def concat(parts) -> "Sparse":
        width = max(s.cells.shape[1] for s in parts)
        pad = lambda a, v: np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=v)
        return Sparse(np.concatenate([pad(s.cells, -1) for s in parts]),
                      np.concatenate([pad(s.probs, 0.0) for s in parts]))


def _top(cells, probs, top):
    if len(cells) <= top:
        return cells, probs
    keep = np.argsort(-probs, kind="stable")[:top]
    return cells[keep], probs[keep]


class Popularity:
    """The training popularity of the grid cells (strictly positive), with what pooling needs."""

    def __init__(self, pop: np.ndarray):
        p = np.asarray(pop, float)
        self.p = p / p.sum()
        self.logp = np.log(self.p)
        self.order = np.argsort(-self.p, kind="stable")          # most popular first
        self.asc = np.sort(self.logp)
        self.n = len(p)

    def log_total(self, s: float) -> float:
        """log sum over all cells of pop^s."""
        return float(logsumexp(s * self.logp))

    def count_at_least(self, thr: np.ndarray) -> np.ndarray:
        """Number of cells with log pop >= thr."""
        return self.n - np.searchsorted(self.asc, thr, side="left")


# ============================================================================ predictors in sparse form
def prediction_sparse(pred, grid, top: int, chunk: int = 512) -> Sparse:
    """A model's LocationPrediction (any of its three forms) in sparse form."""
    from scipy import sparse as sp
    from .metrics.classification import normalise_probs
    if pred.grid_scores is not None:
        p = normalise_probs(pred.grid_scores)
        return Sparse.concat([Sparse.from_dense(p[s:s + chunk], top) for s in range(0, len(p), chunk)])
    if pred.token_scores is not None:
        pt = normalise_probs(pred.token_scores)
        tl = np.asarray(pred.token_latlon, float)
        cells = grid.cell_of(tl[:, 0], tl[:, 1])
        uniq, inv = np.unique(cells, return_inverse=True)
        M = sp.csr_matrix((np.ones(len(cells)), (np.arange(len(cells)), inv)), shape=(len(cells), len(uniq)))
        return Sparse.concat([Sparse.from_dense(np.asarray(M.T @ pt[s:s + chunk].T).T, top, uniq)
                              for s in range(0, len(pt), chunk)])
    ll = np.asarray(pred.latlon, float)
    return Sparse(grid.cell_of(ll[:, 0], ll[:, 1]).astype(np.int64)[:, None], np.ones((len(ll), 1)))


def probe_sparse(cand_probs: np.ndarray, cand: np.ndarray, pop: Popularity, backoff: float = 1e-3) -> Sparse:
    """A location probe's output (probabilities over its candidate cells, popularity elsewhere)."""
    cand = np.asarray(cand, np.int64)
    probs = (1 - backoff) * np.asarray(cand_probs, float) + backoff * pop.p[cand][None, :]
    return Sparse(np.tile(cand, (len(probs), 1)), probs)


def context_frequency(v, pop: Popularity, alpha: float = 1e-3) -> Sparse:
    """`user_frequent`: the cells of the C context visits, by count, with a little popularity."""
    rows = []
    for row in np.asarray(v.ctx_cell, int):
        c, n = np.unique(row, return_counts=True)
        rows.append((c, (n + alpha * pop.p[c]) / (len(row) + alpha)))
    return Sparse.from_rows(rows)


def global_markov(v, trans: Dict[int, np.ndarray], pop: Popularity, top: int, alpha: float = 1e-2) -> Sparse:
    """`markov1`: transitions out of the last context cell, counted over every training user."""
    memo, rows = {}, []
    for last in np.asarray(v.ctx_cell[:, -1], int):
        if last not in memo:
            counts = trans.get(int(last))
            if counts is None:
                memo[last] = (np.empty(0, np.int64), np.empty(0))
            else:
                nz = np.flatnonzero(counts)
                memo[last] = _top(nz, (counts[nz] + alpha * pop.p[nz]) / (counts.sum() + alpha), top)
        rows.append(memo[last])
    return Sparse.from_rows(rows)


class UserPriors:
    """Who the user is, as the user-aware baselines know it: that user's visits in the TRAINING split
    (their targets, i.e. each training staypoint after the first C of a user)."""

    def __init__(self, train, pop: Popularity, top: int):
        self.pop, self.top = pop, top
        self._u = np.asarray(train.user_id)
        self._c = np.asarray(train.tgt_cell, np.int64)
        self._l = np.asarray(train.ctx_cell[:, -1], np.int64)
        frame = pd.DataFrame({"u": self._u, "l": self._l})
        self._by_user = frame.groupby("u", sort=False).indices
        self._by_pair = frame.groupby(["u", "l"], sort=False).indices

    def _counts(self, rows, own=None):
        if rows is None or not len(rows):
            return np.empty(0, np.int64), np.empty(0)
        c, n = np.unique(self._c[rows], return_counts=True)
        n = n.astype(float)
        if own is not None:                      # the scored sample is itself a training visit
            n[c == own] -= 1
            c, n = c[n > 0], n[n > 0]
        return c, n

    def has_history(self, v, own: bool = False) -> np.ndarray:
        n = np.array([len(self._by_user.get(u, ())) for u in v.user_id], float)
        return (n - (1 if own else 0)) > 0

    def _history_row(self, u, own_cell=None):
        c, n = self._counts(self._by_user.get(u), own_cell)
        total = n.sum()
        return c, (n + USER_PSEUDO * self.pop.p[c]) / (total + USER_PSEUDO)

    def history(self, v, own: bool = False) -> Sparse:
        """The user's training visits by cell, Dirichlet-smoothed towards popularity
        (`user_history`). `own`: the scored samples are training visits, left out of their own prior."""
        tgt = np.asarray(v.tgt_cell, np.int64)
        return Sparse.from_rows([self._history_row(u, tgt[i] if own else None) for i, u in enumerate(v.user_id)],
                                self.top)

    def markov(self, v, own: bool = False) -> Sparse:
        """The user's own transitions out of the last context cell, backed off to the user's history
        (`user_markov1`): p(c) = (n_u(last -> c) + g * history_u(c)) / (n_u(last -> .) + g)."""
        rows, tgt = [], np.asarray(v.tgt_cell, np.int64)
        for i, (u, last) in enumerate(zip(v.user_id, np.asarray(v.ctx_cell[:, -1], np.int64))):
            own_cell = tgt[i] if own else None
            hc, hp = self._history_row(u, own_cell)
            tc, tn = self._counts(self._by_pair.get((u, last)), own_cell)
            cells = np.union1d(hc, tc).astype(np.int64)
            h_tail = 1.0 - hp.sum()
            h = self.pop.p[cells] * h_tail / max(1.0 - self.pop.p[hc].sum(), 1e-12)
            h[np.searchsorted(cells, hc)] = hp
            n = np.zeros(len(cells))
            n[np.searchsorted(cells, tc)] = tn
            rows.append((cells, (n + MARKOV_PSEUDO * h) / (tn.sum() + MARKOV_PSEUDO)))
        return Sparse.from_rows(rows, self.top)


# ============================================================================ pooling
@dataclass
class PairTable:
    """Two sparse distributions over the same samples, on the union of their head cells."""
    cells: np.ndarray       # (N, H)
    lm: np.ndarray          # log of the first (floored) distribution at those cells
    lu: np.ndarray          # log of the second
    lp: np.ndarray          # log popularity at those cells
    valid: np.ndarray       # (N, H) bool
    km: np.ndarray          # (N,) log factor: first(c) = pop(c) * exp(km) outside the head
    ku: np.ndarray
    ycol: np.ndarray        # (N,) column of the target, -1 when it is outside the head
    ylp: np.ndarray         # (N,) log popularity of the target


def _log_tail_factor(s: Sparse, pop: Popularity, floor: float) -> np.ndarray:
    head_pop = np.where(s.cells >= 0, pop.p[np.maximum(s.cells, 0)], 0.0).sum(1)
    tail = np.clip(1.0 - s.probs.sum(1), 0.0, 1.0)
    return np.log((1 - floor) * tail / np.maximum(1.0 - head_pop, 1e-12) + floor)


def pair_table(m: Sparse, u: Sparse, y: np.ndarray, pop: Popularity, floor: float = FLOOR) -> PairTable:
    y = np.asarray(y, np.int64)
    km, ku = _log_tail_factor(m, pop, floor), _log_tail_factor(u, pop, floor)
    rows = []
    for i in range(len(y)):
        cm, cu = m.cells[i], u.cells[i]
        vm, vu = cm >= 0, cu >= 0
        cm, pm, cu, pu = cm[vm], m.probs[i][vm], cu[vu], u.probs[i][vu]
        cells = np.union1d(cm, cu).astype(np.int64)
        lp = pop.logp[cells]
        lm, lu = lp + km[i], lp + ku[i]
        lm[np.searchsorted(cells, cm)] = np.log((1 - floor) * pm + floor * pop.p[cm])
        lu[np.searchsorted(cells, cu)] = np.log((1 - floor) * pu + floor * pop.p[cu])
        rows.append((cells, lm, lu, lp))
    width = max([len(r[0]) for r in rows] + [1])
    n = len(rows)
    cells = np.full((n, width), -1, np.int64)
    lm, lu, lp = (np.zeros((n, width)) for _ in range(3))
    valid = np.zeros((n, width), bool)
    ycol = np.full(n, -1, np.int64)
    for i, (c, a, b, p) in enumerate(rows):
        k = len(c)
        cells[i, :k], lm[i, :k], lu[i, :k], lp[i, :k], valid[i, :k] = c, a, b, p, True
        j = np.searchsorted(c, y[i])
        if j < k and c[j] == y[i]:
            ycol[i] = j
    return PairTable(cells, lm, lu, lp, valid, km, ku, ycol, pop.logp[y])


def _pooled(T: PairTable, pop: Popularity, a: float, b: float):
    """-> (head scores, tail constant, a + b, log normaliser, score of the target)."""
    n = len(T.ycol)
    S = np.where(T.valid, a * T.lm + b * T.lu, -np.inf)
    s = a + b
    tc = a * T.km + b * T.ku
    total = pop.log_total(s)
    head = logsumexp(np.where(T.valid, s * T.lp, -np.inf), axis=1)
    rest = total + np.log(np.maximum(1.0 - np.exp(np.minimum(head - total, 0.0)), 1e-300))
    logz = np.logaddexp(logsumexp(S, axis=1), tc + rest)
    sy = np.where(T.ycol >= 0, S[np.arange(n), np.maximum(T.ycol, 0)], tc + s * T.ylp)
    return S, tc, s, logz, sy


def mean_nll(T: PairTable, pop: Popularity, a: float, b: float) -> float:
    _, _, _, logz, sy = _pooled(T, pop, a, b)
    return float(np.mean(logz - sy))


def _rank(T: PairTable, pop: Popularity, S, tc, s, sy) -> np.ndarray:
    """1-based rank of the target over the whole grid, ties pessimistic (as everywhere else)."""
    head_ge = ((S >= sy[:, None]) & T.valid).sum(1)
    if s > 0:
        thr = np.where(T.ycol >= 0, (sy - tc) / s, T.ylp)
        tail_ge = pop.count_at_least(thr) - ((T.lp >= thr[:, None]) & T.valid).sum(1)
    else:
        tail_ge = np.where(tc >= sy, pop.n - T.valid.sum(1), 0)
    return (head_ge + tail_ge).astype(float)


def ranks(T: PairTable, pop: Popularity, a: float, b: float) -> np.ndarray:
    S, tc, s, _, sy = _pooled(T, pop, a, b)
    return _rank(T, pop, S, tc, s, sy)


def fit_weights(T: PairTable, pop: Popularity, n_angles: int = 41, mrr_cutoff: int = 20) -> Tuple[float, float]:
    """The pooling weights (a, b) for these samples. How the two sources are traded off - the ratio
    a:b, which alone decides the ranking - is chosen for ranking quality (mean reciprocal rank, so
    that acc@k is what is optimised, not only calibration); how sharp the result is - the common
    scale, which leaves the ranking alone - for likelihood (mean NLL, a convex problem)."""
    thetas = np.linspace(0.0, np.pi / 2, n_angles)
    direction = lambda t: (0.0 if t == thetas[-1] else float(np.cos(t)), 0.0 if t == 0 else float(np.sin(t)))
    mrr = []
    for t in thetas:
        r = ranks(T, pop, *direction(t))
        mrr.append(float(np.mean(np.where(r <= mrr_cutoff, 1.0 / r, 0.0))))
    mrr = np.array(mrr)
    best = thetas[mrr >= mrr.max() - 1e-12]
    t = best[len(best) // 2]                                  # the middle of the best stretch
    ca, cb = direction(t)
    res = minimize_scalar(lambda r: mean_nll(T, pop, r * ca, r * cb), bounds=(1e-3, MAX_WEIGHT), method="bounded")
    return float(res.x * ca), float(res.x * cb)


def pooled_metrics(T: PairTable, pop: Popularity, a: float, b: float, grid, tgt_lat, tgt_lon,
                   ks=(1, 5, 10, 20), mrr_cutoff: int = 20) -> Dict[str, np.ndarray]:
    """The location metrics of the pooled distribution, over the whole grid: rank of the target (ties
    pessimistic, as everywhere else), its NLL, and the distance from the top-1 cell."""
    S, tc, s, logz, sy = _pooled(T, pop, a, b)
    n = len(sy)
    rank = _rank(T, pop, S, tc, s, sy)
    out = {f"acc@{k}": (rank <= k).astype(float) for k in ks}
    out[f"mrr@{mrr_cutoff}"] = np.where(rank <= mrr_cutoff, 1.0 / rank, 0.0)
    out["loc_nll"] = logz - sy
    # top-1: the best head cell, or the most popular cell outside the head if that scores higher
    hbest = np.where(T.valid.any(1), S.argmax(1), 0)
    hval = S[np.arange(n), hbest]
    first = pop.order[:T.cells.shape[1] + 1]
    tail_best = np.full(n, -1, np.int64)
    for i in range(n):
        outside = first[~np.isin(first, T.cells[i][T.valid[i]])]
        if len(outside):                         # empty only when the head covers the whole grid
            tail_best[i] = outside[0]
    tval = np.where(tail_best >= 0, tc + s * pop.logp[np.maximum(tail_best, 0)], -np.inf)
    top = np.where(tval > hval, tail_best, T.cells[np.arange(n), hbest])
    lat, lon = grid.centroid(top)
    d = haversine_m(np.asarray(lat), np.asarray(lon), np.asarray(tgt_lat, float), np.asarray(tgt_lon, float))
    out.update({"dist_err_m": d, "median_dist_err_m": d, "acc_1km": (d <= 1000).astype(float)})
    return out


def score_pooled(m: Sparse, u: Sparse, v, pop: Popularity, grid, a: float, b: float) -> Dict[str, np.ndarray]:
    """pooled_metrics over all samples of v, a chunk at a time (the table is (N, head cells))."""
    parts: Dict[str, list] = {}
    for s in range(0, len(v.tgt_cell), CHUNK):
        idx = np.arange(s, min(s + CHUNK, len(v.tgt_cell)))
        T = pair_table(m.take(idx), u.take(idx), v.tgt_cell[idx], pop)
        for k, arr in pooled_metrics(T, pop, a, b, grid, v.tgt_lat[idx], v.tgt_lon[idx]).items():
            parts.setdefault(k, []).append(arr)
    return {k: np.concatenate(vs) for k, vs in parts.items()}


def fuse_location(m_test: Sparse, u_test: Sparse, v_test, pop: Popularity, grid,
                  m_fit: Optional[Sparse] = None, u_fit: Optional[Sparse] = None, v_fit=None,
                  seed: int = 0) -> Dict[str, np.ndarray]:
    """Pool m with u, weights fitted on the fit samples - or cross-fitted on the scored samples when
    there are none. -> the location metrics plus the per-sample weights (w_model, w_user)."""
    n = len(v_test.tgt_cell)
    if m_fit is not None:
        a, b = fit_weights(pair_table(m_fit, u_fit, v_fit.tgt_cell, pop), pop)
        out = score_pooled(m_test, u_test, v_test, pop, grid, a, b)
        out["w_model"], out["w_user"] = np.full(n, a), np.full(n, b)
        return out
    folds = _folds(n, seed)
    out: Dict[str, np.ndarray] = {}
    for k, idx in enumerate(folds):
        other = folds[1 - k]
        vo = _take_visits(v_test, other)
        a, b = fit_weights(pair_table(m_test.take(other), u_test.take(other), vo.tgt_cell, pop), pop)
        part = score_pooled(m_test.take(idx), u_test.take(idx), _take_visits(v_test, idx), pop, grid, a, b)
        part["w_model"], part["w_user"] = np.full(len(idx), a), np.full(len(idx), b)
        for key, arr in part.items():
            out.setdefault(key, np.full(n, np.nan))[idx] = arr
    return out


def _folds(n: int, seed: int):
    perm = np.random.default_rng(seed).permutation(n)
    return [np.sort(perm[: n // 2]), np.sort(perm[n // 2:])]


@dataclass
class _Visits:
    tgt_cell: np.ndarray
    tgt_lat: np.ndarray
    tgt_lon: np.ndarray


def _take_visits(v, idx) -> _Visits:
    return _Visits(np.asarray(v.tgt_cell)[idx], np.asarray(v.tgt_lat)[idx], np.asarray(v.tgt_lon)[idx])


# ============================================================================ time targets
class UserValuePrior:
    """Who the user is, for a time target: the user's training values as a log-normal over log
    minutes, shrunk towards the population (mean and spread) when the user has few of them."""

    def __init__(self, users, y_min, kappa: float = VALUE_PSEUDO):
        z = np.log(np.asarray(y_min, float))
        self.kappa = kappa
        self.mu_g, self.sd_g = float(z.mean()), max(float(z.std()), 1e-3)
        frame = pd.DataFrame({"u": np.asarray(users), "z": z})
        g = frame.groupby("u", sort=False).z
        self.n, self.s = g.size().to_dict(), g.sum().to_dict()
        resid = z - frame.u.map(g.mean()).to_numpy()
        multi = frame.u.map(g.size()).to_numpy() > 1
        self.sd_w = min(max(float(np.sqrt(np.mean(resid[multi] ** 2))), 1e-3), self.sd_g) if multi.any() else self.sd_g

    def params(self, users, own_z=None):
        """-> (mu, sd, has history). `own_z`: log value of each scored sample when it is itself a
        training value (left out of its own prior; NaN where it is not)."""
        n = np.array([self.n.get(u, 0) for u in users], float)
        s = np.array([self.s.get(u, 0.0) for u in users], float)
        if own_z is not None:
            own = np.isfinite(own_z)
            n, s = n - own, s - np.where(own, own_z, 0.0)
        n = np.maximum(n, 0.0)
        mu = (s + self.kappa * self.mu_g) / (n + self.kappa)
        shrink = self.kappa / (n + self.kappa)
        sd = np.sqrt(self.sd_w ** 2 + (self.sd_g ** 2 - self.sd_w ** 2) * shrink)
        return mu, sd, n > 0


def linear_to_log_grid(mix, n: int = 64):
    """A mixture over the value itself (TrajGPT's) as a mixture over log minutes: its density on n
    log-spaced points spanning each row's mass, as narrow Gaussians. Exact up to the grid spacing,
    except that mass below zero - which a value cannot have - is dropped. (Replacing each component
    by the log-normal of the same mean and variance, the obvious alternative, distorts wide
    components badly.)"""
    from scipy.stats import norm
    from .metrics.probabilistic import Mixture
    m, s, w = mix.means, mix.stds, mix.weights
    top = np.maximum((m + 5 * s).max(1), 1e-3)
    low = np.maximum((m - 5 * s).min(1), top * 1e-4)
    lo, hi = np.log(low), np.log(top)
    z = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, n)[None, :]
    dz = np.maximum((hi - lo) / (n - 1), 1e-6)
    x = np.exp(z)
    dens = np.zeros_like(z)
    for k in range(m.shape[1]):
        dens += w[:, k:k + 1] * norm.pdf((x - m[:, k:k + 1]) / s[:, k:k + 1]) / s[:, k:k + 1]
    wts = np.maximum(dens * x * dz[:, None], 1e-300)
    return Mixture(wts / wts.sum(1, keepdims=True), z, np.repeat(dz[:, None], n, 1), "log")


def to_log_mixture(point=None, mixture=None, samples=None, log_sigma: Optional[float] = None):
    """Any continuous prediction (in minutes) as a Gaussian mixture over log minutes: log-space
    mixtures as they are, linear-space ones through `linear_to_log_grid`, a point forecast as a
    log-normal with that median and the given spread, samples as the log-normal they fit."""
    if mixture is not None:
        return mixture if mixture.space == "log" else linear_to_log_grid(mixture)
    from .metrics.probabilistic import Mixture
    if samples is not None:
        lz = np.log(np.maximum(np.asarray(samples, float), 1e-6))
        return Mixture(np.ones((len(lz), 1)), lz.mean(1, keepdims=True), lz.std(1, keepdims=True) + 1e-3, "log")
    pt = np.log(np.maximum(np.asarray(point, float), 1e-6))
    return Mixture(np.ones((len(pt), 1)), pt[:, None], np.full((len(pt), 1), log_sigma or 1.0), "log")


def fuse_value(mix, mu_u, sd_u, b: float):
    """mix(z) * N(z; mu_u, sd_u)^b, renormalised: still a Gaussian mixture over log minutes."""
    from .metrics.probabilistic import Mixture
    if b <= 0:
        return mix
    var_u = (np.asarray(sd_u, float) ** 2 / b)[:, None]
    mu_u = np.asarray(mu_u, float)[:, None]
    var_k = mix.stds ** 2
    var = 1.0 / (1.0 / var_k + 1.0 / var_u)
    mean = var * (mix.means / var_k + mu_u / var_u)
    tot = var_k + var_u
    logc = -0.5 * np.log(2 * np.pi * tot) - 0.5 * (mix.means - mu_u) ** 2 / tot
    logw = np.log(np.maximum(mix.weights, 1e-300)) + logc
    w = np.exp(logw - logw.max(1, keepdims=True))
    return Mixture(w, mean, np.sqrt(var), "log")


def value_metrics(y, mix, support_max=None, chunk: int = 1000) -> Dict[str, np.ndarray]:
    """continuous_metrics of a log-space mixture, a chunk of samples at a time (the sampled CRPS of a
    many-component mixture is (samples x draws x components) in memory)."""
    from .metrics.probabilistic import continuous_metrics
    parts: Dict[str, list] = {}
    for s in range(0, len(y), chunk):
        idx = np.arange(s, min(s + chunk, len(y)))
        for k, arr in continuous_metrics(np.asarray(y)[idx], None, take_mixture(mix, idx), support_max=support_max).items():
            parts.setdefault(k, []).append(arr)
    return {k: np.concatenate(v) for k, v in parts.items()}


def take_mixture(mix, idx):
    from .metrics.probabilistic import Mixture
    return Mixture(mix.weights[idx], mix.means[idx], mix.stds[idx], mix.space)


def crps_on_grid(mix, y, z: np.ndarray) -> np.ndarray:
    """CRPS of a log-space mixture, in minutes: the integral of (F(x) - 1[x >= y])^2 dx on a fixed grid
    of z = log x. Deterministic and smooth in the mixture's parameters, which is what fitting needs
    (the metric itself, crps_mixture, samples a log-space mixture)."""
    from scipy.stats import norm
    out = np.empty(len(y))
    ez = np.exp(z)
    for s in range(0, len(y), 500):
        sl = slice(s, s + 500)
        F = (mix.weights[sl, None, :] * norm.cdf((z[None, :, None] - mix.means[sl, None, :])
                                                 / mix.stds[sl, None, :])).sum(2)
        H = z[None, :] >= np.log(np.asarray(y[sl], float))[:, None]
        out[sl] = np.trapezoid((F - H) ** 2 * ez[None, :], z, axis=1)
    return out


def fit_value_weight(mix, y, mu_u, sd_u, n_grid: int = 300) -> float:
    """The weight b of the user's prior with the lowest mean CRPS on these samples (CRPS being the
    headline metric of the time targets)."""
    y = np.asarray(y, float)
    lo = min(np.log(y).min(), (mix.means - 6 * mix.stds).min(), (np.asarray(mu_u) - 6 * np.asarray(sd_u)).min())
    hi = max(np.log(y).max(), (mix.means + 6 * mix.stds).max(), (np.asarray(mu_u) + 6 * np.asarray(sd_u)).max())
    z = np.linspace(lo, hi, n_grid)
    f = lambda b: float(np.mean(crps_on_grid(fuse_value(mix, mu_u, sd_u, b), y, z)))
    res = minimize_scalar(f, bounds=(0.0, MAX_WEIGHT), method="bounded", options={"xatol": 1e-3})
    return 0.0 if f(0.0) <= res.fun else float(res.x)


def fuse_values(mix_test, y_test, mu_t, sd_t, mix_fit=None, y_fit=None, mu_f=None, sd_f=None, seed: int = 0):
    """-> (fused mixture over the scored samples, per-sample weight b). Weights fitted on the fit
    samples, or cross-fitted on the scored ones when there are none."""
    from .metrics.probabilistic import Mixture
    n = len(y_test)
    if mix_fit is not None:
        b = fit_value_weight(mix_fit, y_fit, mu_f, sd_f)
        return fuse_value(mix_test, mu_t, sd_t, b), np.full(n, b)
    folds = _folds(n, seed)
    width = mix_test.weights.shape[1]
    W, M, SD, B = np.zeros((n, width)), np.zeros((n, width)), np.ones((n, width)), np.zeros(n)
    for k, idx in enumerate(folds):
        other = folds[1 - k]
        b = fit_value_weight(take_mixture(mix_test, other), y_test[other], mu_t[other], sd_t[other])
        part = fuse_value(take_mixture(mix_test, idx), mu_t[idx], sd_t[idx], b)
        W[idx], M[idx], SD[idx], B[idx] = part.weights, part.means, part.stds, b
    return Mixture(W, M, SD, "log"), B
