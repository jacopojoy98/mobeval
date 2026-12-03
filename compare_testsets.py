#!/usr/bin/env python3
"""Compare the evaluations of one training on several test sets.

    python compare_testsets.py $RESULTS_DIR [--out $RESULTS_DIR/testsets]

Reads every run of a named test set - `runs/<run_id>-test-<name>/`, written by
`mobeval evaluate --test-path FILE` (jobs/submit_testsets.sh submits one per file of a folder) -
keeps the newest run of each test set, and writes into --out:

  testsets_leaderboard.csv   every result of every test set (the runs' leaderboards, stacked)
  testsets_headline.csv      the headline metric of each task: task, protocol, model x test set
  testsets_epochs.csv        for runs of chosen epochs (evaluate --from-sweep / --epoch): which epoch
                             scored which task families
  report.md                  the test sets (size, run, weights, grid) and, per family, task · model x test set
  70_testsets_overview       each model's median gain over the best baseline, per family and test set
  71_testsets_<family>       each model's value on each test set, next to that test set's best baseline

Each model's numbers come from its newest run on each test set. `--weights kept` keeps only runs of
the weights each training kept, `--weights chosen` only runs of chosen epochs (run ids
<run_id>-chosen-test-<name>), so the two can be compared side by side in two output folders.

Run it on your own machine (copy the runs' leaderboard.csv and run_info.json) or in a short job:
jobs/compare_testsets.pbs, which submit_testsets.sh queues after the evaluations.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_results as P                                     # noqa: E402  (shared style and helpers)

import matplotlib.pyplot as plt                              # noqa: E402  (after plot_results set Agg)
from matplotlib.lines import Line2D                          # noqa: E402
from matplotlib.ticker import FuncFormatter                  # noqa: E402


# --------------------------------------------------------------------------- the runs
def find_runs(root: Path) -> pd.DataFrame:
    """Every finished test-set run under root/runs and root/latest/runs (a job's durable copy)."""
    rows = []
    for base in (root / "runs", root / "latest" / "runs"):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if "-test-" not in d.name or not (d / "leaderboard.csv").is_file():
                continue
            info = {}
            if (d / "run_info.json").is_file():
                try:
                    info = json.loads((d / "run_info.json").read_text())
                except json.JSONDecodeError:
                    pass
            ts = info.get("test_set") or {}
            rows.append(dict(test_set=ts.get("name") or d.name.split("-test-", 1)[1], run_id=d.name, dir=str(d),
                             path=ts.get("path"), grid=ts.get("grid"), train_fingerprint=ts.get("train_fingerprint"),
                             users=ts.get("test_users"), trajectories=ts.get("test_trajectories"),
                             errors=len(info.get("errors") or []), weights=weights_label(info)))
    if not rows:
        return pd.DataFrame()
    runs = pd.DataFrame(rows).sort_values("run_id")
    return runs.drop_duplicates("run_id", keep="first").reset_index(drop=True)   # the same run in both places


def weights_label(info: dict) -> str:
    """Which weights a run scored: `kept` (each training's lowest validation loss), or the epochs chosen
    by `mobeval evaluate --from-sweep / --epoch` (its run_info.json `weights`), e.g. `sweep:family`."""
    w = info.get("weights") or {}
    return str(w.get("mode") or "kept")


def epochs_used(runs: pd.DataFrame) -> pd.DataFrame:
    """For runs of chosen epochs: model, test set, epoch, tasks (from run_info.json)."""
    rows = []
    for r in runs.itertuples():
        if r.weights == "kept":
            continue
        try:
            info = json.loads((Path(r.dir) / "run_info.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for w in (info.get("weights") or {}).get("rows", []):
            rows.append(dict(test_set=r.test_set, run_id=r.run_id, model=w.get("model"), weights=w.get("weights"),
                             epoch=w.get("epoch"), families=", ".join(w.get("families") or []),
                             chosen_by=w.get("chosen_by"), sweep=w.get("sweep")))
    return pd.DataFrame(rows)


def epochs_markdown(ep: pd.DataFrame) -> str:
    out = ["## Chosen epochs", "",
           "Runs of chosen epochs (`mobeval evaluate --from-sweep / --epoch`): which weights scored which task "
           "families. Families not listed for a model were scored with its other row.", "",
           "| test set | model | weights | families | chosen by |", "|---|---|---|---|---|"]
    for r in ep.itertuples():
        w = f"epoch {r.epoch}" if r.weights == "snapshot" else f"kept (epoch {r.epoch})"
        out.append(f"| {r.test_set} | {r.model} | {w} | {r.families or '-'} | {r.chosen_by}"
                   + (f" (`{r.sweep}`)" if isinstance(r.sweep, str) and r.sweep else "") + " |")
    return "\n".join(out) + "\n"


def load_all(runs: pd.DataFrame) -> pd.DataFrame:
    """Every result of every run; for each test set, model, task and metric the newest run's value.
    So a model evaluated again on its own (MODELS=...) replaces its old numbers, and models evaluated
    in separate jobs come together."""
    parts = []
    for r in runs.itertuples():
        df = P.load(Path(r.dir) / "leaderboard.csv")
        df["test_set"], df["run_id"] = r.test_set, r.run_id
        parts.append(df)
    df = pd.concat(parts, ignore_index=True).sort_values("run_id", kind="stable")
    return df.drop_duplicates(["test_set", "model", "task", "metric", "protocol"], keep="last").reset_index(drop=True)


def runs_used(runs: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """The runs that supplied at least one number, with the models they supplied."""
    got = df[~df.is_baseline].groupby("run_id").name.agg(lambda s: ", ".join(dict.fromkeys(s)))
    used = runs[runs.run_id.isin(set(df.run_id))].copy()
    used["models"] = used.run_id.map(got).fillna("(baselines only)")
    return used


def headline(df: pd.DataFrame, order) -> pd.DataFrame:
    """plot_results.headline_rows on each test set: one row per task, protocol and model, with its
    gain over that test set's best baseline."""
    parts = []
    for ts in order:
        h = P.headline_rows(df[df.test_set.eq(ts)], "best")
        if not h.empty:
            parts.append(h.assign(test_set=ts))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# --------------------------------------------------------------------------- tables
def headline_table(df: pd.DataFrame, order) -> pd.DataFrame:
    """Wide: the headline metric's value per (family, task, protocol, model) x test set, baselines too."""
    sub = pd.concat([P.wanted(df, fam, P.HEADLINE) for fam in P.FAMILY_ORDER], ignore_index=True)
    if sub.empty:
        return pd.DataFrame()
    wide = sub.pivot_table(index=["family", "stem", "metric", "protocol", "model"], columns="test_set",
                           values="value", aggfunc="first")
    return wide[[c for c in order if c in wide.columns]].reset_index()


def markdown(runs: pd.DataFrame, df: pd.DataFrame, h: pd.DataFrame, order) -> str:
    out = ["# The models on each test set", "",
           "Every test set is scored with the same trained models, the same baselines (fitted on the same "
           "training data) and, by default, the same grid. Cells: the task's headline metric; in brackets the "
           "gain over that test set's best baseline (+20% = 20% better than the best baseline, -100% = twice "
           "its error). The baselines are refitted on nothing: what changes from one column to the next is "
           "only the data being scored.", "", "## Test sets", "",
           "| test set | trajectories | users | run | weights | models from this run | errors |",
           "|---|---:|---:|---|---|---|---:|"]
    for r in runs.itertuples():
        out.append(f"| {r.test_set} | {_n(r.trajectories)} | {_n(r.users)} | `{r.run_id}` | {r.weights} | {r.models} "
                   f"| {r.errors} |")
    out += ["", "When a test set has several runs, each model's numbers come from the newest run that "
            "evaluated it.", ""]
    grids = runs.grid.dropna().unique()
    if len(grids) > 1:
        out += [f"**Warning: the test sets were scored on different grids** ({', '.join(grids)}): location "
                f"metrics are not comparable across them. Evaluate with `--test-path` (grid from the training "
                f"data) for all of them.", ""]
    fps = runs.train_fingerprint.dropna().unique()
    if len(fps) > 1:
        out += [f"**Warning: these runs come from different training data** (train fingerprints "
                f"{', '.join(fps)}).", ""]
    for fam in [f for f in P.FAMILY_ORDER if f in set(df.family)]:
        metric = P.HEADLINE.get(fam, [None])[0]
        sub = df[(df.family == fam) & (df.metric_base == metric)]
        if sub.empty:
            continue
        unit = sub.unit.iloc[0]
        cols = [c for c in order if c in set(sub.test_set)]
        out += [f"## {P.FAMILY_TITLE.get(fam, fam)} - {P.METRIC_NAME.get(metric, metric)}", "",
                "| task | model | " + " | ".join(cols) + " |", "|---|---|" + "---:|" * len(cols)]
        gains = h[h.family.eq(fam)] if not h.empty else h
        for (stem, protocol), g in sub.groupby(["stem", "protocol"], sort=False):
            task = P.pretty_task(stem) + ("" if protocol == "native" else f" ({P.PROTOCOL_NAME.get(protocol, protocol)})")
            for model in [m for m in P.model_order(g)]:
                cells = []
                for ts in cols:
                    v = g[g.name.eq(model) & g.test_set.eq(ts) & ~g.is_baseline].value
                    gain = gains[(gains.stem == stem) & (gains.protocol == protocol) & (gains.model == model)
                                 & (gains.test_set == ts)].improvement if not gains.empty else pd.Series(dtype=float)
                    cells.append("–" if v.empty else P.fmt(float(v.iloc[0]), unit)
                                 + ("" if gain.empty or not np.isfinite(gain.iloc[0]) else f" [{gain.iloc[0]:+.0%}]"))
                out.append(f"| {task} | {model} | " + " | ".join(cells) + " |")
            cells = []
            for ts in cols:
                bb = P.best_baseline(sub[sub.stem.eq(stem) & sub.test_set.eq(ts)])
                cells.append("–" if bb is None else f"{P.fmt(bb.value, unit)} ({bb['name']})")
            out.append(f"| {task} | *best baseline* | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def _n(v):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{int(v):,}"


# --------------------------------------------------------------------------- 70: overview
def fig_overview(h: pd.DataFrame, order, models, out: Path, formats):
    """Rows: family x model; columns: test sets; colour and number: the model's median gain over the
    best baseline across that family's tasks, on that test set."""
    g = (h.groupby(["family", "model", "test_set"]).improvement.median().reset_index())
    fams = [f for f in P.FAMILY_ORDER if f in set(g.family)]
    rows = [(f, m) for f in fams for m in models if ((g.family == f) & (g.model == m)).any()]
    if not rows:
        return
    M = np.full((len(rows), len(order)), np.nan)
    for _, r in g.iterrows():
        if (r.family, r.model) in rows and r.test_set in order:
            M[rows.index((r.family, r.model)), order.index(r.test_set)] = r.improvement
    label_w = 0.075 * max(len(m) for _, m in rows) + 0.5
    left_in = 1.1 + label_w
    axes_w = max(0.95 * len(order), 3.0)
    rotate = len(order) > 6
    top_in = 1.25 + (0.055 * max(len(t) for t in order) if rotate else 0.0)   # title, subtitle, column names
    fig_h = top_in + 0.75 + 0.30 * len(rows)
    fig_w = max(left_in + axes_w + 0.4, 8.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(top=1 - top_in / fig_h, bottom=0.65 / fig_h, left=left_in / fig_w,
                        right=(left_in + axes_w) / fig_w)
    ax.pcolormesh(np.ma.masked_invalid(np.clip(M, -1, 1)), cmap=P.DIVERGING, vmin=-1, vmax=1,
                  edgecolors=P.SURFACE, linewidth=2)
    for i in range(len(rows)):
        for j in range(len(order)):
            v = M[i, j]
            ax.text(j + 0.5, i + 0.5, "·" if not np.isfinite(v) else (f"{v:+.2f}" if abs(v) < 10 else f"{v:+.0f}"),
                    ha="center", va="center", fontsize=8,
                    color=P.AXIS if not np.isfinite(v) else (P.SURFACE if abs(v) > 0.6 else P.INK))
    ax.set_xlim(0, len(order)); ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(order)) + 0.5, order, fontsize=8.5, rotation=30 if rotate else 0,
                  ha="left" if rotate else "center")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rows)) + 0.5, [m for _, m in rows])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    start = 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or rows[i][0] != rows[start][0]:
            if i < len(rows):
                ax.axhline(i, color=P.INK2, linewidth=0.8, xmin=-(left_in - 0.1) / axes_w, clip_on=False)
            fam = rows[start][0]
            ax.text(-(label_w + 0.35) / axes_w, (start + i) / 2,
                    P.FAMILY_TITLE.get(fam, fam).replace(", given the user", "\ngiven the user"),
                    transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5, color=P.MUTED)
            start = i
    cax = fig.add_axes([left_in / fig_w, 0.3 / fig_h, min(axes_w, 3.2) / fig_w, 0.10 / fig_h])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=P.DIVERGING, norm=plt.Normalize(-1, 1)), cax=cax,
                      orientation="horizontal", ticks=[-1, 0, 1])
    cb.ax.set_xticklabels(["≤ −1 worse", "0 = best baseline", "≥ +1 better"], fontsize=7.5)
    cb.outline.set_visible(False)
    P.header(fig, "The models on each test set",
             "Median over each family's tasks (headline metric) of the gain over the test set's best baseline: "
             "0 = as good, +0.2 = 20% better, −1 = twice the error.\nA column is one test set, scored with the "
             "same trained models and baselines; the figures 71_* show the values.")
    P.save(fig, out, "70_testsets_overview", formats)


# --------------------------------------------------------------------------- 71: per family
def fig_family(df: pd.DataFrame, family: str, order, models, colors, out: Path, formats, index: str):
    """A panel per task (headline metric); a row per test set; each model's value with its 95% interval,
    and that test set's best baseline as a grey diamond."""
    sub = P.wanted(df, family, P.HEADLINE)
    if sub.empty:
        return
    panels = list(dict.fromkeys(zip(sub.stem, sub.metric)))
    rank = P._task_rank([s for s, _ in panels])
    panels.sort(key=lambda p: rank[p[0]])
    ncols = min(3, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    row_h = 0.34
    panel_h = 0.9 + row_h * len(order)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, panel_h * nrows + 1.6), squeeze=False)
    present = [m for m in models if m in set(sub.loc[~sub.is_baseline, "name"])]
    # each model and protocol on its own line within a test set's row, so that intervals never overlap
    lanes = [(m, pr) for m in present for pr in ("native", "linear_probe", "embedding_knn", "embedding",
                                                 "reconstruction", "rollout")
             if ((sub.name == m) & (sub.protocol == pr) & ~sub.is_baseline).any()]
    lanes += [(m, pr) for m, pr in dict.fromkeys(zip(sub.loc[~sub.is_baseline, "name"], sub.loc[~sub.is_baseline, "protocol"]))
              if (m, pr) not in lanes and m in present]
    k = max(len(lanes), 1)
    offsets = {lane: (i - (k - 1) / 2) * min(0.66 / k, 0.16) for i, lane in enumerate(lanes)}
    for ax, (stem, metric) in zip(axes.flat, panels):
        g = sub[(sub.stem == stem) & (sub.metric == metric)]
        unit, hib = g.unit.iloc[0], bool(g.higher_is_better.iloc[0])
        for y, ts in enumerate(order):
            t = g[g.test_set.eq(ts)]
            bb = P.best_baseline(t)
            if bb is not None:
                ax.scatter([bb.value], [y], marker="D", s=34, color=P.BASELINE_GREY, edgecolor=P.SURFACE,
                           linewidth=1.0, zorder=3)
            for _, r in t[~t.is_baseline].iterrows():
                yy = y + offsets.get((r["name"], r.protocol), 0.0)
                c = colors.get(r["name"], P.INK2)
                if np.isfinite(r.ci_low) and np.isfinite(r.ci_high):
                    ax.plot([r.ci_low, r.ci_high], [yy, yy], color=c, linewidth=1.2, alpha=0.75, zorder=2,
                            solid_capstyle="round")
                probe = r.protocol != "native"
                ax.scatter([r.value], [yy], s=40, zorder=4, linewidth=1.4,
                           facecolor=P.SURFACE if probe else c, edgecolor=c)
        ax.set_yticks(range(len(order)), order)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p, u=unit: P.fmt(v, u)))
        ax.set_title(P.pretty_task(stem))
        ax.set_xlabel(f"{P.METRIC_NAME.get(metric.split(':')[0], metric)}, "
                      + ("higher is better →" if hib else "← lower is better"), color=P.MUTED, fontsize=8)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=7, color=colors.get(m, P.INK2), label=m)
               for m in present]
    handles += [Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=P.SURFACE,
                       markeredgecolor=P.INK2, label="hollow: linear probe"),
                Line2D([], [], marker="D", linestyle="", markersize=6, color=P.BASELINE_GREY,
                       label="best baseline of the test set")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.95 / fig.get_figheight()),
               ncol=min(len(handles), 5), frameon=False, handletextpad=0.4, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.45 / fig.get_figheight()))
    P.header(fig, f"{P.FAMILY_TITLE.get(family, family)}: each test set",
             "A row per test set, scored with the same trained models; bars = 95% interval.")
    P.save(fig, out, f"{index}_testsets_{family}", formats)


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", help="the training's results folder (holds runs/<run_id>-test-<name>/)")
    ap.add_argument("--out", help="output folder (default: <results>/testsets)")
    ap.add_argument("--format", default="png", help="figure formats, comma-separated (png,pdf,svg)")
    ap.add_argument("--models", nargs="*", help="only these models")
    ap.add_argument("--test-sets", nargs="*", help="only these test sets, in this order")
    ap.add_argument("--weights", choices=["newest", "kept", "chosen"], default="newest",
                    help="which runs: newest (default: each model's newest run, whatever its weights), kept (only "
                         "runs of the weights each training kept) or chosen (only runs of epochs chosen with "
                         "`mobeval evaluate --from-sweep / --epoch`)")
    a = ap.parse_args(argv)
    root = Path(a.results)
    out = Path(a.out) if a.out else root / "testsets"
    runs = find_runs(root)
    if runs.empty:
        raise SystemExit(f"no test-set runs (runs/*-test-*/leaderboard.csv) under {root}")
    if a.weights != "newest":
        runs = runs[runs.weights.eq("kept") if a.weights == "kept" else runs.weights.ne("kept")]
        if runs.empty:
            raise SystemExit(f"no test-set runs with --weights {a.weights} under {root}")
    if a.test_sets:
        runs = runs[runs.test_set.isin(a.test_sets)]
        runs = runs.assign(_o=runs.test_set.map(a.test_sets.index)).sort_values(["_o", "run_id"]).drop(columns="_o")
        if runs.empty:
            raise SystemExit(f"none of {a.test_sets} has a run under {root}")
    order = list(dict.fromkeys(runs.test_set)) if a.test_sets else sorted(set(runs.test_set))
    out.mkdir(parents=True, exist_ok=True)
    df = load_all(runs)
    if a.models:
        df = df[df.is_baseline | df.name.isin(a.models)]
    used = runs_used(runs, df)
    used = used.assign(_o=used.test_set.map(order.index)).sort_values(["_o", "run_id"]).drop(columns="_o")
    df.to_csv(out / "testsets_leaderboard.csv", index=False)
    table = headline_table(df, order)
    table.to_csv(out / "testsets_headline.csv", index=False)
    h = headline(df, order)
    md = markdown(used, df, h, order)
    ep = epochs_used(used)
    if not ep.empty:
        ep.to_csv(out / "testsets_epochs.csv", index=False)
        md += "\n" + epochs_markdown(ep)
    (out / "report.md").write_text(md)
    P.style()
    formats = [f.strip() for f in a.format.split(",") if f.strip()]
    models = P.model_order(df)
    colors = P.model_colors(df)
    print(f"{len(order)} test sets: {', '.join(order)}")
    if not h.empty:
        fig_overview(h, order, models, out, formats)
    fams = [f for f in P.FAMILY_ORDER if f in set(df.family) and f in P.HEADLINE]
    for fam in fams:
        fig_family(df, fam, order, models, colors, out, formats, "71")
    print(f"wrote {out}/report.md, testsets_leaderboard.csv, testsets_headline.csv")


if __name__ == "__main__":
    main()
