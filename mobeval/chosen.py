"""Evaluate the epochs a snapshot sweep chose, instead of the weights each training kept.

    python -m mobeval evaluate --config exp.yaml --from-sweep [latest|RUN_ID|FOLDER] [--pick overall|family]
    python -m mobeval evaluate --config exp.yaml --epoch CLIPMobility=2000 UniTraj-fulltrain=kept
    (on the cluster: qsub -v ...,FROM_SWEEP=latest,PICK=family jobs/evaluate.pbs - add TEST_FILE for
    one test set, or run jobs/submit_testsets.sh with FROM_SWEEP for every file of a folder)

Which weights:

    --pick overall (default)  each model's best overall epoch in the sweep (the "Best overall" of its
                              report.md: the lowest position averaged per task family, then over the
                              families), for every task;
    --pick family             every task family scored with the epoch that does best on that family
                              in the sweep: e.g. CLIP's location and duration heads at an early epoch,
                              its recovery and retrieval at the last one. A family the sweep did not
                              score (efficiency, or generation when the sweep left it out) uses the
                              overall choice;
    --epoch MODEL=EPOCH       by hand (an epoch number, `kept` or `last`), with or without a sweep;
                              it overrides the sweep for that model.

`--from-sweep latest` takes, for each model, the newest snapshot run (runs/<run_id>-snapshots) that
evaluated it, so models swept in separate jobs are each taken from their own run. Models no sweep
evaluated, and models without `train:` (public checkpoints, reference models), keep their usual
weights. The weights come from the snapshot files (<results>/snapshots/<model>/epoch_NNNN.pt, as the
sweep found them); the kept checkpoint is used when the chosen epoch is the one it holds.

Results keep the model's own name, so the leaderboard, the report and compare_testsets.py read as
usual. Which weights scored which task is written in weights.json, in run_info.json and at the top of
report.md. The runs are named <run_id>-chosen (or <run_id>-chosen-test-<name>), so `--resume latest`
never mixes them with runs of the kept weights, and compare_testsets.py --weights tells them apart.

The sweep should have scored the VALIDATION split (its default): an epoch chosen on test makes that
epoch's test score optimistic, and this module says so when it happens.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from . import snapshots as S

log = logging.getLogger("mobeval.chosen")

PICKS = ("overall", "family")
LABEL = "chosen"                     # run ids: <run_id>-chosen, <run_id>-chosen-test-<name>
# pipeline task unit -> the sweep's task family (snapshots.PRIMARY); efficiency has none
UNIT_FAMILY = {"recovery": "recovery", "next_location": "location", "continuous": "continuous",
               "mode_classification": "classification", "generation": "generation",
               "user_identification": "identity", "anomaly_detection": "anomaly", "retrieval": "retrieval"}


def unit_family(unit: str) -> Optional[str]:
    return UNIT_FAMILY.get(str(unit).split("/")[0])


# ------------------------------------------------------------------ the sweeps
def runs_folders(cfg: dict, persist_dir=None) -> List[Path]:
    """Where run folders can be: this config's output, the durable copy, and $RESULTS_DIR (where the
    PBS jobs stage results out), with its `latest/` mirror."""
    out = [Path(cfg["output_dir"]) / "runs"]
    persist = persist_dir or os.environ.get("MOBEVAL_PERSIST_DIR") or cfg.get("persist_dir")
    if persist:
        out.append(Path(persist) / "runs")
    if os.environ.get("RESULTS_DIR"):
        out += [Path(os.environ["RESULTS_DIR"]) / "runs", Path(os.environ["RESULTS_DIR"]) / "latest" / "runs"]
    seen, uniq = set(), []
    for p in out:
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def is_sweep(d: Path) -> bool:
    return d.is_dir() and (d / "snapshots.csv").is_file() and (d / "leaderboard.csv").is_file()


def find_sweeps(folders: Iterable) -> List[Path]:
    """Finished snapshot runs (<run_id>-snapshots) in these runs/ folders, oldest first. The same run
    in two places (scratch and its durable copy): the one with the newer leaderboard."""
    found: Dict[str, Path] = {}
    for base in folders:
        base = Path(base)
        if not base.is_dir():
            continue
        for d in base.iterdir():
            if not d.name.endswith("-snapshots") or not is_sweep(d):
                continue
            old = found.get(d.name)
            if old is None or (d / "leaderboard.csv").stat().st_mtime > (old / "leaderboard.csv").stat().st_mtime:
                found[d.name] = d
    return [found[k] for k in sorted(found)]


@dataclass
class Sweep:
    run: Path
    snaps: pd.DataFrame
    split: str
    overall: pd.DataFrame
    fam: pd.DataFrame

    @property
    def name(self) -> str:
        return self.run.name

    def bases(self) -> set:
        return set(self.snaps.base.astype(str))


def load_sweep(run) -> Sweep:
    run = Path(run)
    snaps = pd.read_csv(run / "snapshots.csv")
    snaps["kept"] = snaps.kept.astype(str).str.lower().eq("true")
    lb = pd.read_csv(run / "leaderboard.csv")
    split = "val"
    for f, key in (("snapshots_meta.json", "split"), ("run_info.json", "eval_split")):
        try:
            split = json.loads((run / f).read_text()).get(key) or split
            break
        except (OSError, json.JSONDecodeError):
            continue
    _, overall, fam = S.summarize_full(lb, snaps)
    return Sweep(run, snaps, split, overall, fam)


def resolve_sweep(value, folders: Sequence) -> Optional[Path]:
    """--from-sweep RUN_ID or FOLDER -> that run's folder (None for `latest`)."""
    if value in (None, True, "latest"):
        return None
    p = Path(str(value))
    if is_sweep(p):
        return p
    for base in folders:
        d = Path(base) / str(value)
        if is_sweep(d):
            return d
    have = ", ".join(d.name for d in find_sweeps(folders)) or "none"
    raise SystemExit(f"--from-sweep {value}: no snapshot run of that name (or folder) in "
                     f"{', '.join(map(str, folders))}. Snapshot runs found: {have}")


# ------------------------------------------------------------------ the chosen weights
@dataclass
class Weights:
    model: str
    epoch: Optional[int]
    source: str                         # "kept" (the checkpoint the training kept) | "snapshot"
    file: str
    chosen_by: str                      # why these weights, in words
    sweep: str = ""                     # the snapshot run it comes from

    @property
    def key(self) -> Tuple:
        return (self.source, self.epoch) if self.source == "snapshot" else ("kept",)

    def spec(self, base: dict, stage_to=None) -> dict:
        """The config entry that loads these weights under the model's own name."""
        if self.source == "kept":
            return base
        f = stage(self.file, stage_to) if stage_to else self.file
        return {**base, "checkpoint": str(f)}

    def label(self) -> str:
        if self.source == "kept":
            return "kept" + (f" (epoch {self.epoch})" if self.epoch is not None else "")
        return f"epoch {self.epoch}"


def stage(path, output_dir) -> Path:
    """A snapshot outside output_dir (on a cluster: the results folder in home/project, while the job
    works in scratch) is read from a scratch copy. copy2 keeps its time stamp, so staging the results
    out afterwards does not write it back."""
    path, output_dir = Path(path), Path(output_dir)
    try:
        path.resolve().relative_to(output_dir.resolve())
        return path
    except ValueError:
        pass
    dst = output_dir / "snapshots" / path.parent.name / path.name
    if not dst.exists() or dst.stat().st_size != path.stat().st_size:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
    return dst


def parse_epochs(items: Optional[Sequence[str]]) -> Dict[str, str]:
    """--epoch A=2000 B=kept C=last -> {"A": "2000", ...}."""
    out = {}
    for it in items or []:
        name, sep, val = str(it).rpartition("=")
        val = val.strip().lower()
        if not sep or not name or not (val.isdigit() or val in ("kept", "last")):
            raise SystemExit(f"--epoch {it}: expected MODEL=EPOCH, with EPOCH a number, `kept` or `last`")
        out[name.strip()] = val
    return out


@dataclass
class Selection:
    """The weights each model is scored with: per model, a default (key None) and, with --pick family,
    one per task family."""
    mode: str
    choices: Dict[str, Dict[Optional[str], Weights]] = field(default_factory=dict)
    sweeps: Dict[str, str] = field(default_factory=dict)          # model -> snapshot run
    sweep_split: Dict[str, str] = field(default_factory=dict)     # snapshot run -> split it scored

    def plan(self, specs: Sequence[dict], units: Sequence[str]) -> List[Tuple[dict, Optional[List[str]], Optional[Weights]]]:
        """-> (config entry to load, the task units to score with it or None for all, its Weights).

        A model whose families all chose the same weights is loaded once for every task. Otherwise it
        is loaded once per set of weights, each scoring its own families' tasks; efficiency goes with
        the last of them, as it reads the latencies the other tasks measured."""
        out = []
        units = list(units)
        for spec in specs:
            ch = self.choices.get(spec["name"])
            if not ch:
                out.append((spec, None, None))
                continue
            groups: Dict[Tuple, List] = {}               # key -> [weights, units, reasons]
            for u in units:
                w = ch.get(unit_family(u)) or ch[None]
                g = groups.setdefault(w.key, [w, [], []])
                g[1].append(u)
                if unit_family(u) is not None and w.chosen_by not in g[2]:
                    g[2].append(w.chosen_by)
            if len(groups) <= 1:
                w = next(iter(groups.values()))[0] if groups else ch[None]
                out.append((spec, None, w))
                continue
            items = list(groups.values())
            for g in items[:-1]:
                if "efficiency" in g[1]:
                    g[1].remove("efficiency")
                    items[-1][1].append("efficiency")
            for w, us, reasons in items:
                if us:
                    why = "; ".join(r.replace("sweep: ", "") for r in reasons) if reasons else w.chosen_by
                    out.append((spec, us, replace(w, chosen_by=("sweep: " + why) if reasons and
                                                  all(r.startswith("sweep: ") for r in reasons) else why)))
        return out

    def describe(self, plan, units: Sequence[str]) -> dict:
        rows = []
        for spec, us, w in plan:
            if w is None:
                continue
            tasks = list(units) if us is None else list(us)
            fams = sorted({f for f in map(unit_family, tasks) if f})
            rows.append(dict(model=spec["name"], epoch=w.epoch, weights=w.source, file=w.file,
                             chosen_by=w.chosen_by, sweep=w.sweep, families=fams, tasks=tasks))
        return {"mode": self.mode, "sweeps": dict(self.sweeps), "sweep_split": dict(self.sweep_split),
                "rows": rows}

    def markdown(self, doc: dict) -> str:
        lines = ["## Weights", ""]
        what = {"sweep:overall": "each model's best overall epoch in its snapshot sweep, for every task",
                "sweep:family": "for each task family, the epoch that does best on that family in the model's "
                                "snapshot sweep",
                "epochs": "epochs given by hand (`--epoch`)"}
        mode = doc["mode"]
        lines.append("Scored with " + "; ".join(what.get(m, m) for m in mode.split("+")) +
                     ", instead of the weights each training kept (its lowest validation loss). "
                     "Results keep the model's own name.")
        on_test = sorted(r for r, s in doc.get("sweep_split", {}).items() if s == "test")
        if on_test:
            lines += ["", f"> **Epochs chosen on the test split** ({', '.join(on_test)}): their test scores are "
                          f"optimistic. Choose on the validation split (the sweep's default) for numbers to report."]
        lines += ["", "| model | weights | families | tasks | chosen by |", "|---|---|---|---|---|"]
        for r in doc["rows"]:
            w = (f"epoch {r['epoch']}" if r["weights"] == "snapshot"
                 else "kept" + (f" (epoch {r['epoch']})" if r["epoch"] is not None else ""))
            lines.append(f"| {r['model']} | {w} | {', '.join(r['families']) or '-'} | "
                         f"{', '.join(r['tasks'])} | {r['chosen_by']}" + (f" (`{r['sweep']}`)" if r["sweep"] else "")
                         + " |")
        return "\n".join(lines) + "\n"


def comparable(doc: dict) -> list:
    """What must match for a resumed run to carry on: the same weights for the same tasks (file
    paths differ from one job's scratch to the next)."""
    return sorted((r["model"], r["weights"], r["epoch"], tuple(r["tasks"])) for r in (doc or {}).get("rows", []))


def _int(v) -> Optional[int]:
    try:
        return None if v is None or pd.isna(v) else int(v)
    except (TypeError, ValueError):
        return None


def select(cfg: dict, names: Optional[Sequence[str]], from_sweep=None, pick: str = "overall",
           epochs: Optional[Sequence[str]] = None, snapshot_dirs: Sequence = (),
           folders: Optional[Sequence] = None) -> Optional[Selection]:
    """Decide the weights of every selected model (None: neither --from-sweep nor --epoch).
    Runs before any data is loaded, so a missing snapshot stops the job at once."""
    from .registry import TRAIN_METHOD, checkpoint_path
    manual = parse_epochs(epochs)
    if not from_sweep and not manual:
        return None
    if pick not in PICKS:
        raise SystemExit(f"--pick {pick}: one of {', '.join(PICKS)}")
    models = cfg["models"] if not names else [m for m in cfg["models"] if m["name"] in names]
    known = {m["name"] for m in cfg["models"]}
    unknown = set(manual) - known
    if unknown:
        raise SystemExit(f"--epoch: unknown model(s) {sorted(unknown)}")
    if names and set(manual) - set(names):
        log.warning(f"--epoch for {sorted(set(manual) - set(names))}: not among --models, ignored")
    folders = list(folders) if folders is not None else runs_folders(cfg)
    explicit = resolve_sweep(from_sweep, folders) if from_sweep else None
    candidates = ([explicit] if explicit else find_sweeps(folders)) if from_sweep else []
    if from_sweep and not candidates:
        raise SystemExit(f"--from-sweep: no snapshot run (runs/*-snapshots with snapshots.csv) in "
                         f"{', '.join(map(str, folders))}. Run `mobeval snapshots` first "
                         f"(jobs/evaluate_snapshots.pbs), or name its folder.")
    loaded: Dict[Path, Sweep] = {}

    def sweep_of(model: str) -> Optional[Sweep]:
        for run in reversed(candidates):                 # the newest run that evaluated this model
            if run not in loaded:
                loaded[run] = load_sweep(run)
            if model in loaded[run].bases():
                return loaded[run]
        return None

    modes = []
    if from_sweep:
        modes.append(f"sweep:{pick}")
    if manual:
        modes.append("epochs")
    sel = Selection(mode="+".join(modes))
    dirs = list(snapshot_dirs)
    for spec in models:
        name = spec["name"]
        trained = spec["type"] in TRAIN_METHOD and "train" in spec
        if name in manual and not (spec["type"] in TRAIN_METHOD):
            raise SystemExit(f"--epoch {name}: a {spec['type']} model has no weights to choose from")
        if not trained and name not in manual:
            continue                                     # reference models, public checkpoints: as usual
        ck = checkpoint_path(spec, cfg["output_dir"])
        kept_now = S.kept_epoch(S.read_history(ck)) if ck.exists() else None
        found = S.find_snapshots(name, dirs)

        def kept(why: str, sweep: str = "") -> Weights:
            if not ck.exists():
                raise SystemExit(f"{name}: {why}, but there is no checkpoint at {ck} - train it first")
            return Weights(name, kept_now, "kept", str(ck), why, sweep)

        def at(epoch: int, why: str, sweep: str = "", fallback: Optional[str] = None) -> Weights:
            if kept_now is not None and epoch == kept_now and ck.exists():
                return Weights(name, epoch, "kept", str(ck), why, sweep)
            f = found.get(epoch)
            if f is None and fallback and Path(fallback).is_file():
                f = Path(fallback)
            if f is None:
                have = ", ".join(map(str, found)) or "none"
                raise SystemExit(f"{name}: {why} chose epoch {epoch}, but no snapshot of that epoch is in "
                                 f"{', '.join(map(str, dirs))} (snapshots found: {have}). Pass the folder that "
                                 f"holds {name}/epoch_*.pt with --snapshot-dir.")
            return Weights(name, epoch, "snapshot", str(f), why, sweep)

        if name in manual:
            v = manual[name]
            if v == "kept":
                w = kept("--epoch kept")
            elif v == "last":
                if not found:
                    raise SystemExit(f"--epoch {name}=last: no snapshots of {name} in {', '.join(map(str, dirs))}")
                w = at(max(found), "--epoch last")
            else:
                w = at(int(v), "--epoch")
            sel.choices[name] = {None: w}
            continue
        sw = sweep_of(name)
        if sw is None:
            log.info(f"{name}: no snapshot run evaluated it - scoring the weights its training kept")
            sel.choices[name] = {None: kept("not in the sweep: the kept weights")}
            continue
        sel.sweeps[name] = sw.name
        sel.sweep_split[sw.name] = sw.split
        if sw.split == "test":
            log.warning(f"{name}: {sw.name} chose the epochs on the TEST split, so their test scores are optimistic")
        then = sw.snaps[sw.snaps.base.eq(name) & sw.snaps.kept]
        then_epoch = _int(then.epoch.iloc[0]) if len(then) else None
        if then_epoch is not None and kept_now is not None and then_epoch != kept_now:
            log.warning(f"{name}: the training kept epoch {then_epoch} when {sw.name} ran and keeps epoch "
                        f"{kept_now} now (trained further since?): the sweep did not see the newer epochs - "
                        f"consider running it again")

        def from_row(row, why: str) -> Weights:
            e = _int(row.epoch)
            if row.kind == S.CHECKPOINT and (e is None or e == kept_now):
                return kept(why, sw.name)
            if e is None:
                raise SystemExit(f"{name}: {sw.name} chose weights without an epoch ({row.model})")
            src = sw.snaps.loc[sw.snaps.model.eq(row.model), "checkpoint"]
            return at(e, why, sw.name, fallback=str(src.iloc[0]) if len(src) else None)

        best = S.best_overall(sw.overall, name)
        if best is None:
            log.warning(f"{name}: {sw.name} has no scores for it - scoring the weights its training kept")
            sel.choices[name] = {None: kept("no scores in the sweep: the kept weights", sw.name)}
            continue
        ch = {None: from_row(best, "sweep: best overall")}
        if pick == "family":
            for fam in sorted(set(sw.fam.family[sw.fam.base.eq(name)])):
                row = S.best_in_family(sw.fam, name, fam)
                if row is not None:
                    ch[fam] = from_row(row, f"sweep: best on {fam}")
        sel.choices[name] = ch
        if pick == "family":
            byf = ", ".join(f"{f} {w.label()}" for f, w in ch.items() if f is not None)
            log.info(f"{name}: from {sw.name} ({sw.split} split): {byf}; other tasks {ch[None].label()}")
        else:
            log.info(f"{name}: from {sw.name} ({sw.split} split): best overall {ch[None].label()}")
    if not sel.choices:
        raise SystemExit("--from-sweep / --epoch: none of the selected models is trained by mobeval")
    return sel
