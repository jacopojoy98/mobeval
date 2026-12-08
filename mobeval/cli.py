"""Command line interface.

    python -m mobeval train    --config exp.yaml [--models A B]   # train models that have a `train` section
    python -m mobeval evaluate --config exp.yaml [--models A B]   # evaluate all models, write report
    python -m mobeval snapshots --config exp.yaml --models A [--every 100] [--max-snapshots 10]
                                                                  # which epoch is best (train.save_every)
    python -m mobeval evaluate --config exp.yaml --from-sweep [--pick family]   # ... and evaluate it
    python -m mobeval run      --config exp.yaml                  # train (missing checkpoints) + evaluate
    python -m mobeval run      --config exp.yaml --resume         # continue the newest run after a crash
    python -m mobeval context  --config exp.yaml --out data/context   # POI/road features from OSM
    python -m mobeval status   [--config exp.yaml | --progress-dir DIR] [--watch 10]  # how is it going?
    python -m mobeval smoke    [--out DIR]                        # tiny synthetic end-to-end check
    python -m mobeval recipes  [--models omnitraj]                # original training recipes
    python -m mobeval roads    --pbf italy.osm.pbf --bbox ... --out net.npz    # OmniTraj road segments
    python -m mobeval mapmatch --config exp.yaml --roads net.npz --out matched.csv.gz --workers 16
    python -m mobeval info     --config exp.yaml                  # dataset/split summary + fingerprint

Nothing finished ever waits for the end of the job: a checkpoint is written (and copied to
--persist-dir) after every epoch that improves, and results are written after every task. Each
invocation gets its own <output_dir>/runs/<run_id>/ directory, with <output_dir>/latest pointing
at the newest, so repeated or concurrent jobs never overwrite each other.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

from . import progress
from .progress import Interrupted

log = logging.getLogger("mobeval")


RUN_COMMANDS = ("train", "evaluate", "run", "smoke", "snapshots")


def ensure_progress(directory, command, meta=None):
    """Start progress reporting, or update the already-running reporter."""
    rep = progress.get()
    if rep.active:
        if meta:
            rep.state.update(meta)
            rep._flush()
        return rep
    return progress.start(directory, command, meta=meta)


def progress_dir(cfg, args=None):
    """Where live progress is written. On a cluster this must be visible from the submitting
    machine, so it deliberately does NOT follow output_dir when that points at node-local scratch."""
    explicit = getattr(args, "progress_dir", None) or os.environ.get("MOBEVAL_PROGRESS_DIR")
    if explicit:
        return Path(explicit)
    if cfg and cfg.get("progress_dir"):
        return Path(cfg["progress_dir"])
    return Path(cfg["output_dir"]) / "progress" if cfg else None


def _select(cfg, names):
    models = cfg["models"]
    if names:
        missing = set(names) - {m["name"] for m in models}
        if missing:
            raise SystemExit(f"unknown model(s): {sorted(missing)}")
        models = [m for m in models if m["name"] in names]
    return models


def _context(cfg):
    from .config import eval_config, load_dataset
    from .runner import EvaluationPipeline
    d = dict(cfg["dataset"])
    test_name, reference = d.pop("test_name", None), d.pop("reference_test_path", None)
    ecfg = dict(cfg["eval"])
    if test_name:
        d.setdefault("name", test_name)              # records carry the test set's name
        ecfg.setdefault("grid_from", "train")        # every test set of this training on the same cells
    pipe = EvaluationPipeline(eval_config(ecfg))
    ctx = pipe.prepare(load_dataset(d))
    if test_name:
        ctx.test_set = test_name
    # the test file the checkpoints were trained next to, when another one is scored: from --test-path,
    # or written in the config by hand (dataset.reference_test_path) after editing test_path there
    if reference and d.get("test_path") and Path(reference).resolve() != Path(d["test_path"]).resolve():
        ctx.reference_test_ids = lambda: _test_ids(d, reference)
    return pipe, ctx


def _test_ids(dataset_cfg, path):
    """The trajectory ids a test file yields under this config's loading and preprocessing (which act
    trajectory by trajectory, so a file read on its own gives the ids it had next to the training file)."""
    from .config import load_dataset
    if dataset_cfg.get("on_split_overlap", "warn") == "separate":
        log.warning("on_split_overlap: separate renames trajectories by split, so checkpoints from before "
                    "train_split_fingerprint cannot be matched to another test set")
    alone = {**dataset_cfg, "path": path, "train_path": None, "test_path": None, "val_path": None}
    return load_dataset(alone).points.traj_id.unique()


def _apply_test_set(cfg, test_path, test_name=None, train_eval=False):
    """`--test-path FILE`: score FILE in place of the config's test file, as test set `test_name`
    (default: the file name). The training side is unchanged; the config's own test file is kept as
    the reference that older checkpoints are checked against."""
    d = cfg["dataset"]
    if d.get("loader", "csv") != "csv" or not d.get("test_path"):
        raise SystemExit("--test-path needs a csv dataset with train_path and test_path")
    if not Path(test_path).is_file():
        raise SystemExit(f"--test-path {test_path}: no such file")
    d.setdefault("reference_test_path", d["test_path"])
    d["test_path"] = str(test_path)
    d["test_name"] = test_name or Path(test_path).stem
    # the training side is the same for every test set: scoring it again each time would only repeat it
    cfg["eval"]["train_eval"] = bool(train_eval)
    return cfg


def test_set_slug(name: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "test"


def _run_label(args) -> str:
    """The command's name in run ids: `test-<name>` for a named test set, so its runs can be told
    apart (and resumed) among the runs sharing one results folder; `chosen` / `chosen-test-<name>`
    when the weights are chosen from a snapshot sweep or by hand (mobeval/chosen.py)."""
    chosen = args.command == "evaluate" and (getattr(args, "from_sweep", None) or getattr(args, "epoch", None))
    if args.command == "evaluate" and getattr(args, "test_path", None):
        name = "test-" + test_set_slug(args.test_name or Path(args.test_path).stem)
        return f"chosen-{name}" if chosen else name
    return "chosen" if chosen else args.command


def _resume_training(spec, cfg, only_missing):
    """Should this model be trained, and should it continue from an existing checkpoint?
    -> (train it, file to continue from or None, "resume" | "extend" | None).

    A checkpoint written by an interrupted job holds the best epoch it reached, marked
    incomplete. Skipping it would quietly evaluate a half-trained model, so it is continued
    from instead - which is also what makes a re-submitted PBS job pick up where it left off.

    `train: {continue: true}` carries a FINISHED training on to the config's `epochs` (see
    `_continue_plan`), with or without --resume.
    """
    from .nn.common import checkpoint_status, last_epoch
    from .registry import checkpoint_path
    path = checkpoint_path(spec, cfg["output_dir"])
    status = checkpoint_status(path)
    if (spec.get("train") or {}).get("continue"):
        return _continue_plan(spec, cfg, path, status)
    if not only_missing or status == "missing":
        return True, None, None
    if status == "complete":
        log.info(f"{spec['name']}: checkpoint exists, skipping training")
        return False, None, None
    epoch = last_epoch(path)
    log.warning(f"{spec['name']}: {path.name} is from an interrupted run"
                + (f" (best epoch {epoch})" if epoch else "")
                + " - continuing training from those weights")
    return True, str(path), "resume"


def _snapshot_dirs(cfg) -> list:
    """Where snapshots (train.save_every) can be: this run's output folder, the durable copy
    mirrored during training, and $RESULTS_DIR/snapshots where PBS jobs stage them out."""
    from . import layout
    dirs = [Path(cfg["output_dir"]) / "snapshots"]
    lay = layout.get()
    if lay is not None and lay.persist_dir is not None:
        dirs.append(Path(lay.persist_dir) / "snapshots")
    if os.environ.get("RESULTS_DIR"):
        dirs.append(Path(os.environ["RESULTS_DIR"]) / "snapshots")
    return dirs


def _continue_plan(spec, cfg, path, status):
    """`train: {continue: true}` (or `continue: <snapshot file>`): carry a finished training on to
    the config's `epochs`, from the weights of its last epoch - which only a snapshot holds, as the
    checkpoint holds the best epoch's. Already there: nothing to do. No checkpoint: an ordinary
    training from scratch.

    A continued training that was itself interrupted (walltime) left a checkpoint marked
    incomplete: it carries on from the newest snapshot when there is one at or after its best epoch
    (fewer epochs trained again than from the best epoch), otherwise it resumes as `--resume` does -
    with or without --resume, since retraining from scratch is never what `continue` means."""
    from . import recipes
    from . import snapshots as S
    from .nn.common import TrainConfig
    name, tr = spec["name"], spec.get("train") or {}
    if status == "missing":
        log.info(f"{name}: continue: no checkpoint yet at {path}, so it is trained from the start")
        return True, None, None
    epochs = tr.get("epochs")
    if epochs is None and spec.get("recipe"):
        epochs = recipes.get(spec["type"], spec["recipe"]).get("train", {}).get("epochs")
    epochs = int(epochs if epochs is not None else TrainConfig().epochs)
    history = S.read_history(path)
    done = int(history[-1]["epoch"]) if history else 0
    kept = S.kept_epoch(history)
    if status == "partial":
        found = {e: f for e, f in S.find_snapshots(name, _snapshot_dirs(cfg)).items()
                 if kept is None or e >= kept}
        if isinstance(tr["continue"], str) or not found:
            log.warning(f"{name}: {path.name} is from an interrupted run (best epoch {kept}) - "
                        f"continuing training from those weights")
            return True, str(path), "resume"
        at, source = max(found.items())
        log.warning(f"{name}: continue: the last training stopped at epoch {done} (interrupted); "
                    f"carrying on from the epoch-{at} snapshot to epoch {epochs}")
        return True, str(source), "extend"
    if done >= epochs:
        log.info(f"{name}: continue: already trained for {done} epochs (train.epochs is {epochs}) - "
                 f"raise train.epochs to train it further")
        return False, None, None
    if isinstance(tr["continue"], str):
        source = Path(tr["continue"]).expanduser()
        m = S.SNAPSHOT_RE.match(source.name)
        if not source.is_file():
            raise SystemExit(f"{name}: continue: {source} does not exist")
        at = int(m.group(1)) if m else None
    else:
        found = S.find_snapshots(name, _snapshot_dirs(cfg))
        if kept == done:                         # the kept weights ARE the last epoch's
            found.setdefault(done, path)
        if not found:
            raise SystemExit(
                f"{name}: continue: no snapshot of {name} in {', '.join(map(str, _snapshot_dirs(cfg)))}. "
                f"Continuing needs the weights of the last epoch ({done}); the checkpoint holds those of the "
                f"best one ({kept}). Train with train.save_every to keep them, or start a new training from the "
                f"checkpoint under another name (train: {{init_from: model:{name}}}).")
        at, source = max(found.items())
    if at is not None and kept is not None and at < kept:
        raise SystemExit(f"{name}: continue: the newest snapshot (epoch {at}) is older than the weights the "
                         f"training kept (epoch {kept}); continuing from it would lose them")
    if at is not None and at < done:
        log.warning(f"{name}: continue: the newest snapshot is epoch {at} but the training ran {done} epochs - "
                    f"epochs {at + 1}-{done} are trained again")
    log.info(f"{name}: continue: from epoch {at if at is not None else '?'} ({source}) to epoch {epochs}")
    return True, str(source), "extend"


def cmd_train(cfg, names, ctx=None, only_missing=False):
    from .registry import TRAIN_METHOD, train_model
    # decided (and logged) once, before the data is loaded: a model that cannot be continued stops
    # the job at once, not after the preprocessing
    plans = {m["name"]: _resume_training(m, cfg, only_missing) for m in _select(cfg, names)
             if "train" in m and m["type"] in TRAIN_METHOD}
    if ctx is None and not any(p[0] for p in plans.values()):
        log.info("nothing to train")
        return None
    ctx = ctx or _context(cfg)[1]
    rep = progress.get()
    todo = [m for m in _select(cfg, names) if plans.get(m["name"], (False,))[0]]
    rep.set_plan(rep.state.get("steps_total", 0) + len(todo) if rep.active else len(todo))
    for m in _select(cfg, names):
        rep.model(m["name"], state="pending" if m in todo else "ready")
    trained_any = False
    for spec in _select(cfg, names):
        if "train" not in spec or spec["type"] not in TRAIN_METHOD:
            why = (f"its type '{spec['type']}' has no training routine" if spec["type"] not in TRAIN_METHOD
                   else "it has no `train:` section in the config (add one, or it is meant to be "
                        "loaded from an existing `checkpoint:`)")
            log.warning(f"NOT training {spec['name']}: {why}")
            progress.get().model(spec["name"], state="not trained", detail=why)
            continue
        train_it, continue_from, mode = plans[spec["name"]]
        if not train_it:
            continue
        if continue_from:
            # resume / extend: the same run carries on (epoch count, schedule, optimizer), rather than
            # a new training that merely starts from those weights
            key = "resume" if mode == "resume" else "extend"
            spec = {**spec, "train": {**spec["train"], "init_from": continue_from, key: True}}
        t0 = time.time()
        trained_any = True
        train_model(spec, ctx, cfg["output_dir"])
        log.info(f"{spec['name']}: trained in {time.time() - t0:.0f}s")
    if names and not trained_any:
        log.warning(f"nothing was trained for {names}: no checkpoint will be written")
    return ctx


def cmd_evaluate(cfg, names, pipe=None, ctx=None, resume=False, weights=None):
    """Evaluate the selected models. `weights` (mobeval/chosen.py): score chosen epochs instead of
    the weights each training kept - a model whose task families chose different epochs is loaded
    once per epoch, one at a time, each scoring its own families' tasks."""
    from . import layout
    from .registry import load_model
    from .report import family_summary, leaderboard, markdown_report
    from .results import ResultStore
    if ctx is None:
        pipe, ctx = _context(cfg)
    lay = layout.get()
    out = lay.run_dir if lay else Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    specs = _select(cfg, names)
    units = [t.name for t in pipe.tasks]
    plan = weights.plan(specs, units) if weights is not None else [(s, None, None) for s in specs]
    weights_doc = weights.describe(plan, units) if weights is not None else None
    _check_weights(out, weights_doc, resume)
    if weights_doc is not None:
        (out / "weights.json").write_text(json.dumps(weights_doc, indent=2, default=str))
        layout.mirror(out / "weights.json")
        for r in weights_doc["rows"]:
            log.info(f"{r['model']}: {r['weights']} epoch {r['epoch']} for {', '.join(r['tasks'])} ({r['chosen_by']})")
    stage_to = cfg["output_dir"]
    grouped = any(us is not None for _, us, _ in plan)

    # Bound to its file from the start: every finished task is written out immediately, so a
    # crash (or a walltime kill) half-way through leaves the completed tasks on disk.
    store = ResultStore(out / "results.jsonl", resume=resume)
    if lay is not None:
        store.on_persist = lay.mirror
    if store.resumed:
        log.info(f"resuming run {out.name}: {store.resumed} records kept from the previous attempt")
    te = None
    if not grouped:
        adapters = [load_model(w.spec(s, stage_to) if w is not None else s, ctx, cfg["output_dir"],
                               cfg["check_provenance"]) for s, _, w in plan]
        store = pipe.run(adapters, ctx, store)
    else:
        adapters = None
        te = _train_eval_start(ctx, out, resume, lay) if ctx.cfg.train_eval else None
        store = _evaluate_groups(cfg, plan, pipe, ctx, store, te, stage_to)

    leaderboard(store).to_csv(out / "leaderboard.csv", index=False)
    family_summary(store.to_frame()).to_csv(out / "family_summary.csv")
    progress.get().set_phase("writing report")
    report = markdown_report(store, ctx, cfg.get("title", f"Evaluation on {ctx.dataset_name}"))
    if weights_doc is not None:
        report = weights.markdown(weights_doc) + "\n" + report
    (out / "report.md").write_text(report)
    test_set = None
    if ctx.test_set:
        test_set = {"name": ctx.test_set, "path": cfg["dataset"].get("test_path"),
                    "reference_test_path": cfg["dataset"].get("reference_test_path"),
                    "grid": ctx.grid.describe(), "grid_bounds": list(getattr(ctx.grid, "bounds", ()) or ()),
                    "train_fingerprint": ctx.train_fingerprint,
                    "test_users": int(ctx.splits["test"].points.user_id.nunique()),
                    "test_trajectories": int(ctx.splits["test"].points.traj_id.nunique())}
    (out / "run_info.json").write_text(json.dumps({"fingerprint": ctx.fingerprint, "config": cfg,
                                                   "run_id": lay.run_id if lay else None, "test_set": test_set,
                                                   "weights": weights_doc or {"mode": "kept"},
                                                   "errors": [e[:3] for e in ctx.errors], "skipped": ctx.skipped},
                                                  indent=2, default=str))
    if not grouped:
        extra = _train_eval(cfg, names, pipe, ctx, adapters, store, out, resume, lay) if ctx.cfg.train_eval else []
    else:
        extra = _train_eval_finish(cfg, names, ctx, te[0], te[2], store, out) if te is not None else []
    if ctx.cfg.visualize_samples and grouped:
        log.info("sample figures: not drawn when a model is scored with several epochs (--pick family); "
                 "use --pick overall or --epoch for them")
    elif ctx.cfg.visualize_samples:
        progress.get().set_phase("drawing sample figures")
        try:                                            # pictures must never cost a finished evaluation
            from .visualize import make_samples
            for f in make_samples(ctx, adapters, out / "samples", ctx.cfg.visualize_samples, ctx.cfg.visualize_roads):
                layout.mirror(f)
        except Exception as e:                          # noqa: BLE001
            log.error(f"sample figures failed: {e!r}")
            ctx.errors.append(("visualize", "samples", repr(e), ""))
    for name in ["leaderboard.csv", "family_summary.csv", "report.md", "run_info.json"] + extra:
        layout.mirror(out / name)
    for m, t, e, _ in ctx.errors:
        log.error(f"{m} · {t}: {e}")
    log.info(f"wrote {out}/report.md ({len(store.records)} records)")
    return store, ctx


def _check_weights(out, doc, resume):
    """A resumed run carries on only with the weights it started with (weights.json)."""
    from . import chosen
    f = Path(out) / "weights.json"
    if not resume:
        return
    old = json.loads(f.read_text()) if f.exists() else None
    if old is None and doc is None:
        return
    if old is None and (Path(out) / "results.jsonl").exists():
        raise SystemExit(f"--resume: {Path(out).name} scored the weights each training kept; start a new run "
                         f"for the chosen epochs (without --resume)")
    if old is not None and doc is None:
        raise SystemExit(f"--resume: {Path(out).name} scored chosen epochs ({old.get('mode')}); resume it with the "
                         f"same --from-sweep / --pick / --epoch, or start a new run")
    if old is not None and chosen.comparable(old) != chosen.comparable(doc):
        raise SystemExit(f"--resume: {Path(out).name} scored other weights (see its weights.json): the sweep or "
                         f"the choice has changed since. Start a new run (without --resume).")


def _evaluate_groups(cfg, plan, pipe, ctx, store, te, stage_to):
    """One set of weights at a time: load it, score the tasks it was chosen for (and their share of
    eval.train_eval), then forget it - including what the context cached for it, which is keyed by
    the model's name and would otherwise be reused by the next epoch of the same model."""
    import dataclasses
    import gc
    from . import snapshots as S
    from .registry import load_model
    from .runner import EvaluationPipeline
    tview, tpipe, tstore = te if te is not None else (None, None, None)
    rep = progress.get()
    for spec, units, w in plan:
        ad = load_model(w.spec(spec, stage_to) if w is not None else spec, ctx, cfg["output_dir"],
                        cfg["check_provenance"])
        sub = pipe if units is None else EvaluationPipeline(pipe.cfg, tasks=[t for t in pipe.tasks if t.name in units])
        tsub = None
        if tpipe is not None:
            tsub = tpipe if units is None else EvaluationPipeline(
                dataclasses.replace(tpipe.cfg), tasks=[t for t in tpipe.tasks if t.name in units])
        n = sum(t.applicable(ad) for t in sub.tasks) + (sum(t.applicable(ad) for t in tsub.tasks) if tsub else 0)
        rep.set_plan(rep.state.get("steps_total", 0) + n if rep.active else n)
        if w is not None:
            log.info(f"{spec['name']}: {w.label()} for {', '.join(t.name for t in sub.tasks) or 'nothing'}")
        store = sub.run([ad], ctx, store, count_plan=False)
        if tsub is not None and tsub.tasks:
            te[2] = tstore = tsub.run([ad], tview, tstore, count_plan=False)
        S.release(ad, [ctx, tview])
        del ad
        gc.collect()
    return store


def _train_eval_start(ctx, out, resume, lay):
    """The training-data side of `eval.train_eval`: [view, pipeline, store], or None."""
    import dataclasses
    from .results import ResultStore
    from .runner import EvaluationPipeline
    wanted = set(ctx.cfg.train_eval_tasks) & (set(ctx.cfg.tasks) if ctx.cfg.tasks is not None else set(ctx.cfg.train_eval_tasks))
    if not wanted:
        log.warning("train_eval: none of train_eval_tasks is among eval.tasks - nothing to score on train")
        return None
    view = ctx.split_view("train")
    tpipe = EvaluationPipeline(dataclasses.replace(ctx.cfg, tasks=tuple(sorted(wanted))))
    tstore = ResultStore(out / "results_train.jsonl", resume=resume)
    if lay is not None:
        tstore.on_persist = lay.mirror
    return [view, tpipe, tstore]


def _train_eval(cfg, names, pipe, ctx, adapters, store, out, resume, lay) -> list:
    """`eval.train_eval`: score the same models on a sample of the train split and compare with test."""
    te = _train_eval_start(ctx, out, resume, lay)
    if te is None:
        return []
    progress.get().set_phase("scoring on the training data")
    view, tpipe, tstore = te
    tstore = tpipe.run(adapters, view, tstore)
    return _train_eval_finish(cfg, names, ctx, view, tstore, store, out)


def _train_eval_finish(cfg, names, ctx, view, tstore, store, out) -> list:
    """Write the training-data results and the train-vs-test comparison, and add the fit section."""
    from .registry import checkpoint_path
    from .report import fit_section, leaderboard, train_vs_test, training_curves
    for r in tstore.records:
        r.split = "train"
    tstore.persist()
    ctx.errors += [(m, f"[train] {t}", e, tb) for m, t, e, tb in view.errors]
    leaderboard(tstore).to_csv(out / "leaderboard_train.csv", index=False)
    cmp = train_vs_test(store.to_frame(), tstore.to_frame())
    cmp.to_csv(out / "train_vs_test.csv", index=False)
    histories = {}
    for spec in _select(cfg, names):
        side = checkpoint_path(spec, cfg["output_dir"]).with_suffix(".json")
        try:
            histories[spec["name"]] = json.loads(side.read_text()).get("history")
        except (OSError, json.JSONDecodeError):
            pass
    with open(out / "report.md", "a") as f:
        f.write("\n" + fit_section(cmp, training_curves(histories)) + "\n")
    log.info(f"train_eval: {len(tstore.records)} records on the train sample -> {out}/train_vs_test.csv")
    return ["results_train.jsonl", "leaderboard_train.csv", "train_vs_test.csv"]


def cmd_snapshots(cfg, args, resume=False):
    """`mobeval snapshots`: evaluate the weights kept every N epochs (train.save_every), next to the
    checkpoint each training kept, and find each model's best epoch (see mobeval/snapshots.py).

    One model is loaded at a time and dropped once scored, so a sweep over many snapshots needs the
    memory of one model. Scored on the validation split unless --split test."""
    import dataclasses
    import gc
    from . import layout
    from . import snapshots as S
    from .registry import load_model
    from .report import family_summary, leaderboard, markdown_report, train_vs_test
    from .results import ResultStore
    from .runner import EvaluationPipeline
    from .tasks import TASK_NAMES
    lay = layout.get()
    out = lay.run_dir if lay else Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    dirs = [Path(d) for d in (args.snapshot_dir or [])] + [Path(cfg["output_dir"]) / "snapshots"]
    if lay is not None and lay.persist_dir is not None:
        dirs.append(Path(lay.persist_dir) / "snapshots")
    specs, snaps, histories = S.plan(cfg, args.models, dirs, every=args.every, max_n=args.max_snapshots)
    split = args.split
    tasks = [t for t in (args.tasks or cfg["eval"].get("tasks") or TASK_NAMES) if t != "efficiency"]
    S.check_resume(out, {"split": split, "tasks": tasks}, resuming=resume)
    snaps.to_csv(out / "snapshots.csv", index=False)
    S.history_frame(histories).to_csv(out / "training_history.csv", index=False)
    for name in ("snapshots.csv", "training_history.csv", "snapshots_meta.json"):
        layout.mirror(out / name)

    # efficiency is the same for every snapshot; sample maps of every snapshot would be noise
    # given_user off: the sweep compares a model's epochs, and the `|given:user` rows would only add
    # panels whose model part is the same question again
    ecfg = {**cfg["eval"], "tasks": tasks, "visualize_samples": 0, "train_eval": bool(args.train_eval),
            "given_user": False}
    scfg = {**cfg, "eval": ecfg, "models": specs}
    pipe, ctx = _context(scfg)
    view = ctx.split_view(split) if split != "test" else ctx
    log.info(f"scoring {len(specs)} models on the {split} split: {', '.join(s['name'] for s in specs)}")
    store = ResultStore(out / "results.jsonl", resume=resume)
    tview = tpipe = tstore = None
    wanted = sorted(set(ctx.cfg.train_eval_tasks) & set(tasks)) if ctx.cfg.train_eval else []
    if wanted:
        tview = view.split_view("train")
        tpipe = EvaluationPipeline(dataclasses.replace(ctx.cfg, tasks=tuple(wanted)))
        tstore = ResultStore(out / "results_train.jsonl", resume=resume)
    if lay is not None:
        store.on_persist = lay.mirror
        if tstore is not None:
            tstore.on_persist = lay.mirror
    rep = progress.get()
    count = snaps.base.value_counts().to_dict()
    planned = set()
    for spec in specs:
        base = snaps.loc[snaps.model.eq(spec["name"]), "base"].iloc[0]
        ad = load_model(spec, view, cfg["output_dir"], cfg["check_provenance"])
        if base not in planned and rep.active:          # every snapshot of a model has the same tasks
            n = sum(t.applicable(ad) for t in pipe.tasks) + (sum(t.applicable(ad) for t in tpipe.tasks)
                                                             if tpipe else 0)
            rep.set_plan(rep.state.get("steps_total", 0) + n * count[base])
            planned.add(base)
        store = pipe.run([ad], view, store, count_plan=False)
        if tpipe is not None:
            tstore = tpipe.run([ad], tview, tstore, count_plan=False)
        S.release(ad, [view, tview])
        del ad
        gc.collect()

    progress.get().set_phase("writing report")
    lb = leaderboard(store)
    lb.to_csv(out / "leaderboard.csv", index=False)
    family_summary(store.to_frame()).to_csv(out / "family_summary.csv")
    summary, overall = S.summarize(lb, snaps)
    summary.to_csv(out / "best_snapshots.csv", index=False)
    overall.to_csv(out / "snapshot_ranking.csv", index=False)
    split_name = "validation" if split == "val" else split
    title = f"{cfg.get('title', 'Evaluation')} - snapshots on the {split_name} split"
    bases = {m["name"]: m for m in cfg["models"]}
    (out / "report.md").write_text(S.markdown(summary, overall, snaps, split, bases) + "\n\n"
                                   + markdown_report(store, view, title))
    extra = []
    if tstore is not None:
        for r in tstore.records:
            r.split = "train"
        tstore.persist()
        leaderboard(tstore).to_csv(out / "leaderboard_train.csv", index=False)
        train_vs_test(store.to_frame(), tstore.to_frame()).to_csv(out / "train_vs_test.csv", index=False)
        extra = ["results_train.jsonl", "leaderboard_train.csv", "train_vs_test.csv"]
    errors = list(ctx.errors) + (list(view.errors) if view is not ctx else []) + \
        ([(m, f"[train] {t}", e, tb) for m, t, e, tb in tview.errors] if tview is not None else [])
    (out / "run_info.json").write_text(json.dumps({
        "fingerprint": ctx.fingerprint, "config": scfg, "run_id": lay.run_id if lay else None,
        "eval_split": split, "snapshot_dirs": [str(d) for d in dirs],
        "errors": [e[:3] for e in errors], "skipped": view.skipped}, indent=2, default=str))
    for name in ["leaderboard.csv", "family_summary.csv", "best_snapshots.csv", "snapshot_ranking.csv",
                 "report.md", "run_info.json"] + extra:
        layout.mirror(out / name)
    for m, t, e, _ in errors:
        log.error(f"{m} · {t}: {e}")
    for base in summary.base.unique() if len(summary) else []:
        b = S.best_overall(overall, base)
        if b is not None:
            log.info(f"{base}: best overall epoch {b.epoch} ({b.model}), best or tied on "
                     f"{int(b.best_or_tied_on)}/{int(b.tasks)} tasks")
    durable = (lay._twin(out) if lay is not None else None) or out
    log.info(f"wrote {out}/report.md - figures: python plot_snapshots.py {durable}")
    return store, view


def cmd_visualize(cfg, args):
    """Sample figures for trained models, without re-running the evaluation."""
    from .registry import load_model
    from .visualize import make_samples
    _, ctx = _context(cfg)
    adapters = [load_model(s, ctx, cfg["output_dir"], cfg["check_provenance"]) for s in _select(cfg, args.models)]
    out = Path(cfg["output_dir"]) / "samples"
    files = make_samples(ctx, adapters, out, args.n or ctx.cfg.visualize_samples or 6,
                         args.roads or ctx.cfg.visualize_roads)
    print(f"{len(files)} files in {out}")
    return 0


def cmd_context(cfg, args):
    """Build POI / road-network context features for the dataset's area (TransferTraj uses them)."""
    from .config import load_dataset
    from .context_features import (bbox_area_km2, build_from_osm, clip_to_bbox, dataset_bbox, pois_from_file,
                                   roads_from_file, suggest_radius_m, thin, write_context)
    ds = load_dataset(cfg["dataset"])
    bbox = dataset_bbox(ds, args.pad_km)
    out = Path(args.out or Path(cfg["output_dir"]) / "context")
    log.info(f"dataset area: {bbox_area_km2(bbox):,.0f} km²  bbox lat {bbox[0]:.4f}..{bbox[1]:.4f} "
             f"lon {bbox[2]:.4f}..{bbox[3]:.4f}")
    if args.poi_file or args.road_file:
        poi = (thin(clip_to_bbox(pois_from_file(args.poi_file, layer=args.poi_layer), bbox), args.max_features)
               if args.poi_file else None)
        road = (thin(clip_to_bbox(roads_from_file(args.road_file, layer=args.road_layer,
                                                  max_spacing_m=args.road_spacing), bbox),
                     args.max_features) if args.road_file else None)
        ctx = write_context(out, poi, road, args.dim)
        ctx["_suggested_poi_dist"] = round(suggest_radius_m(poi, bbox) ** 2)
    else:
        ctx = build_from_osm(bbox, out, dim=args.dim, max_spacing_m=args.road_spacing,
                             max_features=args.max_features)
    radius = ctx.pop("_suggested_poi_dist", 250000)
    print("\nAdd this to the TransferTraj model in your config (paths are read at run time):\n")
    print("    adapter:")
    print("      context:")
    for k, v in ctx.items():
        print(f"        {k}: {v}")
    print(f"\n    arch: {{poi_dist: {radius}, rn_dist: {radius}}}   "
          f"# SQUARED metres, i.e. a {radius ** 0.5:.0f} m radius")
    return ctx


def cmd_status(args, cfg=None):
    """Show how running (and recent) jobs are doing, from their progress files."""
    d = progress_dir(cfg, args)
    if d is None:
        raise SystemExit("give --progress-dir, --config, or set MOBEVAL_PROGRESS_DIR")

    def render():
        runs = progress.load_runs(d, limit=args.limit)
        text = progress.format_runs(runs, verbose=args.verbose, ascii_only=args.ascii)
        if args.events and runs:
            text += f"\n\nlast {args.events} events of {runs[0]['run_id']}:\n"
            for e in progress.tail_events(runs[0]["_events"], args.events):
                text += "  " + progress.event_line(e) + "\n"
        return f"progress: {d}\n\n{text}"

    if not args.watch:
        print(render())
        return
    try:
        while True:
            print("\033[2J\033[H" + render(), flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


SMOKE = {
    "output_dir": "mobeval_smoke", "title": "mobeval smoke test",
    "dataset": {"loader": "synthetic", "n_users": 20, "n_days": 8, "seed": 0},
    "eval": {"window_length": 32, "recovery_ratios": [0.5], "recovery_kinds": ["block"], "eval_seeds": [0],
             "n_boot": 50, "max_eval_samples": 150, "visit_context": 4, "label_fractions": [1.0],
             "generation_max_trajectories": 20},
    "models": [
        {"name": "UniTraj-tiny", "type": "unitraj", "arch": {"trajectory_length": 32, "embedding_dim": 32,
                                                              "encoder_layers": 1, "decoder_layers": 1},
         "train": {"epochs": 2, "batch_size": 32, "lr": 1e-3}},
        {"name": "TrajGPT-tiny", "type": "trajgpt", "arch": {"num_layers": 1},
         "train": {"epochs": 2, "batch_size": 32, "options": {"tokenizer": {"cell_m": 1000}}}},
        {"name": "CLIP-tiny", "type": "clip_mobility", "arch": {"d_model": 32, "nhead": 2, "num_layers": 1,
                                                                 "dim_feedforward": 64, "embedding_dim": 16},
         "train": {"epochs": 2, "batch_size": 32, "lr": 1e-3}, "adapter": {"head_train": {"epochs": 5}}},
        {"name": "TransferTraj-tiny", "type": "transfertraj", "arch": {"embed_size": 16, "d_model": 32, "rafee_layer": 1},
         "train": {"epochs": 2, "batch_size": 16, "lr": 1e-3}},
        {"name": "KinematicRef", "type": "kinematic_ref"},
    ],
}


def cmd_roads(args):
    """Road segments between intersections from an OSM extract (OmniTraj's road modality)."""
    from .roads import from_osm
    if not args.pbf or not args.out:
        raise SystemExit("mobeval roads --pbf FILE.osm.pbf --out roads.npz [--bbox ...] [--fmm roads.gpkg]")
    net = from_osm(args.pbf, args.bbox)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    net.save(args.out)
    print(f"{len(net):,} segments -> {args.out}")
    if args.fmm:
        net.to_fmm(args.fmm)


def cmd_mapmatch(cfg, args):
    """One road-segment id per GPS point of the configured dataset (after `prepare:`)."""
    from . import mapmatch
    from .config import load_dataset
    ds = load_dataset(cfg["dataset"])
    if args.fmm_export:
        mapmatch.fmm_export(ds, args.fmm_export)
        print(f"wrote {args.fmm_export} (+ .ids.csv) for FMM")
        return
    if not args.out:
        raise SystemExit("mapmatch needs --out matched.parquet")
    if args.fmm_import:
        out = mapmatch.fmm_import(ds, args.fmm_import, args.fmm_network)
    else:
        from .roads import RoadNetwork
        if not args.roads:
            raise SystemExit("mapmatch needs --roads roads.npz (from `mobeval roads`) or --fmm-import")
        out = mapmatch.match_dataset(ds, RoadNetwork.load(args.roads), args.workers, args.max_trajectories,
                                     sigma_m=args.sigma_m, radius_m=args.radius_m)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    mapmatch.write_table(out, args.out)
    print(f"{len(out):,} points, {float((out.seg >= 0).mean()):.1%} matched -> {args.out}")


def cmd_recipes(types=None):
    """Print every training recipe that reproduces an original methodology, with its sources and
    what it deliberately does not reproduce (`mobeval recipes [--models unitraj trajgpt]`)."""
    import json
    from . import recipes
    from .paper_metrics import describe
    for mtype, rs in recipes.RECIPES.items():
        if types and mtype not in types:
            continue
        for name, r in rs.items():
            print(f"=== {mtype} / recipe: {name}")
            print("sources:  " + "; ".join(r["sources"]))
            for k in ("arch", "train", "options", "eval"):
                if r.get(k):
                    print(f"{k + ':':9s} {json.dumps(r[k])}")
            print(f"dataset:  {r.get('dataset')}  (see DATASETS.md)")
            for item in r.get("not_reproduced", []):
                print(f"  not reproduced: {item}")
            if r.get("finetune"):
                print(f"finetune: {json.dumps(r['finetune'])}")
            print()
    print("clip_mobility: no recipe (no publication to reproduce)\n")
    print("Metrics the papers report (marked in report.md and by make_table.py):\n")
    print(describe())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mobeval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "evaluate", "snapshots", "run", "smoke", "info", "context", "status",
                                        "recipes", "roads", "mapmatch", "visualize"])
    ap.add_argument("--config")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--out", help="override output_dir (roads / mapmatch: the output file)")
    ap.add_argument("--device", help="override train.device for all models (e.g. cuda, cpu)")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--progress-dir", help="where live progress is written/read (must be visible from "
                                           "the submitting machine, not node-local scratch)")
    ap.add_argument("--persist-dir", help="durable directory (home/project, NOT scratch). Checkpoints are "
                                          "copied there as each model finishes training and results after "
                                          "each task, so a crash or walltime kill loses nothing finished.")
    ap.add_argument("--resume", nargs="?", const=True, metavar="RUN_ID",
                    help="continue the newest run (or the named one): keep its finished tasks and "
                         "only compute what is missing")
    r = ap.add_argument_group("roads / mapmatch (OmniTraj's road modality)")
    r.add_argument("--pbf", help="roads: OpenStreetMap extract (.osm.pbf)")
    r.add_argument("--bbox", nargs=4, type=float, metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"),
                   help="roads: keep ways with a node inside this box")
    r.add_argument("--fmm", help="roads: also write the network as an FMM GeoPackage")
    r.add_argument("--roads", help="mapmatch: road network (.npz from `mobeval roads`); visualize: the road "
                                   "background (that file, or an (N, 2) .npy of road points)")
    ap.add_argument("--n", type=int, help="visualize: how many sample windows / seed trajectories (default 6)")
    r.add_argument("--workers", type=int, default=1, help="mapmatch: parallel processes")
    r.add_argument("--max-trajectories", type=int, help="mapmatch: match a random subset")
    r.add_argument("--sigma-m", type=float, default=20.0, help="mapmatch: GPS noise (emission sigma), metres")
    r.add_argument("--radius-m", type=float, default=60.0, help="mapmatch: candidate search radius, metres")
    r.add_argument("--fmm-export", help="mapmatch: write the GPS points for FMM instead of matching")
    r.add_argument("--fmm-import", help="mapmatch: read an FMM result (opath field) instead of matching")
    r.add_argument("--fmm-network", help="mapmatch: the FMM GeoPackage written by `mobeval roads --fmm`")
    n = ap.add_argument_group("snapshots (which epoch is best; models trained with train.save_every)")
    n.add_argument("--every", type=int, help="snapshots: only epochs divisible by this")
    n.add_argument("--max-snapshots", type=int, default=10,
                   help="snapshots: at most this many per model, evenly spread (default 10; 0 = all)")
    n.add_argument("--split", choices=["val", "test"], default="val",
                   help="snapshots: score on the validation split (default: choosing an epoch on test "
                        "overstates its test score) or on test")
    n.add_argument("--snapshot-dir", nargs="*", help="snapshots, evaluate --from-sweep/--epoch: extra folders "
                   "holding <model>/epoch_*.pt (<output_dir>/snapshots, <persist_dir>/snapshots and "
                   "$RESULTS_DIR/snapshots are always searched)")
    n.add_argument("--tasks", nargs="*", help="snapshots: only these tasks (default: eval.tasks, without efficiency); "
                   "evaluate: only these tasks, in place of eval.tasks (e.g. recovery next_location)")
    n.add_argument("--train-eval", action="store_true",
                   help="snapshots: also score each snapshot on a sample of the training data (eval.train_eval)")
    c = ap.add_argument_group("chosen epochs (evaluate the epochs a snapshot sweep chose; see mobeval/chosen.py)")
    c.add_argument("--from-sweep", nargs="?", const="latest", metavar="RUN",
                   help="evaluate: score each model with the epoch its snapshot sweep chose, not the weights its "
                        "training kept. RUN: latest (default: each model's newest sweep), a run id "
                        "(<run_id>-snapshots) or a run folder")
    c.add_argument("--pick", choices=["overall", "family"], default="overall",
                   help="evaluate --from-sweep: overall = each model's best overall epoch for every task "
                        "(default); family = each task family with the epoch that does best on it")
    c.add_argument("--epoch", nargs="*", metavar="MODEL=EPOCH",
                   help="evaluate: these models with these epochs (a number, kept or last), with or without "
                        "--from-sweep, which they override")
    t = ap.add_argument_group("test sets (evaluate one of several test files of the same training)")
    t.add_argument("--test-path", help="evaluate: score this csv file in place of dataset.test_path (same columns); "
                                       "run once per file of a folder: jobs/submit_testsets.sh")
    t.add_argument("--test-name", help="evaluate: the test set's name in results and run ids (default: file name)")
    s = ap.add_argument_group("status")
    s.add_argument("--watch", type=float, nargs="?", const=10.0, help="refresh every N seconds (default 10)")
    s.add_argument("--events", type=int, default=0, help="also show the last N events of the newest run")
    s.add_argument("--limit", type=int, default=5, help="how many runs to show (default 5)")
    s.add_argument("--ascii", action="store_true", help="plain ASCII progress bars")
    g = ap.add_argument_group("context")
    g.add_argument("--poi-file", help="GeoJSON/GeoPackage/shapefile/CSV of POIs (offline instead of OSM)")
    g.add_argument("--road-file", help="GeoJSON/GeoPackage/shapefile/CSV of road geometries (offline)")
    g.add_argument("--poi-layer", help="layer name, for a multi-layer GeoPackage")
    g.add_argument("--road-layer", help="layer name, for a multi-layer GeoPackage")
    g.add_argument("--dim", type=int, default=64, help="embedding dimension (default 64)")
    g.add_argument("--pad-km", type=float, default=2.0, help="padding around the data's bounding box")
    g.add_argument("--road-spacing", type=float, default=100.0, help="metres between road sample points")
    g.add_argument("--max-features", type=int, default=50000, help="cap on POIs / road points")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(name)s: %(message)s")

    if args.command == "recipes":
        return cmd_recipes(args.models) or 0
    if args.command == "roads":
        return cmd_roads(args) or 0
    if args.command == "status" and not args.config:
        return cmd_status(args) or 0                # inspecting only needs the progress directory

    # Start reporting BEFORE the config is read, whenever the directory is known without it, so that
    # a failure while loading the config still leaves a visible "failed" run rather than nothing.
    early = getattr(args, "progress_dir", None) or os.environ.get("MOBEVAL_PROGRESS_DIR")
    if early and args.command in RUN_COMMANDS:
        ensure_progress(early, _run_label(args), {"config_path": args.config})
        progress.get().set_phase("loading config")
    try:
        cfg = _load_cfg(args, ap)
    except BaseException as e:                                          # noqa: BLE001
        progress.stop("failed", failure=repr(e))
        raise
    if args.command == "status":
        return cmd_status(args, cfg) or 0
    if args.command == "context":
        return cmd_context(cfg, args) and 0
    if args.command == "mapmatch":
        return cmd_mapmatch(cfg, args) or 0
    if args.command == "visualize":
        return cmd_visualize(cfg, args)
    if args.command == "info":
        from . import layout
        _, ctx = _context(cfg)
        print(ctx.summary())
        print("fingerprint:", ctx.fingerprint)
        print("progress dir:", progress_dir(cfg, args))
        print(layout.from_config(cfg, "info", persist_dir=args.persist_dir).describe())
        return 0

    rep = ensure_progress(progress_dir(cfg, args), _run_label(args),
                          {"config_path": args.config, "output_dir": cfg["output_dir"],
                           **({"test_set": cfg["dataset"]["test_name"]} if cfg["dataset"].get("test_name") else {})})
    lay = _setup_layout(cfg, args, rep)
    log.info(f"progress: {rep.status_path if rep.active else 'disabled'}")
    log.info("\n" + lay.describe())
    if rep.active:
        rep.state.update({"run_dir": str(lay.run_dir), "persist_dir": str(lay.persist_dir or "")})
    _install_signal_handlers()
    try:
        if args.command == "train":
            # Plain `train` retrains. With --resume it skips models that finished and continues
            # one whose checkpoint is marked incomplete, which is what a re-submitted job wants.
            cmd_train(cfg, args.models, only_missing=bool(args.resume))
        elif args.command == "evaluate":
            weights = None
            if args.from_sweep or args.epoch:
                from . import chosen
                weights = chosen.select(cfg, args.models, from_sweep=args.from_sweep, pick=args.pick,
                                        epochs=args.epoch,
                                        snapshot_dirs=[Path(d) for d in (args.snapshot_dir or [])] + _snapshot_dirs(cfg),
                                        folders=chosen.runs_folders(cfg, lay.persist_dir))
            cmd_evaluate(cfg, args.models, resume=bool(args.resume), weights=weights)
        elif args.command == "snapshots":
            cmd_snapshots(cfg, args, resume=bool(args.resume))
        else:                                   # run / smoke
            pipe, ctx = _context(cfg)
            cmd_train(cfg, args.models, ctx, only_missing=args.command == "run")
            store, ctx = cmd_evaluate(cfg, args.models, pipe, ctx, resume=bool(args.resume))
            if args.command == "smoke":
                ok = not ctx.errors
                progress.stop("done" if ok else "failed")
                print(("SMOKE TEST PASSED" if ok else "SMOKE TEST FAILED")
                      + f" - {len(store.records)} records in {lay.run_dir}/")
                return 0 if ok else 1
    except Interrupted as e:
        # SIGTERM, which on PBS means the walltime ran out. Everything finished so far is
        # already on disk; say where, and exit non-zero so `depend=afterok` does not continue.
        log.warning(f"{e}. Finished work is in {lay.persist_dir or lay.run_dir}; "
                    f"re-submit with --resume to carry on from here.")
        progress.stop("interrupted", failure=str(e))
        return 143
    except BaseException as e:                                          # noqa: BLE001
        progress.stop("failed", failure=repr(e))
        log.error(f"run failed; finished work is in {lay.persist_dir or lay.run_dir} "
                  f"(re-submit with --resume to keep it)")
        raise
    progress.stop("done")
    log.info(f"run {lay.run_id} complete -> {lay.persist_dir or lay.output_dir}")
    return 0


def _install_signal_handlers():
    """Turn SIGTERM/SIGINT into an ordinary exception, so the `except` clauses above run.

    PBS sends SIGTERM before SIGKILL when the walltime expires. Without this the process dies
    where it stands, the progress file is left saying "running" for ever, and no summary is
    written - even though the per-task results and per-epoch checkpoints are safely on disk.
    """
    def handler(signum, _frame):
        raise Interrupted(f"received {signal.Signals(signum).name}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):           # not on the main thread; nothing we can do
            pass


def run_kind(run_dir) -> str:
    """The command part of a run id (<date>-<time>-<job>-<kind>): evaluate, snapshots, test-A, chosen..."""
    parts = Path(run_dir).name.split("-", 3)
    return parts[3] if len(parts) == 4 else Path(run_dir).name


def resumable_runs(previous, command: str, label: str) -> list:
    """The earlier runs `--resume latest` may continue: never a run of another kind - a snapshot
    sweep continues its own runs, a test set its own, an evaluation of chosen epochs its own, an
    ordinary evaluation none of those."""
    if command == "snapshots" or label.startswith(("test-", "chosen")):
        return [d for d in previous if run_kind(d) == label]
    return [d for d in previous if run_kind(d) != "snapshots" and not run_kind(d).startswith(("test-", "chosen"))]


def _setup_layout(cfg, args, rep):
    """Decide where this run writes, and make a resumed run reuse the earlier directory."""
    from . import layout
    resume_dir = None
    label = _run_label(args)
    if args.resume:
        probe = layout.from_config(cfg, label, run_id=rep.run_id if rep.active else None,
                                   persist_dir=args.persist_dir)
        if args.resume is not True and str(args.resume) != "latest":
            resume_dir = probe.output_dir / layout.RUNS / str(args.resume)
            if not resume_dir.is_dir():
                raise SystemExit(f"--resume {args.resume}: no such run directory {resume_dir}")
        else:
            previous = resumable_runs(probe.previous_runs(), args.command, label)
            resume_dir = previous[-1] if previous else None
            if resume_dir is None:
                log.info("--resume: no previous run found, starting a fresh one")
    lay = layout.from_config(cfg, label, run_id=rep.run_id if rep.active else None,
                             persist_dir=args.persist_dir, resume_dir=resume_dir)
    layout.activate(lay).create()
    lay.restore_checkpoints()                  # reuse weights an earlier job already mirrored home
    if resume_dir is not None:
        lay.restore_run()                      # the earlier attempt may only survive in persist_dir
    return lay


def _load_cfg(args, ap):
    """Build the configuration dictionary, applying the command-line overrides."""
    if args.command == "smoke":
        from .config import apply_defaults
        cfg = apply_defaults(json.loads(json.dumps(SMOKE)))
    else:
        if not args.config:
            ap.error("--config is required")
        from .config import load_config
        cfg = load_config(args.config)
    if (args.from_sweep or args.epoch) and args.command != "evaluate":
        ap.error("--from-sweep / --epoch are for `mobeval evaluate`")
    if args.pick != "overall" and not args.from_sweep:
        ap.error("--pick needs --from-sweep")
    if args.tasks is not None and args.command not in ("evaluate", "snapshots"):
        ap.error("--tasks is for `mobeval evaluate` and `mobeval snapshots`")
    if args.tasks is not None and args.command == "evaluate":
        from .tasks import TASK_NAMES
        unknown = sorted(set(args.tasks) - set(TASK_NAMES))
        if unknown or not args.tasks:
            ap.error(f"--tasks: unknown or no tasks {unknown}; known: {' '.join(TASK_NAMES)}")
        cfg.setdefault("eval", {})["tasks"] = list(dict.fromkeys(args.tasks))
    if getattr(args, "test_path", None):
        if args.command != "evaluate":
            ap.error("--test-path is for `mobeval evaluate` (models are trained on the config's own data)")
        _apply_test_set(cfg, args.test_path, args.test_name, args.train_eval)
    if args.out:
        cfg["output_dir"] = args.out
    if args.device:
        for m in cfg["models"]:
            if "train" in m:
                m["train"]["device"] = args.device
            m.setdefault("adapter", {})["device"] = args.device
    return cfg


if __name__ == "__main__":
    sys.exit(main())
