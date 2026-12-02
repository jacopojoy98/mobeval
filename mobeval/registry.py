"""Model registry: build, train and load adapters from plain dictionaries (config files)."""
from __future__ import annotations

import contextlib
import logging
import time
from pathlib import Path
from typing import Dict, Optional

log = logging.getLogger("mobeval.registry")


def _unitraj():
    from .adapters.unitraj import UniTrajAdapter
    return UniTrajAdapter


def _trajgpt():
    from .adapters.trajgpt import TrajGPTAdapter
    return TrajGPTAdapter


def _clip():
    from .adapters.clip_mobility import CLIPMobilityAdapter
    return CLIPMobilityAdapter


def _transfertraj():
    from .adapters.transfertraj import TransferTrajAdapter
    return TransferTrajAdapter


def _omnitraj():
    from .adapters.omnitraj import OmniTrajAdapter
    return OmniTrajAdapter


def _kinematic():
    from .adapters.reference import KinematicReference
    return KinematicReference


def _weak():
    from .adapters.reference import WeakReference
    return WeakReference


MODEL_TYPES = {"unitraj": _unitraj, "trajgpt": _trajgpt, "clip_mobility": _clip, "transfertraj": _transfertraj,
               "omnitraj": _omnitraj, "kinematic_ref": _kinematic, "weak_ref": _weak}
TRAIN_METHOD = {"unitraj": "pretrain", "trajgpt": "train", "clip_mobility": "pretrain", "transfertraj": "pretrain",
                "omnitraj": "pretrain"}


class ProvenanceError(RuntimeError):
    pass


def checkpoint_path(spec: dict, output_dir) -> Path:
    """Where this model's weights live. An explicit `checkpoint:` in the config always wins;
    otherwise it is the run layout's shared checkpoint directory, which deliberately does NOT
    vary per run so a second job reuses the first job's training."""
    if spec.get("checkpoint"):
        return Path(spec["checkpoint"])
    from . import layout
    lay = layout.get()
    if lay is not None and Path(lay.output_dir) == Path(output_dir):
        return lay.checkpoint(spec["name"])
    return Path(output_dir) / "checkpoints" / f"{spec['name']}.pt"


def train_model(spec: dict, ctx, output_dir) -> Path:
    """Train (or fine-tune, with train.init_from) the model described by `spec` on ctx's train split."""
    mtype = spec["type"]
    if mtype not in TRAIN_METHOD:
        raise ValueError(f"model type '{mtype}' has no training routine")
    cls = MODEL_TYPES[mtype]()
    from . import recipes
    spec, recipe_record = recipes.apply(spec)
    if recipe_record:
        recipe_record["eval_differences"] = recipes.check_eval(spec["name"], mtype, spec["recipe"], ctx.cfg)
    tr = dict(spec.get("train", {}))
    out = Path(tr.pop("out", None) or checkpoint_path(spec, output_dir))
    kwargs = dict(tr.pop("options", {}))
    if "arch" in spec:
        kwargs["arch"] = spec["arch"]
    init_from = tr.pop("init_from", None)
    continuing = bool(tr.pop("resume", False)) and bool(init_from)
    tr.pop("continue", None)                   # decided by `mobeval train` (cli._resume_training)
    extending = bool(tr.pop("extend", False)) and bool(init_from) and not continuing
    if isinstance(init_from, str) and init_from.startswith("model:"):
        # another model of this config, e.g. a fine-tuning run starting from the pre-trained model:
        # resolved to wherever that model's checkpoint lives in THIS run (also inside a PBS job,
        # where output_dir is rewritten to scratch)
        base = init_from.split(":", 1)[1]
        init_from = str(checkpoint_path({"name": base}, output_dir))
        if not Path(init_from).exists():
            raise FileNotFoundError(f"{spec['name']}: init_from model '{base}' has no checkpoint at {init_from}; "
                                    f"list '{base}' before '{spec['name']}' in the config so it is trained first")
    if init_from:
        kwargs["init_from"] = init_from
    from . import progress
    rep, t0 = progress.get(), time.time()
    log.info(f"training {spec['name']} ({mtype}) -> {out}")
    rep.set_phase(f"training {spec['name']}")
    rep.model(spec["name"], state="training", detail="starting")
    rep.event("train_start", model=spec["name"], model_type=mtype, epochs=tr.get("epochs"),
              message=f"training {spec['name']} ({mtype})")
    ctx.active_recipe = recipe_record or None          # stored in the checkpoint's provenance
    if continuing:
        from .nn.common import resuming
        carry_on = resuming(init_from)
    elif extending:
        # a finished training carried on: init_from is its last-epoch snapshot; the checkpoint at
        # `out` holds the weights it kept, which stay the best until the continued run beats them
        from .nn.common import extending as carry_on_from, keep_as_snapshot
        kept = out if out.exists() and tr.get("restore_best", True) else None
        if kept is not None:
            root = out.parent.parent if out.parent.name == "checkpoints" else out.parent
            kept_copy = keep_as_snapshot(out, root / "snapshots" / out.stem)
            if kept_copy:
                log.info(f"{spec['name']}: the weights it kept are also in {kept_copy}, "
                         f"so they stay available whatever the continued training keeps")
        carry_on = carry_on_from(init_from, kept)
    else:
        carry_on = contextlib.nullcontext()
    try:
        with rep.scoped(spec["name"]), carry_on:
            getattr(cls, TRAIN_METHOD[mtype])(ctx, train=tr, out=str(out), **kwargs, **spec.get("adapter", {}))
    except progress.Interrupted:
        # Not a failure: the best epoch reached is already saved (and mirrored), and a resumed
        # run continues from it because that checkpoint is marked incomplete.
        rep.model(spec["name"], state="interrupted",
                  detail="stopped mid-training; re-run with --resume to continue from the best epoch")
        rep.event("train_interrupted", model=spec["name"], seconds=time.time() - t0,
                  message=f"{spec['name']}: interrupted after {time.time() - t0:.0f}s, best epoch kept")
        raise
    except Exception as e:                                             # noqa: BLE001
        ctx.active_recipe = None
        rep.model(spec["name"], state="failed", detail=repr(e)[:80])
        rep.error(f"training {spec['name']} failed: {e!r}", model=spec["name"])
        raise
    ctx.active_recipe = None
    # The checkpoint was already mirrored after every improving epoch; mirror once more so the
    # durable copy is the final one (best weights + full history) the moment training ends,
    # rather than whenever the job gets around to staging out.
    from . import layout
    kept = layout.mirror(out)
    layout.mirror(out.with_suffix(".json"))
    rep.model(spec["name"], state="trained", train_seconds=time.time() - t0, detail=f"-> {out.name}")
    rep.event("train_end", model=spec["name"], seconds=time.time() - t0, checkpoint=str(kept or out),
              message=f"{spec['name']}: trained in {time.time() - t0:.0f}s -> {kept or out}")
    if kept:
        log.info(f"{spec['name']}: checkpoint kept at {kept}")
    rep.step_done()
    return out


def load_model(spec: dict, ctx=None, output_dir=".", check_provenance: str = "error"):
    """Instantiate an adapter. Torch models load `checkpoint` (default <output>/checkpoints/<name>.pt).
    check_provenance: 'error' | 'warn' | 'off' - compare the checkpoint's train-split fingerprint with ctx."""
    mtype = spec["type"]
    cls = MODEL_TYPES[mtype]()
    common = {k: spec[k] for k in ("run_tag",) if k in spec}
    if mtype not in TRAIN_METHOD:                                   # reference models: no weights
        ad = cls(**{k: v for k, v in spec.get("adapter", {}).items() if k != "device"})
    else:
        path = checkpoint_path(spec, output_dir)
        if not path.exists():
            raise FileNotFoundError(f"{spec['name']}: checkpoint {path} not found - run `mobeval train` first")
        ad = cls.from_checkpoint(str(path), **spec.get("adapter", {}), **common)
        prov = getattr(ad, "provenance", {}) or {}
        fp = prov.get("train_fingerprint")
        if ctx is not None and check_provenance != "off" and not spec.get("external_pretraining", False):
            if fp is None:
                msg = (f"{spec['name']}: checkpoint has no split fingerprint (trained outside mobeval?). Make sure its "
                       f"training data does not overlap the test split, then set external_pretraining: true.")
            elif fp == ctx.fingerprint:
                msg = None
            elif prov.get("train_split_fingerprint") == ctx.train_fingerprint:
                # same training data; another test set (the loader has already checked that no test
                # trajectory is also a training one)
                msg = None
            elif fp in ctx.reference_fingerprints():
                # a checkpoint from before train_split_fingerprint: it matches this context with the
                # original test split, i.e. the training data are the same
                log.info(f"{spec['name']}: trained on the same data, next to the original test set; scoring "
                         f"test set {ctx.test_set}")
                msg = None
            else:
                msg = (f"{spec['name']}: checkpoint was trained on a different split ({fp} != {ctx.fingerprint}); "
                       f"its training data may overlap this test set.")
            if msg:
                if check_provenance == "error":
                    raise ProvenanceError(msg)
                log.warning(msg + " Evaluating it anyway (check_provenance: warn; set it to error to stop).")
    ad.name = spec.get("name", ad.name)
    if "run_tag" in spec:
        ad.run_tag = spec["run_tag"]
    return ad
