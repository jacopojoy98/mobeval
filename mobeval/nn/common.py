"""Training utilities shared by all model adapters: device/seed handling, a generic
early-stopping fit loop, checkpoint I/O and small task heads for frozen encoders."""
from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional

from .. import progress

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger("mobeval.train")
CHECKPOINT_FORMAT = "mobeval-checkpoint-v1"


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 0.01
    patience: int = 8                      # early stopping on validation loss (epochs)
    grad_clip: float = 1.0                 # 0 / None: no clipping
    optimizer: str = "adamw"               # adamw | adam (L2-coupled weight decay, as torch.optim.Adam) | adafactor
    scheduler: str = "plateau"             # plateau | step | cosine | none
    cosine_eta_min: float = 0.0            # CosineAnnealingLR over `epochs` (scheduler: cosine)
    step_size: int = 5                     # StepLR (scheduler: step)
    step_gamma: float = 0.5
    restore_best: bool = True              # False: keep the last epoch's weights (original TransferTraj)
    drop_last: bool = True                 # drop the last incomplete training batch (the originals keep it)
    plateau_factor: float = 0.5
    plateau_patience: Optional[int] = None # default: max(1, patience // 3)
    max_steps_per_epoch: Optional[int] = None
    device: str = "auto"
    seed: int = 0
    log_every: int = 50
    amp: bool = False                      # mixed precision on CUDA GPUs: float16 with loss scaling before
                                           # Ampere (V100), bfloat16 from Ampere on; weights stay float32
    save_train_state: bool = True          # interim checkpoints also hold optimizer, schedule and data
                                           # order, so a resumed job continues the run exactly
    save_every: int = 0                    # also keep the weights of every N-th epoch, as they are at that
                                           # epoch: <output>/snapshots/<model>/epoch_0010.pt (0: off)
    train_eval_samples: int = 2048         # recorded runs (see fit's log_to): every epoch, also the loss on
                                           # this many training samples (whole batches) measured like the
                                           # validation loss - eval mode, fixed batches. 0: off

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "TrainConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown TrainConfig keys: {sorted(unknown)}")
        return cls(**d)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def minibatches(n: int, batch_size: int, shuffle: bool, rng: Optional[np.random.Generator] = None,
                drop_last: bool = False) -> Iterator[np.ndarray]:
    idx = (rng or np.random.default_rng()).permutation(n) if shuffle else np.arange(n)
    stop = n - (n % batch_size) if drop_last and n >= batch_size else n
    for s in range(0, stop, batch_size):
        yield idx[s:s + batch_size]


def make_optimizer(params, cfg: TrainConfig):
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adafactor":
        # torch's defaults (lr 1e-2, relative-step decay), as TrajGPT's HEAD calls Adafactor(params)
        # without arguments; `lr` is ignored so the default recipe cannot silently override it.
        return torch.optim.Adafactor(params)
    raise ValueError("optimizer must be 'adamw', 'adam' or 'adafactor'")


# Set while `fit` runs: the optimiser/schedule state written into interim checkpoints.
_LIVE_STATE: Optional[Callable[[], dict]] = None
# Set by `resuming(path)`: the next `fit` continues the run stored in that checkpoint.
_RESUME_FROM: Optional[str] = None
# Set by `extending(last, kept)`: the next `fit` carries a FINISHED run on for more epochs.
_EXTEND_FROM: Optional[tuple] = None
# Set by `fit` just before it saves the last epoch's snapshot: that save also keeps the train state.
_STATE_IN_SNAPSHOT = False


@contextlib.contextmanager
def resuming(path):
    """Within this block, the (first) `fit` continues the interrupted run whose interim checkpoint
    is `path`: epoch count, learning-rate schedule, early-stopping state and history carry on,
    and the optimizer state and data order too when the checkpoint holds them. The weights
    themselves are loaded by the adapter (init_from), as before."""
    global _RESUME_FROM
    _RESUME_FROM = str(path) if path else None
    try:
        yield
    finally:
        _RESUME_FROM = None


@contextlib.contextmanager
def extending(last, kept=None):
    """Within this block, the (first) `fit` carries on a training that FINISHED, up to the epochs of
    the current config (`train: {continue: true}`).

    `last` is the snapshot of its last epoch (train.save_every), whose weights the adapter loads
    (init_from): the run goes on from where it stopped - epoch count, history, learning-rate
    schedule (replayed with the current config) - and with the optimizer state and data order when
    the snapshot holds them (the last-epoch snapshot does, from this version on). `kept` is the
    checkpoint the training kept (the lowest validation loss): its weights stay the best until an
    epoch of the continued run beats them, exactly as if the run had been set up longer from the
    start."""
    global _EXTEND_FROM
    _EXTEND_FROM = (str(last), str(kept) if kept else None)
    try:
        yield
    finally:
        _EXTEND_FROM = None


def _kept_weights(kept_path, history: List[dict], best: float) -> dict:
    """The state dict of the checkpoint a finished training kept, checked against the history the
    continued run starts from: its epoch must be in that history, with the best validation loss."""
    ck = torch.load(kept_path, map_location="cpu", weights_only=False)
    kh = [h for h in (ck.get("history") or []) if h.get("val_loss") is not None]
    if not kh:
        raise ValueError(f"{kept_path}: the kept checkpoint has no training history to continue from")
    ke = int(min(kh, key=lambda h: float(h["val_loss"]))["epoch"])
    at = [h for h in history if int(h["epoch"]) == ke]
    if not at or abs(float(at[0]["val_loss"]) - best) > 1e-9 * max(1.0, abs(best)):
        raise ValueError(
            f"the kept weights ({kept_path}, epoch {ke}) are newer than the snapshot the training would "
            f"continue from (epoch {int(history[-1]['epoch'])}); continue from a snapshot at or after epoch {ke}")
    return ck["state_dict"]


def _amp_context(cfg: TrainConfig, model: nn.Module):
    """(autocast context factory, GradScaler or None) for `cfg.amp`, or (None, None)."""
    if not cfg.amp:
        return None, None
    try:
        dev = next(model.parameters()).device
    except StopIteration:
        return None, None
    if dev.type != "cuda":
        log.info(f"amp: mixed precision is for GPUs; training on {dev.type} in float32")
        return None, None
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
    scaler = None
    if dtype == torch.float16:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):                         # torch < 2.3
            scaler = torch.cuda.amp.GradScaler()
    log.info(f"mixed precision: {str(dtype).replace('torch.', '')} on {dev}"
             + (" with loss scaling" if scaler is not None else ""))
    return (lambda: torch.autocast(dev.type, dtype=dtype)), scaler


# ------------------------------------------------------------------ what fit records per epoch
# Set while `fit` evaluates one batch: the named terms of that batch's loss (see report_loss_parts).
_PARTS: Optional[dict] = None
# True while `fit` computes a loss only to monitor it (validation, or the training sample in eval mode).
_EVALUATING = False


def report_loss_parts(**parts):
    """Called from inside a loss function: the named terms its loss is made of, as scalars (tensors
    are detached; None or empty ones are skipped). `fit` averages each term over the epoch's
    training batches, validation batches and training sample, and records them next to the total
    as `train_loss:<name>`, `val_loss:<name>`, `train_eval_loss:<name>`, so a curve shows which
    part is learning and which is not. Report each term as it enters the loss, before any weight.
    Outside `fit` this does nothing, and it never changes the loss."""
    if _PARTS is None:
        return
    for name, v in parts.items():
        if v is None:
            continue
        if torch.is_tensor(v):
            if v.numel() == 0:
                continue
            v = v.detach().float().mean()
        _PARTS[str(name)] = v


def evaluating() -> bool:
    """True while `fit` computes a loss to monitor it: the validation loss, and the training loss
    measured the same way (TrainConfig.train_eval_samples). A loss function that draws random masks,
    orders or augmentations from its own generator during training should then build the batch
    deterministically, as for validation, whichever split it reads:

        stochastic = training and not evaluating()

    Otherwise the extra pass would use up draws of the training stream and change the training."""
    return _EVALUATING


@contextlib.contextmanager
def _monitoring():
    global _EVALUATING
    prev, _EVALUATING = _EVALUATING, True
    try:
        yield
    finally:
        _EVALUATING = prev


@contextlib.contextmanager
def _collect_parts(sink: list):
    global _PARTS
    prev, _PARTS = _PARTS, {}
    try:
        yield
    finally:
        if _PARTS:
            sink.append(_PARTS)
        _PARTS = prev


@contextlib.contextmanager
def _rng_preserved():
    """Global random states (python, numpy, torch, CUDA) as they were before the block."""
    import random
    py, npg, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(npg)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def _mean_parts(rows: List[dict]) -> Dict[str, float]:
    """Per term: the mean over the batches that reported it (one device sync per term)."""
    out = {}
    for name in dict.fromkeys(k for r in rows for k in r):
        vals = [r[name] for r in rows if name in r]
        tens = [v for v in vals if torch.is_tensor(v)]
        total = sum(float(v) for v in vals if not torch.is_tensor(v))
        if tens:
            total += float(torch.stack([t.to(tens[0].device) for t in tens]).sum())
        out[name] = total / len(vals)
    return out


def _grad_norm(parameters) -> Optional[torch.Tensor]:
    """Total 2-norm of the gradients, as clip_grad_norm_ reports it (read only)."""
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return None
    dev = grads[0].device
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g, dtype=torch.float32).to(dev)
                                                 for g in grads]))


def _train_eval_batches(n_train: int, batch_size: int, n_samples: int, seed: int) -> List[np.ndarray]:
    """Fixed batches of training samples for the train-eval loss, composed like the validation
    batches: consecutive samples in split order, whole batches, the batches themselves spread at
    random over the split. Composition matters for contrastive losses, whose value depends on the
    other samples in the batch (neighbours in split order are often the same user's trips)."""
    if not n_samples or n_train <= 0:
        return []
    bs = max(1, int(batch_size))
    if n_train <= bs:
        return [np.arange(n_train)]
    chunks = n_train // bs
    k = min(chunks, math.ceil(n_samples / bs))
    pick = np.sort(np.random.default_rng([int(seed), 0x7E]).choice(chunks, k, replace=False))
    return [np.arange(c * bs, (c + 1) * bs) for c in pick]


def loss_log_path(checkpoint) -> Path:
    """<checkpoint stem>.losses.csv next to the checkpoint (a .csv path is used as it is)."""
    p = Path(checkpoint)
    return p if p.suffix == ".csv" else p.with_name(p.stem + ".losses.csv")


LOSS_LOG_FIRST = ["epoch", "train_loss", "train_eval_loss", "val_loss", "best_val_loss", "improved",
                  "lr", "grad_norm", "grad_norm_max", "seconds"]


def loss_log_columns(history: List[dict]) -> List[str]:
    keys = list(dict.fromkeys(k for h in history for k in h))
    first = [k for k in LOSS_LOG_FIRST if k in keys]
    parts = list(dict.fromkeys(k.split(":", 1)[1] for k in keys if ":" in k))
    split_order = ("train_loss", "train_eval_loss", "val_loss")
    part_cols = [f"{s}:{p}" for p in parts for s in split_order if f"{s}:{p}" in keys]
    return first + part_cols + [k for k in keys if k not in first and k not in part_cols]


def write_loss_log(path, history: List[dict]):
    """The whole history as a CSV, one row per epoch; written atomically, then mirrored to
    durable storage like the checkpoint. Rewritten every epoch, so it is current while a job runs."""
    import csv
    from .. import layout
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = loss_log_columns(history)

    def cell(v):
        if v is None:
            return ""
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else f"{float(v):.6g}"
        return v

    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for h in history:
            w.writerow([cell(h.get(c)) for c in cols])
    os.replace(tmp, path)
    layout.mirror(path)


def _replay(history: List[dict], sched) -> tuple:
    """Best validation loss and epochs-without-improvement after `history`, stepping `sched` through
    it exactly as the original run did (so the learning rate is where that run left it)."""
    best, bad = math.inf, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)                # "scheduler.step() before optimizer.step()"
        for h in history:
            vl = float(h["val_loss"])
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sched.step(vl)
            elif sched is not None:
                sched.step()
            if vl < best - 1e-6:
                best, bad = vl, 0
            else:
                bad += 1
    return best, bad


def fit(model: nn.Module, n_train: int, n_val: int, loss_fn: Callable[[np.ndarray, bool], torch.Tensor],
        cfg: TrainConfig, params: Optional[Iterable] = None, drop_last: bool = True,
        on_best: Optional[Callable[[List[dict]], None]] = None,
        on_epoch: Optional[Callable[[List[dict]], None]] = None, log_to=None) -> List[dict]:
    """Generic loop. `loss_fn(indices, train)` builds the batch for those sample indices
    and returns a scalar loss. Restores the best validation state at the end.

    `on_best(history)` is called every time validation improves, with the model's weights
    already at that best state. Adapters pass a checkpoint saver, so a run that is killed
    at epoch 40 of 100 still leaves the best-so-far model on disk instead of nothing.
    `on_epoch(history)` is called after every epoch (before `on_best`); it may add fields to
    history[-1], which are then saved with the checkpoint.
    With TrainConfig.save_every = N, `on_best.snapshot(history, epoch)` (when the saver has one,
    as TorchAdapter.epoch_checkpointer's does) is also called every N epochs, with the weights of
    that epoch, whether or not it improved.

    Every epoch's history entry holds the mean training loss (over the epoch's steps, in train
    mode), the validation loss, the learning rate, the gradient norm before clipping (mean and
    max over the steps) and the terms the loss function reports (`report_loss_parts`).
    `log_to` (the checkpoint path) records the run: the history is written to
    <checkpoint>.losses.csv after every epoch (`loss_log_path`), and the loss on a fixed sample
    of the training data is measured the way the validation loss is (`train_eval_loss`, see
    TrainConfig.train_eval_samples and `evaluating`) - the number to compare with the
    validation loss. That extra pass leaves the training itself unchanged.

    Inside `resuming(path)` the loop continues the run stored in that checkpoint instead of
    starting at epoch 1 (see `resuming`); inside `extending(last, kept)` it carries a finished run
    on to cfg.epochs (see `extending`). With save_every, the last epoch's weights are always kept
    as a snapshot (with the optimizer state), whether or not the epoch is a multiple of N, so a
    finished training can be continued later.
    """
    global _LIVE_STATE, _RESUME_FROM, _EXTEND_FROM
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    opt = make_optimizer(params if params is not None else model.parameters(), cfg)
    if cfg.scheduler == "plateau":
        pp = cfg.plateau_patience if cfg.plateau_patience is not None else max(1, cfg.patience // 3)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=cfg.plateau_factor, patience=pp)
    elif cfg.scheduler == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg.step_size, gamma=cfg.step_gamma)
    elif cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.cosine_eta_min)
    elif cfg.scheduler == "none":
        sched = None
    else:
        raise ValueError("scheduler must be 'plateau', 'step', 'cosine' or 'none'")
    autocast, scaler = _amp_context(cfg, model)
    amp = autocast if autocast is not None else contextlib.nullcontext
    best, best_state, bad, history, start = math.inf, None, 0, [], 1
    resume_from, _RESUME_FROM = _RESUME_FROM, None                 # only the first fit of a resumed training
    extend_from, _EXTEND_FROM = _EXTEND_FROM, None                 # ... or of a continued one
    if extend_from and not resume_from:
        resume_from = extend_from[0]
    else:
        extend_from = None
    if extend_from:
        ck = torch.load(resume_from, map_location="cpu", weights_only=False)
        if not ck.get("history"):
            raise ValueError(f"{resume_from} has no training history: it cannot be continued")
    if resume_from:
        ck = ck if extend_from else torch.load(resume_from, map_location="cpu", weights_only=False)
        history = [dict(h) for h in (ck.get("history") or [])]
        state = ck.get("train_state") or {}
        if history:
            start = int(history[-1]["epoch"]) + 1
            best, bad = _replay(history, sched)
            how = "learning-rate schedule replayed"
            if state.get("epoch") == history[-1]["epoch"]:
                if state.get("optimizer") is not None:
                    lrs = [g["lr"] for g in opt.param_groups]
                    try:
                        opt.load_state_dict(state["optimizer"])
                        how += ", optimizer state restored"
                    except (ValueError, KeyError, RuntimeError) as e:   # e.g. another optimizer in the config
                        how += f", optimizer starts afresh ({e})"
                    for g, lr in zip(opt.param_groups, lrs):        # the schedule of THIS config (epochs may
                        g["lr"] = lr                                 # have changed) decides the learning rate
                if scaler is not None and state.get("scaler"):
                    scaler.load_state_dict(state["scaler"])
                if state.get("rng") is not None:
                    rng.bit_generator.state = state["rng"]
                    how += ", data order continued"
                if state.get("torch_rng") is not None:                  # dropout continues its stream too
                    torch.set_rng_state(state["torch_rng"])
                if state.get("cuda_rng") is not None and torch.cuda.is_available():
                    try:
                        torch.cuda.set_rng_state_all(state["cuda_rng"])
                    except (RuntimeError, IndexError):                  # another number of GPUs
                        pass
            else:
                rng = np.random.default_rng([cfg.seed, start])
                how += ("; the optimizer starts afresh (its moments were not saved in this checkpoint, "
                        "written by an older mobeval) - they re-adapt within a few hundred steps")
            if extend_from:
                # the weights loaded are the LAST epoch's; the best ones are those the training kept
                best_state = (_kept_weights(extend_from[1], history, best) if extend_from[1]
                              else copy.deepcopy(model.state_dict()))
                if not extend_from[1]:                             # nothing kept: selection restarts here
                    best, bad = float(history[-1]["val_loss"]), 0
                lr_now, lr_was = opt.param_groups[0].get("lr"), history[-1].get("lr")
                lr_text = (f"; learning rate {lr_now:.3g}" if lr_now is not None else "") + (
                    f" (epoch {start - 1} ran at {float(lr_was):.3g})" if lr_was is not None else "")
                if cfg.epochs < start:
                    log.warning(f"nothing to continue: the training already ran {start - 1} epochs "
                                f"and train.epochs is {cfg.epochs}")
                log.info(f"continuing the finished training at epoch {start} of {cfg.epochs} from the "
                         f"epoch-{start - 1} weights (the kept ones, val {best:.4f}, stay the best until an "
                         f"epoch beats them; {how}{lr_text})")
            else:
                best_state = copy.deepcopy(model.state_dict())      # the weights loaded ARE the best so far
                log.info(f"continuing the interrupted training at epoch {start} of {cfg.epochs} "
                         f"(best val {best:.4f}; {how})")
    log_path = loss_log_path(log_to) if log_to else None
    te_batches = (_train_eval_batches(n_train, cfg.batch_size, cfg.train_eval_samples, cfg.seed)
                  if log_path is not None else [])
    log_failed = False
    if log_path is not None:
        log.info(f"training log: {log_path} (every epoch"
                 + (f"; training loss also measured like validation on {sum(map(len, te_batches)):,} samples)"
                    if te_batches else ")"))
    rep = progress.get()
    who = getattr(rep, "scope", None) or "model"
    rep.model(who, state="training", detail=f"epoch {start - 1}/{cfg.epochs}")
    epoch = start - 1

    def train_state():
        return {"epoch": epoch, "epochs": cfg.epochs, "best": best, "bad": bad, "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None, "rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

    _LIVE_STATE = train_state if cfg.save_train_state else None
    snapshot = getattr(on_best, "snapshot", None)

    def keep_snapshot(final: bool):
        """The live weights of this epoch (not the best) in snapshots/; the last epoch's also keeps
        the optimizer state and data order, for a later `train: {continue: true}`."""
        global _STATE_IN_SNAPSHOT
        _STATE_IN_SNAPSHOT = bool(final and cfg.save_train_state)
        try:
            where = snapshot(history, epoch)
        except Exception as e:                                      # noqa: BLE001
            log.warning(f"could not save the epoch-{epoch} snapshot: {e!r}")
        else:
            rep.event("snapshot", model=who, epoch=epoch, path=str(where),
                      message=f"{who}: kept the epoch-{epoch} weights in {where}")
        finally:
            _STATE_IN_SNAPSHOT = False

    try:
        for epoch in range(start, cfg.epochs + 1):
            model.train()
            t0, tr_losses, tr_parts, norms = time.time(), [], [], []
            lr = opt.param_groups[0].get("lr")                             # this epoch's (the schedule steps after it)
            for step, idx in enumerate(minibatches(n_train, cfg.batch_size, True, rng,
                                                   drop_last and cfg.drop_last and n_train > cfg.batch_size)):
                if cfg.max_steps_per_epoch and step >= cfg.max_steps_per_epoch:
                    break
                with amp(), _collect_parts(tr_parts):
                    loss = loss_fn(idx, True)
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"non-finite training loss at epoch {epoch}, step {step}. Common causes: extreme or invalid input "
                        f"values (clean the GPS data, see mobeval.data.clean_points), or a learning rate that is too high "
                        f"(current {opt.param_groups[0]['lr']:.2e})"
                        + (". Mixed precision is on (amp): try again without it." if autocast is not None else "."))
                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)                 # what scaler.step would do anyway; the norm is then real
                    gn = (torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip) if cfg.grad_clip
                          else _grad_norm(model.parameters()))
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    gn = (torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip) if cfg.grad_clip
                          else _grad_norm(model.parameters()))
                    opt.step()
                if gn is not None:
                    norms.append(gn.detach())
                tr_losses.append(loss.item())
                if cfg.log_every and step % cfg.log_every == 0:
                    log.debug(f"epoch {epoch} step {step} loss {loss.item():.4f}")
            model.eval()
            va, va_parts, te, te_parts = [], [], [], []
            with torch.no_grad(), amp(), _monitoring():
                for idx in (minibatches(n_val, cfg.batch_size, False) if n_val else []):
                    with _collect_parts(va_parts):
                        va.append(loss_fn(idx, False).item())
                if te_batches:
                    # the same batches every epoch, built as validation batches are; the random
                    # states are put back, so the training that follows is the one without this pass
                    with _rng_preserved():
                        for idx in te_batches:
                            with _collect_parts(te_parts):
                                te.append(loss_fn(idx, True).item())
            tr, vl = float(np.mean(tr_losses)), (float(np.mean(va)) if va else float(np.mean(tr_losses)))
            if not np.isfinite(vl):
                bad_batches = int(np.sum(~np.isfinite(va))) if va else 0
                raise FloatingPointError(
                    f"non-finite validation loss at epoch {epoch} ({bad_batches}/{len(va)} batches). Early stopping "
                    "cannot work with NaN; check the validation inputs for NaN/inf or extreme values.")
            improved = vl < best - 1e-6
            entry = {"epoch": epoch, "train_loss": tr, "val_loss": vl, "seconds": time.time() - t0}
            if te:
                entry["train_eval_loss"] = float(np.mean(te))
            entry.update(best_val_loss=min(best, vl), improved=bool(improved))
            if lr is not None:
                entry["lr"] = float(lr)
            if norms:
                g = torch.stack([n.to(norms[0].device).float() for n in norms])
                g = g[torch.isfinite(g)]                    # loss-scaling overflow steps are skipped anyway
                if g.numel():
                    entry.update(grad_norm=float(g.mean()), grad_norm_max=float(g.max()))
            for split, rows in (("train_loss", tr_parts), ("train_eval_loss", te_parts), ("val_loss", va_parts)):
                for name, v in _mean_parts(rows).items():
                    entry[f"{split}:{name}"] = v
            history.append(entry)
            if on_epoch is not None:
                on_epoch(history)
            if log_path is not None:
                try:
                    write_loss_log(log_path, history)
                except Exception as e:                                  # noqa: BLE001
                    if not log_failed:                                  # never let the log stop a training
                        log.warning(f"could not write the loss log {log_path}: {e!r}")
                    log_failed = True
            te_text = f"  train(eval) {entry['train_eval_loss']:.4f}" if "train_eval_loss" in entry else ""
            log.info(f"epoch {epoch:3d}  train {tr:.4f}{te_text}  val {vl:.4f}  ({time.time() - t0:.0f}s)")
            rep.model(who, state="training", epoch=epoch, epochs=cfg.epochs, train_loss=tr, val_loss=vl,
                      best_val=min(best, vl), detail=f"epoch {epoch}/{cfg.epochs}  val {vl:.4g}"
                                                     f"  best {min(best, vl):.4g}")
            extra = {k: float(f"{entry[k]:.6g}") for k in ("train_eval_loss", "lr", "grad_norm") if k in entry}
            rep.event("epoch", model=who, epoch=epoch, epochs=cfg.epochs, train_loss=float(f"{tr:.6g}"),
                      val_loss=float(f"{vl:.6g}"), improved=improved, seconds=round(time.time() - t0, 1), **extra)
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                sched.step(vl)
            elif sched is not None:
                sched.step()
            if cfg.save_every and snapshot is not None and (epoch % cfg.save_every == 0 or epoch == cfg.epochs):
                keep_snapshot(final=epoch == cfg.epochs)     # the last epoch always, so it can be continued
            if vl < best - 1e-6:
                best, bad, best_state = vl, 0, copy.deepcopy(model.state_dict())
                if on_best is not None:
                    # The live weights ARE the best weights at this instant, so the saver can just
                    # write model.state_dict(). Never let a failed save abort a good training run.
                    try:
                        on_best(history)
                    except Exception as e:                                  # noqa: BLE001
                        log.warning(f"could not save the epoch-{epoch} checkpoint: {e!r}")
                        rep.event("checkpoint_failed", model=who, epoch=epoch, error=repr(e))
                    else:
                        rep.event("checkpoint", model=who, epoch=epoch, val_loss=float(f"{vl:.6g}"),
                                  message=f"{who}: saved checkpoint at epoch {epoch} (val {vl:.4g})")
            else:
                bad += 1
                if bad >= cfg.patience:
                    log.info(f"early stopping at epoch {epoch} (best val {best:.4f})")
                    if cfg.save_every and snapshot is not None and epoch % cfg.save_every:
                        keep_snapshot(final=True)
                    rep.event("early_stop", model=who, epoch=epoch, best_val=best,
                              message=f"{who}: early stop at epoch {epoch} (best val {best:.4g})")
                    break
    finally:
        _LIVE_STATE = None
    if best_state is not None and cfg.restore_best:
        model.load_state_dict(best_state)
    model.eval()
    return history


# ------------------------------------------------------------------ checkpoints
def save_checkpoint(path, model: nn.Module, model_type: str, config: dict, meta: Optional[dict] = None,
                    history: Optional[list] = None, quiet: bool = False, complete: bool = True):
    """Write a checkpoint atomically, then mirror it to durable storage.

    Atomicity matters because this is now called after every improving epoch: a job killed
    part-way through `torch.save` must not be able to destroy the previous good checkpoint.
    We write to a temporary file in the same directory and rename, which is atomic on POSIX.
    """
    from .. import layout
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # `complete` marks the difference between "this is the best epoch so far" and "training
    # finished". A training job that is killed leaves complete=False, which tells a resumed run
    # to continue from these weights instead of accepting a half-trained model as final.
    blob = {"format": CHECKPOINT_FORMAT, "model_type": model_type, "config": config, "complete": complete,
            "meta": meta or {}, "history": history or [], "state_dict": model.state_dict()}
    if (not complete or _STATE_IN_SNAPSHOT) and _LIVE_STATE is not None:
        # An interim checkpoint written from inside `fit`: keep what a resumed job needs to carry
        # on exactly (optimizer moments, data order). Final checkpoints do not carry it; the
        # snapshot of the last epoch does, so a finished training can be continued exactly.
        try:
            blob["train_state"] = _LIVE_STATE()
        except Exception as e:                                      # noqa: BLE001
            log.debug(f"train state not saved: {e!r}")
    sidecar = {"model_type": model_type, "config": config, "complete": complete,
               "meta": meta or {}, "history": history or []}
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    torch.save(blob, tmp)
    os.replace(tmp, path)
    json_path = path.with_suffix(".json")
    tmp_json = json_path.with_suffix(f".json.tmp{os.getpid()}")
    tmp_json.write_text(json.dumps(sidecar, indent=2,
                                   default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    os.replace(tmp_json, json_path)
    kept = layout.mirror(path)
    layout.mirror(json_path)
    if not quiet:
        log.info(f"saved checkpoint -> {path}" + (f"  (kept in {kept.parent})" if kept else ""))


def checkpoint_status(path) -> str:
    """'missing' | 'partial' | 'complete', read from the sidecar so nothing has to be unpickled.

    'partial' means the last training of this model was interrupted: the weights are the best
    epoch it reached, and training should continue from them rather than be skipped.
    """
    path = Path(path)
    if not path.exists():
        return "missing"
    side = path.with_suffix(".json")
    if side.exists():
        try:
            return "complete" if json.loads(side.read_text()).get("complete", True) else "partial"
        except (OSError, json.JSONDecodeError):
            pass
    return "complete"                       # checkpoints from before this field existed


def keep_as_snapshot(checkpoint, snapshot_dir) -> Optional[Path]:
    """Copy the weights a finished training kept (its lowest validation loss) into snapshot_dir as
    epoch_NNNN.pt of their epoch, with the history up to that epoch - before a continued training
    replaces the checkpoint. Nothing is written when that snapshot exists already. -> its path."""
    from .. import layout
    checkpoint, snapshot_dir = Path(checkpoint), Path(snapshot_dir)
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hist = [dict(h) for h in (blob.get("history") or []) if h.get("val_loss") is not None]
    if not isinstance(blob, dict) or blob.get("format") != CHECKPOINT_FORMAT or not hist:
        return None
    ke = int(min(hist, key=lambda h: float(h["val_loss"]))["epoch"])
    path = snapshot_dir / f"epoch_{ke:04d}.pt"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {**blob, "complete": True, "history": [h for h in blob["history"] if int(h["epoch"]) <= ke]}
    blob.pop("train_state", None)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    torch.save(blob, tmp)
    os.replace(tmp, path)
    side = {k: blob[k] for k in ("model_type", "config", "complete", "meta", "history") if k in blob}
    path.with_suffix(".json").write_text(json.dumps(side, indent=2,
                                                    default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    layout.mirror(path)
    layout.mirror(path.with_suffix(".json"))
    return path


def last_epoch(path) -> Optional[int]:
    side = Path(path).with_suffix(".json")
    try:
        hist = json.loads(side.read_text()).get("history") or []
    except (OSError, json.JSONDecodeError):
        return None
    return hist[-1].get("epoch") if hist else None


def load_checkpoint(path, map_location="cpu") -> dict:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(ck, dict) and ck.get("format") == CHECKPOINT_FORMAT:
        return ck
    # raw state dict (e.g. the public UniTraj model.pt, or a TrajGPT best_state_dict)
    if isinstance(ck, dict) and "model_state_dict" in ck:
        ck = ck["model_state_dict"]
    return {"format": "raw", "model_type": None, "config": {}, "meta": {}, "history": [], "state_dict": ck}


# ------------------------------------------------------------- frozen-encoder heads
class MLPHead(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        self.net = (nn.Linear(d_in, d_out) if not hidden else
                    nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_out)))

    def forward(self, x):
        return self.net(x)


class GMMHead(nn.Module):
    """Mixture of Gaussians over log(value), predicted from a representation."""

    def __init__(self, d_in: int, n_components: int = 3, hidden: int = 128):
        super().__init__()
        self.k = n_components
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU())
        self.out = nn.Linear(hidden, 3 * n_components)

    def forward(self, x):
        w, mu, s = self.out(self.body(x)).chunk(3, dim=-1)
        return F.softmax(w, -1), mu, F.softplus(s) + 1e-3

    @staticmethod
    def nll(params, y_log):
        w, mu, s = params
        comp = torch.log(w + 1e-12) - torch.log(s) - 0.5 * math.log(2 * math.pi) - 0.5 * ((y_log[:, None] - mu) / s) ** 2
        return -torch.logsumexp(comp, -1).mean()


def _split_train_val(n: int, frac: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(round(frac * n)) if n >= 20 else 0
    return idx[n_val:], idx[:n_val]


def fit_classifier_head(Z: np.ndarray, y: np.ndarray, n_classes: int, cfg: TrainConfig,
                        hidden: Optional[int] = 256, class_weighted: bool = True) -> MLPHead:
    """Head on frozen embeddings; 15% of the (few-shot) train labels are held out for early stopping."""
    dev = resolve_device(cfg.device)
    set_seed(cfg.seed)
    Zt = torch.as_tensor(Z, dtype=torch.float32, device=dev)
    mu, sd = Zt.mean(0, keepdim=True), Zt.std(0, keepdim=True) + 1e-6
    Zt = (Zt - mu) / sd
    yt = torch.as_tensor(y, dtype=torch.long, device=dev)
    head = MLPHead(Z.shape[1], n_classes, hidden).to(dev)
    head.register_buffer("mu", mu); head.register_buffer("sd", sd)
    counts = torch.bincount(yt, minlength=n_classes).float()
    weight = (counts.sum() / (n_classes * counts.clamp(min=1))) if class_weighted else None
    tr, va = _split_train_val(len(y), 0.15, cfg.seed)
    loss = lambda i, train: F.cross_entropy(head((Zt[(tr if train else va)[i]])), yt[(tr if train else va)[i]], weight=weight)
    fit(head, len(tr), len(va), loss, cfg, drop_last=False)
    return head


def predict_head(head: MLPHead, Z: np.ndarray, softmax: bool = True) -> np.ndarray:
    dev = next(head.parameters()).device
    with torch.no_grad():
        z = (torch.as_tensor(Z, dtype=torch.float32, device=dev) - head.mu) / head.sd
        out = head(z)
        return (F.softmax(out, -1) if softmax else out).cpu().numpy()
