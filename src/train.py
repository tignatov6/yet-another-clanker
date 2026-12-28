"""Train one action-sequence predictor configuration.

Usage:
    python -m src.train --data data/ds_inferno --arch gru --horizon 20 \
        --hidden 128 --epochs 10 --out runs/gru_h20

The script writes results.json (metrics + config) and, with --save-model,
the checkpoint + normalisation statistics.

Training tensors move to --device (default "auto": CUDA when available,
else CPU; previously the GPU was silently ignored and everything ran on
CPU). The statistics step is chunked and its big intermediates are freed
before the epoch loop -- on merged multi-demo datasets the old code held
several full copies of the data (hist[tr], act_rows, two more filtered
copies) and Colab kernels died with SIGKILL (OOM) before epoch 1.
"""
import argparse
import traceback
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from .common import ACTION_DIM, BUTTONS, NUMERIC_ACTIONS, STATE_DIM
from .models import build_model

NUMERIC = list(range(4))
BUTTON = list(range(4, ACTION_DIM))


def _rss_mb() -> float:
    """Current RSS of this process in MB (VmRSS on Linux, else peak RSS)."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _gpu_mem_mb(device):
    """(allocated, reserved) CUDA MB for device, or None when not CUDA."""
    try:
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            return (torch.cuda.memory_allocated(device) / 1e6,
                    torch.cuda.memory_reserved(device) / 1e6)
    except Exception:
        pass
    return None


def _mem_suffix(device) -> str:
    s = f"RSS {_rss_mb():.0f}MB"
    g = _gpu_mem_mb(device)
    if g is not None:
        s += f", GPU alloc {g[0]:.0f}MB/res {g[1]:.0f}MB"
    return s


class _Progress:
    """tqdm bar when available, else a throttled \r line printer.

    Writes to stderr so stdout stays parseable; update() is a no-op when
    disabled. The model is tiny, so VRAM stays low (~0.2GB is just the
    CUDA context) -- the bar + GPU alloc in the epoch log are the way to
    tell training is actually running on the GPU."""

    def __init__(self, total, desc, enabled):
        self.total = max(int(total), 1)
        self.desc = desc
        self.n = 0
        self.enabled = bool(enabled)
        self._bar = None
        self._t0 = time.time()
        self._last = 0.0
        self._postfix = {}
        if self.enabled:
            try:
                from tqdm import tqdm
                self._bar = tqdm(total=self.total, desc=desc, unit="batch",
                                 dynamic_ncols=True, leave=False)
            except Exception:
                self._bar = None

    def update(self, loss=None):
        if not self.enabled:
            return
        self.n += 1
        if loss is not None:
            self._postfix = {"loss": f"{loss:.4f}"}
        if self._bar is not None:
            self._bar.update(1)
            if self._postfix:
                self._bar.set_postfix(self._postfix, refresh=False)
            return
        now = time.time()
        if now - self._last >= 1.0 or self.n >= self.total:
            self._last = now
            frac = self.n / self.total
            filled = int(frac * 24)
            bar_str = "\u2588" * filled + "\u00b7" * (24 - filled)
            eta = (now - self._t0) * (self.total - self.n) / max(self.n, 1)
            pf = " ".join(f"{k}={v}" for k, v in self._postfix.items())
            print(f"\r{self.desc}: {self.n}/{self.total} |{bar_str}| "
                  f"{frac:.0%} elapsed {now-self._t0:.0f}s eta {eta:.0f}s {pf}",
                  end="", file=sys.stderr, flush=True)

    def close(self):
        if self._bar is not None:
            self._bar.close()
        elif self.enabled:
            print(file=sys.stderr, flush=True)


def load_dataset(path):
    if os.path.isdir(path):
        path = os.path.join(path, "dataset.npz")
    d = np.load(path)
    return {k: d[k] for k in d.files}


def make_splits(tick, pid, mode="random", seed=0, frac=(0.8, 0.1, 0.1)):
    rng = np.random.default_rng(seed)
    n = len(tick)
    idx = np.arange(n)
    if mode == "random":
        rng.shuffle(idx)
        n_tr = int(frac[0] * n)
        n_va = int(frac[1] * n)
        return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
    if mode == "time":
        t = tick
        lo, hi = np.quantile(t, [frac[0], frac[0] + frac[1]])
        tr = idx[t < lo]
        va = idx[(t >= lo) & (t < hi)]
        te = idx[t >= hi]
        return tr, va, te
    raise ValueError(mode)


class Normalizer:
    """Mean/std for ctx and for the action vector.

    `act` may be a full [P, T, A] matrix (legacy behaviour: statistics over
    every finite row) or a [N, A] matrix of already-filtered finite rows.
    train() passes train-split rows only -- the historical code computed
    action statistics over the whole act matrix, i.e. including val/test
    futures (mild leakage; see docs/AUDIT_RU.md).
    """

    def __init__(self, ctx, act):
        self.ctx_mean = ctx.mean(0)
        self.ctx_std = ctx.std(0) + 1e-6
        a = np.asarray(act)
        if a.ndim == 3:
            a = a[np.isfinite(a).all(axis=2)]
        elif not np.isfinite(a).all():
            # 2D rows produced by train_action_rows are already
            # finite-filtered; skip the extra full copy (the statistics
            # over the same rows are identical either way)
            a = a[np.isfinite(a).all(axis=1)]
        if len(a) == 0:
            raise ValueError("Normalizer: no finite action rows")
        self.act_mean = a.mean(0)
        self.act_std = a.std(0) + 1e-6

    def norm_ctx(self, x):
        return (x - self.ctx_mean) / self.ctx_std

    def norm_act(self, x):
        """Standardise the 4 numeric dims in place-safe copy; buttons stay 0/1."""
        y = x.copy()
        y[..., NUMERIC] = ((y[..., NUMERIC] - self.act_mean[NUMERIC])
                           / self.act_std[NUMERIC])
        return y

    def to_dict(self):
        return {"ctx_mean": self.ctx_mean.tolist(),
                "ctx_std": self.ctx_std.tolist(),
                "act_mean": self.act_mean.tolist(),
                "act_std": self.act_std.tolist()}

    @staticmethod
    def from_dict(d):
        n = Normalizer.__new__(Normalizer)
        n.ctx_mean = np.array(d["ctx_mean"], dtype=np.float32)
        n.ctx_std = np.array(d["ctx_std"], dtype=np.float32)
        n.act_mean = np.array(d["act_mean"], dtype=np.float32)
        n.act_std = np.array(d["act_std"], dtype=np.float32)
        return n


def gather_targets(act, pid, tick, horizon):
    """[B, H, A] targets = act[pid, tick+1 .. tick+H]; NaN where invalid."""
    p = pid.astype(np.int64)
    t = tick.astype(np.int64)
    T = act.shape[1]
    cols = t[:, None] + np.arange(1, horizon + 1)[None, :]
    in_range = cols < T
    y = act[p[:, None], np.clip(cols, 0, T - 1), :]
    y[~in_range] = np.nan
    return y


def buttons_pos_weight(act):
    """pos_weight from finite action rows: [P,T,A] matrix or [N,A] rows."""
    a = np.asarray(act)
    if a.ndim == 3:
        a = a[np.isfinite(a).all(axis=2)]
    elif not np.isfinite(a).all():
        a = a[np.isfinite(a).all(axis=1)]
    if len(a) == 0:
        raise ValueError("buttons_pos_weight: no finite action rows")
    p = np.clip(a[:, BUTTON].mean(0), 1e-4, 1 - 1e-4)
    w = np.clip((1 - p) / p, 1.0, 5.0)
    return torch.tensor(w, dtype=torch.float32)


def train_action_rows(hist, act, pid, tick, horizon, idx=None, chunk=50_000):
    """Finite action rows belonging to the train split (hist + targets).

    Chunked over the split indices `idx` (default: all samples) so neither
    a full hist[idx] copy nor the [N, H, A] target gather ever
    materialises at once. Row order (all hist rows in split order, then
    all target rows in split order) matches the previous implementation
    exactly, so the statistics derived from these rows are unchanged.
    Used for Normalizer / pos_weight so no val/test future leaks into the
    training statistics. train() itself uses _train_stats below, which
    computes the same statistics streamed (no rows matrix materialised);
    this helper remains for tests/compatibility.
    """
    if idx is None:
        idx = np.arange(len(tick))
    A = hist.shape[-1]
    # pass 1: count finite rows (hist segment, then targets segment) so the
    # result can be preallocated -- collecting pieces + np.concatenate
    # would transiently double the (large) output's footprint
    n_rows = 0
    for s in range(0, len(idx), chunk):
        ii = idx[s:min(s + chunk, len(idx))]
        h = hist[ii].reshape(-1, A)
        n_rows += int(np.isfinite(h).all(axis=1).sum())
    for s in range(0, len(idx), chunk):
        ii = idx[s:min(s + chunk, len(idx))]
        y = gather_targets(act, pid[ii], tick[ii], horizon).reshape(-1, A)
        n_rows += int(np.isfinite(y).all(axis=1).sum())
    # pass 2: fill the preallocated output in the same order
    out = np.empty((n_rows, A), dtype=np.float32)
    o = 0
    for s in range(0, len(idx), chunk):
        ii = idx[s:min(s + chunk, len(idx))]
        h = hist[ii].reshape(-1, A)
        fin = h[np.isfinite(h).all(axis=1)]
        out[o:o + len(fin)] = fin
        o += len(fin)
    for s in range(0, len(idx), chunk):
        ii = idx[s:min(s + chunk, len(idx))]
        y = gather_targets(act, pid[ii], tick[ii], horizon).reshape(-1, A)
        fin = y[np.isfinite(y).all(axis=1)]
        out[o:o + len(fin)] = fin
        o += len(fin)
    return out


def _train_stats(ctx, hist, act, pid, tick, tr, horizon, chunk=50_000,
                 verbose=False):
    """Normalizer + button pos_weight from the train split, streamed.

    Accumulates count/sum/sumsq over exactly the finite hist+target rows
    of train_action_rows(idx=tr) in chunks, so no [N,H,A] gather and no
    act-rows matrix (GBs on merged multi-demo data) is materialised --
    that materialisation OOM-killed training during setup (SIGKILL)
    before epoch 1, before the model ever reached the GPU (VRAM stayed
    0). Sums are float64: act mean/std thus differ from the materialised
    float32 computation by ~1e-7 relative; ctx statistics are computed
    exactly as before on the gathered train copy.
    """
    A = hist.shape[-1]
    count = 0
    s = np.zeros(A, dtype=np.float64)
    ss = np.zeros(A, dtype=np.float64)
    btn = np.zeros(len(BUTTON), dtype=np.float64)

    def acc(rows):
        nonlocal count, s, ss, btn
        if len(rows) == 0:
            return
        r64 = rows.astype(np.float64)
        count += len(rows)
        s += r64.sum(0)
        ss += (r64 * r64).sum(0)
        btn += r64[:, BUTTON].sum(0)

    _t0 = time.time()
    _last = [0.0]

    def _prog(phase, done):
        now = time.time()
        if verbose and now - _last[0] >= 5.0:
            _last[0] = now
            print(f"[train] stats {phase}: {done}/{len(tr)} samples, "
                  f"{count} finite rows, {_rss_mb():.0f}MB RSS, {now - _t0:.0f}s",
                  flush=True)

    for s0 in range(0, len(tr), chunk):
        ii = tr[s0:min(s0 + chunk, len(tr))]
        h = hist[ii].reshape(-1, A)
        acc(h[np.isfinite(h).all(axis=1)])
        _prog("hist rows", min(s0 + chunk, len(tr)))
    for s0 in range(0, len(tr), chunk):
        ii = tr[s0:min(s0 + chunk, len(tr))]
        y = gather_targets(act, pid[ii], tick[ii], horizon).reshape(-1, A)
        acc(y[np.isfinite(y).all(axis=1)])
        _prog("target rows", min(s0 + chunk, len(tr)))
    if count == 0:
        raise ValueError("_train_stats: no finite action rows")

    mean64 = s / count
    var64 = np.maximum(ss / count - mean64 ** 2, 0.0)
    ctx_tr = ctx[tr]
    norm = Normalizer.__new__(Normalizer)
    norm.ctx_mean = ctx_tr.mean(0)
    norm.ctx_std = ctx_tr.std(0) + 1e-6
    norm.act_mean = mean64.astype(np.float32)
    norm.act_std = (np.sqrt(var64) + 1e-6).astype(np.float32)
    del ctx_tr
    p = np.clip(btn / count, 1e-4, 1 - 1e-4)
    w = np.clip((1 - p) / p, 1.0, 5.0)
    if verbose:
        print(f"[train] stats done: {count} finite rows, "
              f"{_rss_mb():.0f}MB RSS, {time.time() - _t0:.0f}s", flush=True)
    return norm, torch.tensor(w, dtype=torch.float32)


def _prep_batch_gpu(ctx_g, hist_g, act_g, tick_g, pid_g,
                    ctx_mean_g, ctx_std_g, act_mean_num_g, act_std_num_g,
                    idx, horizon, residual, arange_h):
    """GPU twin of the CPU per-batch prep in train()'s loop.

    Returns (c[keep], h[keep], yt, v[keep]) on the tensors' device, or
    None when no row has any valid target step. Values are bit-identical
    to the numpy path: exact indexing plus elementwise IEEE float32
    arithmetic (subtract/divide are correctly rounded on both sides),
    same standardisation order, same residual handling.
    """
    device = ctx_g.device
    idx_t = torch.from_numpy(np.ascontiguousarray(idx)).to(device)
    c = (ctx_g[idx_t] - ctx_mean_g) / ctx_std_g
    h = hist_g[idx_t].clone()
    h[..., NUMERIC] = (h[..., NUMERIC] - act_mean_num_g) / act_std_num_g
    cols = tick_g[idx_t][:, None] + arange_h
    T = act_g.shape[1]
    y = act_g[pid_g[idx_t][:, None], cols.clamp(0, T - 1)]
    y = torch.where(cols.unsqueeze(-1) < T, y, torch.full_like(y, float("nan")))
    v = torch.isfinite(y).all(2)
    keep = torch.where(v.any(1))[0]
    if len(keep) == 0:
        return None
    yt = y[keep]
    if residual:
        # learn the deviation from the last observed action; the last
        # action is added back at inference (see metrics)
        yt = yt.clone()
        yt[..., NUMERIC] -= hist_g[idx_t[keep], -1][:, None, NUMERIC]
    yt = yt.clone()
    yt[..., NUMERIC] = (yt[..., NUMERIC] - act_mean_num_g) / act_std_num_g
    yt = torch.where(torch.isfinite(yt), yt, torch.zeros_like(yt))
    return c[keep], h[keep], yt, v[keep]


def loss_fn(pred, tgt, valid, pos_weight, w_num=1.0, w_btn=1.0):
    """pred/tgt [B,H,A]; valid [B,H] bool."""
    m = valid[..., None].float()
    n_num = len(NUMERIC)
    n_btn = len(BUTTON)
    denom_num = m.sum().clamp(min=1.0) * n_num
    denom_btn = m.sum().clamp(min=1.0) * n_btn
    num = (((pred[..., NUMERIC] - tgt[..., NUMERIC]) ** 2) * m).sum() / denom_num
    bce = nn.functional.binary_cross_entropy_with_logits(
        pred[..., BUTTON], tgt[..., BUTTON], pos_weight=pos_weight,
        reduction="none")
    btn = (bce * m).sum() / denom_btn
    return (w_num * num + w_btn * btn, float(num.detach()),
            float(btn.detach()))


@torch.no_grad()
def _eval_batches(model, ctx, hist, act, pid, tick, horizon, norm, batch=2048):
    """Yield (pred, tgt, valid, hist_last) per batch: streamed evaluation
    with O(batch) memory instead of concatenating the whole split."""
    model.eval()
    device = next(model.parameters()).device
    n = len(ctx)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        c = torch.from_numpy(norm.norm_ctx(ctx[s:e])).to(device)
        h = torch.from_numpy(norm.norm_act(hist[s:e])).to(device)
        y = gather_targets(act, pid[s:e], tick[s:e], horizon)
        v = np.isfinite(y).all(2)
        p = model(c, h)
        yield p.detach().cpu().numpy(), y, v, hist[s:e, -1, :]


def evaluate(model, ctx, hist, act, pid, tick, horizon, norm, batch=2048):
    preds, tgts, valids = [], [], []
    for p, y, v, _hl in _eval_batches(model, ctx, hist, act, pid, tick,
                                     horizon, norm, batch=batch):
        preds.append(p)
        tgts.append(y)
        valids.append(v)
    return np.concatenate(preds), np.concatenate(tgts), np.concatenate(valids)


def metrics(pred, tgt, valid, norm, hist_last, horizon, residual=False):
    """Metrics in original units + persistence baseline."""
    pred = np.where(np.isfinite(pred), pred, 0.0)
    tgt = np.where(np.isfinite(tgt), tgt, 0.0)
    m = valid[..., None].astype("float64")
    denom = float(m.sum())
    out = {}
    # numeric MAE (original units); targets are raw, preds are standardised
    pn = pred[..., NUMERIC] * norm.act_std[NUMERIC] + norm.act_mean[NUMERIC]
    if residual:
        pn = pn + hist_last[:, None, NUMERIC]
    tn = tgt[..., NUMERIC]
    mae = np.abs(pn - tn)
    per_dim = (mae * m).sum((0, 1)) / denom
    for i, name in enumerate(NUMERIC_ACTIONS):
        out[f"mae_{name}"] = float(per_dim[i])
    out["mae_num"] = float((mae * m).sum() / (denom * len(NUMERIC)))
    # per-horizon numeric MAE
    mh = (mae * m).sum((0, 2)) / (m.sum((0, 2)) * len(NUMERIC) + 1e-9)
    out["mae_by_step"] = [float(x) for x in mh]
    # buttons
    pb = (pred[..., BUTTON] > 0.0)
    tb = tgt[..., BUTTON] > 0.5
    acc = ((pb == tb) * m).sum((0, 1)) / denom
    for i, name in enumerate(BUTTONS):
        out[f"acc_{name}"] = float(acc[i])
    out["acc_btn"] = float(acc.mean())
    tp = (pb & tb) * m
    fp = (pb & ~tb) * m
    fn = (~pb & tb) * m
    f1 = (2 * tp.sum((0, 1)) / (2 * tp.sum((0, 1)) + fp.sum((0, 1))
                               + fn.sum((0, 1)) + 1e-9))
    for i, name in enumerate(BUTTONS):
        out[f"f1_{name}"] = float(f1[i])
    out["f1_btn"] = float(f1.mean())
    # persistence baseline: repeat the last observed action into the future
    pers = np.repeat(hist_last[:, None, :], horizon, axis=1)
    sp = pers[..., NUMERIC]
    sn = tgt[..., NUMERIC]
    pmae = np.abs(sp - sn)
    out["persist_mae_num"] = float((pmae * m).sum() / (denom * len(NUMERIC)))
    out["persist_mae_by_dim"] = {
        name: float((np.abs(sp[..., i] - sn[..., i]) * m[..., 0]).sum()
                    / denom)
        for i, name in enumerate(NUMERIC_ACTIONS)}
    pb_p = pers[..., BUTTON] > 0.5
    out["persist_acc_btn"] = float(
        (((pb_p == tb) * m).sum()) / (denom * len(BUTTON)))
    return out



class _MetricsAccumulator:
    """Streaming twin of metrics(): same global sums, O(batch) memory.

    metrics() materialises several (n, horizon, features) float64
    temporaries over the whole split; on a 269k-sample test split that
    peak (plus the concatenated preds/tgts) is the largest memory spike
    of the whole run -- large enough to get the process SIGKILLed right
    after training, before anything was saved. Accumulating the same
    reductions chunk by chunk keeps peak memory at one batch.
    """

    def __init__(self, norm, horizon, residual=False):
        self.norm = norm
        self.horizon = horizon
        self.residual = residual
        self.denom = 0.0
        self.denom_step = np.zeros(horizon)
        self.mae_dim = np.zeros(len(NUMERIC))
        self.mae_tot = 0.0
        self.mae_step = np.zeros(horizon)
        self.acc = np.zeros(len(BUTTON))
        self.tp = np.zeros(len(BUTTON))
        self.fp = np.zeros(len(BUTTON))
        self.fn = np.zeros(len(BUTTON))
        self.pmae_tot = 0.0
        self.pmae_dim = np.zeros(len(NUMERIC))
        self.pacc = 0.0

    def add(self, pred, tgt, valid, hist_last):
        norm = self.norm
        pred = np.where(np.isfinite(pred), pred, 0.0)
        tgt = np.where(np.isfinite(tgt), tgt, 0.0)
        m = valid[..., None].astype("float64")
        self.denom += float(m.sum())
        self.denom_step += m.sum((0, 2))
        pn = pred[..., NUMERIC] * norm.act_std[NUMERIC] + norm.act_mean[NUMERIC]
        if self.residual:
            pn = pn + hist_last[:, None, NUMERIC]
        mae = np.abs(pn - tgt[..., NUMERIC])
        mam = mae * m
        self.mae_dim += mam.sum((0, 1))
        self.mae_tot += float(mam.sum())
        self.mae_step += mam.sum((0, 2))
        pb = pred[..., BUTTON] > 0.0
        tb = tgt[..., BUTTON] > 0.5
        self.acc += ((pb == tb) * m).sum((0, 1))
        self.tp += ((pb & tb) * m).sum((0, 1))
        self.fp += ((pb & ~tb) * m).sum((0, 1))
        self.fn += ((~pb & tb) * m).sum((0, 1))
        pmae = np.abs(hist_last[:, None, NUMERIC] - tgt[..., NUMERIC])
        self.pmae_tot += float((pmae * m).sum())
        self.pmae_dim += (pmae * m[..., 0][..., None]).sum((0, 1))
        pb_p = hist_last[:, None, BUTTON] > 0.5
        self.pacc += float(((pb_p == tb) * m).sum())

    def finish(self):
        denom = self.denom
        out = {}
        for i, name in enumerate(NUMERIC_ACTIONS):
            out[f"mae_{name}"] = float(self.mae_dim[i] / denom)
        out["mae_num"] = float(self.mae_tot / (denom * len(NUMERIC)))
        out["mae_by_step"] = [float(x) for x in
                              self.mae_step / (self.denom_step * len(NUMERIC) + 1e-9)]
        acc = self.acc / denom
        for i, name in enumerate(BUTTONS):
            out[f"acc_{name}"] = float(acc[i])
        out["acc_btn"] = float(acc.mean())
        f1 = 2 * self.tp / (2 * self.tp + self.fp + self.fn + 1e-9)
        for i, name in enumerate(BUTTONS):
            out[f"f1_{name}"] = float(f1[i])
        out["f1_btn"] = float(f1.mean())
        out["persist_mae_num"] = float(self.pmae_tot / (denom * len(NUMERIC)))
        out["persist_mae_by_dim"] = {
            name: float(self.pmae_dim[i] / denom)
            for i, name in enumerate(NUMERIC_ACTIONS)}
        out["persist_acc_btn"] = float(self.pacc / (denom * len(BUTTON)))
        return out

def train(cfg, data, out_dir, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", 2))
    ctx, hist, tick, pid, act = (data["ctx"], data["hist"], data["tick"],
                                 data["pid"], data["act"])
    horizon = cfg["horizon"]
    hist_len = hist.shape[1]
    rng = np.random.default_rng(cfg.get("seed", 0))
    tr, va, te = make_splits(tick, pid, cfg.get("split", "random"),
                             cfg.get("seed", 0))
    if cfg.get("max_train_samples"):
        tr = tr[:cfg["max_train_samples"]]
    if cfg.get("max_eval_samples"):
        va = va[:cfg["max_eval_samples"]]
        te = te[:cfg["max_eval_samples"]]
    _dev = cfg.get("device", "auto")
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if _dev == "auto" else torch.device(_dev))
    if verbose:
        print(f"device={device} (torch {torch.__version__}, "
              f"cuda_available={torch.cuda.is_available()}) "
              f"train={len(tr)} val={len(va)} test={len(te)}", flush=True)
    if verbose:
        _gb = sum(a.nbytes for a in (ctx, hist, tick, pid, act)) / 1024 ** 3
        print(f"[train] data ctx{ctx.shape} hist{hist.shape} act{act.shape} "
              f"ticks={act.shape[1]} samples={len(ctx)} ({_gb:.2f} GiB in RAM)",
              flush=True)
        print("[train] computing train statistics (streamed)...", flush=True)
    # statistics from the train split only (hist rows + train targets);
    # the historical code used the full act matrix incl. val/test futures.
    # Streamed: no act-rows matrix is materialised (see _train_stats).
    norm, pos_w = _train_stats(ctx, hist, act, pid, tick, tr, horizon,
                               verbose=verbose)
    if verbose:
        print(f"[train] statistics ready, {_mem_suffix(device)}", flush=True)

    model = build_model(cfg["arch"], horizon, hist_len,
                        hidden=cfg.get("hidden", 128),
                        layers=cfg.get("layers", 1),
                        dropout=cfg.get("dropout", 0.1),
                        heads=cfg.get("heads", 4))
    model.to(device)
    pos_w = pos_w.to(device)

    # Optionally keep the whole dataset resident on the GPU: batch prep
    # (normalise + target gather) then runs on-device instead of numpy
    # + a ~0.5MB H2D copy per step. Host copies are retained for
    # evaluate(), so RAM use is unchanged; VRAM grows by the dataset
    # size (auto-disabled when it does not fit comfortably).
    gpu_data = False
    ctx_g = hist_g = act_g = tick_g = pid_g = None
    ctx_mean_g = ctx_std_g = act_mean_num_g = act_std_num_g = None
    arange_h = None
    if device.type == "cuda" and cfg.get("data_on_gpu", True):
        need = ctx.nbytes + hist.nbytes + act.nbytes + tick.nbytes + pid.nbytes
        try:
            free_b, _total_b = torch.cuda.mem_get_info(device)
        except Exception:
            free_b = 0
        if need < 0.75 * free_b:
            try:
                ctx_g = torch.from_numpy(ctx).to(device)
                hist_g = torch.from_numpy(hist).to(device)
                act_g = torch.from_numpy(act).to(device)
                tick_g = torch.from_numpy(tick.astype(np.int64)).to(device)
                pid_g = torch.from_numpy(pid.astype(np.int64)).to(device)
                ctx_mean_g = torch.from_numpy(norm.ctx_mean).to(device)
                ctx_std_g = torch.from_numpy(norm.ctx_std).to(device)
                act_mean_num_g = torch.from_numpy(
                    norm.act_mean[NUMERIC]).to(device)
                act_std_num_g = torch.from_numpy(
                    norm.act_std[NUMERIC]).to(device)
                arange_h = torch.arange(1, horizon + 1, device=device)[None, :]
                gpu_data = True
            except Exception as e:
                ctx_g = hist_g = act_g = tick_g = pid_g = None
                torch.cuda.empty_cache()
                if verbose:
                    print(f"[train] data-on-GPU failed ({e}); "
                          "falling back to CPU batch prep", flush=True)
        elif verbose:
            print(f"[train] dataset {need / 1024**3:.2f} GiB does not fit "
                  f"VRAM comfortably ({free_b / 1024**3:.2f} GiB free); "
                  "CPU batch prep", flush=True)
    if verbose:
        print(f"[train] data placement: {'GPU' if gpu_data else 'CPU RAM'} "
              f"({(ctx.nbytes + hist.nbytes + act.nbytes) / 1024**3:.2f} GiB "
              f"tensors, {_mem_suffix(device)})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 2e-3),
                            weight_decay=cfg.get("wd", 1e-4))
    bs = cfg.get("batch_size", 256)
    epochs = cfg.get("epochs", 10)
    w_num, w_btn = cfg.get("w_num", 1.0), cfg.get("w_btn", 1.0)
    residual = bool(cfg.get("residual_num", False))

    show_progress = verbose and bool(cfg.get("progress", True))
    steps_per_epoch = max(1, (len(tr) + bs - 1) // bs)
    hist_last_all = hist[:, -1, :]
    t0 = time.time()
    log = []
    res = {"config": cfg, "n_train": int(len(tr)), "n_val": int(len(va)),
           "n_test": int(len(te)), "test": None, "val": None,
           "train_log": log, "seconds": 0.0,
           "params": int(sum(p.numel() for p in model.parameters()))}

    def _write_results():
        with open(os.path.join(out_dir, "results.json"), "w") as fh:
            json.dump(res, fh, indent=2)

    def _save_checkpoint():
        # Provisional results.json (test/val=null until evaluated) plus,
        # with --save-model, an atomic model.pt (tmp + replace): called
        # after EVERY epoch and once more before evaluation, so a silent
        # death (OOM kill / dropped Colab runtime) at any point keeps
        # the last completed epoch's weights instead of losing the run.
        res["seconds"] = time.time() - t0
        _write_results()
        if cfg.get("save_model"):
            _tmp = os.path.join(out_dir, "model.pt.tmp")
            torch.save({"state_dict": model.state_dict(), "config": cfg,
                        "norm": norm.to_dict()}, _tmp)
            os.replace(_tmp, os.path.join(out_dir, "model.pt"))

    for ep in range(epochs):
        model.train()
        perm = tr.copy()
        rng.shuffle(perm)
        tot = 0.0
        nb = 0
        ema = None
        bar = _Progress(steps_per_epoch, f"epoch {ep+1}/{epochs}", show_progress)
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            if gpu_data:
                prep = _prep_batch_gpu(
                    ctx_g, hist_g, act_g, tick_g, pid_g,
                    ctx_mean_g, ctx_std_g, act_mean_num_g, act_std_num_g,
                    idx, horizon, residual, arange_h)
                if prep is None:
                    bar.update(ema)
                    continue
                c_k, h_k, yt_t, v_k = prep
                pred = model(c_k, h_k)
                loss, ln, lb = loss_fn(pred, yt_t, v_k, pos_w, w_num, w_btn)
            else:
                c = torch.from_numpy(norm.norm_ctx(ctx[idx]))
                h = torch.from_numpy(norm.norm_act(hist[idx]))
                y = gather_targets(act, pid[idx], tick[idx], horizon)
                v = np.isfinite(y).all(2)
                keep = np.where(v.any(1))[0]
                if len(keep) == 0:
                    bar.update(ema)
                    continue
                y = y[keep]
                v = v[keep]
                # numeric targets are standardised, buttons stay 0/1
                yt = y.copy()
                if residual:
                    # learn the deviation from the last observed action;
                    # the last action is added back at inference (see metrics)
                    yt[..., NUMERIC] -= hist_last_all[idx][keep][:, None, NUMERIC]
                yt[..., NUMERIC] = (yt[..., NUMERIC]
                                    - norm.act_mean[NUMERIC]) / \
                    norm.act_std[NUMERIC]
                yt = np.where(np.isfinite(yt), yt, 0.0)
                pred = model(c[keep].to(device), h[keep].to(device))
                loss, ln, lb = loss_fn(
                    pred, torch.from_numpy(yt.astype("float32")).to(device),
                    torch.from_numpy(v).to(device), pos_w, w_num, w_btn)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            _loss = float(loss.detach())
            tot += _loss
            nb += 1
            ema = _loss if ema is None else 0.98 * ema + 0.02 * _loss
            bar.update(ema)
        bar.close()
        msg = (f"epoch {ep+1}/{epochs} loss={tot/max(nb,1):.4f} "
               f"({time.time()-t0:.0f}s, {_mem_suffix(device)})")
        if verbose:
            print(msg, flush=True)
        log.append({"epoch": ep + 1, "loss": tot / max(nb, 1)})
        _save_checkpoint()

    _save_checkpoint()
    if verbose:
        print("[train] checkpoint saved (model.pt + provisional results.json); "
              "evaluating splits (streamed)...", flush=True)
    _eb = cfg.get("eval_batch", 2048)
    for _tag, _idx in (("test", te), ("val", va)):
        try:
            _acc = _MetricsAccumulator(norm, horizon, residual)
            _done = 0
            _t_ev = _last_log = time.time()
            for _pred, _tgt, _valid, _hl in _eval_batches(
                    model, ctx[_idx], hist[_idx], act, pid[_idx], tick[_idx],
                    horizon, norm, batch=_eb):
                _acc.add(_pred, _tgt, _valid, _hl)
                _done += len(_pred)
                if verbose and time.time() - _last_log > 10:
                    print(f"[train] eval {_tag}: {_done}/{len(_idx)} samples "
                          f"({time.time() - _t_ev:.0f}s, {_mem_suffix(device)})",
                          flush=True)
                    _last_log = time.time()
            res[_tag] = _acc.finish()
            if verbose:
                print(f"[train] eval {_tag} done: "
                      f"mae_num={res[_tag]['mae_num']:.4f} "
                      f"acc_btn={res[_tag]['acc_btn']:.4f} "
                      f"({time.time() - _t_ev:.0f}s)", flush=True)
        except Exception:
            traceback.print_exc()
            res[_tag + "_error"] = traceback.format_exc()
            print(f"[train] WARNING: {_tag} evaluation failed "
                  f"(checkpoint already saved): "
                  f"{res[_tag + '_error'].splitlines()[-1]}", flush=True)
        res["seconds"] = time.time() - t0
        _write_results()
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="gru")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--split", default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-eval-samples", type=int, default=None)
    ap.add_argument("--w-num", type=float, default=1.0)
    ap.add_argument("--w-btn", type=float, default=1.0)
    ap.add_argument("--residual-num", action="store_true")
    ap.add_argument("--layout", default="fixed", choices=("fixed", "legacy"),
                    help="feature layout of the dataset (recorded in the "
                         "checkpoint config so inference can match it; "
                         "the shipped final checkpoint predates this and "
                         "is implicitly 'legacy')")
    ap.add_argument("--device", default="auto",
                    help="auto (cuda if available else cpu), cpu, or cuda[:N]")
    ap.add_argument("--progress", action=argparse.BooleanOptionalAction,
                    default=True, help="tqdm-style per-epoch progress bar "
                    "(stderr; falls back to a simple line printer without tqdm)")
    ap.add_argument("--data-on-gpu", action=argparse.BooleanOptionalAction,
                    default=True, help="keep ctx/hist/act resident on GPU "
                    "when they fit (auto-fallback to CPU batch prep)")
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = {k: v for k, v in vars(args).items() if k not in ("data", "out")}
    # First lines must appear immediately: silence here means the process
    # has not even started loading (or stale code is running -- the old
    # train.py printed nothing until the end of epoch 1).
    print(f"[train] torch {torch.__version__} "
          f"cuda_available={torch.cuda.is_available()} device={args.device} "
          f"data_on_gpu={args.data_on_gpu} progress={args.progress}", flush=True)
    print(f"[train] loading dataset from {args.data} ...", flush=True)
    _t_load = time.time()
    data = load_dataset(args.data)
    _shapes = ", ".join(f"{k}{v.shape}" for k, v in data.items())
    print(f"[train] loaded in {time.time() - _t_load:.0f}s: {_shapes} "
          f"({_mem_suffix('cpu')})", flush=True)
    res = train(cfg, data, args.out)
    print(json.dumps({"test": res["test"], "params": res["params"],
                      "seconds": res["seconds"]}, indent=2))


if __name__ == "__main__":
    main()
