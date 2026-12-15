"""ORCA — "Learning the Context of Errors: Black-Box Online Adaptation of
Time Series Foundation Models" (arXiv:2606.14222).

Reference: https://github.com/Fifthky/ORCA

Confirmed from a direct fetch of the actual source (``core/refiner_orca.py``,
``core/adapter_network.py`` -- the paper's own text and its code disagree in
a few places; the code is treated as ground truth below since that's what
actually produced the paper's reported numbers):

- **Black-box**: the wrapped base forecaster is only ever called for its
  own point predictions. Gradients flow only through ORCA's own adapter,
  never through the base model -- confirmed, this fits wrapping ANY of
  this registry's ~30 existing forecasters generically.
- **Adapter**: a residual-correction network, input
  ``[context window, base prediction]`` concatenated along the time axis,
  output ``delta_y`` (added to the base prediction: ``y_ada = y_base +
  delta_y``, not a replacement). Architecture (confirmed from
  ``adapter_network.py``): moving-average series decomposition (trend /
  seasonal, DLinear-style) of the concatenated sequence, a separate
  ``Linear(seq_len+pred_len, pred_len)`` projection for each of
  trend/seasonal, summed; refined through ``num_blocks`` TSMixer-style
  "channel-mixer" blocks (LayerNorm, Linear, GELU, Dropout, Linear,
  residual) fused in via a **zero-initialized gate**; a final
  **zero-initialized** ``Linear(pred_len, pred_len)`` output projection
  guarantees ``delta_y == 0`` at initialization -- the adapter starts as a
  pure no-op, same design philosophy as ``st_ttc.py``'s zero-init
  calibrator.
- **Replay buffer**: a FIFO deque (``buffer_size``) of
  ``(context, base_pred, true_future)`` triples, sampled with
  ``torch.multinomial`` weights ``exp(-alpha * age)`` (age 0 = newest) for
  each training step -- confirmed exact decay formula and rate
  (``alpha = 2/4000``) from source, though this port exposes it as a
  configurable hparam rather than hard-coding the paper's own value,
  since this benchmark's buffer sizes are much smaller (see below).
- **"Bayesian" regularization**: NOT closed-form ridge regression (the
  paper's own Eq. 6 closed form is never actually used by the code) --
  it's a frozen **snapshot** of the adapter taken at the end of the
  previous adaptation cycle, used (with its gradient stopped) as a
  "prior" target: the loss is
  ``MSE(y_ref, y_true) + confidence * MSE(y_ref, y_prior) + l1_coef * L1(mixer weights)``,
  trained by ordinary AdamW gradient steps (not a closed-form solve),
  confirmed from source.
- **Router**: an EMA (decay 0.2) of each of the base model's and the
  adapter-corrected output's own recent absolute errors feeds a Boltzmann
  (softmax-style) confidence score
  ``c = exp(-e_ref/tau) / (exp(-e_base/tau) + exp(-e_ref/tau))``,
  ``tau=0.1`` -- confirmed exact formula from source. The final combined
  prediction is ``y_base + c * delta_y``, so the adapter's correction is
  only trusted once it's actually beating the uncorrected base model on
  the recent error stream; at ``c=0`` (its start) the output is
  identical to the uncorrected base prediction.
- **Cadence**: a cycle runs once the buffer is full and
  ``step_counter % pred_len == 0``; the first cycle does
  ``first_cycle_epochs`` passes over the whole buffer, every later cycle
  does ``cycle_steps`` sampled gradient steps -- confirmed from source
  (paper's repo defaults: 50 / 10, buffer 3000, batch 256; this port
  defaults to much smaller values, see below).

**Port-specific decisions, stated plainly (not pinned down by the
research behind this port, or necessarily what the original repo does)**:

1. **Single shared adapter+buffer across all nodes**, not one instance
   per node. ORCA's own setting is a single time series; this benchmark
   is spatio-temporal (up to ~170 nodes). Giving every node its own full
   adapter+buffer (each a real neural net, unlike ``st_ttc.py``'s cheap
   per-node scalar calibrator) would multiply both parameter count and
   per-cycle training cost by the node count -- a shared adapter instead
   pools every node's residual-correction examples into one buffer and
   lets the context window itself (which already reflects that node's
   own recent values) carry whatever node-specific signal there is,
   rather than giving the adapter an explicit per-node identity.
2. **Context is the target channel's own history only**
   (``x[:, target_idx]``, not the full multivariate covariate set) --
   the base prediction and the context must share a channel axis to be
   concatenated along time for the trend/seasonal decomposition, and this
   benchmark's covariate count varies per dataset while the target is
   always ``Dy=1`` (see ``stacking.py``'s own Dy==1 invariant), so this
   port uses the simpler, always-well-defined single-channel version
   (closest to the paper's own ``--refiner_input xy`` setting, which
   drops the past-error term the code's own default additionally
   includes).
3. **Hyperparameters scaled down** from the paper's own defaults (buffer
   3000, batch 256, 50/10 cycle epochs/steps) to fit this benchmark's
   much smaller per-run window counts (e.g. a few hundred test windows
   total, not thousands per series) -- see the smaller defaults below,
   all exposed as hparams.
4. Same ``on_split_start`` cross-split reset pattern as ``st_ttc.py``, for
   the same reason (see that module's docstring) -- every split's
   evaluation starts this model from a clean slate (empty buffer, fresh
   adapter, zero confidence), so results never depend on what was
   evaluated earlier on the same fitted instance.

Reuses this registry's raw-space-combination convention: the base model's
prediction is inverted to raw units before the adapter ever sees it, the
correction and router confidence operate in raw units, and the combined
result is re-encoded to processed space for the shared outer
``invert_to_raw`` call to recover unchanged.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from st_numeric_baselines.bundles.datatypes import ProcBundle
from st_numeric_baselines.metrics.evaluator import invert_pred_to_raw, raw_target_to_proc
from st_numeric_baselines.models.base import BaseForecaster
from st_numeric_baselines.models.ensemble_utils import fit_or_load_submodel, is_graph_model, select_best_base_model
from st_numeric_baselines.models.hparams import apply_hparams
from st_numeric_baselines.models.registry import get as get_model
from st_numeric_baselines.models.registry import register


class _MovingAvgDecomp(nn.Module):
    """DLinear-style trend/seasonal decomposition via a replicate-padded
    moving average -- confirmed as the decomposition style used (kernel 7
    if pred_len<=30 else 25 in source; this port additionally clamps the
    kernel to fit short sequences, e.g. redfin_metro_housing's seq_len=4)."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.avg = nn.AvgPool1d(self.kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        k = self.kernel_size
        left = (k - 1) // 2
        right = k - 1 - left
        front = x[:, :1].repeat(1, left) if left > 0 else x[:, :0]
        end = x[:, -1:].repeat(1, right) if right > 0 else x[:, :0]
        x_pad = torch.cat([front, x, end], dim=1)
        trend = self.avg(x_pad.unsqueeze(1)).squeeze(1)
        seasonal = x - trend
        return trend, seasonal


class _ChannelMixerBlock(nn.Module):
    """TSMixer-style channel-mixer block -- confirmed structure from
    source (LayerNorm, Linear, GELU, Dropout, Linear, residual). With this
    benchmark's Dy==1 target, the channel axis has size 1, so this acts as
    a shared pointwise nonlinearity applied identically across the
    sequence rather than genuine cross-channel mixing -- still real added
    capacity, just not what "channel mixing" buys when D>1."""

    def __init__(self, hidden: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(1)
        self.fc1 = nn.Linear(1, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.unsqueeze(-1)  # [B, H, 1]
        z = self.norm(h)
        z = self.fc2(self.drop(F.gelu(self.fc1(z))))
        return (h + z).squeeze(-1)


class ORCAAdapter(nn.Module):
    """Context-conditioned residual adapter -- see module docstring for
    exactly what's confirmed from source vs. this port's own decisions."""

    def __init__(self, seq_len: int, pred_len: int, *, num_blocks: int = 2, hidden: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        in_len = self.seq_len + self.pred_len

        kernel = 7 if self.pred_len <= 30 else 25
        kernel = min(kernel, max(1, in_len - 1))
        if kernel % 2 == 0:
            kernel += 1
        kernel = max(kernel, 1)
        self.decomp = _MovingAvgDecomp(kernel)

        self.trend_proj = nn.Linear(in_len, self.pred_len)
        self.seasonal_proj = nn.Linear(in_len, self.pred_len)
        self.mixers = nn.ModuleList([_ChannelMixerBlock(hidden, dropout) for _ in range(num_blocks)])
        self.gamma = nn.Parameter(torch.zeros(1))
        self.out_proj = nn.Linear(self.pred_len, self.pred_len)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_target: torch.Tensor, y_base: torch.Tensor) -> torch.Tensor:
        """x_target: [B, seq_len], y_base: [B, pred_len] (both raw units).
        Returns delta_y [B, pred_len], ==0 for every input at init."""
        combined = torch.cat([x_target, y_base], dim=1)
        trend, seasonal = self.decomp(combined)
        base_out = self.trend_proj(trend) + self.seasonal_proj(seasonal)
        mixed = base_out
        for blk in self.mixers:
            mixed = blk(mixed)
        fused = base_out + self.gamma * (mixed - base_out)
        return self.out_proj(fused)


_BufferItem = Tuple[np.ndarray, np.ndarray, np.ndarray]  # (x_target[L], y_base[H], y_true[H]), raw units


@register("orca")
class ORCAForecaster(BaseForecaster):
    """ORCA: frozen single base forecaster + a shared, online black-box
    residual adapter + Boltzmann-confidence blending, learned purely from
    the test-time error stream (no separate training phase)."""

    name: str = "orca"

    def __init__(self) -> None:
        # None -> auto-pick the best-validating model from
        # base_model_candidates at fit() time (see select_best_base_model);
        # set an explicit name to force a specific wrapped model instead.
        self.base_model: Optional[str] = None
        self.base_model_candidates: List[str] = [
            "dcrnn", "stid", "graph_wavenet", "staeformer",
            "dlinear", "itransformer", "patchtst", "timemixer",
        ]
        self.base_model_hparams: Dict[str, Any] = {}
        self.base_model_selection: Optional[Dict[str, Any]] = None
        self.use_pretrained: bool = True

        # Adapter architecture
        self.num_blocks: int = 2
        self.hidden: int = 128
        self.dropout: float = 0.1

        # Replay buffer / optimizer (scaled down from the paper's own
        # defaults -- see module docstring point 3)
        self.buffer_size: int = 256
        self.batch_size: int = 32
        self.age_decay_alpha: float = 0.01
        self.first_cycle_epochs: int = 10
        self.cycle_steps: int = 5
        self.opt_lr: float = 1e-4
        self.opt_weight_decay: float = 1e-5
        self.grad_clip: float = 1.0
        self.l1_coef: float = 1e-3

        # Router (Boltzmann confidence blending)
        self.ema_alpha: float = 0.2
        self.tau: float = 0.1

        self._base: Optional[BaseForecaster] = None
        self._adapter: Optional[ORCAAdapter] = None
        self._opt: Optional[torch.optim.Optimizer] = None
        self._prior_state: Optional[Dict[str, torch.Tensor]] = None
        self._buffer: Deque[_BufferItem] = deque(maxlen=self.buffer_size)
        self._staging: Dict[str, Deque[_BufferItem]] = {}  # per-entity, delays observation by pred_len
        self._step_counter: int = 0
        self._e_base_ema: Optional[float] = None
        self._e_ref_ema: Optional[float] = None
        self._confidence: float = 0.0

        self._node_ids: Optional[List[str]] = None
        self._target_idx: Optional[int] = None
        self._seq_len: Optional[int] = None
        self._pred_len: Optional[int] = None
        self._graph_dataloaders: Optional[Dict[str, Any]] = None
        self._run_context: Optional[Dict[str, Any]] = None

    def _instantiate(self, name: str) -> BaseForecaster:
        sub = get_model(name)
        apply_hparams(sub, self.base_model_hparams or {})
        return sub

    def set_run_context(self, *, dataset_name: str, task_name: str, out_root: Union[str, Path]) -> None:
        """Called by experiments.sweep.run_one_cfg -- see ensemble_st.py's own
        set_run_context for what this enables."""
        self._run_context = {"dataset_name": dataset_name, "task_name": task_name, "out_root": out_root}

    def on_split_start(self, split: str) -> None:
        """See module docstring point 4 and st_ttc.py's identical rationale --
        clean slate at the start of every split's evaluation."""
        self._buffer = deque(maxlen=self.buffer_size)
        self._staging = {}
        self._step_counter = 0
        self._e_base_ema = None
        self._e_ref_ema = None
        self._confidence = 0.0
        if self._adapter is not None:
            with torch.no_grad():
                for p in self._adapter.parameters():
                    p.zero_()
                nn.init.zeros_(self._adapter.out_proj.weight)
                nn.init.zeros_(self._adapter.out_proj.bias)
            self._prior_state = {k: v.detach().clone() for k, v in self._adapter.state_dict().items()}

    # ── fit: just fits/loads the frozen base model, adapter starts at zero ──

    def fit(self, bundle: ProcBundle, *, device: Optional[torch.device] = None) -> None:
        dev = device if device is not None else torch.device("cpu")
        if self.base_model is None:
            sub, chosen_name, selection_info = select_best_base_model(
                self.base_model_candidates,
                instantiate=self._instantiate,
                bundle=bundle,
                device=dev,
                use_pretrained=self.use_pretrained,
                run_context=self._run_context,
            )
            self.base_model = chosen_name
            self.base_model_selection = selection_info
        else:
            sub, _ = fit_or_load_submodel(
                self.base_model,
                instantiate=self._instantiate,
                bundle=bundle,
                device=dev,
                use_pretrained=self.use_pretrained,
                run_context=self._run_context,
            )
        net = getattr(sub, "_net", None)
        if net is not None:
            for p in net.parameters():
                p.requires_grad_(False)
        self._base = sub
        self._graph_dataloaders = getattr(sub, "_graph_dataloaders", None)

        x_cols = list(bundle.x_cols)
        y_cols = list(bundle.y_cols)
        if len(y_cols) != 1:
            raise NotImplementedError(f"{self.name}: raw-space adaptation only supports Dy=1, got Dy={len(y_cols)}")
        self._target_idx = x_cols.index(y_cols[0])
        self._seq_len = int(bundle.raw.spec.seq_len)
        self._pred_len = int(bundle.raw.spec.pred_len)
        self._node_ids = list(bundle.aligned_proc.zipcodes)

        self._adapter = ORCAAdapter(
            self._seq_len, self._pred_len, num_blocks=int(self.num_blocks), hidden=int(self.hidden), dropout=float(self.dropout),
        ).to(dev)
        self._opt = torch.optim.AdamW(
            self._adapter.parameters(), lr=float(self.opt_lr), weight_decay=float(self.opt_weight_decay),
        )
        self._prior_state = {k: v.detach().clone() for k, v in self._adapter.state_dict().items()}
        self._buffer = deque(maxlen=int(self.buffer_size))
        self._staging = {}
        self._step_counter = 0
        self._e_base_ema = None
        self._e_ref_ema = None
        self._confidence = 0.0

    def _entity_ids(self, batch: Dict[str, Any]) -> List[str]:
        """Same row-order convention as st_ttc.py/timefuse.py -- 'meta'
        zipcodes for flat batches, or this bundle's node order repeated
        b*N+n for graph batches."""
        meta = batch.get("meta")
        if meta is not None and not is_graph_model(self._base):
            return [m["zipcode"] for m in meta]
        x = batch["x"]
        B = int(x.shape[0])
        assert self._node_ids is not None
        N = len(self._node_ids)
        return [self._node_ids[n] for _b in range(B) for n in range(N)]

    def _flatten_x_target(self, batch: Dict[str, Any]) -> np.ndarray:
        """[Brows, seq_len] raw target-channel history, same row order as
        _entity_ids/the base model's own prediction rows."""
        x = batch["x"]
        if x.dim() == 4:
            B, L, N, Dx = x.shape
            x = x.permute(0, 2, 1, 3).reshape(B * N, L, Dx)
        x_np = x.detach().cpu().numpy()[:, :, self._target_idx]  # [Brows, L], processed space
        # Re-use invert_pred_to_raw by treating this [Brows, L] slice as if
        # it were a [Brows, L, 1] "prediction" -- same per-column inverse
        # transform applies to any leading batch/time shape (see
        # metrics/evaluator.py's invert_pred_to_raw docstring).
        return invert_pred_to_raw(bundle=self._fit_bundle, y_proc=torch.from_numpy(x_np).unsqueeze(-1))  # type: ignore[arg-type]

    def _router_combine(self, y_base_raw: np.ndarray, delta_y: np.ndarray) -> np.ndarray:
        return y_base_raw + self._confidence * delta_y

    def predict_batch(
        self,
        batch: Dict[str, Any],
        *,
        bundle: ProcBundle,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if self._base is None or self._adapter is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_batch()")
        assert self._seq_len is not None and self._pred_len is not None

        dev = device if device is not None else next(self._adapter.parameters()).device
        self._fit_bundle = bundle  # needed by _flatten_x_target's invert_pred_to_raw call

        base_pred = self._base.predict_batch(batch, bundle=bundle, device=dev)  # [Brows, H, Dy]
        y_base_raw = invert_pred_to_raw(bundle, base_pred)  # [Brows, H]
        x_target_raw = self._flatten_x_target(batch)  # [Brows, L]

        self._adapter.eval()
        with torch.no_grad():
            xt = torch.tensor(x_target_raw, dtype=torch.float32, device=dev)
            yb = torch.tensor(y_base_raw, dtype=torch.float32, device=dev)
            delta_y = self._adapter(xt, yb).detach().cpu().numpy()  # [Brows, H]

        raw_pred = self._router_combine(y_base_raw, delta_y)

        entity_ids = self._entity_ids(batch)
        y_true_raw: Optional[np.ndarray] = None
        if "y" in batch and batch["y"] is not None:
            y_proc = batch["y"][:, -self._pred_len :, :]
            y_true_raw = invert_pred_to_raw(bundle, y_proc)

        self._observe(entity_ids, x_target_raw, y_base_raw, y_true_raw, dev)

        y_hat = raw_target_to_proc(bundle, raw_pred)
        if device is not None:
            y_hat = y_hat.to(device)
        return y_hat

    def _observe(
        self,
        entity_ids: List[str],
        x_target_raw: np.ndarray,
        y_base_raw: np.ndarray,
        y_true_raw: Optional[np.ndarray],
        dev: torch.device,
    ) -> None:
        """Stage each row behind a per-entity FIFO of length pred_len
        (same delayed-observation mechanism as st_ttc.py, so a window's
        true label is only used pred_len steps after it was first seen,
        not immediately -- avoids an unrealistic "already knows the
        future" shortcut in this offline-but-sequential eval harness),
        then once observed: push into the shared replay buffer, update the
        router's error EMAs/confidence, and run a cycle if due."""
        H = int(self._pred_len)  # type: ignore[arg-type]
        if y_true_raw is None:
            return
        for row, eid in enumerate(entity_ids):
            q = self._staging.setdefault(eid, deque(maxlen=H))
            if len(q) == H:
                old_x, old_yb, old_yt = q[0]
                self._on_observed(old_x, old_yb, old_yt, dev)
            q.append((x_target_raw[row].copy(), y_base_raw[row].copy(), y_true_raw[row].copy()))

    def _on_observed(self, x_target: np.ndarray, y_base: np.ndarray, y_true: np.ndarray, dev: torch.device) -> None:
        self._buffer.append((x_target, y_base, y_true))
        self._step_counter += 1

        with torch.no_grad():
            self._adapter.eval()
            xt = torch.tensor(x_target, dtype=torch.float32, device=dev).unsqueeze(0)
            yb = torch.tensor(y_base, dtype=torch.float32, device=dev).unsqueeze(0)
            yt = torch.tensor(y_true, dtype=torch.float32, device=dev).unsqueeze(0)
            delta = self._adapter(xt, yb)
            y_ref = yb + self._confidence * delta
            e_base = float(F.l1_loss(yb, yt).item())
            e_ref = float(F.l1_loss(y_ref, yt).item())
        a = float(self.ema_alpha)
        self._e_base_ema = e_base if self._e_base_ema is None else (1 - a) * self._e_base_ema + a * e_base
        self._e_ref_ema = e_ref if self._e_ref_ema is None else (1 - a) * self._e_ref_ema + a * e_ref
        tau = float(self.tau)
        eb, er = self._e_base_ema / tau, self._e_ref_ema / tau
        m = max(eb, er)  # numerically-stable softmax of 2 values
        self._confidence = float(np.exp(-er + m) / (np.exp(-eb + m) + np.exp(-er + m)))

        buf_full = len(self._buffer) >= self.buffer_size
        if buf_full and self._step_counter % int(self._pred_len) == 0:
            n_steps = int(self.first_cycle_epochs) if self._step_counter <= self.buffer_size else int(self.cycle_steps)
            self._run_cycle(n_steps, dev)
            self._prior_state = {k: v.detach().clone() for k, v in self._adapter.state_dict().items()}

    def _run_cycle(self, n_steps: int, dev: torch.device) -> None:
        assert self._adapter is not None and self._opt is not None
        n = len(self._buffer)
        ages = np.arange(n - 1, -1, -1, dtype=np.float64)  # 0 = newest (last appended)
        weights = np.exp(-float(self.age_decay_alpha) * ages)
        weights = weights / weights.sum()

        xs = np.stack([b[0] for b in self._buffer], axis=0)
        ybs = np.stack([b[1] for b in self._buffer], axis=0)
        yts = np.stack([b[2] for b in self._buffer], axis=0)

        prior_adapter = ORCAAdapter(
            self._seq_len, self._pred_len, num_blocks=int(self.num_blocks), hidden=int(self.hidden), dropout=float(self.dropout),
        ).to(dev)
        prior_adapter.load_state_dict(self._prior_state)
        prior_adapter.eval()

        self._adapter.train()
        bs = min(int(self.batch_size), n)
        # evaluate_forecaster (the usual caller, via predict_batch) wraps
        # every call in torch.no_grad() -- this online training step needs
        # its own torch.enable_grad() to actually track gradients despite
        # that outer context (same fix as st_ttc.py's _calibrator_step).
        with torch.enable_grad():
            for _ in range(int(n_steps)):
                idx = np.random.choice(n, size=bs, replace=(n < bs), p=weights)
                xt = torch.tensor(xs[idx], dtype=torch.float32, device=dev)
                yb = torch.tensor(ybs[idx], dtype=torch.float32, device=dev)
                yt = torch.tensor(yts[idx], dtype=torch.float32, device=dev)

                delta = self._adapter(xt, yb)
                y_ref = yb + self._confidence * delta
                with torch.no_grad():
                    delta_prior = prior_adapter(xt, yb)
                    y_prior = (yb + self._confidence * delta_prior).detach()

                loss = F.mse_loss(y_ref, yt) + self._confidence * F.mse_loss(y_ref, y_prior)
                l1 = sum(p.abs().sum() for blk in self._adapter.mixers for p in blk.parameters() if p.dim() > 1)
                loss = loss + float(self.l1_coef) * l1

                self._opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._adapter.parameters(), float(self.grad_clip))
                self._opt.step()
        self._adapter.eval()

    # ── checkpoint: delegate base model to its own save/load, pickle adapter arch ──

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        if self._base is None or self._adapter is None:
            return
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "base_model_name": self.base_model,
                "node_ids": self._node_ids,
                "target_idx": self._target_idx,
                "seq_len": self._seq_len,
                "pred_len": self._pred_len,
                # Not the mid-adaptation weights -- on_split_start resets
                # them to zero at the start of every split anyway, same
                # reasoning as st_ttc.py.
            },
            p,
        )
        self._base.save_checkpoint(p.parent / f"{p.stem}__{self.base_model}.pt")

    def load_checkpoint(self, path: Union[str, Path], *, device: Optional[torch.device] = None) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        payload = torch.load(p, map_location=device or "cpu", weights_only=False)
        self.base_model = payload["base_model_name"]
        self._node_ids = payload["node_ids"]
        self._target_idx = payload["target_idx"]
        self._seq_len = payload["seq_len"]
        self._pred_len = payload["pred_len"]

        sub = self._instantiate(self.base_model)
        sub.load_checkpoint(p.parent / f"{p.stem}__{self.base_model}.pt", device=device)
        self._base = sub
        self._graph_dataloaders = getattr(sub, "_graph_dataloaders", None)

        dev = device or torch.device("cpu")
        self._adapter = ORCAAdapter(
            self._seq_len, self._pred_len, num_blocks=int(self.num_blocks), hidden=int(self.hidden), dropout=float(self.dropout),
        ).to(dev)
        self._opt = torch.optim.AdamW(
            self._adapter.parameters(), lr=float(self.opt_lr), weight_decay=float(self.opt_weight_decay),
        )
        self._prior_state = {k: v.detach().clone() for k, v in self._adapter.state_dict().items()}
        self._buffer = deque(maxlen=int(self.buffer_size))
        self._staging = {}
        self._step_counter = 0
        self._e_base_ema = None
        self._e_ref_ema = None
        self._confidence = 0.0

    def setup_graph_dataloaders(self, bundle: ProcBundle) -> None:
        """Rebuild the base model's graph dataloaders after load_checkpoint()
        (mirrors GNNForecasterBase.setup_graph_dataloaders)."""
        if self._base is not None and hasattr(self._base, "setup_graph_dataloaders"):
            self._base.setup_graph_dataloaders(bundle)
            self._graph_dataloaders = getattr(self._base, "_graph_dataloaders", None)
