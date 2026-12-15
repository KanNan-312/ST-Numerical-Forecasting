"""ST-TTC — "Learning with Calibration: Exploring Test-Time Computing of
Spatio-Temporal Forecasting" (Chen & Liang, NeurIPS 2025 Spotlight).

Reference: https://github.com/Onedean/ST-TTC (arXiv:2506.00635)

Confirmed from both the paper (Sec. 4) and the actual source
(``small_scale_scenario/src/base/engine.py``'s ``FRPlusModule`` +
``evaluate_with_ttc``): a small, frequency-domain calibrator sits on top
of a FROZEN base forecaster's own prediction, learned purely at test
time -- there is no separate training phase for the calibrator at all:

1. rFFT the base model's prediction along the horizon axis -> amplitude
   ``A``, phase ``P``.
2. Split the horizon's ``M = H//2+1`` frequency bins into ``G`` (4 in the
   paper) contiguous groups. Each group has its own learned, per-node
   offset pair ``(amp_offset, phase_offset)``, **zero-initialized** (so
   calibration starts as a pure no-op, identical to the uncalibrated base
   prediction):
   ``A' = A * (1 + amp_offset)``, ``P' = P + phase_offset``.
3. irFFT back to get the calibrated horizon.
4. "Flash update": a per-node FIFO queue of size ``H`` (the horizon
   length) holds ``(base_prediction, true_future)`` pairs as windows are
   processed in time order. Once a node's queue is full, the OLDEST pair
   is evicted -- by the time ``H`` more windows for that node have been
   processed, that pair's own horizon has fully elapsed, so using it now
   doesn't leak information from the future -- and ONE gradient step
   (Adam, lr=1e-4 in the paper's code; the paper's text says plain SGD,
   the two sources disagree on optimizer and agree on everything else) is
   taken on the calibrator's offset parameters only, with the (already
   computed, reused rather than recomputed) frozen base prediction on
   that old window as input and its true label as the target.

Confirmed: operates per-node independently (offsets are node-indexed, but
there is no cross-node term anywhere in the calibration itself), no
graph/adjacency requirement at all -- this wraps exactly ONE base model
(unlike ensemble_st/stacking/timefuse's sub_models list), since the whole
method is a post-hoc calibrator on a single forecaster's own output.

Applied here in **raw target units** (the base model's prediction is
inverted to raw first, calibrated there, then re-encoded) -- the
original method calibrates directly in whatever units its own
experiments' data already is in; this round-trip is this benchmark's own
convention (see ``ensemble_st.py``'s module docstring), not part of
ST-TTC itself.

**Requires sequential, time-ordered batches** -- the FIFO queue only
makes sense if ``predict_batch`` is called in a split's own natural
chronological order, which is already true here (``shuffle=False`` on
non-train splits, see ``bundles/builder.py::build_proc_bundle``) but is a
real precondition this wrapper depends on, unlike every other model in
this registry's stateless, order-independent ``predict_batch`` contract.
Online gradient steps happen inside an explicit ``torch.enable_grad()``
block, since the standard evaluation path
(``metrics.evaluator.evaluate_forecaster``) wraps every ``predict_batch``
call in ``torch.no_grad()``.

**Cross-split state reset**: this model's calibrator and FIFO queues are
genuinely stateful across ``predict_batch`` calls, which conflicts with
``experiments.sweep.run_one_cfg``'s own habit of evaluating val *then*
test on the same fitted model instance -- without an explicit reset, the
calibrator would start adapting from val-split errors before test-split
evaluation even begins, which is not what the paper's test-only online
protocol does. ``on_split_start(split)`` (called by both
``metrics.evaluator.evaluate_forecaster`` and
``case_library._iter_instance_forecasts``, the two places in this repo
that drive ``predict_batch`` over a whole split) resets the calibrator to
its zero-init state and clears every queue at the start of **every**
split's evaluation, so each call to evaluate this model on a given split
always starts from a clean slate and only ever adapts on that split's own
stream -- reproducible regardless of what was evaluated earlier on the
same instance, and matching the paper's test-only semantics when the
harness evaluates test last (today's actual order).
"""
from __future__ import annotations

import math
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


class _FreqCalibrator(nn.Module):
    """Per-node, per-frequency-group learned (amp_offset, phase_offset),
    zero-initialized -- confirmed formula/zero-init from source."""

    def __init__(self, n_nodes: int, n_groups: int) -> None:
        super().__init__()
        self.n_groups = int(n_groups)
        self.amp_offset = nn.Parameter(torch.zeros(n_nodes, self.n_groups))
        self.phase_offset = nn.Parameter(torch.zeros(n_nodes, self.n_groups))

    def forward(self, y_raw: torch.Tensor, node_idx: torch.Tensor) -> torch.Tensor:
        """y_raw: [B, H] (one node per row, indexed by node_idx [B] into
        this module's per-node offset tables). Returns calibrated [B, H]."""
        B, H = y_raw.shape
        Yf = torch.fft.rfft(y_raw, dim=-1)  # [B, M] complex
        M = Yf.shape[-1]
        amp = Yf.abs()
        phase = torch.angle(Yf)

        group_size = max(1, math.ceil(M / self.n_groups))
        amp_o = self.amp_offset[node_idx]  # [B, n_groups]
        phase_o = self.phase_offset[node_idx]  # [B, n_groups]
        amp_o_full = amp_o.repeat_interleave(group_size, dim=1)[:, :M]
        phase_o_full = phase_o.repeat_interleave(group_size, dim=1)[:, :M]

        amp2 = amp * (1.0 + amp_o_full)
        phase2 = phase + phase_o_full
        Yf2 = torch.polar(amp2, phase2)
        return torch.fft.irfft(Yf2, n=H, dim=-1)

    def reset_(self) -> None:
        with torch.no_grad():
            self.amp_offset.zero_()
            self.phase_offset.zero_()


# Each queued item: (node index, base prediction [H] (raw units), true
# future [H] (raw units)).
_QueueItem = Tuple[int, torch.Tensor, np.ndarray]


@register("st_ttc")
class STTTCForecaster(BaseForecaster):
    """ST-TTC: frozen base forecaster + an online, frequency-domain
    per-node calibrator learned purely from the test-time error stream."""

    name: str = "st_ttc"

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
        self.n_groups: int = 4
        self.calib_lr: float = 1e-4
        self.use_pretrained: bool = True

        self._base: Optional[BaseForecaster] = None
        self._calibrator: Optional[_FreqCalibrator] = None
        self._opt: Optional[torch.optim.Optimizer] = None
        self._node_ids: Optional[List[str]] = None
        self._node_id_to_idx: Dict[str, int] = {}
        self._queues: Dict[str, Deque[_QueueItem]] = {}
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
        """See module docstring -- reset to a clean slate at the start of
        every split's evaluation, so this model's test-time adaptation
        never carries state over from a different (or earlier) split."""
        self._queues = {}
        if self._calibrator is not None:
            self._calibrator.reset_()

    # ── fit: just fits/loads the frozen base model, calibrator starts at zero ──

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

        self._pred_len = int(bundle.raw.spec.pred_len)
        self._node_ids = list(bundle.aligned_proc.zipcodes)
        self._node_id_to_idx = {zc: i for i, zc in enumerate(self._node_ids)}

        M = self._pred_len // 2 + 1
        g = max(1, min(int(self.n_groups), M))
        self._calibrator = _FreqCalibrator(len(self._node_ids), g).to(dev)
        self._opt = torch.optim.Adam(self._calibrator.parameters(), lr=float(self.calib_lr))
        self._queues = {}

    def _entity_ids(self, batch: Dict[str, Any]) -> List[str]:
        """Per-row entity id, aligned with the base model's own prediction
        row order -- 'meta' zipcodes for flat batches, or this bundle's
        node order repeated b*N+n for graph batches (same row-order
        convention confirmed in ensemble_utils.adapt_batch_for_submodel /
        case_library._iter_instance_forecasts)."""
        meta = batch.get("meta")
        if meta is not None and not is_graph_model(self._base):
            return [m["zipcode"] for m in meta]
        x = batch["x"]
        B = int(x.shape[0])
        assert self._node_ids is not None
        N = len(self._node_ids)
        return [self._node_ids[n] for _b in range(B) for n in range(N)]

    def _calibrator_step(self, node_idx_scalar: int, old_pred_raw: torch.Tensor, old_true_raw: np.ndarray) -> None:
        assert self._calibrator is not None and self._opt is not None
        dev = next(self._calibrator.parameters()).device
        with torch.enable_grad():
            pred_t = old_pred_raw.unsqueeze(0).to(dev)
            true_t = torch.tensor(old_true_raw, dtype=torch.float32, device=dev).unsqueeze(0)
            nidx_t = torch.tensor([node_idx_scalar], dtype=torch.long, device=dev)
            y_cal = self._calibrator(pred_t, nidx_t)
            loss = F.mse_loss(y_cal, true_t)
            self._opt.zero_grad(set_to_none=True)
            loss.backward()
            self._opt.step()

    def predict_batch(
        self,
        batch: Dict[str, Any],
        *,
        bundle: ProcBundle,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if self._base is None or self._calibrator is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_batch()")
        assert self._pred_len is not None

        dev = device if device is not None else next(self._calibrator.parameters()).device
        base_pred = self._base.predict_batch(batch, bundle=bundle, device=dev)  # [Brows, H, Dy]
        raw_pred = invert_pred_to_raw(bundle, base_pred)  # [Brows, H]

        entity_ids = self._entity_ids(batch)
        node_idx = torch.tensor(
            [self._node_id_to_idx[e] for e in entity_ids], dtype=torch.long, device=dev,
        )
        raw_pred_t = torch.tensor(raw_pred, dtype=torch.float32, device=dev)

        with torch.enable_grad():
            y_cal = self._calibrator(raw_pred_t, node_idx)

        y_true_raw: Optional[np.ndarray] = None
        if "y" in batch and batch["y"] is not None:
            y_proc = batch["y"][:, -self._pred_len :, :]
            y_true_raw = invert_pred_to_raw(bundle, y_proc)  # [Brows, H]

        self._online_update(entity_ids, raw_pred_t.detach(), y_true_raw, node_idx)

        y_hat = raw_target_to_proc(bundle, y_cal.detach().cpu().numpy())
        if device is not None:
            y_hat = y_hat.to(device)
        return y_hat

    def _online_update(
        self,
        entity_ids: List[str],
        raw_pred_detached: torch.Tensor,
        y_true_raw: Optional[np.ndarray],
        node_idx: torch.Tensor,
    ) -> None:
        H = int(self._pred_len)  # type: ignore[arg-type]
        for row, eid in enumerate(entity_ids):
            q = self._queues.setdefault(eid, deque(maxlen=H))
            if len(q) == H:
                old_nidx, old_pred, old_true = q[0]
                self._calibrator_step(old_nidx, old_pred, old_true)
            true_row = y_true_raw[row].copy() if y_true_raw is not None else np.zeros((H,), dtype=np.float32)
            q.append((int(node_idx[row].item()), raw_pred_detached[row].clone(), true_row))

    # ── checkpoint: delegate base model to its own save/load, pickle calibrator state ──

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        if self._base is None or self._calibrator is None:
            return
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "base_model_name": self.base_model,
                "node_ids": self._node_ids,
                "pred_len": self._pred_len,
                "n_groups": self._calibrator.n_groups,
                # Not the mid-adaptation weights (those are reset at the
                # start of every split by on_split_start anyway) -- just
                # enough to rebuild a fresh, zero-initialized calibrator.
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
        self._node_id_to_idx = {zc: i for i, zc in enumerate(self._node_ids)}
        self._pred_len = payload["pred_len"]

        sub = self._instantiate(self.base_model)
        sub.load_checkpoint(p.parent / f"{p.stem}__{self.base_model}.pt", device=device)
        self._base = sub
        self._graph_dataloaders = getattr(sub, "_graph_dataloaders", None)

        dev = device or torch.device("cpu")
        self._calibrator = _FreqCalibrator(len(self._node_ids), payload["n_groups"]).to(dev)
        self._opt = torch.optim.Adam(self._calibrator.parameters(), lr=float(self.calib_lr))
        self._queues = {}

    def setup_graph_dataloaders(self, bundle: ProcBundle) -> None:
        """Rebuild the base model's graph dataloaders after load_checkpoint()
        (mirrors GNNForecasterBase.setup_graph_dataloaders)."""
        if self._base is not None and hasattr(self._base, "setup_graph_dataloaders"):
            self._base.setup_graph_dataloaders(bundle)
            self._graph_dataloaders = getattr(self._base, "_graph_dataloaders", None)
