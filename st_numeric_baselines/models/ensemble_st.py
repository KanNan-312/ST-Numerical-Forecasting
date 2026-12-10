"""EnsembleST — a fixed, equal-weight ensemble over a configurable list of
this registry's own models.

This is deliberately the simplest possible combination rule — plain
averaging, zero extra trainable parameters — matching the "zero-parameter
ensemble" baseline that's standard in this line of literature (e.g. GC-MoE's
own paper, ``models/gc_moe.py``, compares against exactly this). Appears as
one registered model (``ensemble_st``): its own ``fit()`` trains every
selected sub-model itself on the same data, so it's usable directly via
``run_one.py --model ensemble_st`` like any other model, with no separate
orchestration script and no dependency on other runs already existing.

The average is taken in **raw target units**, not the model's internal
processed (log1p + zscore) space — each sub-model's own forecast is
inverted to raw units first, then averaged, via
``ensemble_utils.average_predictions_raw``. Averaging in processed space
and inverting once at the end (an earlier version of this file did that)
is NOT equivalent: log1p is nonlinear, so ``expm1(mean(log1p(x)))`` is a
biased (systematically low) estimate of ``mean(x)`` — Jensen's inequality.

``top_k_experts`` (optional, default ``None``): if set, ``fit()`` still
fits/loads every model in ``sub_models``, then keeps only the ``k`` with
the best standalone val-split MAE for the actual average (see
``ensemble_utils.select_top_k_experts``) — a cheap way to avoid letting a
weak sub-model drag the equal-weight average down. Exactly which models
were ranked, their val MAE, and which ``k`` were kept is recorded on
``self.expert_selection`` and folded into the run's own saved/printed
output by ``experiments.sweep.run_one_cfg`` (same mechanism as
``train_history``) — not just acted on silently.

Sub-models may be a mix of GNN models (this registry's ``GraphWindowDataset``
convention — one batch item is *all* N nodes for one time window) and plain
per-node models (``WindowDataset`` convention — one batch item is one node's
one window): ``ensemble_utils.adapt_batch_for_submodel`` reshapes the shared
graph-shaped batch into the flat view a non-GNN sub-model expects before
calling its ``predict_batch``, so the two conventions can be mixed freely.
No GNN sub-model is required at all -- if every sub-model (or every one
``top_k_experts`` keeps) turns out to be plain per-node, evaluation simply
uses the flat per-node batch convention instead of the graph one; see
``_sync_graph_dataloaders``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

from st_numeric_baselines.bundles.datatypes import ProcBundle
from st_numeric_baselines.models.base import BaseForecaster
from st_numeric_baselines.models.ensemble_utils import (
    adapt_batch_for_submodel,
    average_predictions_raw,
    fit_or_load_submodel,
    is_graph_model,
    select_top_k_experts,
)
from st_numeric_baselines.models.hparams import apply_hparams
from st_numeric_baselines.models.registry import get as get_model
from st_numeric_baselines.models.registry import register


@register("ensemble_st")
class EnsembleSTForecaster(BaseForecaster):
    """Fixed equal-weight ensemble over a configurable list of sub-models."""

    name: str = "ensemble_st"

    def __init__(self) -> None:
        # Instance (not class) attributes -- sub_models/sub_model_hparams are
        # mutable, so a shared class-level default would leak edits across
        # every EnsembleSTForecaster instance.
        self.sub_models: List[str] = [
            "dcrnn", "stid", "graph_wavenet", "staeformer",
            "dlinear", "itransformer", "patchtst", "timemixer",
        ]
        self.sub_model_hparams: Dict[str, Dict[str, Any]] = {}

        # If set (e.g. 3), fit() first fits/loads every model in
        # sub_models, then keeps only the k with the best standalone
        # val-split MAE for the actual averaging -- see
        # ensemble_utils.select_top_k_experts. None (default) uses every
        # configured sub_model, unfiltered.
        self.top_k_experts: Optional[int] = None

        # Set by fit() when top_k_experts is used -- the full ranking (every
        # candidate's val MAE) and which ones were kept, folded into the
        # run's own output by experiments.sweep.run_one_cfg. None if
        # top_k_experts was never set (nothing was ranked/filtered).
        self.expert_selection: Optional[Dict[str, Any]] = None

        # If True (default), reuse an already-trained standalone run's
        # checkpoint.pt for a sub-model instead of training it again from
        # scratch -- see ensemble_utils.fit_or_load_submodel. Requires
        # set_run_context() to have been called (run_one.py does this
        # automatically); falls back to training from scratch per sub-model
        # when no matching checkpoint is found yet.
        self.use_pretrained: bool = True

        self._fitted: List[BaseForecaster] = []
        self._fitted_names: List[str] = []
        self._graph_dataloaders: Optional[Dict[str, Any]] = None  # duck-typed "graph mode" signal
        # for evaluate_forecaster/evaluate_mse_loss (metrics/evaluator.py,
        # metrics/loss.py) -- both check getattr(model, "_graph_dataloaders",
        # None), not isinstance(GNNForecasterBase), so just having this
        # attribute set is enough to route evaluation through graph mode.
        self._run_context: Optional[Dict[str, Any]] = None

    def _instantiate(self, name: str) -> BaseForecaster:
        sub = get_model(name)
        apply_hparams(sub, (self.sub_model_hparams or {}).get(name, {}))
        return sub

    def set_run_context(self, *, dataset_name: str, task_name: str, out_root: Union[str, Path]) -> None:
        """Called by experiments.sweep.run_one_cfg so this run's own
        dataset/task/out_root are known -- lets fit() look up each
        sub-model's own standalone run (same dataset/window/task) and reuse
        its checkpoint instead of retraining it."""
        self._run_context = {"dataset_name": dataset_name, "task_name": task_name, "out_root": out_root}

    def _sync_graph_dataloaders(self) -> None:
        """Borrow a GNN sub-model's own ``_graph_dataloaders`` so
        evaluate_forecaster/case_library route this ensemble's batches
        through the graph (all-N-nodes-per-window) convention when at
        least one sub-model needs it -- ``adapt_batch_for_submodel``
        reshapes that batch back down for any plain per-node sub-models
        mixed in. If none of ``self._fitted`` is a GNN model (e.g. every
        sub_model is plain per-node, or ``top_k_experts`` happened to keep
        only plain per-node ones), leaves ``_graph_dataloaders`` at None --
        the flat convention (``bundle.dataloaders[split]``) is then used
        instead, which every sub-model here already natively expects, so
        this is a fully supported case, not a degraded one."""
        self._graph_dataloaders = None
        for sub in self._fitted:
            if is_graph_model(sub):
                self._graph_dataloaders = sub._graph_dataloaders
                return

    # ── fit / predict ────────────────────────────────────────────────────────

    def fit(self, bundle: ProcBundle, *, device: Optional[torch.device] = None) -> None:
        if not self.sub_models:
            raise ValueError(f"{self.name}.sub_models must be a non-empty list of registered model names")

        dev = device if device is not None else torch.device("cpu")
        self._fitted = []
        self._fitted_names = list(self.sub_models)
        for name in self._fitted_names:
            sub, _ = fit_or_load_submodel(
                name,
                instantiate=self._instantiate,
                bundle=bundle,
                device=dev,
                use_pretrained=self.use_pretrained,
                run_context=self._run_context,
            )
            self._fitted.append(sub)

        # Sync graph dataloaders from the *full* fitted set, before any
        # top_k_experts narrowing below -- this is purely evaluation/
        # case_library batch-routing plumbing (which dataloader convention
        # to iterate), not a modeling choice, so it must not depend on
        # which models an accuracy-based filter happens to keep. Without
        # this ordering, top_k_experts could legitimately rank every GNN
        # sub-model below every plain per-node one and keep only the
        # latter, which would otherwise make _sync_graph_dataloaders raise
        # even though the configured sub_models list does include a GNN.
        self._sync_graph_dataloaders()

        if self.top_k_experts is not None:
            self._fitted, self._fitted_names, self.expert_selection = select_top_k_experts(
                self._fitted, self._fitted_names, bundle, k=int(self.top_k_experts), device=dev,
            )

    def predict_batch(
        self,
        batch: Dict[str, Any],
        *,
        bundle: ProcBundle,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if not self._fitted:
            raise RuntimeError(f"{self.name} must be fit() before predict_batch()")
        preds = [
            sub.predict_batch(adapt_batch_for_submodel(sub, batch), bundle=bundle, device=device)
            for sub in self._fitted
        ]
        return average_predictions_raw(preds, bundle, device=device)

    # ── checkpoint: delegate to each sub-model's own save/load ─────────────────

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        if not self._fitted:
            return
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"sub_model_names": self._fitted_names}, p)
        for name, sub in zip(self._fitted_names, self._fitted):
            sub.save_checkpoint(p.parent / f"{p.stem}__{name}.pt")

    def load_checkpoint(self, path: Union[str, Path], *, device: Optional[torch.device] = None) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        payload = torch.load(p, map_location=device or "cpu", weights_only=False)
        names = list(payload["sub_model_names"])

        fitted: List[BaseForecaster] = []
        for name in names:
            sub = self._instantiate(name)
            sub.load_checkpoint(p.parent / f"{p.stem}__{name}.pt", device=device)
            fitted.append(sub)
        self._fitted = fitted
        self._fitted_names = names

    def setup_graph_dataloaders(self, bundle: ProcBundle) -> None:
        """Rebuild every sub-model's graph dataloaders after load_checkpoint()
        (mirrors GNNForecasterBase.setup_graph_dataloaders — called by
        experiments.run_loader.load_run the same way)."""
        for sub in self._fitted:
            if hasattr(sub, "setup_graph_dataloaders"):
                sub.setup_graph_dataloaders(bundle)
        self._sync_graph_dataloaders()
