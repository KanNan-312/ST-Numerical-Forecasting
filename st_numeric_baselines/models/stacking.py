"""Stacking — a learned meta-learner that stacks predictions from a
configurable list of this registry's own models.

The meta-learner is picked via ``method`` (default ``"ridge"``):

* ``"ridge"`` -- ``sklearn.linear_model.RidgeCV``, a plain linear combiner.
  Classic "stacked generalization" (Wolpert 1992) almost always uses a
  simple linear combiner: the meta-learner's whole input is just ``M``
  numbers (one forecast per sub-model, ``M`` = len(sub_models) or
  ``top_k_experts`` if set), fit on limited out-of-sample val data -- a
  more expressive learner risks just overfitting the combination weights
  to val-split noise. ``RidgeCV`` also auto-selects its regularization
  strength (no hyperparameter to tune) and is far more interpretable (its
  coefficients are directly "how much weight does each sub-model get").
* ``"xgb"`` -- ``xgboost.XGBRegressor`` (this model's original
  meta-learner, kept available as an option, not removed).

Unlike ``ensemble_st``'s fixed equal-weight average, this *learns* a
combination rule:

1. ``fit()`` trains every sub-model itself on the training split, exactly
   like ``ensemble_st`` does.
2. It then runs every (now-fitted) sub-model over the **validation split**
   and collects their predictions there — a genuine out-of-sample forecast
   for every sub-model, since none of them ever trained on val rows — via
   ``ensemble_utils.collect_stacking_features``.
3. Every sub-model's val-split prediction (and the true val-split target)
   is inverted to **raw target units** first (see ``ensemble_st.py``'s
   module docstring for why this matters: averaging/fitting in processed
   log1p+zscore space is not equivalent to doing so in raw units, since
   log1p is nonlinear). One meta-regressor is then fit on
   ``[sub-model raw predictions at a point] -> [true raw value at that
   point]`` using those out-of-sample val predictions as its only
   training data. (This benchmark's pipeline always has exactly one raw
   target channel -- ``Dy=1`` -- so there's one regressor, not one per
   channel.)

At inference time (``predict_batch``, called by the usual
evaluate_forecaster/case_library machinery on the test split) the same
learned combiner is applied, in raw units, to the sub-models' test-split
predictions, then the result is re-encoded back to processed space so the
shared outer ``invert_to_raw`` call recovers it unchanged — so the
combiner only ever sees genuinely out-of-sample base forecasts, in the
same units, both when it was trained and when it's deployed.

``top_k_experts`` (optional, default ``None``): same option as
``ensemble_st.py`` -- if set, keeps only the ``k`` sub-models with the
best standalone val-split MAE before building the stacking features
(fewer, stronger inputs for the meta-learner to combine). Exactly which
models were ranked, their val MAE, and which ``k`` were kept is recorded
on ``self.expert_selection`` and folded into the run's own saved/printed
output by ``experiments.sweep.run_one_cfg`` (same mechanism as
``train_history``) — not just acted on silently.

Sub-models may mix GNN models (``GraphWindowDataset`` convention — one
batch item is all N nodes for one time window) and plain per-node models
(``WindowDataset`` convention): see ``ensemble_st.py``'s module docstring
for exactly the same batch-shape adaptation reused here. No GNN sub-model
is required at all -- see ``_sync_graph_dataloaders``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from xgboost import XGBRegressor

from st_numeric_baselines.bundles.datatypes import ProcBundle
from st_numeric_baselines.metrics.evaluator import invert_pred_to_raw, raw_target_to_proc
from st_numeric_baselines.models.base import BaseForecaster
from st_numeric_baselines.models.ensemble_utils import (
    adapt_batch_for_submodel,
    collect_stacking_features,
    fit_or_load_submodel,
    is_graph_model,
    select_top_k_experts,
)
from st_numeric_baselines.models.hparams import apply_hparams
from st_numeric_baselines.models.registry import get as get_model
from st_numeric_baselines.models.registry import register


@register("stacking")
class StackingForecaster(BaseForecaster):
    """Learned meta-learner (RidgeCV or XGBRegressor, see ``method``) over a configurable list of this registry's own models."""

    name: str = "stacking"

    def __init__(self) -> None:
        # Instance (not class) attributes -- see ensemble_st.py for why.
        self.sub_models: List[str] = [
            "dcrnn", "stid", "graph_wavenet", "staeformer",
            "dlinear", "itransformer", "patchtst", "timemixer",
        ]
        self.sub_model_hparams: Dict[str, Dict[str, Any]] = {}

        # If set (e.g. 3), fit() first fits/loads every model in
        # sub_models, then keeps only the k with the best standalone
        # val-split MAE for the stacking features -- see
        # ensemble_utils.select_top_k_experts. None (default) uses every
        # configured sub_model, unfiltered.
        self.top_k_experts: Optional[int] = None

        # Set by fit() when top_k_experts is used -- the full ranking
        # (every candidate's val MAE) and which ones were kept, folded
        # into the run's own output by experiments.sweep.run_one_cfg.
        # None if top_k_experts was never set (nothing was ranked/filtered).
        self.expert_selection: Optional[Dict[str, Any]] = None

        # Meta-learner choice: "ridge" (sklearn RidgeCV, default) or "xgb"
        # (xgboost.XGBRegressor). Only the hyperparameters for whichever
        # one is picked are actually used.
        self.method: str = "ridge"

        # RidgeCV hyperparameters -- candidate regularization strengths;
        # RidgeCV picks the best one internally via efficient leave-one-out
        # cross-validation over this grid. Used only when method="ridge".
        self.alphas: List[float] = [0.01, 0.1, 1.0, 10.0, 100.0]

        # XGBRegressor hyperparameters -- same defaults as models/ml/xgb.py's
        # own XGBForecaster. Used only when method="xgb".
        self.n_estimators: int = 300
        self.learning_rate: float = 0.05
        self.max_depth: int = 6
        self.subsample: float = 0.8
        self.colsample_bytree: float = 0.8
        self.reg_lambda: float = 1.0
        self.random_state: int = 0

        # If True (default), reuse an already-trained standalone run's
        # checkpoint.pt for a sub-model instead of training it again from
        # scratch -- see ensemble_st.py's use_pretrained for the full story
        # (same mechanism, shared via ensemble_utils.fit_or_load_submodel).
        self.use_pretrained: bool = True

        self._fitted: List[BaseForecaster] = []
        self._fitted_names: List[str] = []
        self._meta_model: Optional[Union[RidgeCV, XGBRegressor]] = None
        self._graph_dataloaders: Optional[Dict[str, Any]] = None  # duck-typed "graph mode" signal
        self._run_context: Optional[Dict[str, Any]] = None

    def _instantiate(self, name: str) -> BaseForecaster:
        sub = get_model(name)
        apply_hparams(sub, (self.sub_model_hparams or {}).get(name, {}))
        return sub

    def set_run_context(self, *, dataset_name: str, task_name: str, out_root: Union[str, Path]) -> None:
        """Called by experiments.sweep.run_one_cfg -- see ensemble_st.py's own
        set_run_context for what this enables."""
        self._run_context = {"dataset_name": dataset_name, "task_name": task_name, "out_root": out_root}

    def _sync_graph_dataloaders(self) -> None:
        """See ensemble_st.py's identical method for the full rationale --
        borrows a GNN sub-model's own ``_graph_dataloaders`` when one
        exists among ``self._fitted``, else leaves it at None (the flat
        per-node convention is then used instead, which is fully
        supported, not a degraded fallback)."""
        self._graph_dataloaders = None
        for sub in self._fitted:
            if is_graph_model(sub):
                self._graph_dataloaders = sub._graph_dataloaders
                return

    def _make_regressor(self) -> Union[RidgeCV, XGBRegressor]:
        method = str(self.method).lower()
        if method == "ridge":
            return RidgeCV(alphas=self.alphas)
        if method == "xgb":
            return XGBRegressor(
                objective="reg:squarederror",
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                reg_lambda=self.reg_lambda,
                random_state=self.random_state,
                n_jobs=-1,
            )
        raise ValueError(f"{self.name}.method must be 'ridge' or 'xgb', got {self.method!r}")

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

        # Sync graph dataloaders from the *full* fitted set before any
        # top_k_experts narrowing -- see ensemble_st.py's fit() for why
        # (purely batch-routing plumbing, must not depend on which models
        # an accuracy-based filter happens to keep).
        self._sync_graph_dataloaders()

        if self.top_k_experts is not None:
            self._fitted, self._fitted_names, self.expert_selection = select_top_k_experts(
                self._fitted, self._fitted_names, bundle, k=int(self.top_k_experts), device=dev,
            )

        X_val, Y_val = collect_stacking_features(
            self._fitted, self._fitted_names, bundle, split="val", device=dev,
        )
        n, H, M, Dy = X_val.shape
        if Dy != 1:
            raise NotImplementedError(
                f"{self.name}: raw-space stacking only supports a single target channel (Dy=1), got Dy={Dy}"
            )

        # Invert every sub-model's val-split prediction, and the true
        # val-split target, to raw units before fitting -- see module
        # docstring for why (log1p is nonlinear, so fitting in processed
        # space is not equivalent).
        Y_raw = invert_pred_to_raw(bundle, torch.from_numpy(Y_val))  # [n, H]
        X_raw = np.stack(
            [invert_pred_to_raw(bundle, torch.from_numpy(X_val[:, :, m, :])) for m in range(M)], axis=-1,
        )  # [n, H, M]

        X_flat = X_raw.reshape(n * H, M)
        Y_flat = Y_raw.reshape(n * H)

        self._meta_model = self._make_regressor()
        self._meta_model.fit(X_flat, Y_flat)

    def predict_batch(
        self,
        batch: Dict[str, Any],
        *,
        bundle: ProcBundle,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if not self._fitted or self._meta_model is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_batch()")

        preds = [
            sub.predict_batch(adapt_batch_for_submodel(sub, batch), bundle=bundle, device=device)
            for sub in self._fitted
        ]
        raws = [invert_pred_to_raw(bundle, p) for p in preds]  # each [B,H], raw units
        B, H = raws[0].shape
        M = len(raws)
        feat = np.stack(raws, axis=-1).reshape(B * H, M)  # [B*H, M]
        raw_pred = self._meta_model.predict(feat).reshape(B, H)

        y_hat = raw_target_to_proc(bundle, raw_pred)
        if device is not None:
            y_hat = y_hat.to(device)
        return y_hat

    # ── checkpoint: delegate sub-models to their own save/load, pickle the meta-model ─────

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        if not self._fitted:
            return
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"sub_model_names": self._fitted_names, "meta_model": self._meta_model}, p)
        for name, sub in zip(self._fitted_names, self._fitted):
            sub.save_checkpoint(p.parent / f"{p.stem}__{name}.pt")

    def load_checkpoint(self, path: Union[str, Path], *, device: Optional[torch.device] = None) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        payload = torch.load(p, map_location=device or "cpu", weights_only=False)
        names = list(payload["sub_model_names"])
        self._meta_model = payload["meta_model"]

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
