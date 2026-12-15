"""Shared helpers for ensemble/meta-learner models (``ensemble_st``,
``stacking``) that combine a mix of GNN sub-models (this registry's
``GraphWindowDataset`` convention: one batch item = all N nodes for one
time window, batch["x"] is [B,L,N,Dx]) and plain per-node sub-models
(``WindowDataset`` convention: one batch item = one node's one window,
batch["x"] is [B,L,Dx]).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from st_numeric_baselines.bundles.datatypes import ProcBundle
from st_numeric_baselines.data.graph_dataset import GraphWindowDataset, graph_collate
from st_numeric_baselines.data.windowing import window_label
# metrics/evaluator.py only imports BaseForecaster under TYPE_CHECKING (not
# at runtime) specifically so this import can exist here without creating a
# circular import: metrics.evaluator -> (full models package init) ->
# models.ensemble_st -> models.ensemble_utils -> metrics.evaluator again,
# while metrics.evaluator is still mid-import. Keep that TYPE_CHECKING
# guard in place if you touch either side of this import.
from st_numeric_baselines.metrics.evaluator import evaluate_forecaster, invert_pred_to_raw, raw_target_to_proc
from st_numeric_baselines.models.base import BaseForecaster

# Batch size used only for the ad hoc val-split feature collection in
# collect_stacking_features -- unrelated to any sub-model's own training
# batch size, just a tradeoff between loop overhead and memory here.
_FEATURE_COLLECTION_BATCH_SIZE = 8


def sub_model_checkpoint_path(
    *, out_root: Union[str, Path], dataset_name: str, window: str, task_name: str, sub_name: str
) -> Path:
    """The exact path scripts/run_one.py would have written that sub-model's
    checkpoint to, for a standalone run on the same dataset/window/task --
    see scripts/run_one.py's own ``run_name = f"{dataset}/{window}/{model}__{task}"``."""
    return Path(out_root) / dataset_name / window / f"{sub_name}__{task_name}" / "checkpoint.pt"


def fit_or_load_submodel(
    name: str,
    *,
    instantiate: Callable[[str], BaseForecaster],
    bundle: ProcBundle,
    device: Optional[torch.device],
    use_pretrained: bool,
    run_context: Optional[Dict[str, Any]],
    verbose: bool = True,
) -> Tuple[BaseForecaster, bool]:
    """Reuse an already-trained standalone run's checkpoint for sub-model
    `name` if one exists (same dataset/window/task as the ensemble/stacker's
    own current run, via `run_context` -- see BaseForecaster-adjacent
    `set_run_context`), instead of training it from scratch again. Falls
    back to a fresh `fit()` when `use_pretrained` is False, `run_context`
    wasn't set (e.g. ensemble_st/stacking used directly from Python, not
    through run_one.py), or no matching checkpoint is found yet (e.g. this
    sub-model hasn't had its own standalone run in this sweep).

    Returns (sub_model, was_loaded_from_checkpoint).
    """
    sub = instantiate(name)

    ckpt_path: Optional[Path] = None
    if use_pretrained and run_context:
        ckpt_path = sub_model_checkpoint_path(
            out_root=run_context["out_root"],
            dataset_name=run_context["dataset_name"],
            window=window_label(bundle.raw.spec),
            task_name=run_context["task_name"],
            sub_name=name,
        )

    if ckpt_path is not None and ckpt_path.exists():
        if verbose:
            print(f"[{name}] reusing existing checkpoint: {ckpt_path}")
        sub.load_checkpoint(ckpt_path, device=device)
        if hasattr(sub, "setup_graph_dataloaders"):
            sub.setup_graph_dataloaders(bundle)
        return sub, True

    if verbose and use_pretrained:
        reason = "no run_context" if not run_context else f"no checkpoint at {ckpt_path}"
        print(f"[{name}] training from scratch ({reason})")
    sub.fit(bundle, device=device)
    return sub, False


def is_graph_model(model: BaseForecaster) -> bool:
    """True if `model` exposes a populated `_graph_dataloaders` (set by
    GNNForecasterBase.fit/setup_graph_dataloaders) -- the same duck-typed
    signal metrics/evaluator.py and case_library.py already key off of."""
    return getattr(model, "_graph_dataloaders", None) is not None


def average_predictions_raw(
    preds_proc: Sequence[torch.Tensor],
    bundle: ProcBundle,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Average a list of sub-models' processed-space predictions in **raw
    target units**, not processed space -- plain averaging commutes with
    the pipeline's affine zscore stage but not with its nonlinear log1p
    stage, so averaging in processed space and inverting once at the end
    (the previous behavior) is a biased estimate of the raw-space mean
    (Jensen's inequality), not an equivalent reformulation of it. Used by
    ``ensemble_st.py``'s equal-weight average.

    Each prediction is inverted to raw space individually
    (:func:`st_numeric_baselines.metrics.evaluator.invert_pred_to_raw`),
    averaged there, then re-encoded back to processed space
    (:func:`...raw_target_to_proc`) so the shared evaluate_forecaster/
    case_library machinery's own, single, outer inversion of whatever
    ``predict_batch`` returns recovers exactly this raw average.
    """
    if not preds_proc:
        raise ValueError("average_predictions_raw: preds_proc must be non-empty")
    raws = [invert_pred_to_raw(bundle, p) for p in preds_proc]  # each [B,H]
    raw_avg = np.mean(np.stack(raws, axis=0), axis=0)  # [B,H]
    out = raw_target_to_proc(bundle, raw_avg)
    if device is not None:
        out = out.to(device)
    return out


@torch.no_grad()
def select_top_k_experts(
    fitted: Sequence[BaseForecaster],
    fitted_names: Sequence[str],
    bundle: ProcBundle,
    *,
    k: int,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[List[BaseForecaster], List[str], Dict[str, Any]]:
    """Rank already-fitted sub-models by their own standalone val-split raw
    MAE (:func:`st_numeric_baselines.metrics.evaluator.evaluate_forecaster`)
    and keep only the best ``k``, preserving their original relative order
    (so downstream code that assumes e.g. ``fitted_names[0]`` is stable
    across a run isn't surprised). Selection is purely by each sub-model's
    own solo accuracy -- it does NOT account for how well a pair/triple
    complements each other (no combinatorial search over subsets), which
    is the standard, cheap approximation this kind of expert-pruning uses.

    Returns ``(kept_fitted, kept_names, selection_info)`` -- the third
    element is a plain dict recording exactly how the pick was made (every
    candidate's val MAE, ranked, plus which ones were kept), meant to be
    stashed on the caller (as e.g. ``self.expert_selection``) so
    ``experiments.sweep.run_one_cfg`` can fold it straight into the run's
    own saved/printed output -- this is the mechanism being used to pick,
    so its own evidence should be logged, not just acted on silently.

    A no-op (returns the input unchanged, with a ``"note"`` instead of a
    ranking in ``selection_info``, since none was computed) when
    ``k >= len(fitted)``.
    """
    if k <= 0:
        raise ValueError(f"top_k_experts must be >= 1, got {k}")
    if k >= len(fitted):
        return (
            list(fitted),
            list(fitted_names),
            {
                "top_k": k,
                "ranked_by_val_mae": None,
                "selected": list(fitted_names),
                "note": f"top_k_experts={k} >= {len(fitted)} candidates; kept all, no ranking needed",
            },
        )

    scored = []
    for name, sub in zip(fitted_names, fitted):
        result = evaluate_forecaster(sub, bundle, split="val", device=device)
        scored.append((result.mae, name, sub))
        if verbose:
            print(f"[top_k_experts] {name}: val mae={result.mae:.4f}")

    ranked = sorted(scored, key=lambda t: t[0])
    keep_names = {name for _, name, _ in ranked[:k]}
    if verbose:
        print(f"[top_k_experts] keeping top {k} of {len(fitted)}: {[n for _, n, _ in ranked[:k]]}")

    kept_fitted = [sub for name, sub in zip(fitted_names, fitted) if name in keep_names]
    kept_names = [name for name in fitted_names if name in keep_names]
    selection_info = {
        "top_k": k,
        "ranked_by_val_mae": [{"model": name, "val_mae": float(mae)} for mae, name, _ in ranked],
        "selected": kept_names,
    }
    return kept_fitted, kept_names, selection_info


def select_best_base_model(
    candidates: Sequence[str],
    *,
    instantiate: Callable[[str], BaseForecaster],
    bundle: ProcBundle,
    device: torch.device,
    use_pretrained: bool,
    run_context: Optional[Dict[str, Any]],
) -> Tuple[BaseForecaster, str, Dict[str, Any]]:
    """Fit/load every candidate in ``candidates`` and keep the single one
    with the best standalone val-split MAE (via :func:`select_top_k_experts`
    with ``k=1``). Used by single-base-model wrappers (``st_ttc.py``,
    ``orca.py``) to auto-pick ``base_model`` when it's left unset, instead
    of defaulting to one arbitrarily-chosen model regardless of how well it
    actually validates on this dataset.

    Returns ``(chosen_model, chosen_name, selection_info)`` -- stash
    ``selection_info`` on the caller (as e.g. ``self.base_model_selection``)
    so ``experiments.sweep.run_one_cfg`` folds it into the run's own saved
    output, same convention as ``select_top_k_experts``'s own
    ``selection_info``.
    """
    fitted: List[BaseForecaster] = []
    names: List[str] = []
    for name in candidates:
        sub, _ = fit_or_load_submodel(
            name,
            instantiate=instantiate,
            bundle=bundle,
            device=device,
            use_pretrained=use_pretrained,
            run_context=run_context,
        )
        fitted.append(sub)
        names.append(name)

    kept_fitted, kept_names, selection_info = select_top_k_experts(fitted, names, bundle, k=1, device=device)
    return kept_fitted[0], kept_names[0], selection_info


def adapt_batch_for_submodel(sub: BaseForecaster, batch: Dict[str, Any]) -> Dict[str, Any]:
    """Reshape a graph-shaped batch (`x`: [B,L,N,Dx], `y`: [B*N,H,Dy]) into
    the flat per-row view a non-graph sub-model's `predict_batch` expects
    (`x`: [B*N,L,Dx]), when `sub` isn't itself a GNN model. Row order is
    b*N+n, matching graph_collate's own y-flattening exactly, so `y` (and
    the node axis of `x_mark`, if present) line up unchanged / broadcast
    correctly. No-op when `sub` is a GNN model, or `batch["x"]` is already
    flat (3D, e.g. every sub_model in the ensemble is non-graph)."""
    if is_graph_model(sub):
        return batch
    x = batch["x"]
    if x.dim() != 4:
        return batch
    B, L, N, Dx = x.shape
    flat: Dict[str, Any] = {"x": x.permute(0, 2, 1, 3).reshape(B * N, L, Dx)}
    y = batch.get("y")
    if y is not None:
        flat["y"] = y
    x_mark = batch.get("x_mark")
    if x_mark is not None:
        Lm, Dm = x_mark.shape[1], x_mark.shape[2]
        flat["x_mark"] = x_mark.unsqueeze(1).expand(B, N, Lm, Dm).reshape(B * N, Lm, Dm)
    return flat


@torch.no_grad()
def collect_stacking_features(
    sub_models: Sequence[BaseForecaster],
    sub_names: Sequence[str],
    bundle: ProcBundle,
    *,
    split: str,
    device: Optional[torch.device] = None,
    return_keys: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, List[Tuple[str, int]]]]:
    """Run every (already-fitted) sub-model over `split` and align their
    per-point predictions by (zipcode, t_pred_start), independent of
    whether each sub-model uses the graph dataloader (one batch = all N
    nodes) or the flat per-node dataloader (one batch = one node's one
    window) -- both ultimately slice the same bundle.aligned_proc.values
    for the same split, so this key is enough to match rows across the two
    conventions (and is robust to either dataset silently dropping a
    (zipcode, t0) pair, e.g. WindowDataset's own NaN filtering: only keys
    every sub_model actually produced end up in the output).

    Returns ``(X[n, H, M, Dy], Y[n, H, Dy])`` where ``M = len(sub_models)``,
    or ``(X, Y, keys_sorted)`` when ``return_keys=True`` -- the exact
    ``(zipcode, t_pred_start)`` key each row ``i`` came from, in the same
    order as ``X``/``Y``'s rows, for a caller that needs to align a
    separately-collected per-sample feature (e.g. ``timefuse.py``'s
    per-window meta-features) with these same rows.
    """
    pred_len = int(bundle.raw.spec.pred_len)
    seq_len = int(bundle.raw.spec.seq_len)
    zipcodes = list(bundle.aligned_proc.zipcodes)
    N = len(zipcodes)

    preds_by_model: Dict[str, Dict[Tuple[str, int], np.ndarray]] = {n: {} for n in sub_names}
    true_by_key: Dict[Tuple[str, int], np.ndarray] = {}

    for name, sub in zip(sub_names, sub_models):
        if is_graph_model(sub):
            ds = GraphWindowDataset(bundle, split=split)
            dl = DataLoader(ds, batch_size=_FEATURE_COLLECTION_BATCH_SIZE, shuffle=False, collate_fn=graph_collate)
            cursor = 0
            for batch in dl:
                y_true = batch["y"][:, -pred_len:, :]  # [Bc*N, H, Dy]
                y_pred = sub.predict_batch(batch, bundle=bundle, device=device)
                Bc = y_true.shape[0] // N
                H = y_true.shape[1]
                Dy = y_true.shape[2]
                t0s = ds.time_anchors[cursor : cursor + Bc]
                cursor += Bc
                yt = y_true.detach().cpu().numpy().reshape(Bc, N, H, Dy)
                yp = y_pred.detach().cpu().numpy().reshape(Bc, N, H, Dy)
                for bi, t0 in enumerate(t0s):
                    t_pred_start = int(t0) + seq_len
                    for ni, zc in enumerate(zipcodes):
                        key = (zc, t_pred_start)
                        preds_by_model[name][key] = yp[bi, ni]
                        true_by_key[key] = yt[bi, ni]
        else:
            dl = bundle.dataloaders[split]
            for batch in dl:
                y_true = batch["y"][:, -pred_len:, :]
                y_pred = sub.predict_batch(batch, bundle=bundle, device=device)
                yt = y_true.detach().cpu().numpy()
                yp = y_pred.detach().cpu().numpy()
                for bi, m in enumerate(batch["meta"]):
                    key = (m["zipcode"], int(m["t_pred_start"]))
                    preds_by_model[name][key] = yp[bi]
                    true_by_key[key] = yt[bi]

    common_keys = set(true_by_key.keys())
    for name in sub_names:
        common_keys &= set(preds_by_model[name].keys())
    if not common_keys:
        raise RuntimeError(
            "collect_stacking_features: no overlapping (zipcode, t_pred_start) instances "
            f"across sub_models={list(sub_names)} on split={split!r} -- cannot build stacking features"
        )
    keys_sorted = sorted(common_keys)

    H, Dy = true_by_key[keys_sorted[0]].shape
    M = len(sub_names)
    n = len(keys_sorted)
    X = np.empty((n, H, M, Dy), dtype=np.float32)
    Y = np.empty((n, H, Dy), dtype=np.float32)
    for i, key in enumerate(keys_sorted):
        Y[i] = true_by_key[key]
        for j, name in enumerate(sub_names):
            X[i, :, j, :] = preds_by_model[name][key]
    if return_keys:
        return X, Y, keys_sorted
    return X, Y
