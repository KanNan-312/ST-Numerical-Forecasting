"""TimeFuse — "Breaking Silos: Adaptive Model Fusion Unlocks Better Time
Series Forecasting" (Liu et al., ICML 2025).

Reference: https://github.com/ZhiningLiu1998/TimeFuse (arXiv:2505.18442)

Confirmed from source (direct fetch of the repo's ``timefuse.py`` and
``meta_feature.py``): TimeFuse is a *per-sample* learned fusion over a
fixed pool of existing base forecasters' predictions -- unlike
``stacking.py``'s single, globally-fixed combiner (one RidgeCV/XGB fit
once over the whole val split), TimeFuse computes a small vector of
statistical/temporal **meta-features from each input window itself** and
feeds them through a single linear layer + softmax ("fusor") to get
**per-sample** mixture weights over the base models, so the combination
rule can vary window-to-window depending on what that window looks like
(e.g. favor a more volatility-robust base model when the window itself
looks noisy), rather than one fixed weighting for every sample.

Confirmed verbatim from source:
- Fusor architecture: ``nn.Linear(input_dim, output_dim)`` with
  ``kaiming_uniform_`` init -- no hidden layers. ``forward`` is just
  ``softmax(fc(meta_features), dim=-1)``.
- Combination: plain weighted sum of the k base models' predictions using
  the fusor's softmax weights over the *whole* forecast horizon at once
  (one weight vector per sample, not per horizon-step) --
  ``(weights.unsqueeze(-1) * y_model_preds).sum(dim=1)``.
- Loss (``MixLoss``): ``(1 - mae_ratio) * mse + mae_ratio * mae``.
- ``rate_of_change`` meta-feature formula: ``np.diff(data, axis=0) /
  safe_data`` (zeros in the denominator replaced with NaN first, then
  dropped).
- Base models' predictions are precomputed once (cached to disk in the
  original repo), never re-invoked during fusor training -- this
  registry's equivalent is ``ensemble_utils.collect_stacking_features``'s
  val-split predictions, reused the same way ``stacking.py`` already does.
- Graph-free: no adjacency/cross-series structure anywhere in the
  original method or its meta-features.

**Caveat, stated plainly**: the repo's ``meta_feature.py`` computes 22
named features per window (mean, std, min, max, skewness, kurtosis,
autocorrelation_mean, stationarity, rate_of_change_mean/std,
autoreg_coef_mean, residual_std_mean, frequency_mean, frequency_peak,
spectral_entropy/variation/skewness/kurtosis, covariance_mean/max/min/std)
-- confirmed by name (and, for ``rate_of_change``, by exact formula) from
source, but the precise internal formula for several of them (the AR(1)
fit, its residual std, every ``spectral_*`` and ``covariance_*``
statistic) was not pinned down to a verified line-by-line copy from the
fetch available when this was written. This port uses a documented,
reasonable reconstruction of each (see ``_extract_meta_features`` below),
not a byte-identical copy. Likewise, "trained end-to-end through the
weighted sum" is inferred from the fusor/loss code and the paper's own
framing of it as a differentiable fusion layer, not a verified line-by-
line read of the actual training loop (which lives in the repo's
``exp/``/``run.py``, not fetched for this port).

Reuses this registry's own raw-space-combination convention (see
``ensemble_st.py``'s module docstring): every base model's val-split
prediction is inverted to raw target units before the fusor ever sees it,
the weighted sum happens in raw units, and the result is re-encoded back
to processed space for the shared outer ``invert_to_raw`` call to recover
unchanged -- the original paper combines in whatever units its own data
already is in, so this round-trip is this benchmark's own convention
layered on top, not part of TimeFuse itself.

Sub-models may mix GNN models (``GraphWindowDataset`` convention) and
plain per-node models (``WindowDataset`` convention) -- same batch-shape
adaptation as ``ensemble_st.py``. No GNN sub-model is required.

``top_k_experts`` (optional, default ``None``): same option as
``ensemble_st.py``/``stacking.py`` -- if set, keeps only the ``k``
sub-models with the best standalone val-split MAE before fusor training.
Logged on ``self.expert_selection``, folded into the run's own output by
``experiments.sweep.run_one_cfg`` the same way.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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

_N_META_FEATS = 22


def _safe_ar1(v: np.ndarray) -> Tuple[float, float]:
    """OLS fit of v[t] = a + b*v[t-1] + residual (lag-1 autoregression);
    returns (b, residual_std). Reasonable reconstruction of the repo's
    named ``autoreg_coef``/``residual_std`` features -- see module
    docstring. Falls back to (0.0, std(v)) when there are too few points
    or the lagged series has ~zero variance (a degenerate OLS fit)."""
    if v.shape[0] < 3:
        return 0.0, float(np.std(v)) if v.size else 0.0
    y, x = v[1:], v[:-1]
    if np.std(x) < 1e-12:
        return 0.0, float(np.std(y))
    b = float(np.cov(x, y, bias=True)[0, 1] / np.var(x))
    resid = y - b * x
    return b, float(np.std(resid))


def _spectral_stats(v: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    """Power-spectrum summary stats from v's rfft power spectrum, DC bin
    dropped: (frequency_mean, frequency_peak, spectral_entropy,
    spectral_variation, spectral_skewness, spectral_kurtosis).
    frequency_* are a bin-index fraction of the Nyquist range in (0,1],
    since there's no absolute sampling rate in this benchmark. Reasonable
    reconstruction of the repo's named features -- see module docstring."""
    from scipy.stats import kurtosis, skew

    n = v.shape[0]
    if n < 4:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    spec = np.abs(np.fft.rfft(v - v.mean()))[1:]
    if spec.size == 0 or spec.sum() < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    power = spec ** 2
    freqs = np.arange(1, spec.size + 1, dtype=np.float64) / (spec.size + 1)
    p_norm = power / power.sum()
    freq_mean = float((freqs * p_norm).sum())
    freq_peak = float(freqs[int(np.argmax(power))])
    entropy = float(-(p_norm * np.log(p_norm + 1e-12)).sum())
    variation = float(power.std() / (power.mean() + 1e-12))
    sk = float(skew(power)) if power.size > 2 else 0.0
    ku = float(kurtosis(power)) if power.size > 2 else 0.0
    return freq_mean, freq_peak, entropy, variation, sk, ku


def _covariance_stats(x: np.ndarray) -> Tuple[float, float, float, float]:
    """(covariance_mean, covariance_max, covariance_min, covariance_std)
    from the off-diagonal entries of x's [L,D] cross-channel covariance
    matrix. All zero when D==1 (nothing cross-channel to measure)."""
    L, D = x.shape
    if D < 2 or L < 2:
        return 0.0, 0.0, 0.0, 0.0
    cov = np.atleast_2d(np.cov(x, rowvar=False))
    off = cov[~np.eye(D, dtype=bool)]
    if off.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    return float(off.mean()), float(off.max()), float(off.min()), float(off.std())


def _extract_meta_features(x: np.ndarray) -> np.ndarray:
    """22 statistical/temporal meta-features from an input context window
    ``x`` [L, D] -- every feature except the 4 ``covariance_*`` ones
    (inherently cross-channel) is computed per-channel then averaged over
    D, matching the repo's own "averaged over channels" convention. See
    module docstring for which parts are confirmed verbatim from source
    vs. a reasonable reconstruction."""
    try:
        from scipy.stats import kurtosis, skew
        from statsmodels.tsa.stattools import acf, adfuller
    except ImportError as e:
        raise ImportError(
            "timefuse requires `scipy` and `statsmodels` for its "
            "statistical/temporal meta-features.\n"
            "Install with:  pip install scipy statsmodels"
        ) from e

    x = np.asarray(x, dtype=np.float64)
    L, D = x.shape

    sk_l, ku_l, acf1_l, stat_l = [], [], [], []
    roc_mean_l, roc_std_l, ar1_l, resid_l = [], [], [], []
    fmean_l, fpeak_l, sent_l, svar_l, sskew_l, skurt_l = [], [], [], [], [], []

    for d in range(D):
        v = x[:, d]
        has_var = L > 2 and np.std(v) > 1e-12
        sk_l.append(float(skew(v)) if has_var else 0.0)
        ku_l.append(float(kurtosis(v)) if has_var else 0.0)

        try:
            a = acf(v, nlags=min(10, max(1, L - 1)), fft=True)
            acf1_l.append(float(a[1]) if len(a) > 1 else 0.0)
        except Exception:
            acf1_l.append(0.0)

        try:
            stat_l.append(1.0 if L >= 8 and adfuller(v)[1] < 0.05 else 0.0)
        except Exception:
            stat_l.append(0.0)

        if L >= 2:
            safe_prev = np.where(np.abs(v[:-1]) < 1e-12, np.nan, v[:-1])
            roc = np.diff(v) / safe_prev
            roc = roc[np.isfinite(roc)]
        else:
            roc = np.array([])
        roc_mean_l.append(float(roc.mean()) if roc.size else 0.0)
        roc_std_l.append(float(roc.std()) if roc.size else 0.0)

        b, resid_std = _safe_ar1(v)
        ar1_l.append(b)
        resid_l.append(resid_std)

        fmean, fpeak, sent, svar, sskew_, skurt = _spectral_stats(v)
        fmean_l.append(fmean)
        fpeak_l.append(fpeak)
        sent_l.append(sent)
        svar_l.append(svar)
        sskew_l.append(sskew_)
        skurt_l.append(skurt)

    cov_mean, cov_max, cov_min, cov_std = _covariance_stats(x)

    feats = np.array(
        [
            float(x.mean()), float(x.std()), float(x.min()), float(x.max()),
            float(np.mean(sk_l)), float(np.mean(ku_l)),
            float(np.mean(acf1_l)), float(np.mean(stat_l)),
            float(np.mean(roc_mean_l)), float(np.mean(roc_std_l)),
            float(np.mean(ar1_l)), float(np.mean(resid_l)),
            float(np.mean(fmean_l)), float(np.mean(fpeak_l)),
            float(np.mean(sent_l)), float(np.mean(svar_l)),
            float(np.mean(sskew_l)), float(np.mean(skurt_l)),
            cov_mean, cov_max, cov_min, cov_std,
        ],
        dtype=np.float32,
    )
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    assert feats.shape[0] == _N_META_FEATS
    return feats


def _flatten_x(batch: Dict[str, Any]) -> np.ndarray:
    """Flatten a possibly-graph-shaped batch['x'] ([B,L,N,Dx]) into
    [B*N,L,Dx] -- same reshape convention as
    ``ensemble_utils.adapt_batch_for_submodel`` (row order b*N+n), so these
    rows line up with sub-model predictions collected the same way."""
    x = batch["x"]
    if x.dim() == 4:
        B, L, N, Dx = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B * N, L, Dx)
    return x.detach().cpu().numpy()


class ModelFusor(nn.Module):
    """Confirmed verbatim from source: a single ``Linear(input_dim, k)``
    layer, ``kaiming_uniform_`` init, softmax output -- no hidden layers."""

    def __init__(self, input_dim: int, n_experts: int) -> None:
        super().__init__()
        self.fc = nn.Linear(input_dim, n_experts)
        nn.init.kaiming_uniform_(self.fc.weight, a=math.sqrt(5))

    def forward(self, meta_features: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.fc(meta_features), dim=-1)


def _mix_loss(pred: torch.Tensor, true: torch.Tensor, *, mae_ratio: float) -> torch.Tensor:
    """Confirmed verbatim from source: (1 - mae_ratio) * mse + mae_ratio * mae."""
    mse = F.mse_loss(pred, true)
    mae = F.l1_loss(pred, true)
    return (1.0 - mae_ratio) * mse + mae_ratio * mae


@register("timefuse")
class TimeFuseForecaster(BaseForecaster):
    """TimeFuse: per-sample learned fusion (meta-feature-conditioned softmax
    weights) over a configurable list of this registry's own models."""

    name: str = "timefuse"

    def __init__(self) -> None:
        self.sub_models: List[str] = [
            "dcrnn", "stid", "graph_wavenet", "staeformer",
            "dlinear", "itransformer", "patchtst", "timemixer",
        ]
        self.sub_model_hparams: Dict[str, Dict[str, Any]] = {}

        # Same option as ensemble_st.py/stacking.py -- see select_top_k_experts.
        self.top_k_experts: Optional[int] = None
        self.expert_selection: Optional[Dict[str, Any]] = None

        # fusor / MixLoss hyperparameters
        self.mae_ratio: float = 0.5
        self.fusor_lr: float = 1e-3
        self.fusor_weight_decay: float = 0.0
        self.fusor_epochs: int = 200
        self.fusor_patience: int = 20
        self.fusor_val_frac: float = 0.15

        self.use_pretrained: bool = True

        self._fitted: List[BaseForecaster] = []
        self._fitted_names: List[str] = []
        self._fusor: Optional[ModelFusor] = None
        self._meta_mean: Optional[np.ndarray] = None
        self._meta_std: Optional[np.ndarray] = None
        self._graph_dataloaders: Optional[Dict[str, Any]] = None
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
        """See ensemble_st.py's identical method -- borrows a GNN sub-model's
        own ``_graph_dataloaders`` when one exists, else leaves it at None
        (the flat per-node convention is then used instead, fully
        supported, not a degraded fallback). No GNN sub-model is required."""
        self._graph_dataloaders = None
        for sub in self._fitted:
            if is_graph_model(sub):
                self._graph_dataloaders = sub._graph_dataloaders
                return

    @staticmethod
    def _collect_meta_features_by_key(bundle: ProcBundle, *, split: str) -> Dict[Tuple[str, int], np.ndarray]:
        """Meta-features per (zipcode, t_pred_start), from the flat
        per-node WindowDataset convention (``bundle.dataloaders[split]``),
        which is always built for every dataset in this benchmark
        regardless of whether any sub_model happens to be a GNN model --
        unrelated to is_graph_model/GraphWindowDataset entirely, since the
        input window itself is the same data either way."""
        out: Dict[Tuple[str, int], np.ndarray] = {}
        dl = bundle.dataloaders[split]
        for batch in dl:
            x = batch["x"].detach().cpu().numpy()  # [B, L, Dx]
            for bi, m in enumerate(batch["meta"]):
                key = (m["zipcode"], int(m["t_pred_start"]))
                out[key] = _extract_meta_features(x[bi])
        return out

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
        # top_k_experts narrowing -- see ensemble_st.py's fit() for why.
        self._sync_graph_dataloaders()

        if self.top_k_experts is not None:
            self._fitted, self._fitted_names, self.expert_selection = select_top_k_experts(
                self._fitted, self._fitted_names, bundle, k=int(self.top_k_experts), device=dev,
            )

        X_val, Y_val, keys_val = collect_stacking_features(
            self._fitted, self._fitted_names, bundle, split="val", device=dev, return_keys=True,
        )
        n, H, M, Dy = X_val.shape
        if Dy != 1:
            raise NotImplementedError(
                f"{self.name}: raw-space fusion only supports a single target channel (Dy=1), got Dy={Dy}"
            )

        meta_by_key = self._collect_meta_features_by_key(bundle, split="val")
        missing = [k for k in keys_val if k not in meta_by_key]
        if missing:
            raise RuntimeError(
                f"{self.name}: {len(missing)} of {len(keys_val)} stacking-feature keys have no matching "
                f"input window for meta-features (e.g. {missing[0]!r}) -- val split window indexing mismatch"
            )
        meta = np.stack([meta_by_key[k] for k in keys_val], axis=0)  # [n, 22]

        # Invert every sub-model's val-split prediction, and the true
        # val-split target, to raw units before fitting -- see module
        # docstring for why (log1p is nonlinear, so fitting in processed
        # space is not equivalent).
        Y_raw = invert_pred_to_raw(bundle, torch.from_numpy(Y_val))  # [n, H]
        X_raw = np.stack(
            [invert_pred_to_raw(bundle, torch.from_numpy(X_val[:, :, m, :])) for m in range(M)], axis=1,
        )  # [n, M, H]

        self._meta_mean = meta.mean(axis=0)
        self._meta_std = meta.std(axis=0) + 1e-8
        meta_norm = (meta - self._meta_mean) / self._meta_std

        meta_t = torch.tensor(meta_norm, dtype=torch.float32, device=dev)
        Xraw_t = torch.tensor(X_raw, dtype=torch.float32, device=dev)  # [n, M, H]
        Yraw_t = torch.tensor(Y_raw, dtype=torch.float32, device=dev)  # [n, H]

        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(n, generator=g)
        n_val = max(1, int(round(self.fusor_val_frac * n)))
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        if train_idx.numel() == 0:
            train_idx, val_idx = perm, perm

        fusor = ModelFusor(input_dim=_N_META_FEATS, n_experts=M).to(dev)
        opt = torch.optim.Adam(fusor.parameters(), lr=float(self.fusor_lr), weight_decay=float(self.fusor_weight_decay))

        best_val = math.inf
        best_state = None
        bad = 0
        for _ep in range(int(self.fusor_epochs)):
            fusor.train()
            w = fusor(meta_t[train_idx])  # [ntr, M]
            fused = (w.unsqueeze(-1) * Xraw_t[train_idx]).sum(dim=1)  # [ntr, H]
            loss = _mix_loss(fused, Yraw_t[train_idx], mae_ratio=float(self.mae_ratio))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            fusor.eval()
            with torch.no_grad():
                wv = fusor(meta_t[val_idx])
                fusedv = (wv.unsqueeze(-1) * Xraw_t[val_idx]).sum(dim=1)
                vloss = float(_mix_loss(fusedv, Yraw_t[val_idx], mae_ratio=float(self.mae_ratio)).item())
            if vloss < best_val - 1e-9:
                best_val = vloss
                best_state = {k: v.detach().clone() for k, v in fusor.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= int(self.fusor_patience):
                    break

        if best_state is not None:
            fusor.load_state_dict(best_state)
        self._fusor = fusor

    def predict_batch(
        self,
        batch: Dict[str, Any],
        *,
        bundle: ProcBundle,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if not self._fitted or self._fusor is None:
            raise RuntimeError(f"{self.name} must be fit() before predict_batch()")

        preds = [
            sub.predict_batch(adapt_batch_for_submodel(sub, batch), bundle=bundle, device=device)
            for sub in self._fitted
        ]
        raws = [invert_pred_to_raw(bundle, p) for p in preds]  # each [Brows, H]
        Xraw = np.stack(raws, axis=1)  # [Brows, M, H]

        x_np = _flatten_x(batch)  # [Brows, L, Dx] -- same row order as `preds` above
        meta = np.stack([_extract_meta_features(x_np[i]) for i in range(x_np.shape[0])], axis=0)  # [Brows, 22]
        meta_norm = (meta - self._meta_mean) / self._meta_std

        self._fusor.eval()
        with torch.no_grad():
            dev = next(self._fusor.parameters()).device
            meta_t = torch.tensor(meta_norm, dtype=torch.float32, device=dev)
            Xraw_t = torch.tensor(Xraw, dtype=torch.float32, device=dev)
            w = self._fusor(meta_t)  # [Brows, M]
            fused = (w.unsqueeze(-1) * Xraw_t).sum(dim=1)  # [Brows, H]
        raw_pred = fused.detach().cpu().numpy()

        y_hat = raw_target_to_proc(bundle, raw_pred)
        if device is not None:
            y_hat = y_hat.to(device)
        return y_hat

    # ── checkpoint: delegate sub-models to their own save/load, pickle the fusor ─────

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        if not self._fitted:
            return
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "sub_model_names": self._fitted_names,
                "fusor_state": self._fusor.state_dict(),
                "fusor_init": {"input_dim": _N_META_FEATS, "n_experts": len(self._fitted_names)},
                "meta_mean": self._meta_mean,
                "meta_std": self._meta_std,
            },
            p,
        )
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

        init = payload["fusor_init"]
        fusor = ModelFusor(input_dim=init["input_dim"], n_experts=init["n_experts"])
        fusor.load_state_dict(payload["fusor_state"])
        if device is not None:
            fusor = fusor.to(device)
        self._fusor = fusor
        self._meta_mean = payload["meta_mean"]
        self._meta_std = payload["meta_std"]

    def setup_graph_dataloaders(self, bundle: ProcBundle) -> None:
        """Rebuild every sub-model's graph dataloaders after load_checkpoint()
        (mirrors GNNForecasterBase.setup_graph_dataloaders)."""
        for sub in self._fitted:
            if hasattr(sub, "setup_graph_dataloaders"):
                sub.setup_graph_dataloaders(bundle)
        self._sync_graph_dataloaders()
