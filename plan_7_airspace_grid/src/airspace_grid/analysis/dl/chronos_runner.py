"""Chronos-2 (120M) & Chronos-Bolt-Base Active-Corridor 3D Voxel Occupancy Quantile Forecaster."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from airspace_grid.analysis.dl.st_gat import nominal_interval_coverage
from airspace_grid.evaluation import poisson_deviance

DEFAULT_CHRONOS_MODELS: tuple[str, ...] = (
    "amazon/chronos-2",
    "amazon/chronos-bolt-base",
)


def _require_cuda_and_flag(*, allow_weight_download: bool, component: str) -> None:
    if not allow_weight_download:
        raise RuntimeError(
            f"Refusing to download or run GPU weights for {component!r}: "
            "pass --allow-weight-download explicitly on a CUDA GPU runtime."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA GPU required for {component!r}, but torch.cuda.is_available() is False."
        )


def build_intraday_chronos_contexts(
    panel_df: pd.DataFrame,
    *,
    split: str,
    min_context_len: int = 8,
    max_context_len: int = 56,
) -> dict[str, Any]:
    """Construct strictly intra-day causal `flow_t` contexts for active-corridor windows.

    Boundary Purge Contract:
    - Never concatenates `flow_t` across calendar day boundaries (`date - 1` never leaks into
      `date`).
    - When `window_idx + 1 < min_context_len` early in the morning (`07:00..08:45 ET`), prefixes
      the intra-day prefix strictly with the cell's `Train`-only mean diurnal profile so Chronos
      receives at least `min_context_len` causal observations.
    """
    if split not in {"val", "test"}:
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    train_sub = panel_df.loc[panel_df["split"] == "train"]
    if train_sub.empty:
        global_inactive_mean = 0.01
        cell_train_mean: dict[str, float] = {}
        cell_inactive_mean: dict[str, float] = {}
        cell_inactive_q90: dict[str, float] = {}
    else:
        tr_valid = train_sub.loc[train_sub["has_valid_target"].astype(bool)]
        inact_tr = tr_valid.loc[~tr_valid["has_active_neighborhood"].astype(bool)]
        global_inactive_mean = (
            float(max(inact_tr["y_flow"].mean(), 1e-4)) if not inact_tr.empty else 0.01
        )
        cell_train_mean = (
            train_sub.groupby("cell_id")["flow_t"].mean().astype(float).to_dict()
        )
        cell_inactive_mean = (
            inact_tr.groupby("cell_id")["y_flow"].mean().astype(float).to_dict()
            if not inact_tr.empty
            else {}
        )
        cell_inactive_q90 = (
            inact_tr.groupby("cell_id")["y_flow"].quantile(0.90).astype(float).to_dict()
            if not inact_tr.empty
            else {}
        )

    sp_df = (
        panel_df.loc[panel_df["split"] == split]
        .sort_values(["date", "cell_id", "window_idx"], kind="mergesort")
        .reset_index(drop=True)
    )

    contexts: list[np.ndarray] = []
    active_keys: list[tuple[str, str, int]] = []

    for (dt_val, cid_val), grp in sp_df.groupby(["date", "cell_id"], sort=False):
        cid_s = str(cid_val)
        dt_s = str(dt_val)
        flows = grp["flow_t"].to_numpy(dtype=np.float32)
        wins = grp["window_idx"].to_numpy(dtype=np.int64)
        is_act = grp["has_active_neighborhood"].to_numpy(dtype=bool)
        is_val_t = grp["has_valid_target"].to_numpy(dtype=bool)
        prior_lvl = float(cell_train_mean.get(cid_s, global_inactive_mean))

        for pos_i in range(len(grp)):
            if not (is_val_t[pos_i] and is_act[pos_i]):
                continue
            lo = max(0, pos_i - max_context_len + 1)
            intra_seq = flows[lo : pos_i + 1]
            intra_seq = np.where(np.isfinite(intra_seq), intra_seq, prior_lvl)
            if intra_seq.size < min_context_len:
                pad = np.full(min_context_len - intra_seq.size, prior_lvl, dtype=np.float32)
                seq = np.concatenate([pad, intra_seq], axis=0)
            else:
                seq = intra_seq
            contexts.append(seq.astype(np.float32))
            active_keys.append((cid_s, dt_s, int(wins[pos_i])))

    return {
        "split": split,
        "contexts": contexts,
        "active_keys": active_keys,
        "global_inactive_mean": global_inactive_mean,
        "cell_inactive_mean": cell_inactive_mean,
        "cell_inactive_q90": cell_inactive_q90,
    }


def assemble_full_chronos_predictions(
    panel_df: pd.DataFrame,
    *,
    split: str,
    ctx_bundle: dict[str, Any],
    active_quantiles: np.ndarray,
    active_mean: np.ndarray | None = None,
) -> pd.DataFrame:
    """Merge active-corridor Chronos forecasts with Train-only inactive priors onto full grid."""
    base = (
        panel_df.loc[
            (panel_df["split"] == split) & panel_df["has_valid_target"].astype(bool),
            [
                "cell_id",
                "date",
                "day_idx",
                "window_idx",
                "iz",
                "has_active_neighborhood",
                "y_flow",
                "y_hazard",
            ],
        ]
        .sort_values(["date", "window_idx", "cell_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    g_inact = float(ctx_bundle["global_inactive_mean"])
    c_inact = ctx_bundle["cell_inactive_mean"]
    c_q90 = ctx_bundle["cell_inactive_q90"]

    prior_mu = (
        base["cell_id"]
        .astype(str)
        .map(lambda c: max(float(c_inact.get(c, g_inact)), 1e-4))
        .to_numpy(dtype=np.float64)
    )
    prior_q90 = (
        base["cell_id"]
        .astype(str)
        .map(lambda c: max(float(c_q90.get(c, 0.0)), 0.0))
        .to_numpy(dtype=np.float64)
    )

    q_arr = np.maximum(np.asarray(active_quantiles, dtype=np.float64), 0.0)
    q10_act = q_arr[:, 0]
    q50_act = np.maximum(q_arr[:, 1], q10_act)
    q90_act = np.maximum(q_arr[:, 2], q50_act)

    if active_mean is not None:
        mu_act = np.maximum(np.asarray(active_mean, dtype=np.float64).ravel(), 1e-4)
    else:
        # Smooth three-point Pearson-Tukey count mean approximation when only quantiles are given
        mu_act = np.maximum(0.185 * q10_act + 0.630 * q50_act + 0.185 * q90_act, 1e-4)

    active_df = pd.DataFrame(
        ctx_bundle["active_keys"], columns=["cell_id", "date", "window_idx"]
    )
    active_df["act_mu"] = mu_act
    active_df["act_q10"] = q10_act
    active_df["act_q50"] = q50_act
    active_df["act_q90"] = q90_act

    merged = base.merge(active_df, on=["cell_id", "date", "window_idx"], how="left")
    has_act_pred = merged["act_mu"].notna().to_numpy()

    out = base.copy()
    out["y_flow_hat"] = np.where(has_act_pred, merged["act_mu"].fillna(0.0).to_numpy(), prior_mu)
    out["q10_flow"] = np.where(has_act_pred, merged["act_q10"].fillna(0.0).to_numpy(), 0.0)
    out["q50_flow"] = np.where(has_act_pred, merged["act_q50"].fillna(0.0).to_numpy(), 0.0)
    out["q90_flow"] = np.where(has_act_pred, merged["act_q90"].fillna(0.0).to_numpy(), prior_q90)
    return out


def _load_chronos_pipeline(model_id: str) -> tuple[Any, str]:
    mid_low = model_id.lower()
    if "chronos-2" in mid_low:
        from chronos import Chronos2Pipeline

        return Chronos2Pipeline.from_pretrained(model_id, device_map="cuda"), "chronos2"
    if "bolt" in mid_low:
        try:
            from chronos import BaseChronosPipeline

            return (
                BaseChronosPipeline.from_pretrained(
                    model_id, device_map="cuda", torch_dtype=torch.bfloat16
                ),
                "chronos_bolt",
            )
        except Exception:
            from chronos import ChronosBoltPipeline

            return (
                ChronosBoltPipeline.from_pretrained(
                    model_id, device_map="cuda", torch_dtype=torch.bfloat16
                ),
                "chronos_bolt",
            )
    from chronos import ChronosPipeline

    return (
        ChronosPipeline.from_pretrained(model_id, device_map="cuda", torch_dtype=torch.bfloat16),
        "chronos_v1",
    )


def _predict_active_contexts(
    pipeline: Any,
    kind: str,
    contexts: list[np.ndarray],
    *,
    batch_size: int,
    num_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not contexts:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    q_chunks: list[np.ndarray] = []
    m_chunks: list[np.ndarray] = []
    for start in range(0, len(contexts), batch_size):
        raw_slice = contexts[start : start + batch_size]
        batch_ctx_1d = [torch.tensor(c, dtype=torch.float32) for c in raw_slice]
        b_len = len(batch_ctx_1d)
        if hasattr(pipeline, "predict_quantiles"):
            if kind == "chronos2":
                batch_ctx_2d = [t.unsqueeze(0) for t in batch_ctx_1d]
                try:
                    q_out, mean_out = pipeline.predict_quantiles(
                        batch_ctx_2d,
                        prediction_length=1,
                        quantile_levels=[0.10, 0.50, 0.90],
                    )
                except (ValueError, TypeError):
                    q_out, mean_out = pipeline.predict_quantiles(
                        batch_ctx_1d,
                        prediction_length=1,
                        quantile_levels=[0.10, 0.50, 0.90],
                    )
            else:
                q_out, mean_out = pipeline.predict_quantiles(
                    batch_ctx_1d,
                    prediction_length=1,
                    quantile_levels=[0.10, 0.50, 0.90],
                )
            q_np = (
                q_out.detach().float().cpu().numpy()
                if isinstance(q_out, torch.Tensor)
                else np.stack([q.detach().float().cpu().numpy() for q in q_out], axis=0)
            ).reshape(b_len, 3)
            m_np = (
                mean_out.detach().float().cpu().numpy()
                if isinstance(mean_out, torch.Tensor)
                else np.stack([m.detach().float().cpu().numpy() for m in mean_out], axis=0)
            ).reshape(b_len)
        else:
            samples = pipeline.predict(batch_ctx_1d, prediction_length=1, num_samples=num_samples)
            s_np = np.maximum(samples.detach().float().cpu().numpy().reshape(b_len, -1), 0.0)
            q_np = np.quantile(s_np, [0.10, 0.50, 0.90], axis=1).T
            m_np = np.mean(s_np, axis=1)
        q_chunks.append(np.maximum(q_np, 0.0).astype(np.float32))
        m_chunks.append(np.maximum(m_np, 1e-4).astype(np.float32))

    return np.concatenate(q_chunks, axis=0), np.concatenate(m_chunks, axis=0)


def _eval_flow_df(df: pd.DataFrame) -> dict[str, float]:
    y = df["y_flow"].to_numpy(dtype=np.float64)
    mu = np.maximum(df["y_flow_hat"].to_numpy(dtype=np.float64), 1e-6)
    q10 = df["q10_flow"].to_numpy(dtype=np.float64)
    q90 = df["q90_flow"].to_numpy(dtype=np.float64)
    return {
        "poisson_deviance": poisson_deviance(y, mu),
        "rmse": float(math.sqrt(np.mean((y - mu) ** 2))),
        "mae": float(np.mean(np.abs(y - mu))),
        "nominal_80_coverage": nominal_interval_coverage(y, q10, q90),
        "mean_interval_width_80": float(np.mean(q90 - q10)),
    }


def run_chronos_occupancy_forecasts(
    *,
    panel_df: pd.DataFrame,
    model_id: str = "amazon/chronos-2",
    allow_weight_download: bool = False,
    batch_size: int = 512,
    num_samples: int = 20,
) -> dict[str, Any]:
    """Run zero-shot `Chronos-2` / `Chronos-Bolt-Base` active-corridor occupancy forecasts."""
    _require_cuda_and_flag(
        allow_weight_download=allow_weight_download, component=f"chronos:{model_id}"
    )
    t0 = time.perf_counter()

    pipeline, kind = _load_chronos_pipeline(model_id)
    val_ctx = build_intraday_chronos_contexts(panel_df, split="val")
    test_ctx = build_intraday_chronos_contexts(panel_df, split="test")

    val_q, val_m = _predict_active_contexts(
        pipeline, kind, val_ctx["contexts"], batch_size=batch_size, num_samples=num_samples
    )
    test_q, test_m = _predict_active_contexts(
        pipeline, kind, test_ctx["contexts"], batch_size=batch_size, num_samples=num_samples
    )

    val_pred_df = assemble_full_chronos_predictions(
        panel_df,
        split="val",
        ctx_bundle=val_ctx,
        active_quantiles=val_q,
        active_mean=val_m,
    )
    test_pred_df = assemble_full_chronos_predictions(
        panel_df,
        split="test",
        ctx_bundle=test_ctx,
        active_quantiles=test_q,
        active_mean=test_m,
    )

    full_metrics = _eval_flow_df(test_pred_df)
    act_df = test_pred_df.loc[test_pred_df["has_active_neighborhood"].astype(bool)]
    active_metrics = _eval_flow_df(act_df) if not act_df.empty else full_metrics
    elapsed = round(float(time.perf_counter() - t0), 2)

    print(
        f"[Chronos] {model_id} ({kind}) | active_test={len(test_ctx['contexts']):,} "
        f"| dev_full={full_metrics['poisson_deviance']:.4f} "
        f"| dev_act={active_metrics['poisson_deviance']:.4f} "
        f"| 80%cov={100.0 * active_metrics['nominal_80_coverage']:.1f}% | {elapsed:.1f}s",
        flush=True,
    )
    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "pipeline_kind": kind,
        "val_active_rows": len(val_ctx["contexts"]),
        "test_active_rows": len(test_ctx["contexts"]),
        "test_metrics_full": full_metrics,
        "test_metrics_active_corridor": active_metrics,
        "test_nominal_80_coverage_full": float(full_metrics["nominal_80_coverage"]),
        "test_nominal_80_coverage_active": float(active_metrics["nominal_80_coverage"]),
        "elapsed_sec": elapsed,
        "val_pred_df": val_pred_df,
        "test_pred_df": test_pred_df,
    }


__all__ = [
    "DEFAULT_CHRONOS_MODELS",
    "assemble_full_chronos_predictions",
    "build_intraday_chronos_contexts",
    "run_chronos_occupancy_forecasts",
]
