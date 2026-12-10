"""3D Spatio-Temporal GATv2 (ST-GATv2): 1M vs 10M Capacity Presets & 5-Seed Ensemble."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from airspace_grid.analysis.dl.datasets import STGAT_EDGE_DIM, STGAT_IN_CHANNELS
from airspace_grid.evaluation import compute_ece, poisson_deviance

QUANTILES: tuple[float, float, float] = (0.10, 0.50, 0.90)


@dataclass(frozen=True)
class STGATConfig:
    """Architecture preset for 3D Corridor `SpatioTemporalGATv2`."""

    name: str
    num_nodes: int = 344
    num_bands: int = 3
    lookback: int = 8
    in_channels: int = STGAT_IN_CHANNELS
    edge_dim: int = STGAT_EDGE_DIM
    d_model: int = 144
    n_heads: int = 6
    n_layers: int = 4
    d_ff: int = 384
    dropout: float = 0.10

    def with_overrides(self, **kwargs: Any) -> STGATConfig:
        """Return a modified copy of this configuration with selected fields overridden."""
        return replace(self, **kwargs)


# Capacity ablation presets (~1.22M vs ~10.21M trainable parameters)
STGAT_1M_CONFIG = STGATConfig(
    name="stgat_1m",
    d_model=144,
    n_heads=6,
    n_layers=4,
    d_ff=384,
    dropout=0.10,
)

STGAT_10M_CONFIG = STGATConfig(
    name="stgat_10m",
    d_model=320,
    n_heads=8,
    n_layers=6,
    d_ff=1280,
    dropout=0.12,
)


class GATv2Conv3DLayer(nn.Module):
    """Dynamic edge-featured 3D `GATv2` layer (Brody et al., ICLR 2022) in pure PyTorch."""

    def __init__(self, d_model: int, n_heads: int, edge_dim: int, dropout: float = 0.10) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.w_src = nn.Linear(d_model, d_model, bias=True)
        self.w_dst = nn.Linear(d_model, d_model, bias=True)
        self.w_val = nn.Linear(d_model, d_model, bias=True)
        self.w_edge = nn.Linear(edge_dim, d_model, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(1, 1, n_heads, self.head_dim))
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_drop = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.attn_vec)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Apply multi-head dynamic GATv2 over `(M, N, D)` node features & `E` directed edges."""
        m_batch, n_nodes, _ = h.shape
        e_count = int(src.numel())

        g_src = self.w_src(h).view(m_batch, n_nodes, self.n_heads, self.head_dim)
        g_dst = self.w_dst(h).view(m_batch, n_nodes, self.n_heads, self.head_dim)
        v_src = self.w_val(h).view(m_batch, n_nodes, self.n_heads, self.head_dim)
        g_edge = self.w_edge(edge_attr).view(1, e_count, self.n_heads, self.head_dim)

        # Dynamic GATv2 score: a^T LeakyReLU(W_l h_u + W_r h_v + W_e e_{uv})
        pair_act = F.leaky_relu(g_src[:, src] + g_dst[:, dst] + g_edge, negative_slope=0.2)
        scores = (pair_act * self.attn_vec).sum(dim=-1).float()  # (M, E, H) in fp32

        # Numerically stable segment softmax over incoming edges grouped by destination node `dst`
        dst_idx_3d = dst.view(1, e_count, 1).expand(m_batch, e_count, self.n_heads)
        max_per_dst = torch.full(
            (m_batch, n_nodes, self.n_heads),
            -1e9,
            dtype=torch.float32,
            device=h.device,
        )
        max_per_dst.scatter_reduce_(1, dst_idx_3d, scores, reduce="amax", include_self=True)
        exp_scores = torch.exp(scores - max_per_dst.gather(1, dst_idx_3d))

        denom = torch.zeros(
            (m_batch, n_nodes, self.n_heads),
            dtype=torch.float32,
            device=h.device,
        )
        denom.scatter_add_(1, dst_idx_3d, exp_scores)
        alpha = exp_scores / (denom.gather(1, dst_idx_3d) + 1e-9)
        alpha = self.attn_drop(alpha).to(dtype=v_src.dtype)

        msg = alpha.unsqueeze(-1) * v_src[:, src]  # (M, E, H, head_dim)
        agg = torch.zeros(
            (m_batch, n_nodes, self.n_heads, self.head_dim),
            dtype=v_src.dtype,
            device=h.device,
        )
        dst_idx_4d = dst.view(1, e_count, 1, 1).expand(
            m_batch, e_count, self.n_heads, self.head_dim
        )
        agg.scatter_add_(1, dst_idx_4d, msg)
        return self.out_proj(agg.reshape(m_batch, n_nodes, self.d_model))


class SpatioTemporalGATv2Block(nn.Module):
    """Joint 3D Spatial `GATv2` + Causal `L`-Step Temporal Self-Attention + FFN residual block."""

    def __init__(self, cfg: STGATConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        self.norm_sp = nn.LayerNorm(cfg.d_model)
        self.gat_sp = GATv2Conv3DLayer(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            edge_dim=cfg.edge_dim,
            dropout=cfg.dropout,
        )
        self.drop_sp = nn.Dropout(cfg.dropout)

        self.norm_tp = nn.LayerNorm(cfg.d_model)
        self.qkv_tp = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=True)
        self.out_tp = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
        self.drop_tp = nn.Dropout(cfg.dropout)

        self.norm_ff = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=True)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=True)
        self.drop_ff = nn.Dropout(cfg.dropout)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Transform `(B, L, N, D)` tensor via 3D spatial GATv2 and causal temporal attention."""
        b_sz, l_steps, n_nodes, d_dim = h.shape

        # 1. Spatial 3D GATv2 across N voxels at every lag step independently
        h_sp_in = self.norm_sp(h).reshape(b_sz * l_steps, n_nodes, d_dim)
        h_sp_out = self.gat_sp(h_sp_in, src=src, dst=dst, edge_attr=edge_attr)
        h = h + self.drop_sp(h_sp_out.view(b_sz, l_steps, n_nodes, d_dim))

        # 2. Causal temporal multi-head self-attention across L lag steps per voxel
        h_tp_in = self.norm_tp(h).permute(0, 2, 1, 3).reshape(b_sz * n_nodes, l_steps, d_dim)
        qkv = self.qkv_tp(h_tp_in).view(b_sz * n_nodes, l_steps, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B*N, H, L, head_dim)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.drop_tp.p if self.training else 0.0,
            is_causal=True,
        )
        attn_merged = attn_out.transpose(1, 2).contiguous().view(b_sz * n_nodes, l_steps, d_dim)
        tp_proj = self.out_tp(attn_merged).view(b_sz, n_nodes, l_steps, d_dim).permute(0, 2, 1, 3)
        h = h + self.drop_tp(tp_proj)

        # 3. Positionwise FFN
        ff_out = self.fc2(self.drop_ff(F.gelu(self.fc1(self.norm_ff(h)))))
        return h + self.drop_ff(ff_out)


class SpatioTemporalGATv2(nn.Module):
    """3D Route-Grid `SpatioTemporalGATv2` predicting flow, `(q10,q50,q90)`, and `hazard_logit`."""

    def __init__(self, cfg: STGATConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.in_channels, cfg.d_model)
        self.node_emb = nn.Embedding(cfg.num_nodes, cfg.d_model)
        self.band_emb = nn.Embedding(cfg.num_bands, cfg.d_model)
        self.lag_pos_emb = nn.Parameter(torch.zeros(1, cfg.lookback, 1, cfg.d_model))
        self.in_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([SpatioTemporalGATv2Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, 5),
        )
        nn.init.normal_(self.lag_pos_emb, mean=0.0, std=0.02)

    def _augment_self_loops(
        self,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        n_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loop_nodes = torch.arange(n_nodes, dtype=torch.long, device=edge_index.device)
        loop_attr = torch.zeros(
            (n_nodes, self.cfg.edge_dim), dtype=edge_attr.dtype, device=edge_attr.device
        )
        src = torch.cat([edge_index[0].long(), loop_nodes], dim=0)
        dst = torch.cat([edge_index[1].long(), loop_nodes], dim=0)
        attr = torch.cat([edge_attr, loop_attr], dim=0)
        return src, dst, attr

    def forward(
        self,
        x_seq: torch.Tensor,
        *,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        band_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward `(B, L, N, F)` windows -> `y_flow_hat`, non-crossing `(q10,q50,q90)`, logit."""
        _, l_steps, n_nodes, _ = x_seq.shape
        if l_steps > self.cfg.lookback:
            raise ValueError(f"Input L={l_steps} exceeds configured lookback={self.cfg.lookback}")

        node_idx = torch.arange(n_nodes, dtype=torch.long, device=x_seq.device)
        if band_ids is None:
            b_ids = node_idx % self.cfg.num_bands
        else:
            b_ids = band_ids.to(device=x_seq.device, dtype=torch.long)

        spatial_id_emb = (self.node_emb(node_idx) + self.band_emb(b_ids)).view(1, 1, n_nodes, -1)
        pos_slice = self.lag_pos_emb[:, -l_steps:, :, :]
        h = self.in_drop(self.in_proj(x_seq) + spatial_id_emb + pos_slice)

        src, dst, full_edge_attr = self._augment_self_loops(edge_index, edge_attr, n_nodes)
        for blk in self.blocks:
            h = blk(h, src=src, dst=dst, edge_attr=full_edge_attr)

        h_norm = self.final_norm(h)
        h_last = h_norm[:, -1, :, :]
        h_pool = h_norm.mean(dim=1)
        raw = self.head(torch.cat([h_last, h_pool], dim=-1))

        # Strictly positive Poisson rate + smooth non-crossing non-negative count quantiles
        y_flow_hat = F.softplus(raw[..., 0]) + 1e-5
        q50 = F.softplus(raw[..., 1])
        q10 = q50 * torch.sigmoid(raw[..., 2])
        q90 = q50 + F.softplus(raw[..., 3])
        quantiles = torch.stack([q10, q50, q90], dim=-1)
        hazard_logit = raw[..., 4]

        return {
            "y_flow_hat": y_flow_hat,
            "quantiles": quantiles,
            "hazard_logit": hazard_logit,
        }


def count_trainable_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def pinball_loss(
    pred_quantiles: torch.Tensor,
    target: torch.Tensor,
    quantiles: tuple[float, ...] = QUANTILES,
) -> torch.Tensor:
    """Compute mean quantile Pinball loss across `(q10, q50, q90)`."""
    q_t = torch.tensor(quantiles, dtype=pred_quantiles.dtype, device=pred_quantiles.device)
    err = target.unsqueeze(-1) - pred_quantiles
    return torch.maximum(q_t * err, (q_t - 1.0) * err).mean()


def stgat_joint_loss(
    outputs: dict[str, torch.Tensor],
    *,
    y_flow: torch.Tensor,
    y_hazard: torch.Tensor,
    pos_weight: float | torch.Tensor = 1.0,
    pinball_weight: float = 0.50,
    hazard_weight: float = 0.35,
) -> torch.Tensor:
    """Joint `Poisson NLL + Pinball(0.10, 0.50, 0.90) + weighted BCEWithLogits` loss."""
    flow_hat = outputs["y_flow_hat"].float()
    quants = outputs["quantiles"].float()
    haz_logit = outputs["hazard_logit"].float()
    yf = y_flow.float()
    yh = y_hazard.float()

    loss_pois = F.poisson_nll_loss(flow_hat, yf, log_input=False, full=False, eps=1e-6)
    loss_pin = pinball_loss(quants, yf)
    if isinstance(pos_weight, torch.Tensor):
        pw_t = pos_weight.to(device=haz_logit.device, dtype=torch.float32)
    else:
        pw_t = torch.tensor([float(pos_weight)], dtype=torch.float32, device=haz_logit.device)
    loss_bce = F.binary_cross_entropy_with_logits(haz_logit, yh, pos_weight=pw_t)
    return loss_pois + float(pinball_weight) * loss_pin + float(hazard_weight) * loss_bce


def nominal_interval_coverage(
    y_true: np.ndarray,
    q_low: np.ndarray,
    q_high: np.ndarray,
) -> float:
    """Compute empirical coverage rate for a nominal 80% `[q10, q90]` interval."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(q_low, dtype=np.float64).ravel()
    hi = np.asarray(q_high, dtype=np.float64).ravel()
    if y.size == 0:
        return float("nan")
    return float(np.mean((y >= lo) & (y <= hi)))


def _fit_temp_scaler_inline(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    z = np.asarray(logits_val, dtype=np.float64).ravel()
    y = np.asarray(y_val, dtype=np.float64).ravel()
    mask = np.isfinite(z) & np.isfinite(y)
    z, y = z[mask], y[mask]
    if z.size < 8 or np.unique(y).size < 2:
        return 1.0

    def _nll(temp: float) -> float:
        p = np.clip(expit(z / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(0.15, 20.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_graph_split(
    model: SpatioTemporalGATv2,
    x_seq: torch.Tensor,
    *,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    band_ids: torch.Tensor,
    batch_size: int,
    use_bf16: bool,
) -> dict[str, np.ndarray]:
    model.eval()
    n_snaps = x_seq.size(0)
    f_list, q_list, h_list = [], [], []
    with torch.no_grad():
        for start in range(0, n_snaps, batch_size):
            xb = x_seq[start : min(start + batch_size, n_snaps)]
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(
                        xb,
                        edge_index=edge_index,
                        edge_attr=edge_attr,
                        band_ids=band_ids,
                    )
            else:
                out = model(
                    xb,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    band_ids=band_ids,
                )
            f_list.append(out["y_flow_hat"].float().cpu().numpy())
            q_list.append(out["quantiles"].float().cpu().numpy())
            h_list.append(out["hazard_logit"].float().cpu().numpy())
    return {
        "y_flow_hat": np.concatenate(f_list, axis=0),
        "quantiles": np.concatenate(q_list, axis=0),
        "hazard_logit": np.concatenate(h_list, axis=0),
    }


def _summarize_pred_df(pred_df: pd.DataFrame) -> dict[str, Any]:
    yf = pred_df["y_flow"].to_numpy(dtype=np.float64)
    yh = pred_df["y_hazard"].to_numpy(dtype=np.int64)
    f_hat = np.maximum(pred_df["y_flow_hat"].to_numpy(dtype=np.float64), 1e-6)
    p_cal = np.clip(pred_df["p_hazard_cal"].to_numpy(dtype=np.float64), 1e-7, 1.0 - 1e-7)
    q10 = pred_df["q10_flow"].to_numpy(dtype=np.float64)
    q90 = pred_df["q90_flow"].to_numpy(dtype=np.float64)

    has_two_cls = np.unique(yh).size >= 2
    return {
        "n_rows": int(len(pred_df)),
        "poisson_deviance": poisson_deviance(yf, f_hat),
        "rmse": float(math.sqrt(np.mean((yf - f_hat) ** 2))),
        "mae": float(np.mean(np.abs(yf - f_hat))),
        "pr_auc": float(average_precision_score(yh, p_cal)) if has_two_cls else float("nan"),
        "roc_auc": float(roc_auc_score(yh, p_cal)) if has_two_cls else float("nan"),
        "brier": float(np.mean((yh.astype(np.float64) - p_cal) ** 2)),
        "ece_10bin": compute_ece(yh, p_cal, n_bins=10),
        "nominal_80_coverage": nominal_interval_coverage(yf, q10, q90),
        "mean_interval_width_80": float(np.mean(q90 - q10)),
    }


def _compute_val_brier_with_prior_shift(
    raw_logits: np.ndarray,
    y_hazard: np.ndarray,
    *,
    pos_weight: float,
) -> float:
    """Compute Val Brier score after removing `log(pos_weight)` class-reweighting shift."""
    prior_shift = math.log(float(pos_weight)) if float(pos_weight) > 1.0 else 0.0
    shifted = np.clip(np.asarray(raw_logits, dtype=np.float64) - prior_shift, -20.0, 20.0)
    probs = expit(shifted)
    y_arr = np.asarray(y_hazard, dtype=np.float64)
    return float(np.mean((y_arr - probs) ** 2))


def train_and_predict_stgat(
    *,
    graph_data: dict[str, Any],
    cfg: STGATConfig,
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    epochs: int = 22,
    batch_size: int = 16,
    lr: float = 4e-4,
    weight_decay: float = 1e-2,
    patience: int = 5,
    device: str | None = None,
) -> dict[str, Any]:
    """Train 5-seed `SpatioTemporalGATv2` with `bf16` autocast & `Val` early stopping."""
    t0 = time.perf_counter()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    resolved_cfg = cfg.with_overrides(
        num_nodes=int(graph_data["num_nodes"]),
        in_channels=int(graph_data["in_channels"]),
        edge_dim=int(graph_data["edge_dim"]),
    )

    edge_index_t = torch.from_numpy(np.asarray(graph_data["edge_index"], dtype=np.int64)).to(dev)
    edge_attr_t = torch.from_numpy(np.asarray(graph_data["edge_attr"], dtype=np.float32)).to(dev)
    band_ids_t = torch.from_numpy(np.asarray(graph_data["band_ids"], dtype=np.int64)).to(dev)

    tr = graph_data["splits"]["train"]
    va = graph_data["splits"]["val"]
    te = graph_data["splits"]["test"]

    x_tr = torch.from_numpy(tr["x_seq"]).to(dev)
    yf_tr = torch.from_numpy(tr["y_flow"]).to(dev)
    yh_tr = torch.from_numpy(tr["y_hazard"].astype(np.float32)).to(dev)

    x_va = torch.from_numpy(va["x_seq"]).to(dev)
    x_te = torch.from_numpy(te["x_seq"]).to(dev)

    n_tr = x_tr.size(0)
    eval_bs = max(batch_size * 2, 32)

    pos_cnt = max(float(np.sum(tr["y_hazard"] == 1)), 1.0)
    neg_cnt = max(float(np.sum(tr["y_hazard"] == 0)), 1.0)
    # Moderate positive weight cap prevents raw logits from saturating while lifting rare PR-AUC
    pos_w_scalar = float(min(35.0, max(1.0, math.sqrt(neg_cnt / pos_cnt))))
    pos_w_t = torch.tensor([pos_w_scalar], dtype=torch.float32, device=dev)

    seed_summaries: list[dict[str, Any]] = []
    val_flow_seeds, test_flow_seeds = [], []
    val_q_seeds, test_q_seeds = [], []
    val_logit_seeds, test_logit_seeds = [], []
    param_count = 0

    for idx_s, seed_val in enumerate(seeds, start=1):
        t_s = time.perf_counter()
        _seed_everything(int(seed_val))
        model = SpatioTemporalGATv2(resolved_cfg).to(dev)
        param_count = count_trainable_parameters(model)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed_val))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

        best_val_obj = float("inf")
        best_epoch = 1
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, generator=gen).to(dev)
            for start in range(0, n_tr, batch_size):
                b_idx = perm[start : min(start + batch_size, n_tr)]
                xb = x_tr[b_idx]
                yfb = yf_tr[b_idx]
                yhb = yh_tr[b_idx]

                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(
                            xb,
                            edge_index=edge_index_t,
                            edge_attr=edge_attr_t,
                            band_ids=band_ids_t,
                        )
                else:
                    out = model(
                        xb,
                        edge_index=edge_index_t,
                        edge_attr=edge_attr_t,
                        band_ids=band_ids_t,
                    )
                loss = stgat_joint_loss(out, y_flow=yfb, y_hazard=yhb, pos_weight=pos_w_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            sched.step()

            va_ep = _predict_graph_split(
                model,
                x_va,
                edge_index=edge_index_t,
                edge_attr=edge_attr_t,
                band_ids=band_ids_t,
                batch_size=eval_bs,
                use_bf16=use_bf16,
            )
            va_dev = poisson_deviance(va["y_flow"].ravel(), va_ep["y_flow_hat"].ravel())
            va_brier = _compute_val_brier_with_prior_shift(
                va_ep["hazard_logit"].ravel(),
                va["y_hazard"].ravel(),
                pos_weight=pos_w_scalar,
            )
            val_obj = va_dev + 2.0 * va_brier

            if val_obj < best_val_obj - 1e-6:
                best_val_obj = val_obj
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        va_best = _predict_graph_split(
            model,
            x_va,
            edge_index=edge_index_t,
            edge_attr=edge_attr_t,
            band_ids=band_ids_t,
            batch_size=eval_bs,
            use_bf16=use_bf16,
        )
        te_best = _predict_graph_split(
            model,
            x_te,
            edge_index=edge_index_t,
            edge_attr=edge_attr_t,
            band_ids=band_ids_t,
            batch_size=eval_bs,
            use_bf16=use_bf16,
        )

        val_flow_seeds.append(va_best["y_flow_hat"].ravel())
        test_flow_seeds.append(te_best["y_flow_hat"].ravel())
        val_q_seeds.append(va_best["quantiles"].reshape(-1, 3))
        test_q_seeds.append(te_best["quantiles"].reshape(-1, 3))
        val_logit_seeds.append(va_best["hazard_logit"].ravel())
        test_logit_seeds.append(te_best["hazard_logit"].ravel())

        te_dev_s = poisson_deviance(te["y_flow"].ravel(), te_best["y_flow_hat"].ravel())
        te_cov_s = nominal_interval_coverage(
            te["y_flow"].ravel(),
            te_best["quantiles"][..., 0].ravel(),
            te_best["quantiles"][..., 2].ravel(),
        )
        seed_summaries.append(
            {
                "seed": int(seed_val),
                "best_epoch": int(best_epoch),
                "best_val_objective": float(best_val_obj),
                "test_poisson_deviance": float(te_dev_s),
                "test_nominal_80_coverage": float(te_cov_s),
                "elapsed_sec": round(float(time.perf_counter() - t_s), 2),
            }
        )
        print(
            f"[ST-GATv2 {param_count / 1e6:.2f}M] seed {idx_s}/{len(seeds)} (s={seed_val}) "
            f"| best_ep={best_epoch}/{epochs} | val_obj={best_val_obj:.4f} "
            f"| test_dev={te_dev_s:.4f} | 80%cov={100.0 * te_cov_s:.1f}%",
            flush=True,
        )

    del x_tr, yf_tr, yh_tr, x_va, x_te
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    ens_val_flow = np.mean(val_flow_seeds, axis=0)
    ens_test_flow = np.mean(test_flow_seeds, axis=0)
    ens_val_q = np.mean(val_q_seeds, axis=0)
    ens_test_q = np.mean(test_q_seeds, axis=0)
    ens_val_logit = np.mean(val_logit_seeds, axis=0)
    ens_test_logit = np.mean(test_logit_seeds, axis=0)

    # Fit 1-parameter Temperature Scaling + prior bias offset strictly on Val logits
    # (compensates for pos_weight shift so calibrated probabilities match empirical base rate)
    val_y_haz = va["y_hazard"].ravel().astype(np.float64)
    val_pos_rate = float(np.clip(np.mean(val_y_haz), 1e-5, 1.0 - 1e-5))
    prior_shift = math.log(pos_w_scalar) if pos_w_scalar > 1.0 else 0.0
    shifted_val_logit = ens_val_logit - prior_shift
    shifted_test_logit = ens_test_logit - prior_shift
    temp = _fit_temp_scaler_inline(shifted_val_logit, val_y_haz)
    ens_val_prob = np.clip(expit(shifted_val_logit / max(temp, 1e-3)), 1e-7, 1.0 - 1e-7)
    ens_test_prob = np.clip(expit(shifted_test_logit / max(temp, 1e-3)), 1e-7, 1.0 - 1e-7)

    val_pred_df = va["meta_df"].copy().reset_index(drop=True)
    val_pred_df["y_flow_hat"] = ens_val_flow
    val_pred_df["q10_flow"] = ens_val_q[:, 0]
    val_pred_df["q50_flow"] = ens_val_q[:, 1]
    val_pred_df["q90_flow"] = ens_val_q[:, 2]
    val_pred_df["hazard_logit"] = shifted_val_logit
    val_pred_df["p_hazard_cal"] = ens_val_prob

    test_pred_df = te["meta_df"].copy().reset_index(drop=True)
    test_pred_df["y_flow_hat"] = ens_test_flow
    test_pred_df["q10_flow"] = ens_test_q[:, 0]
    test_pred_df["q50_flow"] = ens_test_q[:, 1]
    test_pred_df["q90_flow"] = ens_test_q[:, 2]
    test_pred_df["hazard_logit"] = shifted_test_logit
    test_pred_df["p_hazard_cal"] = ens_test_prob

    full_metrics = _summarize_pred_df(test_pred_df)
    act_sub = test_pred_df.loc[test_pred_df["has_active_neighborhood"].astype(bool)]
    active_metrics = _summarize_pred_df(act_sub) if not act_sub.empty else full_metrics

    return {
        "config": asdict(resolved_cfg),
        "param_count": int(param_count),
        "seeds": [int(s) for s in seeds],
        "bf16_autocast": bool(use_bf16),
        "pos_weight_used": pos_w_scalar,
        "val_base_hazard_rate": val_pos_rate,
        "val_temperature": float(temp),
        "seed_summaries": seed_summaries,
        "test_metrics_full": full_metrics,
        "test_metrics_active_corridor": active_metrics,
        "test_nominal_80_coverage_full": float(full_metrics["nominal_80_coverage"]),
        "test_nominal_80_coverage_active": float(active_metrics["nominal_80_coverage"]),
        "elapsed_sec": round(float(time.perf_counter() - t0), 2),
        "val_pred_df": val_pred_df,
        "test_pred_df": test_pred_df,
    }


__all__ = [
    "QUANTILES",
    "STGATConfig",
    "STGAT_1M_CONFIG",
    "STGAT_10M_CONFIG",
    "SpatioTemporalGATv2",
    "count_trainable_parameters",
    "nominal_interval_coverage",
    "pinball_loss",
    "stgat_joint_loss",
    "train_and_predict_stgat",
]
