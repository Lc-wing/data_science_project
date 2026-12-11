"""Section 2 & 3.1 DeBERTa-v3-base (184M) Masked FAA Narrative Fine-Tuning & 240-Gold Audit."""

from __future__ import annotations

import math
import re
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from airspace_grid.config import RANDOM_SEED
from airspace_grid.evaluation import compute_ece

DEFAULT_DEBERTA_MODEL: str = "microsoft/deberta-v3-base"

_LEAK_CHECK_RE = re.compile(
    r"\b(?:EVASIVE|NMAC|NOTIFIED|NTFYD|NTFD|LAW\s+ENFORCEMENT)\b",
    re.IGNORECASE,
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


class DebertaMultiTaskModel(nn.Module):
    """Encoder wrapper predicting 3 FAA tactical flags + altitude presence & log1p(altitude_ft)."""

    def __init__(self, encoder: nn.Module, dropout: float = 0.15) -> None:
        super().__init__()
        self.encoder = encoder
        hidden_size = int(getattr(getattr(encoder, "config", None), "hidden_size", 768))
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 5),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Mean-pool masked token states -> `task_logits [B, 3]`, `alt_known_logit`, `log_alt`."""
        enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = enc_out.last_hidden_state
        mask_f = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        pooled = (hidden * mask_f).sum(dim=1) / torch.clamp(mask_f.sum(dim=1), min=1.0)
        raw = self.head(self.drop(self.norm(pooled)))
        return {
            "task_logits": raw[:, :3],
            "alt_known_logit": raw[:, 3],
            "log_alt_pred": F.softplus(raw[:, 4]),
        }


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(accuracy_score(yt, yp)),
        "support_pos": int(np.sum(yt == 1)),
        "pred_pos": int(np.sum(yp == 1)),
        "n_rows": int(yt.size),
    }


def evaluate_faa_predictions_on_gold_240(
    gold_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    model_name: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Score neural/LLM extraction predictions on `faa_gold_audit_240.csv` (19-column schema)."""
    merged = gold_df.merge(pred_df, on="incident_id", how="inner", validate="one_to_one").copy()
    if len(merged) != len(gold_df):
        raise ValueError(
            f"Prediction count mismatch on gold_df: got {len(merged)}, expected {len(gold_df)}."
        )

    partitions: list[tuple[str, pd.DataFrame]] = [("all_240", merged)]
    for sp in ("train", "val", "test"):
        sub = merged.loc[merged["split"] == sp]
        if not sub.empty:
            partitions.append((f"{sp}_{len(sub)}", sub))

    summary_by_scope: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []

    for scope_name, sub in partitions:
        m_exc = _binary_metrics(
            sub["gold_exceeds_400ft"].to_numpy(), sub["pred_exceeds_400ft"].to_numpy()
        )
        m_apch = _binary_metrics(
            sub["gold_is_approach_departure"].to_numpy(),
            sub["pred_is_approach_departure"].to_numpy(),
        )
        m_close = _binary_metrics(
            sub["gold_is_close_or_evasive"].to_numpy(),
            sub["pred_is_close_or_evasive"].to_numpy(),
        )
        macro_f1 = float((m_exc["f1"] + m_apch["f1"] + m_close["f1"]) / 3.0)

        g_alt = pd.to_numeric(sub["gold_uas_altitude_ft"], errors="coerce").to_numpy(dtype=float)
        p_alt = pd.to_numeric(sub["pred_uas_altitude_ft"], errors="coerce").to_numpy(dtype=float)
        g_known = np.isfinite(g_alt)
        p_known = np.isfinite(p_alt)
        both_known = g_known & p_known
        both_missing = (~g_known) & (~p_known)
        exact_all = float(
            np.mean(
                both_missing
                | (both_known & (np.abs(np.where(both_known, p_alt - g_alt, 0.0)) <= 25.0))
            )
        )
        if int(np.sum(g_known)) > 0:
            exact_known = float(
                np.sum(both_known & (np.abs(np.where(both_known, p_alt - g_alt, 1e9)) <= 25.0))
                / float(np.sum(g_known))
            )
            within_50_known = float(
                np.sum(both_known & (np.abs(np.where(both_known, p_alt - g_alt, 1e9)) <= 50.0))
                / float(np.sum(g_known))
            )
            cov_known = float(np.sum(both_known) / float(np.sum(g_known)))
        else:
            exact_known = float("nan")
            within_50_known = float("nan")
            cov_known = float("nan")

        mae_ft = (
            float(np.mean(np.abs(p_alt[both_known] - g_alt[both_known])))
            if int(np.sum(both_known)) > 0
            else float("nan")
        )
        leak_hits = int(
            sum(
                1
                for txt in sub["masked_pre_outcome_text"].fillna("").astype(str).tolist()
                if _LEAK_CHECK_RE.search(txt)
            )
        )

        scope_key = "test" if scope_name.startswith("test_") else scope_name
        summary_by_scope[scope_key] = {
            "n_rows": int(len(sub)),
            "exceeds_400ft": m_exc,
            "is_approach_departure": m_apch,
            "is_close_or_evasive": m_close,
            "macro_f1_3task": macro_f1,
            "uas_altitude_mae_ft": mae_ft,
            "masked_text_leak_count": leak_hits,
        }
        table_rows.append(
            {
                "model": model_name,
                "split_scope": scope_key,
                "n_rows": int(len(sub)),
                "exceeds_400ft_precision": m_exc["precision"],
                "exceeds_400ft_recall": m_exc["recall"],
                "exceeds_400ft_f1": m_exc["f1"],
                "is_approach_departure_precision": m_apch["precision"],
                "is_approach_departure_recall": m_apch["recall"],
                "is_approach_departure_f1": m_apch["f1"],
                "is_close_or_evasive_precision": m_close["precision"],
                "is_close_or_evasive_recall": m_close["recall"],
                "is_close_or_evasive_f1": m_close["f1"],
                "macro_f1_3task": macro_f1,
                "uas_altitude_mae_ft": mae_ft,
                "uas_altitude_exact_match": exact_all,
                "uas_altitude_known_exact_match": exact_known,
                "uas_altitude_within_50ft_known": within_50_known,
                "uas_altitude_coverage": cov_known,
                "masked_text_leak_count": leak_hits,
            }
        )

    return summary_by_scope, pd.DataFrame(table_rows)


def _fit_temperature(logits_val: np.ndarray, y_val: np.ndarray) -> float:
    z = np.asarray(logits_val, dtype=np.float64).ravel()
    y = np.asarray(y_val, dtype=np.float64).ravel()
    if z.size < 10 or np.unique(y).size < 2:
        return 1.0

    def _nll(t_val: float) -> float:
        p = np.clip(expit(z / t_val), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(0.15, 15.0), method="bounded")
    return float(res.x) if res.success else 1.0


def run_deberta_faa_benchmark(
    *,
    faa_incidents_df: pd.DataFrame,
    faa_gold_df: pd.DataFrame,
    model_id: str = DEFAULT_DEBERTA_MODEL,
    allow_weight_download: bool = False,
    max_seq_len: int = 256,
    epochs: int = 3,
    train_batch_size: int = 32,
    eval_batch_size: int = 64,
    lr: float = 2e-5,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Fine-tune `microsoft/deberta-v3-base` on `<= FY24_Q4` masked reports; test `FY26` & Gold."""
    _require_cuda_and_flag(
        allow_weight_download=allow_weight_download, component=f"deberta:{model_id}"
    )

    from transformers import AutoConfig, AutoModel, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda")
    use_bf16 = torch.cuda.is_bf16_supported()

    hf_cfg = AutoConfig.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    encoder = AutoModel.from_pretrained(model_id)
    model = DebertaMultiTaskModel(encoder).to(dev)
    param_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    # Strictly hold out any Val/Test gold incident IDs from training (already split-aligned)
    holdout_gold_ids = set(
        faa_gold_df.loc[faa_gold_df["split"].isin(["val", "test"]), "incident_id"].astype(str)
    )
    tr_df = faa_incidents_df.loc[
        (faa_incidents_df["split"] == "train")
        & (~faa_incidents_df["incident_id"].astype(str).isin(holdout_gold_ids))
    ].reset_index(drop=True)
    va_df = faa_incidents_df.loc[faa_incidents_df["split"] == "val"].reset_index(drop=True)
    te_df = faa_incidents_df.loc[faa_incidents_df["split"] == "test"].reset_index(drop=True)

    tr_texts = tr_df["masked_pre_outcome_text"].fillna("").astype(str).tolist()
    y_tr_tasks = tr_df[
        ["exceeds_400ft", "is_approach_departure", "is_close_or_evasive"]
    ].to_numpy(dtype=np.float32)
    y_tr_alt_known = tr_df["altitude_known"].astype(float).to_numpy(dtype=np.float32)
    y_tr_log_alt = np.log1p(
        np.maximum(tr_df["uas_altitude_ft"].fillna(0.0).to_numpy(dtype=np.float32), 0.0)
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_tr = len(tr_df)
    total_steps = max(1, math.ceil(n_tr / train_batch_size) * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    rng = np.random.default_rng(seed)

    def _infer_df(mdl: DebertaMultiTaskModel, df_in: pd.DataFrame) -> dict[str, np.ndarray]:
        mdl.eval()
        txts = df_in["masked_pre_outcome_text"].fillna("").astype(str).tolist()
        tl_list, ak_list, la_list = [], [], []
        with torch.no_grad():
            for st in range(0, len(txts), eval_batch_size):
                enc = tokenizer(
                    txts[st : st + eval_batch_size],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_len,
                ).to(dev)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = mdl(enc["input_ids"], enc["attention_mask"])
                else:
                    out = mdl(enc["input_ids"], enc["attention_mask"])
                tl_list.append(out["task_logits"].float().cpu().numpy())
                ak_list.append(out["alt_known_logit"].float().cpu().numpy())
                la_list.append(out["log_alt_pred"].float().cpu().numpy())
        return {
            "task_logits": np.concatenate(tl_list, axis=0),
            "alt_known_logit": np.concatenate(ak_list, axis=0),
            "log_alt_pred": np.concatenate(la_list, axis=0),
        }

    best_val_pr = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        for st in range(0, n_tr, train_batch_size):
            idx = order[st : st + train_batch_size]
            batch_txt = [tr_texts[int(i)] for i in idx]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            ).to(dev)
            yt = torch.tensor(y_tr_tasks[idx], dtype=torch.float32, device=dev)
            yak = torch.tensor(y_tr_alt_known[idx], dtype=torch.float32, device=dev)
            yla = torch.tensor(y_tr_log_alt[idx], dtype=torch.float32, device=dev)

            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(enc["input_ids"], enc["attention_mask"])
            else:
                out = model(enc["input_ids"], enc["attention_mask"])

            loss_cls = F.binary_cross_entropy_with_logits(out["task_logits"].float(), yt)
            loss_ak = F.binary_cross_entropy_with_logits(out["alt_known_logit"].float(), yak)
            known_mask = yak > 0.5
            loss_alt = (
                F.smooth_l1_loss(out["log_alt_pred"].float()[known_mask], yla[known_mask])
                if bool(known_mask.any())
                else torch.tensor(0.0, device=dev)
            )
            loss = loss_cls + 0.25 * loss_ak + 0.25 * loss_alt
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            sched.step()

        va_out = _infer_df(model, va_df)
        va_pr = float(
            average_precision_score(
                va_df["is_close_or_evasive"].to_numpy(dtype=int),
                expit(va_out["task_logits"][:, 2]),
            )
        )
        if va_pr > best_val_pr:
            best_val_pr = va_pr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[DeBERTa-v3] Epoch {ep}/{epochs} | FY25_val_PR_AUC={va_pr:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    va_final = _infer_df(model, va_df)
    te_final = _infer_df(model, te_df)
    gold_final = _infer_df(model, faa_gold_df)

    # Fit Temperature Scaling strictly on FY25 Val for each of the 3 classification tasks
    temps = [
        _fit_temperature(va_final["task_logits"][:, j], va_df[col].to_numpy(dtype=int))
        for j, col in enumerate(("exceeds_400ft", "is_approach_departure", "is_close_or_evasive"))
    ]

    # FY26 Holdout evaluation (1,790 rows)
    te_p_close = np.clip(expit(te_final["task_logits"][:, 2] / temps[2]), 1e-7, 1.0 - 1e-7)
    y_te_close = te_df["is_close_or_evasive"].to_numpy(dtype=int)
    fy26_metrics = {
        "n_rows": len(te_df),
        "pr_auc": float(average_precision_score(y_te_close, te_p_close)),
        "roc_auc": float(roc_auc_score(y_te_close, te_p_close)),
        "brier": float(np.mean((y_te_close.astype(float) - te_p_close) ** 2)),
        "ece_10bin": compute_ece(y_te_close, te_p_close, n_bins=10),
        "f1_at_05": _binary_metrics(y_te_close, (te_p_close >= 0.5).astype(int))["f1"],
        "val_temperature_close_evasive": temps[2],
    }

    # 240-row Gold Audit structured extraction evaluation
    gold_p = np.column_stack(
        [expit(gold_final["task_logits"][:, j] / temps[j]) for j in range(3)]
    )
    gold_ak = expit(gold_final["alt_known_logit"]) >= 0.5
    gold_alt_ft = np.where(
        gold_ak,
        np.round(np.expm1(np.clip(gold_final["log_alt_pred"], 0.0, 11.0)) / 50.0) * 50.0,
        np.nan,
    )
    gold_pred_df = pd.DataFrame(
        {
            "incident_id": faa_gold_df["incident_id"].astype(str),
            "pred_uas_altitude_ft": gold_alt_ft,
            "pred_exceeds_400ft": (gold_p[:, 0] >= 0.5).astype(int),
            "pred_is_approach_departure": (gold_p[:, 1] >= 0.5).astype(int),
            "pred_is_close_or_evasive": (gold_p[:, 2] >= 0.5).astype(int),
            "p_close_or_evasive_cal": gold_p[:, 2],
        }
    )
    gold_summary, gold_table_df = evaluate_faa_predictions_on_gold_240(
        faa_gold_df, gold_pred_df, model_name="deberta_v3_base"
    )

    fy26_scores_df = te_df[["incident_id", "fiscal_quarter", "is_close_or_evasive"]].copy()
    fy26_scores_df["deberta_close_logit"] = te_final["task_logits"][:, 2]
    fy26_scores_df["p_close_deberta_cal"] = te_p_close

    revision = str(getattr(hf_cfg, "_commit_hash", None) or "unknown")
    elapsed = round(float(time.perf_counter() - t0), 2)
    del model, encoder
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "revision": revision,
        "param_count": param_count,
        "train_rows": n_tr,
        "val_rows": len(va_df),
        "test_rows_fy26": len(te_df),
        "fy26_holdout_conflict_metrics": fy26_metrics,
        "gold_240_summary": gold_summary,
        "elapsed_sec": elapsed,
        "gold_table_df": gold_table_df,
        "gold_pred_df": gold_pred_df,
        "fy26_scores_df": fy26_scores_df,
    }


__all__ = [
    "DEFAULT_DEBERTA_MODEL",
    "DebertaMultiTaskModel",
    "evaluate_faa_predictions_on_gold_240",
    "run_deberta_faa_benchmark",
]
