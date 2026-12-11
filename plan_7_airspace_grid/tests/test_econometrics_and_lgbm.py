"""Task 4 TDD tests: evaluation metrics, H1a/H1b econometrics, Val-only calibration & TreeSHAP."""

from __future__ import annotations

import json
import math

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from shapely.geometry import box
from sklearn.metrics import mean_poisson_deviance

from airspace_grid.analysis.layer1_faa_static import (
    compute_hub_morans_i,
    evaluate_regex_parser_on_gold,
    fit_exposure_nb_glm,
    run_h1a_faa_static_analysis,
)
from airspace_grid.analysis.layer2_econometrics import (
    bartlett_driscoll_kraay_meat,
    fit_cell_fe_poisson_dk,
    run_h1b_trajair_panel_econometrics,
)
from airspace_grid.analysis.layer2_lgbm_shap import (
    compute_treeshap_explanations,
    fit_val_oof_calibrator,
    run_h2_cpu_baselines_and_lgbm,
)
from airspace_grid.config import ProjectPaths, sha256_file, utc_now_iso
from airspace_grid.evaluation import (
    compute_ece,
    day_block_bootstrap_ci,
    hln_dm_test,
    holm_adjust,
    poisson_deviance,
)


def test_poisson_deviance_exact_properties() -> None:
    """Verify Poisson deviance identity at y == mu, sklearn parity, and zero-prediction safety."""
    y = np.array([0.0, 1.0, 3.0, 0.0, 5.0], dtype=np.float64)
    assert poisson_deviance(y, y) == pytest.approx(0.0, abs=1e-12)

    mu_pos = np.array([0.2, 1.4, 2.1, 0.5, 4.0], dtype=np.float64)
    expected = float(mean_poisson_deviance(y, mu_pos))
    assert poisson_deviance(y, mu_pos) == pytest.approx(expected, rel=1e-11, abs=1e-12)
    assert poisson_deviance(y, mu_pos) > 0.0

    # Zero prediction when y > 0 should remain finite and strictly positive (no NaN/inf)
    mu_with_zero = np.array([0.0, 0.0, 2.5, 0.0, 4.5], dtype=np.float64)
    dev_zero = poisson_deviance(y, mu_with_zero)
    assert math.isfinite(dev_zero)
    assert dev_zero > poisson_deviance(y, mu_pos)


def test_compute_ece_10bin_calibration() -> None:
    """Verify 10-bin ECE equals zero when calibrated within bins and matches closed form."""
    # Construct 100 observations across two bins:
    # 60 obs at p=0.10 with exactly 6 positives (empirical rate = 0.10)
    # 40 obs at p=0.80 with exactly 32 positives (empirical rate = 0.80)
    y_cal = np.array([1] * 6 + [0] * 54 + [1] * 32 + [0] * 8, dtype=np.float64)
    p_cal = np.array([0.10] * 60 + [0.80] * 40, dtype=np.float64)
    assert compute_ece(y_cal, p_cal, n_bins=10) == pytest.approx(0.0, abs=1e-12)

    # Miscalibrated predictions:
    # 60 obs at p=0.25 with empirical rate 0.10 -> |0.10 - 0.25| = 0.15 (weight 0.60)
    # 40 obs at p=0.95 with empirical rate 0.80 -> |0.80 - 0.95| = 0.15 (weight 0.40)
    p_miscal = np.array([0.25] * 60 + [0.95] * 40, dtype=np.float64)
    ece_val = compute_ece(y_cal, p_miscal, n_bins=10)
    assert ece_val == pytest.approx(0.15, abs=1e-12)
    assert 0.0 <= ece_val <= 1.0


def test_day_block_bootstrap_ci_determinism_and_dominance() -> None:
    """Verify day-block bootstrap uses exact positional signature, determinism, and day blocking."""
    rng = np.random.default_rng(123)
    day_ids = np.repeat([f"2021-04-{d:02d}" for d in range(1, 13)], 25)
    y_true = rng.poisson(1.5, size=len(day_ids)).astype(np.float64)
    # Model A is consistently closer to y_true than Model B on every single day block
    pred_a = np.maximum(0.05, y_true + rng.normal(0.0, 0.15, size=len(day_ids)))
    pred_b = np.maximum(0.05, y_true + 1.25 + rng.normal(0.0, 0.15, size=len(day_ids)))

    def rmse_fn(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(np.sqrt(np.mean((yt - yp) ** 2)))

    res1 = day_block_bootstrap_ci(y_true, pred_a, pred_b, day_ids, rmse_fn, n_boot=400, seed=42)
    res2 = day_block_bootstrap_ci(y_true, pred_a, pred_b, day_ids, rmse_fn, n_boot=400, seed=42)
    assert res1["diff_estimate"] == pytest.approx(res2["diff_estimate"], abs=1e-12)
    assert res1["ci_low"] == pytest.approx(res2["ci_low"], abs=1e-12)
    assert res1["ci_high"] == pytest.approx(res2["ci_high"], abs=1e-12)
    # Model A has strictly lower RMSE than Model B -> diff (A - B) < 0 and 95% CI strictly < 0
    assert res1["diff_estimate"] < 0.0
    assert res1["ci_high"] < 0.0

    # Identical predictions yield exact zero difference CI
    res_same = day_block_bootstrap_ci(y_true, pred_a, pred_a, day_ids, rmse_fn, n_boot=200, seed=42)
    assert res_same["diff_estimate"] == pytest.approx(0.0, abs=1e-12)
    assert res_same["ci_low"] == pytest.approx(0.0, abs=1e-12)
    assert res_same["ci_high"] == pytest.approx(0.0, abs=1e-12)


def test_hln_dm_and_holm_adjust_identities() -> None:
    """Verify h=1 HLN-DM matches paired Student-t exactly and step-down Holm preserves order."""
    rng = np.random.default_rng(7)
    t_len = 60
    loss_b = rng.uniform(0.4, 0.9, size=t_len)
    loss_a = loss_b - 0.12 + rng.normal(0.0, 0.08, size=t_len)

    res = hln_dm_test(loss_a, loss_b, h=1)
    diff = loss_a - loss_b
    expected_t = float(np.mean(diff) / (np.std(diff, ddof=1) / math.sqrt(t_len)))
    expected_p = float(2.0 * stats.t.sf(abs(expected_t), df=t_len - 1))

    assert res["hln_stat"] == pytest.approx(expected_t, rel=1e-10, abs=1e-12)
    assert res["p_value"] == pytest.approx(expected_p, rel=1e-10, abs=1e-12)
    assert res["hln_stat"] < 0.0
    assert res["p_value"] < 0.001

    # Equal loss vectors -> stat=0, p=1
    res_tie = hln_dm_test(loss_a, loss_a, h=1)
    assert res_tie["hln_stat"] == pytest.approx(0.0, abs=1e-12)
    assert res_tie["p_value"] == pytest.approx(1.0, abs=1e-12)

    # Holm-Bonferroni step-down check:
    # sorted: 0.005 (*4=0.02), 0.02 (*3=0.06), 0.04 (*2=0.08), 0.60 (*1=0.60)
    raw_p = [0.04, 0.005, 0.02, 0.60]
    adj_p = holm_adjust(raw_p)
    assert adj_p == pytest.approx([0.08, 0.02, 0.06, 0.60], abs=1e-12)

    # Cumulative max enforcement: 0.01 (*3=0.03), 0.012 (*2=0.024 -> max=0.03), 0.80 (*1=0.80)
    assert holm_adjust([0.012, 0.01, 0.80]) == pytest.approx([0.03, 0.03, 0.80], abs=1e-12)


def test_exposure_offset_nb_glm_invariance() -> None:
    """Verify rescaling exposure shifts intercept by -log(c) while NB GLM slopes stay invariant."""
    rng = np.random.default_rng(42)
    n_airports = 30
    quarters = ["FY23_Q1", "FY23_Q2", "FY23_Q3", "FY23_Q4"]
    rows = []
    for a_idx in range(n_airports):
        faaid = f"AP{a_idx:02d}"
        aclass = ["B", "C", "D"][a_idx % 3]
        cliff = float(rng.normal(0.0, 1.0))
        pzero = float(rng.uniform(0.05, 0.45))
        for fq in quarters:
            exp_n = int(rng.integers(5, 40))
            rate = math.exp(-1.5 + 0.35 * cliff + 0.60 * pzero + (0.25 if aclass == "B" else 0.0))
            cnt = int(rng.negative_binomial(n=4, p=4.0 / (4.0 + exp_n * rate)))
            rows.append(
                {
                    "airport_faaid": faaid,
                    "fiscal_quarter": fq,
                    "airspace_class": aclass,
                    "ceiling_cliff_index": cliff,
                    "pct_zero_ceiling": pzero,
                    "total_sightings": exp_n,
                    "close_or_evasive_count": cnt,
                }
            )
    df = pd.DataFrame(rows)

    fit_base = fit_exposure_nb_glm(
        df,
        y_col="close_or_evasive_count",
        exposure_col="total_sightings",
        x_cols=["ceiling_cliff_index", "pct_zero_ceiling"],
        fe_col="airspace_class",
        reference_fe="D",
        cluster_col="airport_faaid",
        alpha=0.25,
    )

    scale_c = 10.0
    df_scaled = df.copy()
    df_scaled["total_sightings"] = df_scaled["total_sightings"] * scale_c
    fit_scaled = fit_exposure_nb_glm(
        df_scaled,
        y_col="close_or_evasive_count",
        exposure_col="total_sightings",
        x_cols=["ceiling_cliff_index", "pct_zero_ceiling"],
        fe_col="airspace_class",
        reference_fe="D",
        cluster_col="airport_faaid",
        alpha=0.25,
    )

    base_coefs = {r["term"]: r for r in fit_base["coefficients"]}
    scaled_coefs = {r["term"]: r for r in fit_scaled["coefficients"]}

    # Intercept shifts by exactly -log(10), while all slope & FE terms and their SEs are invariant
    assert scaled_coefs["const"]["coef"] == pytest.approx(
        base_coefs["const"]["coef"] - math.log(scale_c), abs=1e-7
    )
    for term in ("ceiling_cliff_index", "pct_zero_ceiling"):
        assert scaled_coefs[term]["coef"] == pytest.approx(base_coefs[term]["coef"], abs=1e-7)
        assert scaled_coefs[term]["se_cluster"] == pytest.approx(
            base_coefs[term]["se_cluster"], abs=1e-7
        )
        assert scaled_coefs[term]["se_hc3"] == pytest.approx(base_coefs[term]["se_hc3"], abs=1e-7)
    np.testing.assert_allclose(fit_scaled["fitted_mu"], fit_base["fitted_mu"], rtol=1e-7, atol=1e-7)


def test_bartlett_driscoll_kraay_psd_and_cell_fe_poisson_equivalence() -> None:
    """Verify Bartlett DK meat is PSD and O(N*k) cell-FE Poisson matches explicit cell-dummy GLM."""
    rng = np.random.default_rng(99)
    n_cells = 8
    n_times = 32
    # Check PSD property on arbitrary random score matrix
    random_scores = rng.normal(size=(n_cells * n_times, 4))
    time_codes = np.tile(np.arange(n_times), n_cells)
    meat = bartlett_driscoll_kraay_meat(random_scores, time_codes, n_periods=n_times, maxlags=5)
    np.testing.assert_allclose(meat, meat.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(meat)
    assert float(np.min(eigvals)) >= -1e-11

    # Construct synthetic panel where every cell has positive total count Y_g > 0
    records = []
    alpha_true = rng.uniform(-0.8, 0.8, size=n_cells)
    for g in range(n_cells):
        for t in range(n_times):
            x1 = float(rng.normal(0.0, 1.0))
            x2 = float(rng.uniform(0.0, 2.0))
            mu = math.exp(alpha_true[g] - 0.35 * x1 + 0.50 * x2)
            y = int(rng.poisson(mu))
            records.append(
                {
                    "cell_id": f"C_{g:02d}",
                    "date": f"2021-01-{(t // 8) + 1:02d}",
                    "window_idx": int(t % 8),
                    "abs_wind_cross_ms_t": x1,
                    "neighbor_inflow_t": x2,
                    "y_flow": float(y),
                }
            )
    panel = pd.DataFrame(records)
    # Guarantee Y_g > 0 for every cell in the equivalence test
    for _cid, grp in panel.groupby("cell_id"):
        if grp["y_flow"].sum() == 0:
            panel.loc[grp.index[0], "y_flow"] = 1.0

    x_cols = ["abs_wind_cross_ms_t", "neighbor_inflow_t"]
    fe_fit = fit_cell_fe_poisson_dk(
        panel,
        y_col="y_flow",
        x_cols=x_cols,
        entity_col="cell_id",
        time_cols=("date", "window_idx"),
        maxlags=4,
        ridge=0.0,
    )

    # Compare against explicit dense cell-dummy Poisson GLM in statsmodels + Schur Bartlett DK
    work = panel.sort_values(["date", "window_idx", "cell_id"], kind="mergesort").reset_index(
        drop=True
    )
    dummies = pd.get_dummies(work["cell_id"], dtype=float)
    design = pd.concat([work[x_cols].astype(float), dummies], axis=1)
    glm_res = sm.GLM(
        work["y_flow"].to_numpy(dtype=float), design, family=sm.families.Poisson()
    ).fit(tol=1e-12, maxiter=100)
    beta_ref = glm_res.params[x_cols].to_numpy(dtype=float)
    np.testing.assert_allclose(fe_fit["beta"], beta_ref, rtol=1e-7, atol=1e-8)

    # Full (k + G) sandwich covariance with identical Bartlett time-clustered meat & dof_scale
    x_full = design.to_numpy(dtype=float)
    mu_ref = glm_res.mu
    resid_ref = work["y_flow"].to_numpy(dtype=float) - mu_ref
    t_keys = list(zip(work["date"], work["window_idx"], strict=True))
    uniq_t = sorted(set(t_keys))
    t_codes = np.array([uniq_t.index(k) for k in t_keys], dtype=np.int64)
    scores_full = x_full * resid_ref[:, None]
    meat_full = bartlett_driscoll_kraay_meat(scores_full, t_codes, n_periods=len(uniq_t), maxlags=4)
    bread_inv_full = np.linalg.inv(x_full.T @ (mu_ref[:, None] * x_full))
    n_obs = len(work)
    dof_scale = (n_obs / (n_obs - len(x_cols) - n_cells)) * (len(uniq_t) / (len(uniq_t) - 1.0))
    cov_full = dof_scale * (bread_inv_full @ meat_full @ bread_inv_full)
    cov_beta_ref = cov_full[: len(x_cols), : len(x_cols)]

    np.testing.assert_allclose(fe_fit["cov"], cov_beta_ref, rtol=1e-6, atol=1e-8)
    assert float(np.min(np.linalg.eigvalsh(fe_fit["cov"]))) >= -1e-12


def test_val_only_oof_calibration_never_touches_test() -> None:
    """Verify 4-block Val OOF calibration improves calibration and never touches Test."""
    rng = np.random.default_rng(42)
    val_days = np.repeat([f"2021-03-{d:02d}" for d in range(18, 26)], 150)
    logits_val = rng.normal(-2.5, 1.2, size=len(val_days))
    true_prob_val = 1.0 / (1.0 + np.exp(-logits_val))
    y_val = rng.binomial(1, true_prob_val).astype(np.int64)
    # Distorted raw scores (overconfident & shifted upward, mimicking uncalibrated scores)
    p_val_raw = 1.0 / (1.0 + np.exp(-(1.8 * logits_val + 2.2)))

    logits_test = rng.normal(-2.5, 1.2, size=600)
    p_test_raw = 1.0 / (1.0 + np.exp(-(1.8 * logits_test + 2.2)))

    cal_a = fit_val_oof_calibrator(y_val, p_val_raw, val_days, n_blocks=4, seed=42)
    p_test_cal_a = cal_a["predict"](p_test_raw)

    # Calibration must strictly reduce Val OOF Brier and ECE compared to distorted raw scores
    raw_brier = float(np.mean((y_val - p_val_raw) ** 2))
    oof_brier = float(np.mean((y_val - cal_a["val_oof_pred"]) ** 2))
    assert oof_brier < raw_brier
    assert compute_ece(y_val, cal_a["val_oof_pred"], n_bins=10) < compute_ece(
        y_val, p_val_raw, n_bins=10
    )

    # Fit calibrator a second time: notice Test labels are not even an input parameter, and
    # Val block 3 OOF predictions must NOT depend on Val block 3 labels!
    block_ids = cal_a["val_block_assignment"]
    y_val_perturbed_last_block = y_val.copy()
    y_val_perturbed_last_block[block_ids == 3] = 1 - y_val_perturbed_last_block[block_ids == 3]
    cal_perturbed = fit_val_oof_calibrator(
        y_val_perturbed_last_block, p_val_raw, val_days, n_blocks=4, seed=42
    )
    # Block 3's own OOF predictions come strictly from blocks {0, 1, 2}, so they are 100% identical!
    np.testing.assert_allclose(
        cal_a["val_oof_pred"][block_ids == 3],
        cal_perturbed["val_oof_pred"][block_ids == 3],
        atol=1e-12,
    )
    assert np.all((p_test_cal_a >= 0.0) & (p_test_cal_a <= 1.0))


def test_treeshap_train_only_background_and_additivity() -> None:
    """Verify TreeSHAP uses Train-only background and satisfies < 1e-4 additivity on flow/hazard."""
    rng = np.random.default_rng(42)
    cols = ["flow_t", "neighbor_inflow_t", "abs_wind_cross_ms_t", "iz"]
    X_train = pd.DataFrame(
        {
            "flow_t": rng.poisson(0.6, size=300).astype(np.float32),
            "neighbor_inflow_t": rng.poisson(0.8, size=300).astype(np.float32),
            "abs_wind_cross_ms_t": rng.uniform(0.0, 8.0, size=300).astype(np.float32),
            "iz": rng.integers(0, 3, size=300).astype(np.float32),
        }
    )[cols]
    train_active = (X_train["flow_t"].to_numpy() + X_train["neighbor_inflow_t"].to_numpy()) > 0
    y_flow_tr = rng.poisson(
        np.exp(-0.8 + 0.45 * X_train["flow_t"] + 0.20 * X_train["neighbor_inflow_t"])
    )
    p_haz_tr = 1.0 / (
        1.0 + np.exp(-(-2.2 + 0.7 * X_train["flow_t"] + 0.25 * X_train["abs_wind_cross_ms_t"]))
    )
    y_haz_tr = rng.binomial(1, p_haz_tr)

    X_test_act = X_train.iloc[:60].copy().reset_index(drop=True)

    reg = lgb.LGBMRegressor(
        objective="poisson", n_estimators=40, num_leaves=15, random_state=42, n_jobs=1, verbose=-1
    )
    reg.fit(X_train, y_flow_tr)
    shap_flow = compute_treeshap_explanations(
        reg,
        X_train,
        train_active,
        X_test_act,
        n_background=128,
        max_explain_rows=60,
        seed=42,
        additivity_tol=1e-4,
    )
    assert shap_flow["max_abs_additivity_error"] < 1e-4
    assert shap_flow["background_split"] == "train"
    assert shap_flow["n_background_rows"] == 128
    assert len(shap_flow["feature_importance"]) == len(cols)

    clf = lgb.LGBMClassifier(
        objective="binary", n_estimators=40, num_leaves=15, random_state=42, n_jobs=1, verbose=-1
    )
    clf.fit(X_train, y_haz_tr)
    shap_haz = compute_treeshap_explanations(
        clf,
        X_train,
        train_active,
        X_test_act,
        n_background=128,
        max_explain_rows=60,
        seed=42,
        additivity_tol=1e-4,
    )
    assert shap_haz["max_abs_additivity_error"] < 1e-4
    assert shap_haz["background_split"] == "train"


def _build_synthetic_frozen_fixture(paths: ProjectPaths) -> None:
    """Populate a compact, cryptographically valid `data/frozen/` fixture for end-to-end tests."""
    rng = np.random.default_rng(42)
    fdir = paths.frozen_dir
    fdir.mkdir(parents=True, exist_ok=True)

    # 1. Hub grids GeoPackage (PIT & AGC, 4x4 contiguous squares each)
    geoms, hubs, ceils, max_cliffs, mean_cliffs, lats, lons = [], [], [], [], [], [], []
    for hub, lat0, lon0 in (("PIT", 40.49, -80.23), ("AGC", 40.35, -79.93)):
        for r in range(4):
            for c in range(4):
                y0 = lat0 + r * (1.0 / 120.0)
                x0 = lon0 + c * (1.0 / 120.0)
                geoms.append(box(x0, y0, x0 + 1.0 / 120.0, y0 + 1.0 / 120.0))
                hubs.append(hub)
                ceil_val = 0 if (r < 2 and c < 2) else 400
                ceils.append(ceil_val)
                cliff = 400.0 if (r in (1, 2) or c in (1, 2)) else 0.0
                max_cliffs.append(cliff)
                mean_cliffs.append(cliff / 2.0)
                lats.append(y0)
                lons.append(x0)
    hub_gdf = gpd.GeoDataFrame(
        {
            "APT1_FAAID": hubs,
            "airport_faaid": hubs,
            "LATITUDE": lats,
            "LONGITUDE": lons,
            "CEILING": ceils,
            "ceiling_ft": ceils,
            "is_zero_ceiling": [int(v == 0) for v in ceils],
            "cell_cliff_max_ft": np.array(max_cliffs, dtype=np.float32),
            "cell_cliff_mean_ft": np.array(mean_cliffs, dtype=np.float32),
        },
        geometry=geoms,
        crs="EPSG:4326",
    )
    p_hub = fdir / "faa_hub_grids.gpkg"
    hub_gdf.to_file(p_hub, driver="GPKG")

    # 2. FAA incidents & airport-quarter panel + 24-row gold audit table
    airports = [
        ("PIT", "KPIT", "B", 872, 0.22, 210.0, 31.0, 0.02),
        ("AGC", "KAGC", "D", 317, 0.15, 260.0, 22.0, 0.02),
        ("BOS", "KBOS", "B", 1160, 0.34, 175.0, 38.0, 0.05),
        ("MIA", "KMIA", "B", 558, 0.28, 195.0, 34.0, 0.06),
        ("SAN", "KSAN", "B", 318, 0.25, 205.0, 29.0, 0.04),
        ("CLL", "KCLL", "D", 290, 0.10, 295.0, 14.0, 0.00),
    ]
    q_splits = [
        ("FY24_Q1", 2024, "train", "2023-11-10"),
        ("FY24_Q2", 2024, "train", "2024-02-10"),
        ("FY25_Q1", 2025, "val", "2024-11-10"),
        ("FY26_Q1", 2026, "test", "2025-11-10"),
    ]
    inc_rows = []
    aq_rows = []
    inc_counter = 1
    for faaid, icao, aclass, tcells, pzero, mceil, cliff, ovlp in airports:
        for fq, fy, sp, dt_str in q_splits:
            n_s = int(rng.integers(4, 10))
            c_cnt, e_cnt, a_cnt, se_cnt = 0, 0, 0, 0
            for _ in range(n_s):
                is_close = int(rng.uniform() < (0.12 + 0.006 * cliff))
                is_exc = int(rng.uniform() < 0.80)
                is_apch = int(rng.uniform() < 0.25)
                alt = 1500.0 if is_exc else 300.0
                c_cnt += is_close
                e_cnt += is_exc
                a_cnt += is_apch
                se_cnt += int(is_close or is_exc)
                ev_txt = "TOOK EVASIVE ACTION." if is_close else "NO EVASIVE ACTION TAKEN."
                ap_txt = "ON FINAL APPROACH RWY 28L" if is_apch else "LEVEL FLIGHT"
                summary = (
                    f"PRELIM INFO FROM FAA OPS: PITTSBURGH, PA/UAS INCIDENT/1200E/{faaid} ATCT "
                    f"ADVISED B738 {ap_txt}, REPORTED UAS AT {int(alt)} FEET. "
                    f"{ev_txt} LEO NOTIFIED."
                )
                inc_rows.append(
                    {
                        "incident_id": f"FAA_{inc_counter:05d}",
                        "fiscal_quarter": fq,
                        "fiscal_year": fy,
                        "split": sp,
                        "event_date": pd.Timestamp(dt_str),
                        "state": "PENNSYLVANIA",
                        "city": "PITTSBURGH",
                        "source_file": "synthetic.xlsx",
                        "facility_code": faaid,
                        "airport_faaid": faaid,
                        "match_method": "explicit_facility",
                        "aircraft_altitude_ft": alt,
                        "uas_altitude_ft": alt,
                        "altitude_known": True,
                        "exceeds_400ft": np.int8(is_exc),
                        "is_approach_departure": np.int8(is_apch),
                        "is_close_or_evasive": np.int8(is_close),
                        "summary": summary,
                        "masked_pre_outcome_text": (
                            f"PRELIM INFO FROM FAA OPS: PITTSBURGH, PA/UAS INCIDENT/1200E/"
                            f"{faaid} ATCT ADVISED B738 {ap_txt}, REPORTED UAS AT {int(alt)} FEET."
                        ),
                        "airport_icao": icao,
                        "airport_name": f"{faaid} Airport",
                        "region": "AEA",
                        "primary_airspace_class": aclass,
                        "total_cells": float(tcells),
                        "pct_zero_ceiling": pzero,
                        "mean_ceiling_ft": mceil,
                        "ceiling_cliff_index": cliff,
                        "multi_airport_overlap_share": ovlp,
                        "centroid_lat": 40.49,
                        "centroid_lon": -80.23,
                    }
                )
                inc_counter += 1
            aq_rows.append(
                {
                    "airport_faaid": faaid,
                    "airport_icao": icao,
                    "airport_name": f"{faaid} Airport",
                    "region": "AEA",
                    "primary_airspace_class": aclass,
                    "airspace_class": aclass,
                    "fiscal_quarter": fq,
                    "fiscal_year": fy,
                    "split": sp,
                    "total_sightings": n_s,
                    "close_or_evasive_count": c_cnt,
                    "exceeds_400ft_count": e_cnt,
                    "approach_departure_count": a_cnt,
                    "severe_or_exceed_count": se_cnt,
                    "altitude_known_count": n_s,
                    "mean_uas_altitude_ft": 1200.0,
                    "total_cells": tcells,
                    "pct_zero_ceiling": pzero,
                    "mean_ceiling_ft": mceil,
                    "ceiling_cliff_index": cliff,
                    "multi_airport_overlap_share": ovlp,
                    "centroid_lat": 40.49,
                    "centroid_lon": -80.23,
                }
            )
    inc_df = pd.DataFrame(inc_rows)
    aq_df = pd.DataFrame(aq_rows)
    p_inc = fdir / "faa_incidents.parquet"
    p_aq = fdir / "faa_airport_quarter.parquet"
    inc_df.to_parquet(p_inc, index=False, compression="zstd")
    aq_df.to_parquet(p_aq, index=False, compression="zstd")

    gold_sub = pd.concat(
        [
            inc_df[inc_df["split"] == "train"].head(8),
            inc_df[inc_df["split"] == "val"].head(8),
            inc_df[inc_df["split"] == "test"].head(8),
        ],
        ignore_index=True,
    )
    gold_df = pd.DataFrame(
        {
            "incident_id": gold_sub["incident_id"],
            "fiscal_quarter": gold_sub["fiscal_quarter"],
            "split": gold_sub["split"],
            "event_date": gold_sub["event_date"].dt.strftime("%Y-%m-%d"),
            "state": gold_sub["state"],
            "city": gold_sub["city"],
            "facility_code": gold_sub["facility_code"],
            "airport_faaid": gold_sub["airport_faaid"],
            "summary": gold_sub["summary"],
            "masked_pre_outcome_text": gold_sub["masked_pre_outcome_text"],
            "parser_uas_altitude_ft": gold_sub["uas_altitude_ft"],
            "parser_exceeds_400ft": gold_sub["exceeds_400ft"].astype(int),
            "parser_is_approach_departure": gold_sub["is_approach_departure"].astype(int),
            "parser_is_close_or_evasive": gold_sub["is_close_or_evasive"].astype(int),
            "gold_uas_altitude_ft": gold_sub["uas_altitude_ft"],
            "gold_exceeds_400ft": gold_sub["exceeds_400ft"].astype(int),
            "gold_is_approach_departure": gold_sub["is_approach_departure"].astype(int),
            "gold_is_close_or_evasive": gold_sub["is_close_or_evasive"].astype(int),
            "stratum": "verified_consensus",
            "audit_notes": "synthetic",
        }
    )
    p_gold = fdir / "faa_gold_audit_240.csv"
    gold_df.to_csv(p_gold, index=False)

    # 3. Synthetic TrajAir 3D panel: 6 cells (iz=0,1,2) x 12 days (4 tr / 4 val / 4 te) x 9 windows
    dates_meta = [
        ("2020-10-01", 0, "train"),
        ("2020-10-02", 1, "train"),
        ("2020-10-03", 2, "train"),
        ("2020-10-04", 3, "train"),
        ("2021-03-18", 4, "val"),
        ("2021-03-19", 5, "val"),
        ("2021-03-20", 6, "val"),
        ("2021-03-21", 7, "val"),
        ("2021-04-04", 8, "test"),
        ("2021-04-05", 9, "test"),
        ("2021-04-06", 10, "test"),
        ("2021-04-07", 11, "test"),
    ]
    cells_meta = [
        ("C_x06_y04_z0", 0, 6, 4, 0, "L1", 0.0, 0.0, 200.0, True),
        ("C_x07_y04_z0", 1, 7, 4, 0, "L1", 0.8, 0.0, 200.0, False),
        ("C_x06_y04_z1", 2, 6, 4, 1, "L2", 0.0, 0.0, 500.0, False),
        ("C_x07_y04_z1", 3, 7, 4, 1, "L2", 0.8, 0.0, 500.0, False),
        ("C_x06_y04_z2", 4, 6, 4, 2, "L3", 0.0, 0.0, 900.0, False),
        ("C_x07_y04_z2", 5, 7, 4, 2, "L3", 0.8, 0.0, 900.0, False),
    ]
    tr_rows = []
    for cid, vidx, ix, iy, iz, blab, xc, yc, zc, is_term in cells_meta:
        for dt_s, didx, sp in dates_meta:
            w_cross = float(rng.normal(0.0, 2.5))
            w_along = float(rng.normal(-0.5, 2.0))
            w_spd = math.hypot(w_along, w_cross)
            w_gust = w_spd + float(rng.uniform(0.0, 2.5))
            vis_sm = float(rng.uniform(6.0, 10.0))
            flows = []
            hazards = []
            for _w in range(9):
                base_mu = (1.6 if iz == 0 else (0.7 if iz == 1 else 0.25)) + 0.12 * abs(w_cross)
                fl = int(rng.poisson(base_mu))
                hz = int(fl >= 2 and rng.uniform() < (0.45 if iz == 0 else 0.25))
                flows.append(fl)
                hazards.append(hz)
            for w in range(9):
                nbr = float(rng.poisson(1.2 if iz == 0 else 0.3))
                has_valid = w < 8
                tr_rows.append(
                    {
                        "cell_id": cid,
                        "voxel_idx": vidx,
                        "ix": ix,
                        "iy": iy,
                        "iz": iz,
                        "band_label": blab,
                        "x_center_km": xc,
                        "y_center_km": yc,
                        "z_center_m": zc,
                        "is_terminal_approach_cell": is_term,
                        "train_traversals": 25,
                        "date": dt_s,
                        "day_idx": didx,
                        "split": sp,
                        "window_idx": np.int16(w),
                        "hour_of_day": 7 + (w // 4),
                        "flow_t": np.int32(flows[w]),
                        "flow_lag1": float(flows[w - 1]) if w >= 1 else 0.0,
                        "flow_lag2": float(flows[w - 2]) if w >= 2 else 0.0,
                        "flow_lag3": float(flows[w - 3]) if w >= 3 else 0.0,
                        "aircraft_seconds_t": np.int32(flows[w] * 25),
                        "mean_speed_ms_t": 34.0 if flows[w] > 0 else 0.0,
                        "heading_dispersion_t": 0.25 if flows[w] > 1 else 0.0,
                        "hazard_t": np.int8(hazards[w]),
                        "neighbor_inflow_t": nbr,
                        "wind_along_ms_t": w_along,
                        "wind_cross_ms_t": w_cross,
                        "abs_wind_cross_ms_t": abs(w_cross),
                        "wind_gust_ms_t": w_gust,
                        "visibility_sm_t": vis_sm,
                        "has_active_neighborhood": bool((flows[w] + nbr) > 0),
                        "y_flow": float(flows[w + 1]) if has_valid else np.nan,
                        "y_hazard": float(hazards[w + 1]) if has_valid else np.nan,
                        "has_valid_target": has_valid,
                    }
                )
    tr_df = pd.DataFrame(tr_rows)
    p_tr = fdir / "trajair_3d_panel.parquet"
    tr_df.to_parquet(p_tr, index=False, compression="zstd")

    feat_man = {
        "schema_version": "1.0",
        "fitted_strictly_on_split": "train",
        "random_seed": 42,
        "faa_morphology_features": [
            "total_cells",
            "pct_zero_ceiling",
            "mean_ceiling_ft",
            "ceiling_cliff_index",
            "multi_airport_overlap_share",
        ],
        "faa_scalers": {
            "ceiling_cliff_index": {"mean": 28.0, "std": 8.0},
            "pct_zero_ceiling": {"mean": 0.22, "std": 0.08},
            "mean_ceiling_ft": {"mean": 220.0, "std": 40.0},
            "multi_airport_overlap_share": {"mean": 0.03, "std": 0.02},
            "total_cells": {"mean": 580.0, "std": 320.0},
        },
        "trajair_cell_train_caps": {},
    }
    p_fm = fdir / "feature_manifest.json"
    p_fm.write_text(json.dumps(feat_man, indent=2) + "\n", encoding="utf-8")

    artifacts = {}
    for fp in (p_hub, p_inc, p_aq, p_gold, p_tr, p_fm):
        artifacts[fp.name] = {
            "relative_path": f"data/frozen/{fp.name}",
            "size_bytes": int(fp.stat().st_size),
            "sha256": sha256_file(fp),
        }
    manifest = {
        "schema_version": "1.0",
        "frozen_at_utc": utc_now_iso(),
        "random_seed": 42,
        "splits": {
            "trajair": {
                "train_dates": [d for d, _, s in dates_meta if s == "train"],
                "val_dates": [d for d, _, s in dates_meta if s == "val"],
                "test_dates": [d for d, _, s in dates_meta if s == "test"],
            },
            "faa": {
                "train_quarters": ["FY24_Q1", "FY24_Q2"],
                "val_quarters": ["FY25_Q1"],
                "test_quarters": ["FY26_Q1"],
            },
        },
        "artifacts": artifacts,
    }
    (fdir / "FREEZE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def test_end_to_end_h1a_h1b_h2_on_synthetic_frozen_fixture(
    tmp_project_paths: ProjectPaths,
) -> None:
    """Verify H1a, H1b, and H2 pipelines generate all JSON/CSV/Parquet outputs & pass checks."""
    _build_synthetic_frozen_fixture(tmp_project_paths)

    gold_df = pd.read_csv(tmp_project_paths.frozen_dir / "faa_gold_audit_240.csv")
    nlp_summary, nlp_table = evaluate_regex_parser_on_gold(gold_df)
    assert "test_80" in nlp_summary or "test" in nlp_summary
    assert not nlp_table.empty

    hub_gdf = gpd.read_file(tmp_project_paths.frozen_dir / "faa_hub_grids.gpkg")
    moran_summary, moran_df = compute_hub_morans_i(hub_gdf, permutations=99, seed=42)
    assert "PIT" in moran_summary["by_hub"]
    assert not moran_df.empty

    h1a = run_h1a_faa_static_analysis(tmp_project_paths, permutations=99, seed=42)
    assert (tmp_project_paths.metrics_dir / "h1a_faa_metrics.json").is_file()
    assert (tmp_project_paths.tables_dir / "faa_nlp_benchmark_cpu.csv").is_file()
    assert "morans_i" in h1a

    h1b = run_h1b_trajair_panel_econometrics(tmp_project_paths)
    assert (tmp_project_paths.metrics_dir / "h1b_econometrics.json").is_file()
    assert (tmp_project_paths.tables_dir / "h1b_panel_econometrics.csv").is_file()
    assert "confirmatory_family_holm" in h1b

    h2 = run_h2_cpu_baselines_and_lgbm(
        tmp_project_paths,
        n_boot=50,
        shap_background_rows=64,
        shap_max_explain_rows=48,
        seed=42,
    )
    assert (tmp_project_paths.metrics_dir / "h2_cpu_metrics.json").is_file()
    assert (tmp_project_paths.metrics_dir / "shap_summary.json").is_file()
    assert (tmp_project_paths.tables_dir / "h2_forecast_benchmark.csv").is_file()
    assert (tmp_project_paths.tables_dir / "shap_importance.csv").is_file()
    assert "full_grid" in h2["test_metrics"]
    assert "active_corridor" in h2["test_metrics"]

    val_pq = tmp_project_paths.predictions_dir / "lgbm_val_predictions.parquet"
    test_pq = tmp_project_paths.predictions_dir / "lgbm_test_predictions.parquet"
    assert val_pq.is_file() and test_pq.is_file()
    req_cols = {
        "cell_id",
        "date",
        "day_idx",
        "window_idx",
        "iz",
        "has_active_neighborhood",
        "y_flow",
        "y_flow_hat_persistence",
        "y_flow_hat_glm",
        "y_flow_hat_lgbm",
        "y_hazard",
        "p_hazard_glm",
        "p_hazard_lgbm_raw",
        "p_hazard_lgbm_cal",
    }
    test_pred_df = pd.read_parquet(test_pq)
    assert req_cols.issubset(set(test_pred_df.columns))
    assert test_pred_df["y_flow_hat_lgbm"].dtype == np.float32
    assert test_pred_df["p_hazard_lgbm_cal"].dtype == np.float32


def test_build_l2_logistic_regression_handles_sklearn_c_and_alpha() -> None:
    """Important #4: Panel GLM LogisticRegression must support both sklearn C and alpha APIs."""
    from airspace_grid.analysis.layer2_lgbm_shap import _make_l2_logistic_regression

    class _LegacySklearnLogReg:
        def __init__(
            self,
            *,
            C: float = 1.0,
            solver: str = "lbfgs",
            max_iter: int = 100,
            random_state: int | None = None,
        ) -> None:
            self.C = C
            self.solver = solver
            self.max_iter = max_iter
            self.random_state = random_state

    class _ModernSklearnLogReg:
        def __init__(
            self,
            *,
            alpha: float = 1.0,
            solver: str = "lbfgs",
            max_iter: int = 100,
            random_state: int | None = None,
        ) -> None:
            self.alpha = alpha
            self.solver = solver
            self.max_iter = max_iter
            self.random_state = random_state

    m_old = _make_l2_logistic_regression(
        alpha=0.01, max_iter=300, random_state=42, cls=_LegacySklearnLogReg
    )
    assert m_old.C == pytest.approx(100.0)
    m_new = _make_l2_logistic_regression(
        alpha=0.01, max_iter=300, random_state=42, cls=_ModernSklearnLogReg
    )
    assert m_new.alpha == pytest.approx(0.01)

