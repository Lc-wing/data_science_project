"""300-DPI multi-panel CS482 figures (PNG + vector PDF) built strictly from frozen/output artifacts.

* Figure 1 — empirical airspace diagnostics:
  (a) FAA LAANC ceiling-cliff hotspot map for KPIT/KAGC and the FY20-FY26 UAS sighting
      severity rate by airport ceiling-cliff quartile;
  (b) TrajAir KBTP 3D route-grid co-occupancy (L1 band) and the hazard-rate shift across
      KBTP ASOS crosswind quartiles by altitude band;
  (c) counterfactual P0/P1/P2 conflict-reduction vs detour/delay Pareto frontier.
* Figure 2 — models and Hengqin-Macao transfer:
  (a) LightGBM Train-background TreeSHAP importance and Test reliability curve;
  (b) unified Test PR-AUC comparison and ST-GATv2 nominal-80% interval tracking (shown as
      pending when the remote RTX PRO 6000 outputs are absent — never simulated);
  (c) Hengqin-Macao two-tier H3 3D governance zones and summer-monsoon p90 stress map.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from shapely import wkb  # noqa: E402

from airspace_grid.config import ProjectPaths  # noqa: E402

FIGURE_DPI: int = 300
FIGURE_SIZE_IN: tuple[float, float] = (7.2, 4.15)
FIGURE1_STEM: str = "figure1_airspace_diagnostics"
FIGURE2_STEM: str = "figure2_models_hengqin"
GPU_PENDING_LABEL: str = "pending remote RTX PRO 6000 run"

_GOV_ZONE_COLORS: dict[str, str] = {
    "EAST_VMMC_CONTROL": "#c0392b",
    "HELIPORT_EXCLUSION": "#2c3e50",
    "WEST_CENTRAL_CROSS_BORDER_CORRIDOR": "#f39c12",
    "WEST_HENGQIN_MACAO_GENERAL": "#5dade2",
}
_GOV_ZONE_LABELS: dict[str, str] = {
    "EAST_VMMC_CONTROL": "Tier-1 VMMC control",
    "HELIPORT_EXCLUSION": "Heliport exclusion",
    "WEST_CENTRAL_CROSS_BORDER_CORRIDOR": "Cross-border corridor",
    "WEST_HENGQIN_MACAO_GENERAL": "Tier-2 general",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 6.6,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.4,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.4,
            "axes.titleweight": "bold",
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "savefig.dpi": FIGURE_DPI,
        }
    )


def _save(fig: plt.Figure, paths: ProjectPaths, stem: str) -> dict[str, Path]:
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    png = paths.figures_dir / f"{stem}.png"
    pdf = paths.figures_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=FIGURE_DPI, metadata={"Software": None})
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None, "Producer": None})
    plt.close(fig)
    return {"png": png, "pdf": pdf}


def _wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    n = np.maximum(n.astype(float), 1.0)
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - half, centre + half


def _pending(ax: plt.Axes, text: str = GPU_PENDING_LABEL) -> None:
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.6,
        color="#7f8c8d",
        style="italic",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#bdc3c7", "lw": 0.5},
    )


# ---------------------------------------------------------------------------
# Figure 1 panels
# ---------------------------------------------------------------------------


def _panel_faa_map(ax: plt.Axes, paths: ProjectPaths) -> None:
    hubs = gpd.read_file(paths.frozen_dir / "faa_hub_grids.gpkg")
    sub = hubs[hubs["airport_faaid"].isin(["PIT", "AGC"])].copy()
    sub.plot(
        column="cell_cliff_max_ft",
        cmap="magma_r",
        ax=ax,
        linewidth=0.05,
        edgecolor="white",
        legend=True,
        legend_kwds={"shrink": 0.75, "pad": 0.01, "label": "max ceiling cliff (ft)"},
    )
    zero = sub[sub["is_zero_ceiling"] == 1]
    if len(zero):
        zero.boundary.plot(ax=ax, color="#1f618d", linewidth=0.35)
    aq = pd.read_parquet(paths.frozen_dir / "faa_airport_quarter.parquet")
    for code in ("PIT", "AGC"):
        row = aq[aq["airport_faaid"] == code]
        if len(row):
            ax.plot(row["centroid_lon"].iloc[0], row["centroid_lat"].iloc[0], "k^", ms=3)
            ax.annotate(
                f"K{code}",
                (row["centroid_lon"].iloc[0], row["centroid_lat"].iloc[0]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=5.6,
                weight="bold",
                path_effects=[patheffects.withStroke(linewidth=1.2, foreground="white")],
            )
    ax.set_title("(a) KPIT/KAGC LAANC ceiling cliffs")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.tick_params(axis="x", labelrotation=30)
    ax.legend(
        handles=[Patch(facecolor="none", edgecolor="#1f618d", label="zero-ceiling cell")],
        loc="lower left",
        frameon=False,
    )


def _panel_faa_severity(ax: plt.Axes, paths: ProjectPaths) -> None:
    aq = pd.read_parquet(paths.frozen_dir / "faa_airport_quarter.parquet")
    airports = aq.groupby("airport_faaid")["ceiling_cliff_index"].first()
    q = pd.qcut(airports.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
    aq = aq.assign(cliff_q=aq["airport_faaid"].map(q))
    g = aq.groupby("cliff_q", observed=True)[
        ["total_sightings", "close_or_evasive_count", "severe_or_exceed_count"]
    ].sum()
    x = np.arange(len(g))
    width = 0.38
    for off, col, colour, label in (
        (-width / 2, "close_or_evasive_count", "#c0392b", "close/evasive"),
        (width / 2, "severe_or_exceed_count", "#7d3c98", "severe or >400 ft"),
    ):
        k = g[col].to_numpy(dtype=float)
        n = g["total_sightings"].to_numpy(dtype=float)
        lo, hi = _wilson(k, n)
        rate = k / np.maximum(n, 1)
        ax.bar(x + off, rate, width, color=colour, alpha=0.85, label=label)
        ax.errorbar(x + off, rate, yerr=[rate - lo, hi - rate], fmt="none", ecolor="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(low→high)" if c in ("Q1",) else c for c in g.index.astype(str)])
    ax.set_xlabel("airport ceiling-cliff index quartile (FY20–FY26)")
    ax.set_ylabel("share of UAS sightings")
    ax.set_title("(a) Sighting severity by ceiling gradient")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))


def _load_trajair(paths: ProjectPaths) -> pd.DataFrame:
    cols = [
        "ix",
        "iy",
        "iz",
        "x_center_km",
        "y_center_km",
        "split",
        "date",
        "window_idx",
        "flow_t",
        "hazard_t",
        "abs_wind_cross_ms_t",
    ]
    return pd.read_parquet(paths.frozen_dir / "trajair_3d_panel.parquet", columns=cols)


def _panel_trajair_cooccupancy(ax: plt.Axes, tj: pd.DataFrame) -> None:
    low = tj[tj["iz"] == 0]
    agg = low.groupby(["iy", "ix"])["hazard_t"].mean().unstack("ix").sort_index()
    xs = low.groupby("ix")["x_center_km"].first().sort_index().to_numpy()
    ys = low.groupby("iy")["y_center_km"].first().sort_index().to_numpy()
    half = 0.4
    extent = (xs.min() - half, xs.max() + half, ys.min() - half, ys.max() + half)
    im = ax.imshow(
        agg.to_numpy() * 1000.0,
        origin="lower",
        extent=extent,
        cmap="YlOrRd",
        aspect="equal",
        interpolation="nearest",
    )
    cb = plt.colorbar(im, ax=ax, shrink=0.75, pad=0.01)
    cb.set_label("conflict windows per 1k")
    ax.plot([0.0], [0.0], marker="*", color="#1b4f72", ms=5)
    ax.annotate("KBTP", (0, 0), xytext=(3, -7), textcoords="offset points", fontsize=5.4)
    ax.set_xlabel("runway-aligned x (km)")
    ax.set_ylabel("cross-runway y (km)")
    ax.set_title("(b) TrajAir L1 co-occupancy")


def _panel_trajair_crosswind(ax: plt.Axes, tj: pd.DataFrame) -> None:
    tw = tj.drop_duplicates(["date", "window_idx"])[["date", "window_idx", "abs_wind_cross_ms_t"]]
    tw = tw.assign(
        xq=pd.qcut(tw["abs_wind_cross_ms_t"].rank(method="first"), 4, labels=[1, 2, 3, 4])
    )
    tj = tj.merge(tw[["date", "window_idx", "xq"]], on=["date", "window_idx"], how="left")
    active = tj[tj["flow_t"] > 0]
    labels = {0: "L1 50–350 m", 1: "L2 350–650 m"}
    colours = {0: "#c0392b", 1: "#2471a3"}
    for iz, lab in labels.items():
        sub = active[active["iz"] == iz]
        g = sub.groupby("xq", observed=True)["hazard_t"].agg(["sum", "count"])
        k, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
        lo, hi = _wilson(k, n)
        rate = k / np.maximum(n, 1)
        xpos = np.arange(1, len(g) + 1)
        ax.plot(xpos, rate * 100, marker="o", ms=2.5, lw=0.9, color=colours[iz], label=lab)
        ax.fill_between(xpos, lo * 100, hi * 100, color=colours[iz], alpha=0.15, lw=0)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["Q1 calm", "Q2", "Q3", "Q4 strong"])
    ax.set_xlabel("KBTP ASOS |crosswind| quartile")
    ax.set_ylabel("co-occupancy share of occupied\ncell-windows (%)")
    ax.set_title("(b) Crosswind conflict shift by band")
    ax.legend(frameon=False, loc="center right")


def _panel_pareto(ax: plt.Axes, paths: ProjectPaths) -> None:
    par = pd.read_csv(paths.tables_dir / "management_pareto.csv")
    pol = pd.read_csv(paths.tables_dir / "management_policy_summary.csv")
    sc = None
    vmax_delay = max(15.0, float(pol["mean_slot_delay_s"].max()))
    curve_specs = [
        ("P2-LGBM", "val", "-", "#7f8c8d", "Val τ-grid (P2-LGBM)"),
        ("P2-LGBM", "test", "--", "#7f8c8d", "Test τ-grid (P2-LGBM)"),
        ("P2-GPU", "test", "-.", "#8e44ad", "Test τ-grid (P2-GPU)"),
    ]
    for pid, split, style, lcol, lab in curve_specs:
        s = par[(par["split"] == split) & (par["policy_id"] == pid)]
        s = s.dropna(subset=["tau"]).sort_values("mean_detour_overhead_pct")
        if len(s) == 0:
            continue
        sc = ax.scatter(
            s["mean_detour_overhead_pct"],
            s["conflict_reduction_pct"],
            c=s["mean_slot_delay_s"],
            cmap="viridis",
            s=9,
            zorder=3,
            vmin=0,
            vmax=vmax_delay,
        )
        ax.plot(
            s["mean_detour_overhead_pct"],
            s["conflict_reduction_pct"],
            style,
            color=lcol,
            lw=0.7,
            label=lab,
        )
    if sc is not None:
        cb = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.01)
        cb.set_label("mean slot delay (s)")
    markers = {"P0": ("s", "#2c3e50"), "P1": ("D", "#e67e22"), "P2-LGBM": ("*", "#c0392b")}
    markers["P2-GPU"] = ("P", "#8e44ad")
    for _, r in pol.iterrows():
        m, c = markers.get(str(r["policy_id"]), ("o", "k"))
        ax.scatter(
            r["mean_detour_overhead_pct"],
            r["conflict_reduction_pct"],
            marker=m,
            s=48 if m == "*" else 26,
            color=c,
            edgecolor="k",
            lw=0.4,
            zorder=5,
            label=f"{r['policy_id']} (Test)",
        )
    ax.set_xlabel("mean detour overhead (%)")
    ax.set_ylabel("conflict-slot reduction vs P0 (%)")
    ax.set_title("(c) Counterfactual P0/P1/P2 Pareto")
    ax.set_ylim(-5, 100)
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(frameon=False, loc="lower right")


def build_figure1(paths: ProjectPaths) -> dict[str, Path]:
    """Render Figure 1 (FAA cliffs, TrajAir co-occupancy/crosswind, P0/P1/P2 Pareto)."""
    _style()
    fig = plt.figure(figsize=FIGURE_SIZE_IN, layout="constrained")
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 1.05])
    tj = _load_trajair(paths)
    _panel_faa_map(fig.add_subplot(gs[0, 0]), paths)
    _panel_faa_severity(fig.add_subplot(gs[1, 0]), paths)
    _panel_trajair_cooccupancy(fig.add_subplot(gs[0, 1]), tj)
    _panel_trajair_crosswind(fig.add_subplot(gs[1, 1]), tj)
    _panel_pareto(fig.add_subplot(gs[:, 2]), paths)
    return _save(fig, paths, FIGURE1_STEM)


# ---------------------------------------------------------------------------
# Figure 2 panels
# ---------------------------------------------------------------------------

_FEATURE_SHORT: dict[str, str] = {
    "cell_train_mean_flow": "cell Train mean flow",
    "cell_train_hazard_rate": "cell Train hazard rate",
    "has_active_neighborhood_num": "active neighbourhood",
    "flow_roll4_mean_t": "flow 1-h rolling mean",
    "window_idx": "time of day",
    "wind_cross_ms_t": "signed crosswind",
    "neighbor_inflow_t": "neighbour inflow",
}


def _short_feature(name: str) -> str:
    if name in _FEATURE_SHORT:
        return _FEATURE_SHORT[name]
    return name.replace("_ms_t", "").replace("_t", "").replace("_", " ")


def _panel_shap(ax: plt.Axes, paths: ProjectPaths) -> None:
    shap = pd.read_csv(paths.tables_dir / "shap_importance.csv")
    top = (
        shap[shap["rank"] <= 6]
        .sort_values(["target", "rank"])
        .pivot_table(index="feature", columns="target", values="share_of_total_abs_shap")
    )
    full = shap.pivot_table(index="feature", columns="target", values="share_of_total_abs_shap")
    full = full.loc[top.index].fillna(0.0)
    full = full.sort_values(by=list(full.columns), ascending=True)
    y = np.arange(len(full))
    h = 0.4
    if "y_flow" in full:
        ax.barh(y - h / 2, full["y_flow"], h, color="#2471a3", label="flow (Poisson)")
    if "y_hazard" in full:
        ax.barh(y + h / 2, full["y_hazard"], h, color="#c0392b", label="hazard (binary)")
    ax.set_yticks(y)
    ax.set_yticklabels([_short_feature(f) for f in full.index])
    ax.set_xlabel("share of total |SHAP| (Train background)")
    ax.set_title("(a) LightGBM TreeSHAP importance")
    ax.legend(frameon=False, loc="center right")


def _panel_reliability(ax: plt.Axes, paths: ProjectPaths) -> None:
    te = pd.read_parquet(
        paths.predictions_dir / "lgbm_test_predictions.parquet",
        columns=["y_hazard", "p_hazard_lgbm_raw", "p_hazard_lgbm_cal"],
    )
    y = te["y_hazard"].to_numpy(dtype=float)
    lo_all, hi_all = 1.0, 0.0
    for col, colour, lab in (
        ("p_hazard_lgbm_raw", "#95a5a6", "raw"),
        ("p_hazard_lgbm_cal", "#c0392b", "Val-OOF Platt"),
    ):
        p = np.clip(te[col].to_numpy(dtype=float), 1e-7, 1.0)
        order = np.argsort(p)
        bins = np.array_split(order, 12)
        mp = np.array([p[b].mean() for b in bins])
        my = np.array([y[b].mean() for b in bins])
        keep = my > 0
        ax.plot(mp[keep], my[keep], marker="o", ms=2.5, lw=0.9, color=colour, label=lab)
        lo_all = min(lo_all, float(mp[keep].min()), float(my[keep].min()))
        hi_all = max(hi_all, float(mp[keep].max()), float(my[keep].max()))
    grid = np.array([lo_all * 0.7, hi_all * 1.4])
    ax.plot(grid, grid, ":", color="k", lw=0.6, label="perfect")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mean predicted hazard (Test, quantile bins)")
    ax.set_ylabel("observed hazard rate")
    ax.set_title("(a) Hazard reliability (Test)")
    ax.legend(frameon=False, loc="upper left")


def _gpu_table2(paths: ProjectPaths) -> pd.DataFrame | None:
    p = paths.tables_dir / "table2_gpu_ablation.csv"
    return pd.read_csv(p) if p.is_file() else None


def _panel_test_performance(ax: plt.Axes, paths: ProjectPaths) -> None:
    bench = pd.read_csv(paths.tables_dir / "h2_forecast_benchmark.csv")
    hz = bench[(bench["scope"] == "full_grid") & (bench["target"] == "y_hazard")].set_index(
        "model"
    )
    rows: list[tuple[str, float, float, float, bool]] = []
    for model, lab in (
        ("persistence", "Persistence"),
        ("panel_glm", "Panel GLM"),
        ("global_lightgbm_calibrated", "LightGBM (cal.)"),
    ):
        r = hz.loc[model]
        rows.append((lab, r["pr_auc"], r["pr_auc_ci_low"], r["pr_auc_ci_high"], True))
    t2 = _gpu_table2(paths)
    gpu_arms = (
        ("stgat_10m", "ST-GATv2 10M"),
        ("llm_qlora", "+Qwen QLoRA"),
        ("val_oof_meta_fusion", "Meta-Fusion"),
    )
    for arm, lab in gpu_arms:
        if t2 is not None and arm in set(t2["arm_id"]):
            r = t2.set_index("arm_id").loc[arm]
            ok = bool(np.isfinite(r["pr_auc_full"]))
            rows.append((lab, r["pr_auc_full"], r["pr_auc_ci_low"], r["pr_auc_ci_high"], ok))
        else:
            rows.append((lab, np.nan, np.nan, np.nan, False))
    y = np.arange(len(rows))
    vmax = max([r[3] for r in rows if r[4] and np.isfinite(r[3])] + [0.05])
    for i, (_, v, lo, hi, ok) in enumerate(rows):
        if ok and np.isfinite(v):
            colour = "#7f8c8d" if i < 3 else "#8e44ad"
            ax.barh(i, v, 0.62, color=colour)
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="none", ecolor="k", lw=0.6)
        else:
            ax.barh(i, vmax * 0.06, 0.62, color="white", edgecolor="#bdc3c7", hatch="///", lw=0.5)
            ax.text(vmax * 0.09, i, "pending GPU run", va="center", ha="left", fontsize=5.0,
                    color="#7f8c8d", style="italic")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, vmax * 1.08)
    ax.set_xlabel("Test PR-AUC (day-block 95% CI)")
    ax.set_title("(b) Unified Test hazard performance")


def _panel_interval_tracking(ax: plt.Axes, paths: ProjectPaths) -> None:
    te = pd.read_parquet(
        paths.predictions_dir / "lgbm_test_predictions.parquet",
        columns=["cell_id", "date", "window_idx", "y_flow", "y_flow_hat_lgbm"],
    )
    busiest = te.groupby("cell_id")["y_flow"].sum().idxmax()
    cell = te[te["cell_id"] == busiest]
    peak_days = cell.groupby("date")["y_flow"].sum().nlargest(2).index.sort_values()
    seg = cell[cell["date"].isin(peak_days)].sort_values(["date", "window_idx"])
    t = np.arange(len(seg))
    gpu_path = paths.predictions_dir / "gpu_fused_test_predictions.parquet"
    have_gpu = False
    if gpu_path.is_file():
        gp = pd.read_parquet(gpu_path)
        need = {"q10_flow_stgat_10m", "q90_flow_stgat_10m", "cell_id", "date", "window_idx"}
        if need <= set(gp.columns):
            gp = gp[gp["cell_id"] == busiest]
            seg_g = seg.merge(
                gp[["date", "window_idx", "q10_flow_stgat_10m", "q90_flow_stgat_10m"]],
                on=["date", "window_idx"],
                how="left",
            )
            if seg_g["q10_flow_stgat_10m"].notna().any():
                have_gpu = True
                ax.fill_between(
                    t,
                    seg_g["q10_flow_stgat_10m"],
                    seg_g["q90_flow_stgat_10m"],
                    color="#8e44ad",
                    alpha=0.25,
                    lw=0,
                    step="mid",
                    label="ST-GATv2 nominal 80% interval",
                )
    ax.step(t, seg["y_flow"], where="mid", color="k", lw=0.8, label="observed flow")
    ax.plot(t, seg["y_flow_hat_lgbm"], color="#2471a3", lw=0.9, label="LightGBM forecast")
    n_day = len(seg) // max(len(peak_days), 1)
    for d in range(1, len(peak_days)):
        ax.axvline(d * n_day - 0.5, color="#bdc3c7", lw=0.5)
    if not have_gpu:
        ax.text(
            0.02,
            0.84,
            "ST-GATv2 80% interval:\n" + GPU_PENDING_LABEL,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.2,
            color="#7f8c8d",
            style="italic",
        )
    ax.set_xlabel("15-min windows, two peak Test days")
    ax.set_ylabel("aircraft per window")
    ax.set_title("(b) Peak-burst interval tracking")
    ax.set_ylim(0, float(seg["y_flow"].max()) * 2.0 + 0.5)
    ax.legend(frameon=False, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2)


def _hengqin_gdf(paths: ProjectPaths) -> gpd.GeoDataFrame:
    df = pd.read_parquet(paths.tables_dir / "hengqin_cell_stress.parquet")
    geom = df["geometry"].apply(lambda b: wkb.loads(bytes(b)) if b is not None else None)
    return gpd.GeoDataFrame(df.drop(columns=["geometry"]), geometry=geom, crs="EPSG:32649")


def _panel_hengqin_governance(ax: plt.Axes, gdf: gpd.GeoDataFrame) -> None:
    b2 = gdf[gdf["band_idx"] == 1].copy()
    zones = list(_GOV_ZONE_COLORS)
    cmap = ListedColormap([_GOV_ZONE_COLORS[z] for z in zones])
    b2["zone_code"] = b2["governance_zone"].map({z: i for i, z in enumerate(zones)})
    b2.plot(
        column="zone_code",
        cmap=cmap,
        vmin=-0.5,
        vmax=len(zones) - 0.5,
        ax=ax,
        edgecolor="white",
        linewidth=0.25,
    )
    unauth = b2[~b2["is_tier1_authorized"].astype(bool)]
    if len(unauth):
        unauth.plot(ax=ax, facecolor="none", edgecolor="#333333", hatch="....", linewidth=0.2)
    handles = [Patch(color=_GOV_ZONE_COLORS[z], label=_GOV_ZONE_LABELS[z]) for z in zones]
    handles.append(
        Patch(facecolor="white", edgecolor="#333333", hatch="....", label="not authorized")
    )
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0, x1 + 1.30 * (x1 - x0))  # free space right of the map for the legend
    ax.legend(
        handles=handles,
        frameon=False,
        loc="center right",
        fontsize=4.7,
        handlelength=1.0,
        borderaxespad=0.0,
    )
    ax.set_title("(c) Hengqin–Macao grid (60–120 m)")
    ax.set_axis_off()


def _panel_hengqin_stress(ax: plt.Axes, gdf: gpd.GeoDataFrame) -> None:
    b2 = gdf[gdf["band_idx"] == 1]
    b2.plot(
        column="conflict_stress_summer_p90",
        cmap="RdPu",
        ax=ax,
        edgecolor="white",
        linewidth=0.2,
        legend=True,
        vmin=0,
        vmax=100,
        legend_kwds={"shrink": 0.7, "pad": 0.01, "label": "conflict stress index"},
    )
    corr = b2[b2["governance_zone"] == "WEST_CENTRAL_CROSS_BORDER_CORRIDOR"]
    if len(corr):
        corr.boundary.plot(ax=ax, color="#f39c12", linewidth=0.6)
    ax.set_title("(c) Summer-monsoon p90 stress")
    ax.set_axis_off()


def build_figure2(paths: ProjectPaths) -> dict[str, Path]:
    """Render Figure 2 (SHAP + reliability, Test performance + intervals, Hengqin-Macao)."""
    _style()
    fig = plt.figure(figsize=FIGURE_SIZE_IN, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, wspace=0.05)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.05, 0.98, 1.18])
    _panel_shap(fig.add_subplot(gs[0, 0]), paths)
    _panel_reliability(fig.add_subplot(gs[1, 0]), paths)
    _panel_test_performance(fig.add_subplot(gs[0, 1]), paths)
    _panel_interval_tracking(fig.add_subplot(gs[1, 1]), paths)
    gdf = _hengqin_gdf(paths)
    _panel_hengqin_governance(fig.add_subplot(gs[0, 2]), gdf)
    _panel_hengqin_stress(fig.add_subplot(gs[1, 2]), gdf)
    return _save(fig, paths, FIGURE2_STEM)


def build_all_figures(paths: ProjectPaths | None = None) -> dict[str, dict[str, Any]]:
    """Build Figure 1 and Figure 2 into `outputs/figures/` (300-DPI PNG + vector PDF)."""
    p = paths or ProjectPaths.from_root()
    return {"figure1": build_figure1(p), "figure2": build_figure2(p)}


__all__ = [
    "FIGURE1_STEM",
    "FIGURE2_STEM",
    "FIGURE_DPI",
    "build_all_figures",
    "build_figure1",
    "build_figure2",
]
