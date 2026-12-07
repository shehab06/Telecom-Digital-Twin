"""Visualization suite for 2 km Operator A coverage, SINR, per-EARFCN, and validation plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Wedge

from src.rf_model import earfcn_to_band_info

EARFCN_COLORS: dict[int, str] = {
    6250: "#ffffff",  # B20 801.0 MHz
    1700: "#ff1744",  # B3 1855.0 MHz
    1871: "#ff9100",  # B3 1872.1 MHz
    2850: "#2979ff",  # B7 2630.0 MHz
}
WEDGE_FACE = "#ff00ff"


def draw_sectors(
    ax: plt.Axes,
    manifest_df: pd.DataFrame,
    radius: float = 70.0,
    beamwidth_deg: float = 65.0,
    extent: tuple[float, float, float, float] | None = None,
    alpha: float = 0.35,
    zorder: float = 8.0,
) -> list[Line2D]:
    """Draw 65-degree sector wedges with color-coded rim arcs for active EARFCNs."""
    df = manifest_df.copy()
    if extent is not None:
        xmin, xmax, ymin, ymax = extent
        df = df[
            (df["local_x"] >= xmin - radius)
            & (df["local_x"] <= xmax + radius)
            & (df["local_y"] >= ymin - radius)
            & (df["local_y"] <= ymax + radius)
        ]

    half = beamwidth_deg / 2.0
    keys = [df["local_x"].round(1), df["local_y"].round(1), df["azimuth_deg"].round(1)]
    drawn_earfcns: set[int] = set()

    for (x, y, az), grp in df.groupby(keys):
        theta_c = 90.0 - float(az)
        ax.add_patch(
            Wedge(
                (float(x), float(y)),
                radius,
                theta_c - half,
                theta_c + half,
                facecolor=WEDGE_FACE,
                edgecolor="black",
                linewidth=0.8,
                alpha=alpha,
                zorder=zorder,
            )
        )
        ax.add_patch(
            Wedge(
                (float(x), float(y)),
                radius,
                theta_c - half,
                theta_c + half,
                facecolor="none",
                edgecolor="black",
                linewidth=0.8,
                zorder=zorder + 0.1,
            )
        )
        ax.plot(
            [float(x), float(x) + radius * np.cos(np.radians(theta_c))],
            [float(y), float(y) + radius * np.sin(np.radians(theta_c))],
            color="black",
            linewidth=0.9,
            zorder=zorder + 0.2,
        )

        active_chs = [ch for ch in EARFCN_COLORS if ch in set(int(v) for v in grp["earfcn"])]
        for k, ch in enumerate(active_chs):
            r_arc = radius * (1.06 + 0.10 * k)
            ax.add_patch(
                Arc(
                    (float(x), float(y)),
                    2.0 * r_arc,
                    2.0 * r_arc,
                    theta1=theta_c - half,
                    theta2=theta_c + half,
                    color=EARFCN_COLORS[ch],
                    linewidth=1.8,
                    zorder=zorder + 0.3,
                )
            )
            drawn_earfcns.add(ch)

    handles = [
        Line2D(
            [0],
            [0],
            marker=(3, 0, 0),
            linestyle="none",
            markersize=10,
            markerfacecolor=WEDGE_FACE,
            markeredgecolor="black",
            alpha=0.85,
            label=f"Sector ({beamwidth_deg:.0f}° beam)",
        )
    ]
    for ch in EARFCN_COLORS:
        if ch in drawn_earfcns:
            b_name, _, f_hz = earfcn_to_band_info(ch)
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=EARFCN_COLORS[ch],
                    linewidth=2.8,
                    label=f"EARFCN {ch} ({b_name} {f_hz/1e6:.1f} MHz)",
                )
            )
    return handles


def _overlay_buildings_and_towers(
    ax: plt.Axes,
    bldg_overlay: np.ndarray,
    extent: tuple[float, float, float, float],
    towers_2km: gpd.GeoDataFrame,
    manifest_df: pd.DataFrame,
    tower_color: str = "magenta",
    label_towers: bool = True,
) -> list[Line2D]:
    """Overlay building footprints, 2 km towers, and sector wedges."""
    ax.imshow(
        bldg_overlay,
        extent=extent,
        origin="lower",
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        alpha=0.45,
        interpolation="nearest",
        zorder=3,
    )
    sec_handles = draw_sectors(ax, manifest_df, radius=70.0, extent=extent)
    ax.scatter(
        towers_2km["local_x"],
        towers_2km["local_y"],
        c=tower_color,
        s=55,
        marker="^",
        edgecolors="white",
        linewidths=1.0,
        zorder=10,
        label=f"Operator A Sites ({len(towers_2km)} in eval)",
    )
    if label_towers:
        for _, r in towers_2km.iterrows():
            ax.text(
                float(r["local_x"]) + 18.0,
                float(r["local_y"]) + 18.0,
                f"eNB {int(r['enb_id'])}",
                color="white",
                fontsize=6.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.75),
                zorder=11,
            )
    return sec_handles


def _finish_map(ax: plt.Axes, sec_handles: list[Line2D], eval_half_m: float) -> None:
    ax.set_xlabel("Local X (m from Westbahnhof)", fontsize=10)
    ax.set_ylabel("Local Y (m from Westbahnhof)", fontsize=10)
    ax.set_xlim(-eval_half_m, eval_half_m)
    ax.set_ylim(-eval_half_m, eval_half_m)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles=handles + sec_handles,
        loc="lower right",
        facecolor="#111111",
        labelcolor="white",
        fontsize=8,
    )


def _save_fig(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(
    cfg: dict[str, Any],
    sim_dir: Path,
    kpis: dict[str, Any],
    val_results: dict[str, Any],
    manifest_df: pd.DataFrame,
    towers_gdf: gpd.GeoDataFrame,
    outdoor_mask: np.ndarray,
) -> list[Path]:
    """Generate the 5 core 2 km coverage, SINR, per-EARFCN, difference, and dashboard PNGs."""
    sim_dir = Path(sim_dir)
    eval_half = float(cfg["domain"]["eval_half_m"])
    eval_km = 2.0 * eval_half / 1000.0
    area_tag = f"{eval_km:g} km × {eval_km:g} km"
    extent = (-eval_half, eval_half, -eval_half, eval_half)
    towers_2km = towers_gdf[towers_gdf["in_2km"]].copy()

    def _f(v: float | None, spec: str = ".2f") -> str:
        return format(float(v), spec) if v is not None else "N/A"

    # Masked building overlay (1 inside buildings, transparent outdoors)
    bldg_overlay = np.ma.masked_where(outdoor_mask, np.zeros_like(outdoor_mask, dtype=np.float32))

    comp = kpis["composite"]
    rsrp_grid = comp["rsrp_dbm"]
    sinr_grid = comp["sinr_db"]
    saved: list[Path] = []

    # 1. Composite RSRP coverage map
    fig1, ax1 = plt.subplots(figsize=(10.5, 9.5), dpi=180)
    cmap_r = plt.get_cmap("turbo").with_extremes(bad="#1a1d24")
    im1 = ax1.imshow(rsrp_grid, extent=extent, origin="lower", cmap=cmap_r, vmin=-115.0, vmax=-55.0)
    sec_h = _overlay_buildings_and_towers(ax1, bldg_overlay, extent, towers_2km, manifest_df)
    cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Best-Server Composite RSRP (dBm)", fontsize=10, fontweight="bold")
    stats = comp["stats"]
    ax1.set_title(
        f"Vienna Operator A ({area_tag}) — Composite RSRP Coverage\n"
        f"({len(manifest_df)} cells, {manifest_df['earfcn'].nunique()} EARFCNs | "
        f"Outdoor Hit={stats['outdoor_hit_pct']:.1f}%, Med={_f(stats['rsrp_median_dbm'], '.1f')} dBm)",
        fontsize=11,
        fontweight="bold",
    )
    _finish_map(ax1, sec_h, eval_half)
    p1 = sim_dir / "coverage_rsrp_2km.png"
    _save_fig(fig1, p1)
    saved.append(p1)

    # 2. Composite co-channel SINR map
    fig2, ax2 = plt.subplots(figsize=(10.5, 9.5), dpi=180)
    cmap_s = plt.get_cmap("coolwarm").with_extremes(bad="#1a1d24")
    im2 = ax2.imshow(sinr_grid, extent=extent, origin="lower", cmap=cmap_s, vmin=-5.0, vmax=25.0)
    sec_h = _overlay_buildings_and_towers(
        ax2, bldg_overlay, extent, towers_2km, manifest_df, tower_color="yellow", label_towers=False
    )
    cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Co-Channel SINR (dB)", fontsize=10, fontweight="bold")
    ax2.set_title(
        f"Vienna Operator A ({area_tag}) — Co-Channel SINR\n"
        f"(Per-EARFCN Interference | Outdoor Mean={_f(stats['sinr_mean_db'], '.1f')} dB, "
        f"Med={_f(stats['sinr_median_db'], '.1f')} dB)",
        fontsize=11,
        fontweight="bold",
    )
    _finish_map(ax2, sec_h, eval_half)
    p2 = sim_dir / "sinr_2km.png"
    _save_fig(fig2, p2)
    saved.append(p2)

    # 3. Per-EARFCN 2x2 RSRP comparison
    earfcns_sorted = sorted(kpis["per_earfcn"].keys())
    fig3, axes3 = plt.subplots(2, 2, figsize=(13.5, 12.0), dpi=160)
    for ax, ch in zip(axes3.ravel(), earfcns_sorted):
        ek = kpis["per_earfcn"][ch]
        st = ek["stats"]
        b_name, _, f_hz = earfcn_to_band_info(ch)
        im = ax.imshow(ek["rsrp_dbm"], extent=extent, origin="lower", cmap=cmap_r, vmin=-115.0, vmax=-55.0)
        ax.imshow(bldg_overlay, extent=extent, origin="lower", cmap="gray", vmin=0.0, vmax=1.0, alpha=0.45)
        sub_m = manifest_df[manifest_df["earfcn"] == ch]
        draw_sectors(ax, sub_m, radius=65.0, extent=extent)
        ax.scatter(
            towers_2km["local_x"],
            towers_2km["local_y"],
            c="magenta",
            s=35,
            marker="^",
            edgecolors="white",
            linewidths=0.8,
            zorder=10,
        )
        ax.set_xlim(-eval_half, eval_half)
        ax.set_ylim(-eval_half, eval_half)
        med_str = f"{st['rsrp_median_dbm']:.1f}" if st["rsrp_median_dbm"] is not None else "N/A"
        ax.set_title(
            f"EARFCN {ch} ({b_name}, {f_hz/1e6:.1f} MHz) — {len(sub_m)} cells\n"
            f"Outdoor Hit={st['outdoor_hit_pct']:.1f}% | Median={med_str} dBm",
            fontsize=10,
            fontweight="bold",
        )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03).set_label("RSRP (dBm)", fontsize=8)
    fig3.suptitle(f"Per-EARFCN Outdoor Coverage ({area_tag}, Operator A)", fontsize=13, fontweight="bold")
    fig3.tight_layout()
    p3 = sim_dir / "per_earfcn_rsrp_2km.png"
    _save_fig(fig3, p3)
    saved.append(p3)

    # 4. Spatial difference map (Simulated - Measured Scanner, known-cell best-server)
    diff_grid = val_results["_arrays"].get("scanner_best_known_diff_grid", np.full_like(rsrp_grid, np.nan))
    fig4, ax4 = plt.subplots(figsize=(10.5, 9.5), dpi=180)
    cmap_d = plt.get_cmap("RdBu_r").with_extremes(bad="#eceff1")
    im4 = ax4.imshow(
        diff_grid, extent=extent, origin="lower", cmap=cmap_d, vmin=-20.0, vmax=20.0, interpolation="nearest"
    )
    ax4.imshow(bldg_overlay, extent=extent, origin="lower", cmap="gray", vmin=0.0, vmax=1.0, alpha=0.25)
    sec_h = draw_sectors(ax4, manifest_df, radius=70.0, extent=extent, alpha=0.20)
    ax4.scatter(
        towers_2km["local_x"],
        towers_2km["local_y"],
        c="black",
        s=50,
        marker="^",
        edgecolors="white",
        linewidths=1.0,
        zorder=10,
        label="Operator A Sites",
    )
    cbar4 = plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
    cbar4.set_label("RSRP Difference: Simulated − Scanner (dB)", fontsize=10, fontweight="bold")
    t2_known = val_results["tier2_best_server"]["scanner_known_cells"]["metrics"]
    ax4.set_title(
        f"Spatial Difference vs. Scanner (Matched Known Op-A Cells)\n"
        f"(MAE={_f(t2_known['mae_db'])} dB, Bias={_f(t2_known['bias_db'], '+.2f')} dB | Red=Sim Stronger, Blue=Sim Weaker)",
        fontsize=11,
        fontweight="bold",
    )
    _finish_map(ax4, sec_h, eval_half)
    p4 = sim_dir / "difference_vs_scanner_2km.png"
    _save_fig(fig4, p4)
    saved.append(p4)

    # 5. 4-panel validation dashboard
    arr = val_results["_arrays"]
    t1_m = val_results["tier1_per_cell"]["overall"]["metrics"]
    t2_s = val_results["tier2_best_server"]["scanner_known_cells"]["metrics"]
    t2_p = val_results["tier2_best_server"]["phone_known_cells"]["metrics"]

    fig5, axes5 = plt.subplots(2, 2, figsize=(14, 11.5), dpi=170)

    # A) CDF
    ax = axes5[0, 0]
    for label, errs, col, ls in [
        (f"Tier 1 Per-cell_id Scanner (MAE={_f(t1_m['mae_db'])} dB)", np.abs(arr["t1_err"]), "#00bcd4", "-"),
        (f"Tier 2 Best-Server Scanner (MAE={_f(t2_s['mae_db'])} dB)", np.abs(arr["t2_scan_err"]), "#3f51b5", "-."),
        (f"Tier 2 Phone Known Cells (MAE={_f(t2_p['mae_db'])} dB)", np.abs(arr["t2_phone_err"]), "#ff9800", "--"),
    ]:
        if len(errs) > 1:
            se = np.sort(errs)
            pct = np.linspace(0.0, 100.0, len(se))
            ax.plot(se, pct, color=col, linestyle=ls, linewidth=2.0, label=label)
    ax.axvline(6.0, color="green", linestyle=":", label="±6 dB")
    ax.axvline(10.0, color="red", linestyle=":", label="±10 dB")
    ax.set_title("A. Cumulative Absolute Error Distribution (CDF)", fontweight="bold")
    ax.set_xlabel("|Sim − Measured| (dB)")
    ax.set_ylabel("Cumulative Percentage (%)")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    # B) Tier 1 scatter
    ax = axes5[0, 1]
    real_t1 = arr["t1_meas"]
    sim_t1 = arr["t1_sim"]
    if len(real_t1) > 0:
        n_sub = min(10000, len(real_t1))
        idx = np.random.default_rng(42).choice(len(real_t1), size=n_sub, replace=False)
        ax.scatter(real_t1[idx], sim_t1[idx], alpha=0.22, s=6, c="#009688")
    ax.plot([-130, -45], [-130, -45], "r--", linewidth=1.8, label="1:1 Ideal")
    ax.set_title(f"B. Tier 1 Per-cell_id Scanner Scatter (R = {_f(t1_m['correlation'], '.3f')})", fontweight="bold")
    ax.set_xlabel("Measured Scanner RSRP (dBm)")
    ax.set_ylabel("Simulated RSRP (dBm)")
    ax.set_xlim(-130, -45)
    ax.set_ylim(-130, -45)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    # C) Error histogram
    ax = axes5[1, 0]
    if len(arr["t1_err"]) > 0:
        ax.hist(
            arr["t1_err"],
            bins=np.linspace(-30, 30, 61),
            color="#3f51b5",
            alpha=0.75,
            edgecolor="black",
            label=f"Bias = {_f(t1_m['bias_db'], '+.2f')} dB",
        )
        ax.legend(loc="upper left")
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1.8)
    ax.set_title("C. Tier 1 Per-cell_id Error Distribution (Sim − Meas)", fontweight="bold")
    ax.set_xlabel("Error (dB)")
    ax.set_ylabel("Sample Count")
    ax.grid(True, alpha=0.3)

    # D) Summary report card
    ax = axes5[1, 1]
    ax.axis("off")
    t1_info = val_results["tier1_per_cell"]["overall"]
    card = (
        f"OPERATOR A DIGITAL TWIN VALIDATION REPORT ({area_tag})\n"
        f"{'-' * 56}\n"
        f"Outdoor Coverage:       {stats['outdoor_hit_pct']:.1f}% lit | "
        f"Med RSRP {_f(stats['rsrp_median_dbm'], '.1f')} dBm\n"
        f"Outdoor SINR (Co-Ch):   Mean {_f(stats['sinr_mean_db'])} dB | "
        f"Med {_f(stats['sinr_median_db'])} dB\n"
        f"Coverage >= -95 dBm:    {stats['pct_rsrp_ge_neg95']:.1f}% | "
        f"SINR >= 10 dB: {stats['pct_sinr_ge_10db']:.1f}%\n\n"
        f"TIER 1: PER-CELL_ID MATCHED SCANNER\n"
        f"  Matched / Hit:        {t1_info['matched_rows']:,} rows | "
        f"{t1_info['sim_hit_pct']:.1f}% hit\n"
        f"  Valid Pairs:          {t1_m['count']:,}\n"
        f"  MAE / RMSE:           {_f(t1_m['mae_db'])} / {_f(t1_m['rmse_db'])} dB\n"
        f"  Bias / Corr (R):      {_f(t1_m['bias_db'], '+.2f')} dB / {_f(t1_m['correlation'], '.3f')}\n"
        f"  Within ±6 / ±10 dB:   {_f(t1_m['pct_within_6db'], '.1f')}% / {_f(t1_m['pct_within_10db'], '.1f')}%\n\n"
        f"TIER 2: BEST-SERVER (Known Op-A Cells)\n"
        f"  Scanner MAE / R:      {_f(t2_s['mae_db'])} dB / {_f(t2_s['correlation'], '.3f')} "
        f"({t2_s['count']:,} pts)\n"
        f"  Phone (5dB loss):     MAE {_f(t2_p['mae_db'])} dB / R {_f(t2_p['correlation'], '.3f')} "
        f"({t2_p['count']:,} pts)\n"
    )
    ax.text(
        0.03,
        0.96,
        card,
        fontsize=9.2,
        family="monospace",
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#f5f7fa", edgecolor="#333333"),
    )

    fig5.suptitle(f"Vienna Operator A Digital Twin — Validation Dashboard ({area_tag})", fontsize=13.5, fontweight="bold")
    fig5.tight_layout()
    p5 = sim_dir / "validation_dashboard.png"
    _save_fig(fig5, p5)
    saved.append(p5)

    return saved
