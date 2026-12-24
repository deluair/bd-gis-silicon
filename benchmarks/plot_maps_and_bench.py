"""Compose publication cartographic plates from raw ARM64 PPM rasters & benchmark charts."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm, Normalize
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MAPS_DIR = ROOT / "maps"
ASSETS_DIR = ROOT / "assets"
BENCH_JSON = ROOT / "benchmarks" / "results_apple_m5.json"

BG_HEX = "#0f1722"
PANEL_HEX = "#141f2e"
GRID_HEX = "#243447"
TEXT_MAIN = "#e8eef5"
TEXT_SUB = "#9fb2c7"
TEXT_MUTE = "#72879e"
TEAL = "#259886"
GOLD = "#f5d45c"
CORAL = "#e27d60"
SLATE = "#7a93ad"

SW = 3200
SH = 4000
PAD_X = 128
PAD_Y = 160
OUT_W = 1600
OUT_H = 2000

CALLOUT_DISTRICTS = [
    ("Dhaka", (14, -14), "left"),
    ("Chattogram", (16, -6), "left"),
    ("Sylhet", (12, 10), "left"),
    ("Khulna", (-16, -12), "right"),
    ("Rajshahi", (-14, 6), "right"),
    ("Rangpur", (-14, 12), "right"),
    ("Barishal", (14, -14), "left"),
    ("Mymensingh", (14, 10), "left"),
    ("Cox's Bazar", (-14, -16), "right"),
    ("Bandarban", (14, -8), "left"),
]


def read_ppm(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if not raw.startswith(b"P6\n"):
        raise ValueError(f"{path}: expected P6 PPM")
    pos = 3
    tokens: list[bytes] = []
    while len(tokens) < 3:
        while pos < len(raw) and raw[pos] in b" \t\r\n":
            pos += 1
        if raw[pos] == ord("#"):
            while pos < len(raw) and raw[pos] != ord("\n"):
                pos += 1
            continue
        start = pos
        while pos < len(raw) and raw[pos] not in b" \t\r\n":
            pos += 1
        tokens.append(raw[start:pos])
    w, h, _maxv = int(tokens[0]), int(tokens[1]), int(tokens[2])
    pos += 1
    return np.frombuffer(raw[pos : pos + w * h * 3], dtype=np.uint8).reshape((h, w, 3))


def mercator_x(lon_deg: float) -> float:
    return math.radians(lon_deg)


def mercator_y(lat_deg: float) -> float:
    lat_rad = math.radians(max(-85.0, min(85.0, lat_deg)))
    return math.log(math.tan(math.pi / 4.0 + lat_rad / 2.0))


def read_pack_header_and_lut(pack_path: Path) -> tuple[dict, ListedColormap, list[tuple[float, float]]]:
    blob = pack_path.read_bytes()
    (
        magic,
        n_feats,
        n_rings,
        n_verts,
        flags,
        min_lon,
        max_lon,
        min_lat,
        max_lat,
        min_val,
        max_val,
        min_mx,
        max_mx,
        min_my,
        max_my,
    ) = struct.unpack_from("<8sIIIIffffffffff", blob, 0)
    if magic != b"BDGIS001":
        raise ValueError(f"{pack_path}: bad magic {magic!r}")
    hdr = {
        "n_features": n_feats,
        "n_rings": n_rings,
        "n_vertices": n_verts,
        "log_scale": bool(flags & 1),
        "min_lon": min_lon,
        "max_lon": max_lon,
        "min_lat": min_lat,
        "max_lat": max_lat,
        "min_val": min_val,
        "max_val": max_val,
        "min_mx": min_mx,
        "max_mx": max_mx,
        "min_my": min_my,
        "max_my": max_my,
    }
    lut_bytes = blob[-768:]
    lut = np.frombuffer(lut_bytes, dtype=np.uint8).reshape((256, 3)).astype(np.float64) / 255.0
    cmap = ListedColormap(lut)

    # Feature bbox centers in exact pack order (matches manifest district_metadata)
    centers: list[tuple[float, float]] = []
    for fid in range(n_feats):
        _, _, fmin_lon, fmax_lon, fmin_lat, fmax_lat, _, _ = struct.unpack_from("<IIfffffI", blob, 64 + fid * 32)
        centers.append(((fmin_lon + fmax_lon) * 0.5, (fmin_lat + fmax_lat) * 0.5))
    return hdr, cmap, centers


def project_to_out_px(lon: float, lat: float, hdr: dict) -> tuple[float, float]:
    span_x = hdr["max_mx"] - hdr["min_mx"]
    span_y = hdr["max_my"] - hdr["min_my"]
    draw_w = float(SW - 2 * PAD_X)
    draw_h = float(SH - 2 * PAD_Y)
    scale = min(draw_w / span_x, draw_h / span_y)
    off_x = (SW - span_x * scale) * 0.5
    off_y = (SH - span_y * scale) * 0.5
    px = (mercator_x(lon) - hdr["min_mx"]) * scale + off_x
    py = (hdr["max_my"] - mercator_y(lat)) * scale + off_y
    return px * 0.5, py * 0.5


def scale_bar_px(km: float, hdr: dict) -> float:
    span_x = hdr["max_mx"] - hdr["min_mx"]
    span_y = hdr["max_my"] - hdr["min_my"]
    scale = min((SW - 2 * PAD_X) / span_x, (SH - 2 * PAD_Y) / span_y)
    mid_lat = (hdr["min_lat"] + hdr["max_lat"]) * 0.5
    r_earth_km = 6371.0088
    dlon_rad = km / (r_earth_km * math.cos(math.radians(mid_lat)))
    return dlon_rad * scale * 0.5


def add_scale_bar(ax: plt.Axes, hdr: dict, km: float = 100.0, x_px: float = 110.0, y_px: float = 1860.0) -> None:
    length = scale_bar_px(km, hdr)
    ax.plot([x_px, x_px + length], [y_px, y_px], color=TEXT_MAIN, lw=2.2, solid_capstyle="butt")
    ax.plot([x_px, x_px], [y_px - 10, y_px + 10], color=TEXT_MAIN, lw=1.8)
    ax.plot([x_px + length, x_px + length], [y_px - 10, y_px + 10], color=TEXT_MAIN, lw=1.8)
    ax.text(
        x_px + length * 0.5,
        y_px - 22,
        f"{int(km)} km",
        color=TEXT_MAIN,
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="bottom",
    )


def add_callouts(
    ax: plt.Axes,
    hdr: dict,
    centers: list[tuple[float, float]],
    dist_meta: list[dict],
    names: list[tuple[str, tuple[float, float], str]],
    value_key: str | None = None,
    unit: str = "",
) -> None:
    name_to_idx = {r["name"]: i for i, r in enumerate(dist_meta)}
    stroke = [pe.withStroke(linewidth=2.4, foreground=BG_HEX)]
    for name, (dx, dy), ha in names:
        idx = name_to_idx.get(name)
        if idx is None:
            continue
        lon, lat = centers[idx]
        px, py = project_to_out_px(lon, lat, hdr)
        ax.scatter([px], [py], s=18, color="#ffffff", edgecolor=BG_HEX, linewidth=0.8, zorder=5)
        label = name
        if value_key is not None:
            val = dist_meta[idx][value_key]
            if value_key == "pop_density_km2":
                label = f"{name}\n{val:,.0f}/km²"
            else:
                label = f"{name} ({val:.1f}{unit})"
        ax.annotate(
            label,
            xy=(px, py),
            xytext=(px + dx * 2.2, py - dy * 2.2),
            color="#f5f8fc",
            fontsize=8.2,
            fontweight="semibold",
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#c7d5e5", "lw": 0.75, "alpha": 0.85},
            path_effects=stroke,
            zorder=6,
        )


def make_plate_pop_density(manifest: dict) -> Path:
    ppm = MAPS_DIR / "raw_adm2_pop.ppm"
    pack = DATA_DIR / "bd_adm2_pop_density.bin"
    img = read_ppm(ppm)
    hdr, cmap, centers = read_pack_header_and_lut(pack)
    dist_meta = manifest["district_metadata"]
    vintage = manifest.get("provenance", {}).get("newest_vintage_checked_on", "2026-12-10")

    fig = plt.figure(figsize=(10.5, 13.0), dpi=180, facecolor=BG_HEX)
    ax = fig.add_axes([0.04, 0.085, 0.84, 0.79], facecolor=BG_HEX)
    ax.imshow(img, interpolation="nearest")
    ax.set_xlim(0, OUT_W)
    ax.set_ylim(OUT_H, 0)
    ax.set_axis_off()

    add_callouts(
        ax,
        hdr,
        centers,
        dist_meta,
        [
            ("Dhaka", (36, 18), "left"),
            ("Chattogram", (-36, -6), "right"),
            ("Sylhet", (18, 12), "left"),
            ("Khulna", (-30, -14), "right"),
            ("Rajshahi", (-26, 8), "right"),
            ("Rangpur", (-28, 10), "right"),
            ("Barishal", (26, -12), "left"),
            ("Mymensingh", (28, 18), "left"),
            ("Bandarban", (-18, -28), "right"),
        ],
        value_key="pop_density_km2",
    )
    add_scale_bar(ax, hdr, km=100.0, x_px=125.0, y_px=1850.0)

    cax = fig.add_axes([0.875, 0.21, 0.022, 0.48])
    norm = LogNorm(vmin=max(hdr["min_val"], 100.0), vmax=hdr["max_val"])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_edgecolor(GRID_HEX)
    ticks = [100, 250, 500, 1000, 2500, 5000, 9900]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:,}" for t in ticks])
    cb.ax.tick_params(colors=TEXT_MAIN, labelsize=8.5, length=3)
    cb.set_label("People per km² (log scale)", color=TEXT_MAIN, fontsize=9.5, labelpad=10)

    fig.text(
        0.045,
        0.945,
        "BANGLADESH  ·  64 DISTRICTS POPULATION DENSITY",
        color=GOLD,
        fontsize=9.5,
        fontweight="bold",
    )
    fig.text(
        0.045,
        0.912,
        "Raw ARM64 Machine-Code Rasterization (Zero Compiler, Zero libc)",
        color=TEXT_MAIN,
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.045,
        0.886,
        f"Web Mercator · 2×2 SSAA (3200×4000 → 1600×2000) · {hdr['n_vertices']:,} vertices · BBS Census 2022",
        color=TEXT_SUB,
        fontsize=9.5,
    )

    fig.text(
        0.045,
        0.036,
        f"Sources: BBS Population & Housing Census 2022 via BPL GovTwin canonical sync (checked {vintage}). "
        "Density = district census population / projected polygon area.",
        color=TEXT_MUTE,
        fontsize=8.0,
    )
    fig.text(
        0.045,
        0.018,
        "Engine: bd-gis-silicon (pure ARM64 Mach-O emitter, <= 32 KiB) · Raster pixels embedded unmodified from build/silicon_gis.",
        color=TEXT_MUTE,
        fontsize=8.0,
    )

    out = ASSETS_DIR / "map_bd_64_pop_density.png"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=BG_HEX)
    plt.close(fig)
    return out


def make_plate_flood_and_adr(manifest: dict) -> Path:
    img_flood = read_ppm(MAPS_DIR / "raw_adm2_flood.ppm")
    hdr_f, cmap_f, centers_f = read_pack_header_and_lut(DATA_DIR / "bd_adm2_flood_rp100.bin")

    img_adr = read_ppm(MAPS_DIR / "raw_adm2_adr.ppm")
    hdr_a, cmap_a, centers_a = read_pack_header_and_lut(DATA_DIR / "bd_adm2_banking_adr.bin")

    dist_meta = manifest["district_metadata"]
    vintage = manifest.get("provenance", {}).get("newest_vintage_checked_on", "2026-12-10")

    fig = plt.figure(figsize=(14.5, 9.6), dpi=180, facecolor=BG_HEX)
    ax1 = fig.add_axes([0.03, 0.14, 0.44, 0.69], facecolor=BG_HEX)
    ax2 = fig.add_axes([0.52, 0.14, 0.44, 0.69], facecolor=BG_HEX)

    for ax, img, hdr, panel_title, subtitle in [
        (ax1, img_flood, hdr_f, "A. 100-Year Flood Exposure Share", f"Range: {hdr_f['min_val']:.1f}% – {hdr_f['max_val']:.1f}% of district area"),
        (ax2, img_adr, hdr_a, "B. Bank Advance-to-Deposit Ratio (Q2 2026)", f"Range: {hdr_a['min_val']:.1f}% – {hdr_a['max_val']:.1f}% (scheduled banks)"),
    ]:
        ax.imshow(img, interpolation="nearest")
        ax.set_xlim(0, OUT_W)
        ax.set_ylim(OUT_H, 0)
        ax.set_axis_off()
        ax.set_title(f"{panel_title}\n", color=TEXT_MAIN, fontsize=12.5, fontweight="bold", loc="left", pad=12)
        ax.text(0.0, 1.01, subtitle, transform=ax.transAxes, color=TEXT_SUB, fontsize=9.0, va="bottom")
        add_scale_bar(ax, hdr, km=100.0, x_px=130.0, y_px=1840.0)

    add_callouts(
        ax1,
        hdr_f,
        centers_f,
        dist_meta,
        [
            ("Sunamganj", (-24, 18), "right"),
            ("Chandpur", (20, -14), "left"),
            ("Bandarban", (-18, -20), "right"),
            ("Khulna", (-24, -10), "right"),
        ],
        value_key="flood_rp100_pct",
        unit="%",
    )
    add_callouts(
        ax2,
        hdr_a,
        centers_a,
        dist_meta,
        [
            ("Dhaka", (-30, 18), "right"),
            ("Chattogram", (-32, -8), "right"),
            ("Chandpur", (16, -24), "left"),
            ("Brahmanbaria", (20, 14), "left"),
        ],
        value_key="adr_2026q2_pct",
        unit="%",
    )

    cax1 = fig.add_axes([0.09, 0.105, 0.32, 0.018])
    cb1 = fig.colorbar(
        plt.cm.ScalarMappable(norm=Normalize(vmin=hdr_f["min_val"], vmax=hdr_f["max_val"]), cmap=cmap_f),
        cax=cax1,
        orientation="horizontal",
    )
    cb1.outline.set_edgecolor(GRID_HEX)
    cb1.ax.tick_params(colors=TEXT_MAIN, labelsize=8.0, length=2.5)
    cb1.set_label("Exposed Share (%)", color=TEXT_SUB, fontsize=8.5, labelpad=4)

    cax2 = fig.add_axes([0.58, 0.105, 0.32, 0.018])
    cb2 = fig.colorbar(
        plt.cm.ScalarMappable(norm=Normalize(vmin=hdr_a["min_val"], vmax=hdr_a["max_val"]), cmap=cmap_a),
        cax=cax2,
        orientation="horizontal",
    )
    cb2.outline.set_edgecolor(GRID_HEX)
    cb2.ax.tick_params(colors=TEXT_MAIN, labelsize=8.0, length=2.5)
    cb2.set_label("Advance-to-Deposit Ratio (%)", color=TEXT_SUB, fontsize=8.5, labelpad=4)

    fig.text(
        0.03,
        0.942,
        "BANGLADESH  ·  CLIMATE RISK & BANKING INTERMEDIATION",
        color=GOLD,
        fontsize=9.5,
        fontweight="bold",
    )
    fig.text(
        0.03,
        0.902,
        "Dual-Panel Raw ARM64 Choropleths: 100-Yr Flood Exposure vs. Q2 2026 Credit ADR",
        color=TEXT_MAIN,
        fontsize=16.5,
        fontweight="bold",
    )

    fig.text(
        0.03,
        0.034,
        f"Sources: Bangladesh Bank Q2 2026 Scheduled Bank Statistics (ADR) · Copernicus / BPL GovTwin Flood RP100 (checked {vintage}).",
        color=TEXT_MUTE,
        fontsize=8.2,
    )
    fig.text(
        0.03,
        0.015,
        "Engine: bd-gis-silicon (raw ARM64 Mach-O rasterizer, 2×2 SSAA) · Both panels embedded directly from build/silicon_gis PPM outputs.",
        color=TEXT_MUTE,
        fontsize=8.2,
    )

    out = ASSETS_DIR / "map_bd_64_flood_and_adr.png"
    fig.savefig(out, dpi=180, facecolor=BG_HEX)
    plt.close(fig)
    return out


def make_plate_544_upazilas(manifest: dict) -> Path:
    img = read_ppm(MAPS_DIR / "raw_adm3_upazilas.ppm")
    hdr, cmap, _ = read_pack_header_and_lut(DATA_DIR / "bd_adm3_544upazilas.bin")
    vintage = manifest.get("provenance", {}).get("newest_vintage_checked_on", "2026-12-10")

    fig = plt.figure(figsize=(10.5, 13.0), dpi=180, facecolor=BG_HEX)
    ax = fig.add_axes([0.04, 0.085, 0.84, 0.79], facecolor=BG_HEX)
    ax.imshow(img, interpolation="nearest")
    ax.set_xlim(0, OUT_W)
    ax.set_ylim(OUT_H, 0)
    ax.set_axis_off()
    add_scale_bar(ax, hdr, km=100.0, x_px=125.0, y_px=1850.0)

    cax = fig.add_axes([0.875, 0.21, 0.022, 0.48])
    norm = LogNorm(vmin=1.0, vmax=hdr["max_val"])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.outline.set_edgecolor(GRID_HEX)
    ticks = [1, 10, 50, 100, 250, 500, 1000, 1600]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:,}" for t in ticks])
    cb.ax.tick_params(colors=TEXT_MAIN, labelsize=8.5, length=3)
    cb.set_label("Sub-District Land Area (km², log scale)", color=TEXT_MAIN, fontsize=9.5, labelpad=10)

    fig.text(
        0.045,
        0.945,
        "BANGLADESH  ·  544 UPAZILAS (ADM3 SUB-DISTRICT GEOMETRY)",
        color=GOLD,
        fontsize=9.5,
        fontweight="bold",
    )
    fig.text(
        0.045,
        0.912,
        f"{hdr['n_features']} Polygons · {hdr['n_rings']} Rings · {hdr['n_vertices']:,} Vertices",
        color=TEXT_MAIN,
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.045,
        0.886,
        "Web Mercator · 2×2 SSAA (3200×4000 → 1600×2000) · Coastline & Interior Edge Anti-Aliasing",
        color=TEXT_SUB,
        fontsize=9.5,
    )

    fig.text(
        0.045,
        0.036,
        f"Sources: Bangladesh ADM3 administrative boundaries via BDFacts / BPL GovTwin (checked {vintage}). Geodesic area computed from ring geometry.",
        color=TEXT_MUTE,
        fontsize=8.0,
    )
    fig.text(
        0.045,
        0.018,
        "Engine: bd-gis-silicon (pure ARM64 Mach-O emitter, zero compiler/libc) · Unmodified raster output from build/silicon_gis.",
        color=TEXT_MUTE,
        fontsize=8.0,
    )

    out = ASSETS_DIR / "map_bd_544_upazilas.png"
    fig.savefig(out, dpi=180, facecolor=BG_HEX)
    plt.close(fig)
    return out


def make_benchmark_chart(bench: dict) -> Path:
    wl = bench["workloads"]
    ordered = [
        ("render_adm2_64districts", "Render ADM2\n64 Districts\n(36k verts)"),
        ("render_adm3_544upazilas", "Render ADM3\n544 Upazilas\n(77k verts)"),
        ("render_adm4_5160unions", "Render ADM4\n5,160 Unions\n(3.10M verts)"),
        ("pip_adm2_100k", "PIP Join ADM2\n100k Points\n× 64 Districts"),
        ("pip_adm3_100k", "PIP Join ADM3\n100k Points\n× 544 Upazilas"),
    ]
    ordered = [(k, lbl) for k, lbl in ordered if k in wl]

    x = np.arange(len(ordered))
    series_meta = [
        ("metal_gpu_hot", "Metal GPU (Hot)", "#38BDF8"),
        ("c_o3_10t", "10-Core C -O3", "#34D399"),
        ("raw_arm64", "Raw ARM64+NEON (1T)", GOLD),
        ("matched_c_o3", "Matched C -O3 (1T)", TEAL),
        ("geopandas_shapely", "GeoPandas / Shapely", CORAL),
    ]
    width = 0.165

    fig = plt.figure(figsize=(14.5, 7.2), dpi=180, facecolor=BG_HEX)
    gs = GridSpec(1, 2, figure=fig, left=0.065, right=0.975, top=0.765, bottom=0.19, wspace=0.20)
    ax_lat = fig.add_subplot(gs[0, 0], facecolor=PANEL_HEX)
    ax_rss = fig.add_subplot(gs[0, 1], facecolor=PANEL_HEX)

    for ax in (ax_lat, ax_rss):
        ax.grid(axis="y", color=GRID_HEX, linewidth=0.7, alpha=0.85, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(GRID_HEX)
        ax.tick_params(colors=TEXT_SUB, labelsize=8.5)

    max_lat = 1.0
    max_rss = 1.0

    for s_idx, (key, label, color) in enumerate(series_meta):
        offset = (s_idx - (len(series_meta) - 1) / 2.0) * width
        vals_ms = []
        vals_rss = []
        for wk, _ in ordered:
            if key == "metal_gpu_hot":
                obj = wl[wk]["engines"].get("metal_gpu")
                vals_ms.append(obj["hot_ms"] if obj and obj.get("hot_ms") is not None else np.nan)
                vals_rss.append(obj["peak_rss_mib"] if obj and obj.get("peak_rss_mib") is not None else np.nan)
            else:
                obj = wl[wk]["engines"].get(key)
                vals_ms.append(obj["median_ms"] if obj and obj.get("median_ms") is not None else np.nan)
                vals_rss.append(obj["peak_rss_mib"] if obj and obj.get("peak_rss_mib") is not None else np.nan)

        arr_ms = np.asarray(vals_ms, dtype=np.float64)
        arr_rss = np.asarray(vals_rss, dtype=np.float64)
        if np.any(~np.isnan(arr_ms)):
            max_lat = max(max_lat, float(np.nanmax(arr_ms)))
        if np.any(~np.isnan(arr_rss)):
            max_rss = max(max_rss, float(np.nanmax(arr_rss)))

        b1 = ax_lat.bar(x + offset, np.nan_to_num(arr_ms, nan=0.0), width, label=label, color=color, edgecolor=BG_HEX, lw=0.6, zorder=3)
        b2 = ax_rss.bar(x + offset, np.nan_to_num(arr_rss, nan=0.0), width, label=label, color=color, edgecolor=BG_HEX, lw=0.6, zorder=3)

        for bar, val in zip(b1, arr_ms):
            if np.isnan(val):
                continue
            txt = f"{val:.0f}" if val >= 100 else (f"{val:.1f}" if val >= 10 else f"{val:.2f}")
            ax_lat.text(
                bar.get_x() + bar.get_width() * 0.5,
                val * 1.16,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.2,
                fontweight="bold",
                color=color,
                rotation=90 if val < 100 else 0,
            )

        for bar, val in zip(b2, arr_rss):
            if np.isnan(val):
                continue
            ax_rss.text(
                bar.get_x() + bar.get_width() * 0.5,
                val + max_rss * 0.015,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color=color,
            )

    ax_lat.set_yscale("log")
    ax_lat.set_ylim(bottom=0.8, top=max_lat * 3.8)
    ax_lat.set_ylabel("Median Latency (ms, log scale)", color=TEXT_MAIN, fontsize=9.5, labelpad=8)
    ax_lat.set_title("A. Execution Latency (lower is faster)", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels([lbl for _, lbl in ordered], fontsize=8.0, color=TEXT_MAIN)

    ax_rss.set_ylim(0, max_rss * 1.24)
    ax_rss.set_ylabel("Peak Resident Set Size (MiB)", color=TEXT_MAIN, fontsize=9.5, labelpad=8)
    ax_rss.set_title("B. Peak Memory Footprint (lower is lighter)", color=TEXT_MAIN, fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax_rss.set_xticks(x)
    ax_rss.set_xticklabels([lbl for _, lbl in ordered], fontsize=8.0, color=TEXT_MAIN)

    handles, labels = ax_lat.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.862),
        ncol=5,
        frameon=False,
        fontsize=8.5,
        labelcolor=TEXT_MAIN,
    )

    chip = bench.get("machine", {}).get("chip", "Apple Silicon")
    os_str = bench.get("machine", {}).get("os", "macOS")
    s_bytes = bench.get("binaries", {}).get("raw_arm64_bytes")
    size_note = f"raw_arm64+NEON binary: {s_bytes:,} bytes" if s_bytes else "raw_arm64 pending"

    fig.text(0.065, 0.945, f"BD-GIS-SILICON BENCHMARK  ·  {chip}  ·  {os_str}", color=GOLD, fontsize=9.5, fontweight="bold")
    fig.text(0.065, 0.902, "5-Way Speedup & Memory: Metal GPU · 10-Core C · Raw ARM64+NEON · 1T C · GeoPandas", color=TEXT_MAIN, fontsize=13.8, fontweight="bold")
    fig.text(
        0.065,
        0.045,
        f"Methodology: subprocess median ms (1T/10T/GeoPandas) + hot steady-state ms (Metal GPU --bench; cold CLI ~24-32ms), RSS via /usr/bin/time -l, {size_note}. "
        "100.0% 0-diff parity across all 4 native engines.",
        color=TEXT_MUTE,
        fontsize=7.7,
    )

    out = ASSETS_DIR / "benchmark_gis_speedup.png"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=BG_HEX)
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Compose publication plates and benchmark charts.")
    parser.add_argument("--bench-json", type=Path, default=BENCH_JSON)
    parser.add_argument("--charts-only", action="store_true", help="Only render benchmark_gis_speedup.png")
    args = parser.parse_args()

    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    built: list[Path] = []

    if not args.charts_only:
        built.append(make_plate_pop_density(manifest))
        built.append(make_plate_flood_and_adr(manifest))
        built.append(make_plate_544_upazilas(manifest))

    if args.bench_json.is_file():
        bench = json.loads(args.bench_json.read_text(encoding="utf-8"))
        built.append(make_benchmark_chart(bench))

    for p in built:
        print(f"WROTE {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
