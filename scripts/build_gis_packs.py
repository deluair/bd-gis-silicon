"""Build compact BDGIS001 binary polygon packs & 100k query points from real Bangladesh GIS data."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

MAGIC_POLY = b"BDGIS001"
MAGIC_PTS = b"BDPTS001"

# Standard Bangladesh district spelling normalization (GeoJSON -> BBS/BPL 2022-2026 canonical)
DIST_ALIAS = {
    "barisal": "barishal",
    "bogra": "bogura",
    "brahamanbaria": "brahmanbaria",
    "chittagong": "chattogram",
    "comilla": "cumilla",
    "jessore": "jashore",
    "maulvibazar": "moulvibazar",
    "nawabganj": "chapai nawabganj",
}

# 5-stop perceptually uniform colormaps (256 x 3 RGB uint8)
PALETTE_STOPS = {
    "teal_gold": [
        (0.00, (12, 34, 46)),
        (0.25, (15, 92, 94)),
        (0.50, (37, 152, 134)),
        (0.75, (186, 179, 86)),
        (1.00, (245, 212, 92)),
    ],
    "magma_bpl": [
        (0.00, (20, 16, 38)),
        (0.25, (86, 32, 108)),
        (0.50, (176, 56, 108)),
        (0.75, (238, 128, 78)),
        (1.00, (252, 232, 164)),
    ],
    "diverging_adr": [
        (0.00, (18, 94, 118)),
        (0.30, (78, 166, 164)),
        (0.50, (239, 236, 224)),
        (0.75, (217, 115, 76)),
        (1.00, (148, 32, 42)),
    ],
    "viridis": [
        (0.00, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.00, (253, 231, 37)),
    ],
}


def build_lut(name: str) -> bytes:
    stops = PALETTE_STOPS[name]
    out = bytearray(256 * 3)
    for i in range(256):
        t = i / 255.0
        for k in range(len(stops) - 1):
            t0, c0 = stops[k]
            t1, c1 = stops[k + 1]
            if t0 <= t <= t1:
                u = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                out[i * 3 + 0] = round(c0[0] + u * (c1[0] - c0[0]))
                out[i * 3 + 1] = round(c0[1] + u * (c1[1] - c0[1]))
                out[i * 3 + 2] = round(c0[2] + u * (c1[2] - c0[2]))
                break
    return bytes(out)


def mercator_y(lat_deg: float) -> float:
    lat_rad = math.radians(max(-85.0, min(85.0, lat_deg)))
    return math.log(math.tan(math.pi / 4.0 + lat_rad / 2.0))


def mercator_x(lon_deg: float) -> float:
    return math.radians(lon_deg)


def ring_area_km2(coords: list[list[float]]) -> float:
    """Spherical excess / equirectangular local area in km^2 for sanity metadata."""
    if len(coords) < 3:
        return 0.0
    r_earth = 6371.0088
    lats = [c[1] for c in coords]
    cos_lat0 = math.cos(math.radians(sum(lats) / len(lats)))
    area = 0.0
    for i in range(len(coords)):
        x0 = math.radians(coords[i][0]) * r_earth * cos_lat0
        y0 = math.radians(coords[i][1]) * r_earth
        j = (i + 1) % len(coords)
        x1 = math.radians(coords[j][0]) * r_earth * cos_lat0
        y1 = math.radians(coords[j][1]) * r_earth
        area += x0 * y1 - x1 * y0
    return abs(area) * 0.5


def pack_geojson(
    geojson_path: Path,
    out_path: Path,
    values: list[float],
    palette_name: str = "teal_gold",
    log_scale: bool = False,
) -> dict:
    """Pack GeoJSON FeatureCollection into BDGIS001 binary format.

    BDGIS001 layout (all little-endian):
      Header (64 bytes):
        0..8   : magic b"BDGIS001"
        8..12  : uint32 n_features
        12..16 : uint32 n_rings
        16..20 : uint32 n_vertices
        20..24 : uint32 flags (bit0 = log_scale)
        24..32 : float32 min_lon, float32 max_lon
        32..40 : float32 min_lat, float32 max_lat
        40..48 : float32 min_val, float32 max_val
        48..56 : float32 min_mx, float32 max_mx   (Web Mercator radians)
        56..64 : float32 min_my, float32 max_my   (Web Mercator radians)
      Section 1: Feature table (n_features * 32 bytes):
        uint32 ring_start, uint32 ring_count,
        float32 min_lon, float32 max_lon, float32 min_lat, float32 max_lat,
        float32 norm_val (0..1), uint32 color_rgb (0x00RRGGBB)
      Section 2: Ring table (n_rings * 16 bytes):
        uint32 feat_id, uint32 vert_start, uint32 vert_count, uint32 pad
      Section 3: Vertex array (n_vertices * 8 bytes):
        float32 lon_deg, float32 lat_deg
      Section 4: Colormap LUT (768 bytes = 256 * 3 RGB uint8)
    """
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    feats = gj["features"]
    assert len(feats) == len(values), f"Feature count {len(feats)} != values {len(values)}"

    lut = build_lut(palette_name)
    raw_vals = np.asarray(values, dtype=np.float64)
    if log_scale:
        t_vals = np.log10(np.maximum(raw_vals, 1.0))
    else:
        t_vals = raw_vals
    vmin, vmax = float(np.min(t_vals)), float(np.max(t_vals))
    span = vmax - vmin if vmax > vmin else 1.0

    feat_records: list[bytes] = []
    ring_records: list[bytes] = []
    verts_lon: list[float] = []
    verts_lat: list[float] = []

    g_min_lon, g_max_lon = 1e9, -1e9
    g_min_lat, g_max_lat = 1e9, -1e9

    for fid, (feat, tv) in enumerate(zip(feats, t_vals)):
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        ring_start = len(ring_records)
        f_min_lon, f_max_lon = 1e9, -1e9
        f_min_lat, f_max_lat = 1e9, -1e9

        for poly in polys:
            for ring in poly:
                if len(ring) < 3:
                    continue
                v_start = len(verts_lon)
                # Ensure closed ring
                pts = ring if (ring[0][0] == ring[-1][0] and ring[0][1] == ring[-1][1]) else [*ring, ring[0]]
                for pt in pts:
                    lo, la = float(pt[0]), float(pt[1])
                    verts_lon.append(lo)
                    verts_lat.append(la)
                    f_min_lon = min(f_min_lon, lo)
                    f_max_lon = max(f_max_lon, lo)
                    f_min_lat = min(f_min_lat, la)
                    f_max_lat = max(f_max_lat, la)
                ring_records.append(struct.pack("<IIII", fid, v_start, len(pts), 0))

        ring_count = len(ring_records) - ring_start
        g_min_lon = min(g_min_lon, f_min_lon)
        g_max_lon = max(g_max_lon, f_max_lon)
        g_min_lat = min(g_min_lat, f_min_lat)
        g_max_lat = max(g_max_lat, f_max_lat)

        norm = max(0.0, min(1.0, (float(tv) - vmin) / span))
        ci = round(norm * 255.0)
        rgb = (lut[ci * 3] << 16) | (lut[ci * 3 + 1] << 8) | lut[ci * 3 + 2]
        feat_records.append(
            struct.pack("<IIfffffI", ring_start, ring_count, f_min_lon, f_max_lon, f_min_lat, f_max_lat, norm, rgb)
        )

    n_feats = len(feat_records)
    n_rings = len(ring_records)
    n_verts = len(verts_lon)
    verts_arr = np.empty(n_verts * 2, dtype=np.float32)
    verts_arr[0::2] = np.asarray(verts_lon, dtype=np.float32)
    verts_arr[1::2] = np.asarray(verts_lat, dtype=np.float32)

    hdr = struct.pack(
        "<8sIIIIffffffffff",
        MAGIC_POLY,
        n_feats,
        n_rings,
        n_verts,
        1 if log_scale else 0,
        g_min_lon,
        g_max_lon,
        g_min_lat,
        g_max_lat,
        float(np.min(raw_vals)),
        float(np.max(raw_vals)),
        mercator_x(g_min_lon),
        mercator_x(g_max_lon),
        mercator_y(g_min_lat),
        mercator_y(g_max_lat),
    )
    assert len(hdr) == 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = hdr + b"".join(feat_records) + b"".join(ring_records) + verts_arr.tobytes() + lut
    out_path.write_bytes(blob)
    return {
        "file": str(out_path.relative_to(ROOT)),
        "size_bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "n_features": n_feats,
        "n_rings": n_rings,
        "n_vertices": n_verts,
        "palette": palette_name,
        "log_scale": log_scale,
        "bounds_lon_lat": [round(g_min_lon, 5), round(g_min_lat, 5), round(g_max_lon, 5), round(g_max_lat, 5)],
        "value_min": round(float(np.min(raw_vals)), 4),
        "value_max": round(float(np.max(raw_vals)), 4),
    }


def main() -> int:
    # Default source paths (can be overridden via env vars if needed)
    bdf_dist = Path.home() / "bdfacts" / "dist"
    canon_path = bdf_dist / "data" / "bpl_canonical" / "districts.json"
    adm2_gj = bdf_dist / "geo_adm2.geojson"
    adm3_gj = bdf_dist / "geo_adm3.geojson"
    adm4_gj = bdf_dist / "geo_adm4.geojson"

    canon = json.loads(canon_path.read_text(encoding="utf-8"))
    by_name = {r["district"].strip().lower(): r for r in canon["districts"]}

    g2 = json.loads(adm2_gj.read_text(encoding="utf-8"))
    pop_dens: list[float] = []
    adr_pct: list[float] = []
    flood_pct: list[float] = []
    pm25_vals: list[float] = []
    dist_meta: list[dict] = []

    for feat in g2["features"]:
        raw_name = feat["properties"]["name"].strip()
        key = DIST_ALIAS.get(raw_name.lower(), raw_name.lower())
        row = by_name[key]
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        area_km2 = sum(ring_area_km2(poly[0]) for poly in polys if poly)
        dens = float(row["census_pop2022"]) / max(area_km2, 1.0)
        pop_dens.append(dens)
        adr_pct.append(float(row["adr_2026q2_pct"]))
        flood_pct.append(float(row["flood_rp100_exposed_share_pct"]))
        pm25_vals.append(float(row["cams_pm25_mean_2025_ug_m3"]))
        dist_meta.append(
            {
                "name": row["district"],
                "division": row["division"],
                "adm2_pcode": row["adm2_pcode"],
                "area_km2_approx": round(area_km2, 2),
                "census_pop2022": int(row["census_pop2022"]),
                "pop_density_km2": round(dens, 1),
                "adr_2026q2_pct": float(row["adr_2026q2_pct"]),
                "flood_rp100_pct": float(row["flood_rp100_exposed_share_pct"]),
                "cams_pm25_2025": float(row["cams_pm25_mean_2025_ug_m3"]),
            }
        )

    entries = []
    entries.append(
        {
            "id": "bd_adm2_pop_density_2022",
            "title": "Bangladesh 64 Districts — Population Density (BBS Census 2022, people/km²)",
            **pack_geojson(adm2_gj, DATA_DIR / "bd_adm2_pop_density.bin", pop_dens, "teal_gold", log_scale=True),
        }
    )
    entries.append(
        {
            "id": "bd_adm2_flood_rp100",
            "title": "Bangladesh 64 Districts — 100-Yr Flood Exposure Share (%)",
            **pack_geojson(adm2_gj, DATA_DIR / "bd_adm2_flood_rp100.bin", flood_pct, "magma_bpl", log_scale=False),
        }
    )
    entries.append(
        {
            "id": "bd_adm2_banking_adr_2026q2",
            "title": "Bangladesh 64 Districts — Bank Advance-to-Deposit Ratio (BB Q2 2026, %)",
            **pack_geojson(adm2_gj, DATA_DIR / "bd_adm2_banking_adr.bin", adr_pct, "diverging_adr", log_scale=False),
        }
    )

    # 544 Upazilas: assign exact geodesic area (km^2) as deterministic physical choropleth value
    g3 = json.loads(adm3_gj.read_text(encoding="utf-8"))
    upazila_areas = []
    for feat in g3["features"]:
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        upazila_areas.append(sum(ring_area_km2(poly[0]) for poly in polys if poly))
    entries.append(
        {
            "id": "bd_adm3_544upazilas",
            "title": "Bangladesh 544 Upazilas — Sub-District Land Area (km², log scale)",
            **pack_geojson(adm3_gj, DATA_DIR / "bd_adm3_544upazilas.bin", upazila_areas, "viridis", log_scale=True),
        }
    )

    # 5,160 Unions (3.10M vertices): local stress-test pack (gitignored due to 25 MB size)
    g4 = json.loads(adm4_gj.read_text(encoding="utf-8"))
    union_areas = []
    for feat in g4["features"]:
        geom = feat["geometry"]
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        union_areas.append(sum(ring_area_km2(poly[0]) for poly in polys if poly))
    adm4_meta = {
        "id": "bd_adm4_5160unions",
        "title": "Bangladesh 5,160 Unions (3.10M vertices) — Stress-Test Pack (local-only, gitignored)",
        "gitignored": True,
        **pack_geojson(adm4_gj, DATA_DIR / "bd_adm4_5160unions.bin", union_areas, "teal_gold", log_scale=True),
    }
    entries.append(adm4_meta)

    # Deterministic 100,000 GPS query points spanning Bangladesh bounding box (seed=2026)
    rng = np.random.default_rng(2026)
    n_pts = 100_000
    pts = np.empty((n_pts, 2), dtype=np.float32)
    pts[:, 0] = rng.uniform(88.00, 92.68, size=n_pts).astype(np.float32)
    pts[:, 1] = rng.uniform(20.73, 26.64, size=n_pts).astype(np.float32)
    pts_blob = struct.pack("<8sII", MAGIC_PTS, n_pts, 0) + pts.tobytes()
    pts_path = DATA_DIR / "bd_query_points_100k.bin"
    pts_path.write_bytes(pts_blob)

    manifest = {
        "schema_version": "bd-gis-silicon-v1.0",
        "provenance": canon.get("provenance", {}),
        "district_metadata": dist_meta,
        "packs": entries,
        "query_points": {
            "file": str(pts_path.relative_to(ROOT)),
            "n_points": n_pts,
            "seed": 2026,
            "size_bytes": len(pts_blob),
            "sha256": hashlib.sha256(pts_blob).hexdigest(),
        },
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for e in entries:
        print(f"PACK {e['id']:28s}: {e['n_features']:5d} feats, {e['n_rings']:5d} rings, {e['n_vertices']:7d} verts -> {e['size_bytes']/1024:8.1f} KiB")
    print(f"PTS  bd_query_points_100k        : {n_pts} points -> {len(pts_blob)/1024:.1f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
