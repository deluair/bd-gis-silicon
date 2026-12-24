"""GeoPandas + Shapely + Matplotlib baseline & oracle for bd-gis-silicon.

Run via:
  uv run --with geopandas,shapely,matplotlib,pillow,numpy \
      python baselines/python/bench_geopandas.py <render|pip> ...
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
from shapely import STRtree
from shapely import points as shapely_points

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAGIC_PTS = b"BDPTS001"


def cmd_render(geojson_path: str, out_png: str, width: int = 1600, height: int = 2000) -> int:
    gj_path = Path(geojson_path)
    if not gj_path.is_file():
        print(f"error: GeoJSON not found: {gj_path}", file=sys.stderr)
        return 2

    gdf = gpd.read_file(gj_path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf_merc = gdf.to_crs("EPSG:3857")

    # Compute deterministic choropleth column from projected area (log10) so no external join is required
    values = np.log10(np.maximum(gdf_merc.geometry.area.to_numpy(dtype=np.float64), 1.0))
    gdf_merc = gdf_merc.assign(_val=values)

    dpi = 200
    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#0f1722")
    ax.set_facecolor("#0f1722")
    gdf_merc.plot(
        column="_val",
        cmap="viridis",
        linewidth=0.45,
        edgecolor="#121c26",
        ax=ax,
        legend=False,
    )
    ax.set_axis_off()
    fig.subplots_adjust(left=0.04, right=0.96, top=0.96, bottom=0.04)

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#0f1722")
    plt.close(fig)
    return 0


def read_points_bin(points_path: Path) -> np.ndarray:
    blob = points_path.read_bytes()
    if len(blob) < 16:
        raise ValueError(f"{points_path}: too small for BDPTS001 header")
    magic, n_pts, _pad = struct.unpack_from("<8sII", blob, 0)
    if magic != MAGIC_PTS:
        raise ValueError(f"{points_path}: invalid magic {magic!r}")
    expected = 16 + n_pts * 8
    if len(blob) < expected:
        raise ValueError(f"{points_path}: truncated ({len(blob)} < {expected})")
    return np.frombuffer(blob, dtype=np.float32, count=n_pts * 2, offset=16).reshape((n_pts, 2))


def cmd_pip(geojson_path: str, points_bin: str, out_ids_bin: str) -> int:
    gj_path = Path(geojson_path)
    pts_path = Path(points_bin)
    if not gj_path.is_file() or not pts_path.is_file():
        print("error: input file not found", file=sys.stderr)
        return 2

    gdf = gpd.read_file(gj_path)
    pts_xy = read_points_bin(pts_path)
    n_pts = pts_xy.shape[0]

    # Exact Shapely STRtree spatial index with contains predicate (first matching feature ID)
    geoms = gdf.geometry.to_numpy()
    tree = STRtree(geoms)
    pt_geoms = shapely_points(pts_xy[:, 0].astype(np.float64), pts_xy[:, 1].astype(np.float64))

    pt_idx, poly_idx = tree.query(pt_geoms, predicate="within")

    out_ids = np.full(n_pts, -1, dtype=np.int32)
    # Sort by (point_index, polygon_index) so ties deterministically pick the lowest feature ID,
    # matching the linear scan order of build/silicon_gis and build/c_gis.
    if len(pt_idx) > 0:
        order = np.lexsort((poly_idx, pt_idx))
        pt_sorted = pt_idx[order]
        poly_sorted = poly_idx[order]
        _, first_pos = np.unique(pt_sorted, return_index=True)
        out_ids[pt_sorted[first_pos]] = poly_sorted[first_pos].astype(np.int32)

    out_path = Path(out_ids_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out_ids.tobytes())

    matched = int(np.count_nonzero(out_ids >= 0))
    print(f"MATCHED_POINTS={matched} TOTAL_POINTS={n_pts}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(
            "usage:\n"
            "  bench_geopandas.py render <geojson_path> <out.png> [width=1600] [height=2000]\n"
            "  bench_geopandas.py pip <geojson_path> <points.bin> <out_ids.bin>",
            file=sys.stderr,
        )
        return 1

    cmd = argv[1]
    if cmd == "render":
        if len(argv) not in (4, 6):
            print("usage: bench_geopandas.py render <geojson_path> <out.png> [width] [height]", file=sys.stderr)
            return 1
        width = int(argv[4]) if len(argv) == 6 else 1600
        height = int(argv[5]) if len(argv) == 6 else 2000
        return cmd_render(argv[2], argv[3], width, height)

    if cmd == "pip":
        if len(argv) != 5:
            print("usage: bench_geopandas.py pip <geojson_path> <points.bin> <out_ids.bin>", file=sys.stderr)
            return 1
        return cmd_pip(argv[2], argv[3], argv[4])

    print(f"error: unknown command {cmd!r}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
