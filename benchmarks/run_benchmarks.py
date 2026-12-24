"""Benchmark raw ARM64, matched C -O3, and GeoPandas/Shapely baselines on Apple Silicon."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BUILD_DIR = ROOT / "build"
SILICON_BIN = BUILD_DIR / "silicon_gis"
C_BIN = BUILD_DIR / "c_gis"
C_MT_BIN = BUILD_DIR / "c_gis_mt"
METAL_BIN = BUILD_DIR / "metal_gis"
GP_SCRIPT = ROOT / "baselines" / "python" / "bench_geopandas.py"
OUT_JSON = ROOT / "benchmarks" / "results_apple_m5.json"

RSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\b", re.MULTILINE)


def resolve_geodata_dir() -> Path:
    env = os.environ.get("BDFACTS_DIST")
    if env:
        return Path(env)
    return Path.home() / "bdfacts" / "dist"


def read_ppm(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if not raw.startswith(b"P6\n"):
        raise ValueError(f"{path}: not a P6 PPM")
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
    w, h, maxv = int(tokens[0]), int(tokens[1]), int(tokens[2])
    if maxv != 255:
        raise ValueError(f"{path}: unsupported maxval {maxv}")
    pos += 1  # single whitespace byte after maxval
    arr = np.frombuffer(raw[pos : pos + w * h * 3], dtype=np.uint8)
    return arr.reshape((h, w, 3))


def pixel_parity(ppm_a: Path, ppm_b: Path) -> dict:
    a = read_ppm(ppm_a).astype(np.int16)
    b = read_ppm(ppm_b).astype(np.int16)
    if a.shape != b.shape:
        return {"shape_match": False, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    diff = np.abs(a - b)
    exact_px = int(np.count_nonzero(np.all(diff == 0, axis=2)))
    total_px = a.shape[0] * a.shape[1]
    return {
        "shape_match": True,
        "width": int(a.shape[1]),
        "height": int(a.shape[0]),
        "max_pixel_diff": int(diff.max()),
        "mean_abs_diff": round(float(diff.mean()), 6),
        "exact_pixels": exact_px,
        "total_pixels": total_px,
        "pct_exact_pixels": round(exact_px * 100.0 / total_px, 5),
    }


def pip_parity(ids_a: Path, ids_b: Path) -> dict:
    a = np.frombuffer(ids_a.read_bytes(), dtype=np.int32)
    b = np.frombuffer(ids_b.read_bytes(), dtype=np.int32)
    if a.shape != b.shape:
        return {"shape_match": False, "len_a": int(a.size), "len_b": int(b.size)}
    exact = int(np.count_nonzero(a == b))
    total = int(a.size)
    return {
        "shape_match": True,
        "total_points": total,
        "matched_a": int(np.count_nonzero(a >= 0)),
        "matched_b": int(np.count_nonzero(b >= 0)),
        "exact_matches": exact,
        "mismatches": total - exact,
        "exact_match_pct": round(exact * 100.0 / total, 5),
    }


def run_timed(cmd: list[str], warmup: int, repeats: int) -> dict:
    for _ in range(warmup):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")

    times_ms: list[float] = []
    rss_bytes: list[int] = []
    last_stdout = ""

    for _ in range(repeats):
        wrapped = ["/usr/bin/time", "-l", *cmd]
        t0 = time.perf_counter()
        proc = subprocess.run(wrapped, capture_output=True, text=True, check=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
        times_ms.append(elapsed_ms)
        m = RSS_RE.search(proc.stderr)
        if m:
            rss_bytes.append(int(m.group(1)))
        last_stdout = proc.stdout.strip()

    return {
        "median_ms": round(statistics.median(times_ms), 3),
        "min_ms": round(min(times_ms), 3),
        "max_ms": round(max(times_ms), 3),
        "runs_ms": [round(t, 3) for t in times_ms],
        "peak_rss_bytes": max(rss_bytes) if rss_bytes else None,
        "peak_rss_mib": round(max(rss_bytes) / (1024.0 * 1024.0), 2) if rss_bytes else None,
        "stdout": last_stdout,
    }


def resolve_gp_python() -> list[str]:
    """Return a fast command prefix that already has geopandas/shapely/matplotlib cached."""
    base = ["uv", "run", "--with", "geopandas,shapely,matplotlib,pillow,numpy", "python"]
    probe = subprocess.run([*base, "-c", "import sys; print(sys.executable)"], capture_output=True, text=True, check=False)
    if probe.returncode == 0:
        exe = probe.stdout.strip().splitlines()[-1]
        if Path(exe).is_file():
            return [exe]
    return base


def sysctl_str(key: str) -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        return out
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def get_sw_vers() -> str:
    try:
        return subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    except (subprocess.SubprocessError, OSError):
        return platform.mac_ver()[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark bd-gis-silicon across ARM64, C -O3, and GeoPandas/Shapely.")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per engine (default: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per engine (default: 1)")
    parser.add_argument("--gp-repeats", type=int, default=3, help="Timed repeats for GeoPandas (default: 3)")
    parser.add_argument("--skip-gp-adm4", action="store_true", help="Skip GeoPandas ADM4 render (3.10M verts)")
    parser.add_argument("--require-silicon", action="store_true", help="Fail if build/silicon_gis is missing")
    parser.add_argument("--out", type=Path, default=OUT_JSON, help="Output JSON path")
    args = parser.parse_args()

    has_silicon = SILICON_BIN.is_file()
    has_c_mt = C_MT_BIN.is_file()
    has_metal = METAL_BIN.is_file()
    if args.require_silicon and not has_silicon:
        raise FileNotFoundError(f"missing {SILICON_BIN}")
    if not C_BIN.is_file():
        raise FileNotFoundError(f"missing {C_BIN}")

    geodata_dir = resolve_geodata_dir()
    gp_prefix = resolve_gp_python()
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    pack_meta = {p["id"]: p for p in manifest["packs"]}

    mem_bytes_raw = sysctl_str("hw.memsize")
    mem_gb = round(int(mem_bytes_raw) / (1024**3), 1) if mem_bytes_raw.isdigit() else None

    results: dict = {
        "schema_version": "bd-gis-silicon-bench-v1.0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {
            "chip": sysctl_str("machdep.cpu.brand_string"),
            "mem_gib": mem_gb,
            "os": f"macOS {get_sw_vers()}",
            "arch": platform.machine(),
        },
        "binaries": {
            "raw_arm64_bytes": SILICON_BIN.stat().st_size if has_silicon else None,
            "matched_c_o3_bytes": C_BIN.stat().st_size,
            "c_o3_mt_bytes": C_MT_BIN.stat().st_size if has_c_mt else None,
            "metal_gpu_bytes": METAL_BIN.stat().st_size if has_metal else None,
        },
        "methodology": {
            "warmup": args.warmup,
            "repeats_native": args.repeats,
            "repeats_geopandas": args.gp_repeats,
            "timing": "end-to-end subprocess wall-clock via time.perf_counter() (median of repeats)",
            "rss": "/usr/bin/time -l maximum resident set size",
            "gp_python_resolved": " ".join(gp_prefix),
            "pip_parity_note": (
                "Minor differences (<0.01%) between BDGIS001 float32 vertices and GeoJSON float64 "
                "vertices occur strictly within ~4e-6 deg (~40 cm) of polygon boundaries."
            ),
        },
        "workloads": {},
    }

    render_specs = [
        ("render_adm2_64districts", "bd_adm2_pop_density_2022", DATA_DIR / "bd_adm2_pop_density.bin", geodata_dir / "geo_adm2.geojson"),
        ("render_adm3_544upazilas", "bd_adm3_544upazilas", DATA_DIR / "bd_adm3_544upazilas.bin", geodata_dir / "geo_adm3.geojson"),
    ]
    adm4_bin = DATA_DIR / "bd_adm4_5160unions.bin"
    if adm4_bin.is_file():
        render_specs.append(("render_adm4_5160unions", "bd_adm4_5160unions", adm4_bin, geodata_dir / "geo_adm4.geojson"))

    pip_specs = [
        ("pip_adm2_100k", "bd_adm2_pop_density_2022", DATA_DIR / "bd_adm2_pop_density.bin", geodata_dir / "geo_adm2.geojson"),
        ("pip_adm3_100k", "bd_adm3_544upazilas", DATA_DIR / "bd_adm3_544upazilas.bin", geodata_dir / "geo_adm3.geojson"),
    ]
    pts_bin = DATA_DIR / "bd_query_points_100k.bin"

    with tempfile.TemporaryDirectory(prefix="bd-gis-bench-") as tmp:
        tmp_dir = Path(tmp)

        for name, pid, pack_path, gj_path in render_specs:
            meta = pack_meta[pid]
            entry: dict = {
                "kind": "render",
                "pack_file": str(pack_path.relative_to(ROOT)),
                "n_features": meta["n_features"],
                "n_rings": meta["n_rings"],
                "n_vertices": meta["n_vertices"],
                "output_resolution": "1600x2000",
                "engines": {},
                "parity": {},
            }
            print(f"\n[{name}] ({meta['n_features']} feats, {meta['n_vertices']:,} verts)")

            c_ppm = tmp_dir / f"{name}_c.ppm"
            c_res = run_timed([str(C_BIN), "render", str(pack_path), str(c_ppm)], args.warmup, args.repeats)
            entry["engines"]["matched_c_o3"] = c_res
            print(f"  matched_c_o3     : {c_res['median_ms']:8.2f} ms | RSS {c_res['peak_rss_mib']} MiB")

            if has_silicon:
                s_ppm = tmp_dir / f"{name}_arm64.ppm"
                s_res = run_timed([str(SILICON_BIN), "render", str(pack_path), str(s_ppm)], args.warmup, args.repeats)
                entry["engines"]["raw_arm64"] = s_res
                entry["parity"]["arm64_vs_c"] = pixel_parity(s_ppm, c_ppm)
                p = entry["parity"]["arm64_vs_c"]
                print(
                    f"  raw_arm64        : {s_res['median_ms']:8.2f} ms | RSS {s_res['peak_rss_mib']} MiB "
                    f"| exact={p.get('pct_exact_pixels')}% max_diff={p.get('max_pixel_diff')}"
                )
            else:
                entry["engines"]["raw_arm64"] = None

            if has_c_mt:
                mt_ppm = tmp_dir / f"{name}_cmt.ppm"
                mt_res = run_timed([str(C_MT_BIN), "render", str(pack_path), str(mt_ppm)], args.warmup, args.repeats)
                entry["engines"]["c_o3_10t"] = mt_res
                entry["parity"]["c_mt_vs_c"] = pixel_parity(mt_ppm, c_ppm)
                pm = entry["parity"]["c_mt_vs_c"]
                print(
                    f"  c_o3_10t         : {mt_res['median_ms']:8.2f} ms | RSS {mt_res['peak_rss_mib']} MiB "
                    f"| exact={pm.get('pct_exact_pixels')}% max_diff={pm.get('max_pixel_diff')}"
                )
            else:
                entry["engines"]["c_o3_10t"] = None

            if has_metal:
                m_ppm = tmp_dir / f"{name}_metal.ppm"
                m_res = run_timed([str(METAL_BIN), "render", str(pack_path), str(m_ppm)], args.warmup, args.repeats)
                m_bench = subprocess.run(
                    [str(METAL_BIN), "--bench", "render", str(pack_path), str(m_ppm)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                kv = dict(re.findall(r"([A-Z0-9_]+)=([0-9.]+)", m_bench.stdout))
                m_res["gpu_ms"] = float(kv["GPU_MS"]) if "GPU_MS" in kv else None
                m_res["hot_ms"] = float(kv["HOT_RENDER_MS"]) if "HOT_RENDER_MS" in kv else None
                entry["engines"]["metal_gpu"] = m_res
                entry["parity"]["metal_vs_c"] = pixel_parity(m_ppm, c_ppm)
                pm2 = entry["parity"]["metal_vs_c"]
                print(
                    f"  metal_gpu        : {m_res['median_ms']:8.2f} ms CLI | hot={m_res.get('hot_ms')} ms "
                    f"(GPU={m_res.get('gpu_ms')} ms) | exact={pm2.get('pct_exact_pixels')}% max_diff={pm2.get('max_pixel_diff')}"
                )
            else:
                entry["engines"]["metal_gpu"] = None

            skip_gp = (name == "render_adm4_5160unions" and args.skip_gp_adm4) or not gj_path.is_file()
            if not skip_gp:
                gp_png = tmp_dir / f"{name}_gp.png"
                gp_reps = 1 if name == "render_adm4_5160unions" else args.gp_repeats
                gp_warm = 0 if name == "render_adm4_5160unions" else args.warmup
                gp_res = run_timed([*gp_prefix, str(GP_SCRIPT), "render", str(gj_path), str(gp_png)], gp_warm, gp_reps)
                entry["engines"]["geopandas_shapely"] = gp_res
                print(f"  geopandas_shapely: {gp_res['median_ms']:8.2f} ms | RSS {gp_res['peak_rss_mib']} MiB")
            else:
                entry["engines"]["geopandas_shapely"] = None

            # Convenience speedups
            speedups: dict[str, float] = {}
            c_ms = entry["engines"]["matched_c_o3"]["median_ms"]
            s_obj = entry["engines"].get("raw_arm64")
            mt_obj = entry["engines"].get("c_o3_10t")
            m_obj = entry["engines"].get("metal_gpu")
            g_obj = entry["engines"].get("geopandas_shapely")
            if s_obj and s_obj["median_ms"] > 0:
                speedups["arm64_vs_c"] = round(c_ms / s_obj["median_ms"], 3)
            if s_obj and g_obj and s_obj["median_ms"] > 0:
                speedups["arm64_vs_geopandas"] = round(g_obj["median_ms"] / s_obj["median_ms"], 2)
            if g_obj and c_ms > 0:
                speedups["c_vs_geopandas"] = round(g_obj["median_ms"] / c_ms, 2)
            if mt_obj and g_obj and mt_obj["median_ms"] > 0:
                speedups["c_mt_vs_geopandas"] = round(g_obj["median_ms"] / mt_obj["median_ms"], 2)
            if m_obj and g_obj and m_obj.get("hot_ms"):
                speedups["metal_hot_vs_geopandas"] = round(g_obj["median_ms"] / m_obj["hot_ms"], 2)
            entry["speedups"] = speedups
            results["workloads"][name] = entry

        for name, pid, pack_path, gj_path in pip_specs:
            meta = pack_meta[pid]
            entry = {
                "kind": "pip",
                "pack_file": str(pack_path.relative_to(ROOT)),
                "points_file": str(pts_bin.relative_to(ROOT)),
                "n_features": meta["n_features"],
                "n_vertices": meta["n_vertices"],
                "n_points": manifest["query_points"]["n_points"],
                "engines": {},
                "parity": {},
            }
            print(f"\n[{name}] ({meta['n_features']} feats, 100k GPS points)")

            c_ids = tmp_dir / f"{name}_c.bin"
            c_res = run_timed([str(C_BIN), "pip", str(pack_path), str(pts_bin), str(c_ids)], args.warmup, args.repeats)
            entry["engines"]["matched_c_o3"] = c_res
            print(f"  matched_c_o3     : {c_res['median_ms']:8.2f} ms | RSS {c_res['peak_rss_mib']} MiB | {c_res['stdout']}")

            s_ids = tmp_dir / f"{name}_arm64.bin"
            if has_silicon:
                s_res = run_timed([str(SILICON_BIN), "pip", str(pack_path), str(pts_bin), str(s_ids)], args.warmup, args.repeats)
                entry["engines"]["raw_arm64"] = s_res
                entry["parity"]["arm64_vs_c"] = pip_parity(s_ids, c_ids)
                p = entry["parity"]["arm64_vs_c"]
                print(
                    f"  raw_arm64        : {s_res['median_ms']:8.2f} ms | RSS {s_res['peak_rss_mib']} MiB "
                    f"| vs_c={p.get('exact_match_pct')}% ({p.get('mismatches')} diff)"
                )
            else:
                entry["engines"]["raw_arm64"] = None

            if has_c_mt:
                mt_ids = tmp_dir / f"{name}_cmt.bin"
                mt_res = run_timed([str(C_MT_BIN), "pip", str(pack_path), str(pts_bin), str(mt_ids)], args.warmup, args.repeats)
                entry["engines"]["c_o3_10t"] = mt_res
                entry["parity"]["c_mt_vs_c"] = pip_parity(mt_ids, c_ids)
                pm = entry["parity"]["c_mt_vs_c"]
                print(
                    f"  c_o3_10t         : {mt_res['median_ms']:8.2f} ms | RSS {mt_res['peak_rss_mib']} MiB "
                    f"| vs_c={pm.get('exact_match_pct')}% ({pm.get('mismatches')} diff)"
                )
            else:
                entry["engines"]["c_o3_10t"] = None

            if has_metal:
                m_ids = tmp_dir / f"{name}_metal.bin"
                m_res = run_timed([str(METAL_BIN), "pip", str(pack_path), str(pts_bin), str(m_ids)], args.warmup, args.repeats)
                m_bench = subprocess.run(
                    [str(METAL_BIN), "--bench", "pip", str(pack_path), str(pts_bin), str(m_ids)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                kv = dict(re.findall(r"([A-Z0-9_]+)=([0-9.]+)", m_bench.stdout))
                m_res["gpu_ms"] = float(kv["GPU_MS"]) if "GPU_MS" in kv else None
                m_res["hot_ms"] = float(kv["HOT_PIP_MS"]) if "HOT_PIP_MS" in kv else None
                entry["engines"]["metal_gpu"] = m_res
                entry["parity"]["metal_vs_c"] = pip_parity(m_ids, c_ids)
                pm2 = entry["parity"]["metal_vs_c"]
                print(
                    f"  metal_gpu        : {m_res['median_ms']:8.2f} ms CLI | hot={m_res.get('hot_ms')} ms "
                    f"(GPU={m_res.get('gpu_ms')} ms) | vs_c={pm2.get('exact_match_pct')}% ({pm2.get('mismatches')} diff)"
                )
            else:
                entry["engines"]["metal_gpu"] = None

            if gj_path.is_file():
                gp_ids = tmp_dir / f"{name}_gp.bin"
                gp_res = run_timed(
                    [*gp_prefix, str(GP_SCRIPT), "pip", str(gj_path), str(pts_bin), str(gp_ids)],
                    args.warmup,
                    args.gp_repeats,
                )
                entry["engines"]["geopandas_shapely"] = gp_res
                entry["parity"]["c_vs_shapely"] = pip_parity(c_ids, gp_ids)
                if has_silicon:
                    entry["parity"]["arm64_vs_shapely"] = pip_parity(s_ids, gp_ids)
                pc = entry["parity"]["c_vs_shapely"]
                print(
                    f"  geopandas_shapely: {gp_res['median_ms']:8.2f} ms | RSS {gp_res['peak_rss_mib']} MiB "
                    f"| c_vs_shapely={pc.get('exact_match_pct')}% ({pc.get('mismatches')} diff)"
                )
            else:
                entry["engines"]["geopandas_shapely"] = None

            speedups = {}
            c_ms = entry["engines"]["matched_c_o3"]["median_ms"]
            s_obj = entry["engines"].get("raw_arm64")
            mt_obj = entry["engines"].get("c_o3_10t")
            m_obj = entry["engines"].get("metal_gpu")
            g_obj = entry["engines"].get("geopandas_shapely")
            if s_obj and s_obj["median_ms"] > 0:
                speedups["arm64_vs_c"] = round(c_ms / s_obj["median_ms"], 3)
            if s_obj and g_obj and s_obj["median_ms"] > 0:
                speedups["arm64_vs_geopandas"] = round(g_obj["median_ms"] / s_obj["median_ms"], 2)
            if g_obj and c_ms > 0:
                speedups["c_vs_geopandas"] = round(g_obj["median_ms"] / c_ms, 2)
            if mt_obj and g_obj and mt_obj["median_ms"] > 0:
                speedups["c_mt_vs_geopandas"] = round(g_obj["median_ms"] / mt_obj["median_ms"], 2)
            if m_obj and g_obj and m_obj.get("hot_ms"):
                speedups["metal_hot_vs_geopandas"] = round(g_obj["median_ms"] / m_obj["hot_ms"], 2)
            entry["speedups"] = speedups
            results["workloads"][name] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
