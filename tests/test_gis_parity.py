"""Pixel parity, PIP accuracy, and CLI exit-code verification for bd-gis-silicon."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SILICON_BIN = ROOT / "build" / "silicon_gis"
C_BIN = ROOT / "build" / "c_gis"
C_SIMD_BIN = ROOT / "build" / "c_gis_simd"
C_MT_BIN = ROOT / "build" / "c_gis_mt"
METAL_BIN = ROOT / "build" / "metal_gis"


def _read_ppm(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    assert raw.startswith(b"P6\n"), f"{path} is not P6 PPM"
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
    assert maxv == 255
    pos += 1
    return np.frombuffer(raw[pos : pos + w * h * 3], dtype=np.uint8).reshape((h, w, 3))


@pytest.mark.parametrize(
    "bin_path",
    [SILICON_BIN, C_BIN, C_SIMD_BIN, C_MT_BIN, METAL_BIN],
    ids=["silicon_gis", "c_gis", "c_gis_simd", "c_gis_mt", "metal_gis"],
)
def test_cli_error_exits(bin_path: Path, tmp_path: Path) -> None:
    if not bin_path.is_file():
        pytest.fail(f"missing binary: {bin_path}")

    p_noargs = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert p_noargs.returncode == 1, f"{bin_path.name} no-args rc={p_noargs.returncode}"

    missing = tmp_path / "does_not_exist.bin"
    out = tmp_path / "out.ppm"
    p_bad = subprocess.run([str(bin_path), "render", str(missing), str(out)], capture_output=True, text=True, check=False)
    assert p_bad.returncode == 2, f"{bin_path.name} bad-file rc={p_bad.returncode}"


@pytest.mark.parametrize(
    "pack_name",
    [
        "bd_adm2_pop_density.bin",
        "bd_adm2_flood_rp100.bin",
        "bd_adm2_banking_adr.bin",
        "bd_adm3_544upazilas.bin",
    ],
)
def test_render_pixel_parity_arm64_vs_c(pack_name: str, tmp_path: Path) -> None:
    assert SILICON_BIN.is_file(), f"missing {SILICON_BIN}"
    assert C_BIN.is_file(), f"missing {C_BIN}"

    pack = DATA_DIR / pack_name
    out_s = tmp_path / "arm64.ppm"
    out_c = tmp_path / "c.ppm"

    rs = subprocess.run([str(SILICON_BIN), "render", str(pack), str(out_s)], capture_output=True, text=True, check=False)
    rc = subprocess.run([str(C_BIN), "render", str(pack), str(out_c)], capture_output=True, text=True, check=False)
    assert rs.returncode == 0, rs.stderr
    assert rc.returncode == 0, rc.stderr

    a = _read_ppm(out_s).astype(np.int16)
    b = _read_ppm(out_c).astype(np.int16)
    assert a.shape == (2000, 1600, 3)
    assert b.shape == (2000, 1600, 3)

    diff = np.abs(a - b)
    exact_pct = float(np.count_nonzero(np.all(diff == 0, axis=2))) * 100.0 / (2000 * 1600)
    max_diff = int(diff.max())

    assert exact_pct == 100.0, f"{pack_name}: exact pixel match {exact_pct:.6f}% != 100.0%"
    assert max_diff == 0, f"{pack_name}: expected bit-exact match, got max_diff={max_diff}"

    for extra_bin in (C_SIMD_BIN, C_MT_BIN, METAL_BIN):
        out_e = tmp_path / f"{extra_bin.name}.ppm"
        re_run = subprocess.run([str(extra_bin), "render", str(pack), str(out_e)], capture_output=True, text=True, check=False)
        assert re_run.returncode == 0, f"{extra_bin.name} failed: {re_run.stderr}"
        e_arr = _read_ppm(out_e).astype(np.int16)
        assert int(np.abs(e_arr - b).max()) == 0, f"{extra_bin.name} vs c_gis had pixel diff on {pack_name}"


@pytest.mark.parametrize(
    "pack_name",
    [
        "bd_adm2_pop_density.bin",
        "bd_adm3_544upazilas.bin",
    ],
)
def test_pip_exact_match_arm64_vs_c(pack_name: str, tmp_path: Path) -> None:
    assert SILICON_BIN.is_file(), f"missing {SILICON_BIN}"
    assert C_BIN.is_file(), f"missing {C_BIN}"

    pack = DATA_DIR / pack_name
    pts = DATA_DIR / "bd_query_points_100k.bin"
    out_s = tmp_path / "arm64_ids.bin"
    out_c = tmp_path / "c_ids.bin"

    rs = subprocess.run([str(SILICON_BIN), "pip", str(pack), str(pts), str(out_s)], capture_output=True, text=True, check=False)
    rc = subprocess.run([str(C_BIN), "pip", str(pack), str(pts), str(out_c)], capture_output=True, text=True, check=False)
    assert rs.returncode == 0, rs.stderr
    assert rc.returncode == 0, rc.stderr

    a = np.frombuffer(out_s.read_bytes(), dtype=np.int32)
    b = np.frombuffer(out_c.read_bytes(), dtype=np.int32)
    assert a.size == 100_000
    assert b.size == 100_000

    exact_pct = float(np.count_nonzero(a == b)) * 100.0 / a.size
    assert exact_pct == 100.0, f"{pack_name}: PIP exact match {exact_pct:.5f}% != 100.0%"

    for extra_bin in (C_SIMD_BIN, C_MT_BIN, METAL_BIN):
        out_e = tmp_path / f"{extra_bin.name}_ids.bin"
        re_run = subprocess.run([str(extra_bin), "pip", str(pack), str(pts), str(out_e)], capture_output=True, text=True, check=False)
        assert re_run.returncode == 0, f"{extra_bin.name} pip failed: {re_run.stderr}"
        e_ids = np.frombuffer(out_e.read_bytes(), dtype=np.int32)
        assert np.array_equal(e_ids, b), f"{extra_bin.name} PIP mismatch vs c_gis on {pack_name}"
