# bd-gis-silicon

<p align="center">
  <img src="assets/header.jpg" alt="bd-gis-silicon — Zero-Dependency ARM64+NEON & Metal GPU Bangladesh GIS Cartography Engine" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ARM64%2BNEON-16.24_KiB_(131_NEON_opcodes%2C_0_libc)-0F6B5E?style=for-the-badge" alt="16.24 KiB ARM64+NEON">
  <img src="https://img.shields.io/badge/vs_1T_clang_-O3-1.46x%E2%80%933.40x_faster_(100%25_0--diff)-C78B2B?style=for-the-badge" alt="1.46x-3.40x faster than clang -O3">
  <img src="https://img.shields.io/badge/10--Core_%2F_Metal_GPU-4.24_ms_PIP_%7C_1.90%E2%80%934.29_ms_hot_render-38BDF8?style=for-the-badge" alt="Sub-10ms 10-Core and Metal GPU">
  <img src="https://img.shields.io/badge/vs_GeoPandas-45x%E2%80%93108x_(1T)_%7C_202x_(10T)_%7C_380x_(GPU)-34D399?style=for-the-badge" alt="Up to 380x faster than GeoPandas">
  <img src="https://img.shields.io/badge/license-MIT-5F594F?style=for-the-badge" alt="MIT License">
</p>

**Sub-10 ms Bangladesh administrative cartography (`1600×2000`, `2×2` supersampled anti-aliasing) and `100,000`-point spatial joins on Apple Silicon — featuring a `16,632-byte` (`16.24 KiB`) zero-compiler, zero-`libc` raw ARM64+NEON executable (`131` hand-encoded 128-bit NEON opcodes) that beats single-core `clang -O3 -mcpu=native` by `1.46×–3.40×` across all 5 workloads, plus 10-core CPU (`build/c_gis_mt`) and Apple M5 Metal GPU (`build/metal_gis`) engines verified `100.000000%` byte-for-byte identical (`0` diff across 3.2M pixels and 200k spatial joins).**

Built for **BDPolicyLab (BPL)** spatial briefs across Bangladesh's **64 districts (`36,053` vertices)**, **544 upazilas (`76,976` vertices)**, and **5,160 unions (`3,101,612` vertices)**:
- **Single-Core Raw ARM64 + 128-bit NEON (`16.24 KiB`, zero compiler/libc):** renders 64 districts in **`9.35 ms`** (`45.3×` vs GeoPandas, **`1.64×` vs 1T `clang -O3`**), renders **3.10 million union vertices in `15.12 ms`** (`107.8×` vs GeoPandas, **`2.31×` vs 1T `clang -O3`**), and runs 100k GPS Point-in-Polygon across 544 upazilas in **`18.08 ms`** (**`3.40×` vs 1T `clang -O3`**, `51×` less RAM than Shapely).
- **10-Core `C -O3` (`build/c_gis_mt`, cold CLI):** renders 3.10M union vertices in **`8.08 ms`** (**`201.8×`** vs GeoPandas) and runs 100k GPS PIP in **`4.24 ms`** (**`98.5×`** vs Shapely).
- **Apple M5 Metal GPU (`build/metal_gis`, hot steady-state):** renders 544 upazilas in **`1.90 ms`** (`0.51 ms` GPU, **`248.4×`** vs GeoPandas), 3.10M unions in **`4.29 ms`** (`2.22 ms` GPU, **`380.2×`** vs GeoPandas), and 100k upazila PIP in **`2.43 ms`** (`1.90 ms` GPU, **`169.4×`** vs Shapely).

---

## 1. Real BDPolicyLab Maps Rasterized Directly by Raw ARM64+NEON Machine Code

All raster map interiors, coastlines, and polygon borders below are embedded **unmodified** from the raw `PPM P6` (`1600×2000`) files emitted directly by `./build/silicon_gis render` (`2×2` SSAA at `3200×4000`, 45% shoreline glow and 55% interior border blending); `benchmarks/plot_maps_and_bench.py` adds only the outer title, colorbar, callouts, and source footer.

### A. 64 Districts — BBS Census 2022 Population Density (`9.35 ms` 1T ARM64+NEON, `36,053` vertices)
<p align="center">
  <img src="assets/map_bd_64_pop_density.png" alt="Bangladesh 64 Districts Population Density — Raw ARM64 Rasterization" width="88%">
</p>

### B. Dual-Panel Climate Risk vs. Banking Intermediation (`9.35 ms` per panel)
*Left: 100-year flood-exposed share (`%`). Right: Bangladesh Bank Scheduled Bank Statistics Q2 2026 Advance-to-Deposit Ratio (`ADR %`), highlighting regional credit concentration in Dhaka (`101.6%`) and Chattogram (`108.9%`) versus deposit-exporting districts like Chandpur (`18.8%`) and Brahmanbaria (`22.1%`).*
<p align="center">
  <img src="assets/map_bd_64_flood_and_adr.png" alt="Bangladesh 64 Districts 100-Yr Flood Exposure vs Q2 2026 Banking ADR" width="100%">
</p>

### C. 544 Upazilas — Sub-District Geometry (`11.99 ms` 1T ARM64+NEON, `955` rings, `76,976` vertices)
<p align="center">
  <img src="assets/map_bd_544_upazilas.png" alt="Bangladesh 544 Upazilas Sub-District Geometry — Raw ARM64 Rasterization" width="88%">
</p>

---

## 2. Live 5-Way Apple M5 Benchmarks (All 4 Native Engines `100.0%` `0`-Diff Bit-Exact)

Benchmarked on **Apple M5 (10-core CPU, 24 GiB unified memory, macOS 27.3.1, arm64)**. Subprocess timings wrap each invocation with `/usr/bin/time -l` after 1 warmup (`median` of 5 native runs / 3 GeoPandas runs; direct CLI wall-clock without `/usr/bin/time` is `~1.3–1.5 ms` faster). Metal GPU reports both cold CLI (`~25–34 ms`, dominated by runtime Metal shader compilation) and `--bench` hot steady-state (`10` GPU iterations).

| Workload | `GeoPandas / Shapely` | `Matched C -O3` (1T) | **`Raw ARM64+NEON` (`16.2 KiB`, 1T)** | **`10-Core C -O3` (CLI)** | **`Metal GPU` (`--bench` Hot / Cold CLI)** | **1T ARM64 vs 1T C** | **Peak vs GeoPandas** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Render 64 Districts** (`36k` v) | `423.1 ms` (`156 MiB`) | `15.32 ms` | **`9.35 ms`** (`35.3 MiB`) | **`6.92 ms`** (`35.8 MiB`) | **`2.92 ms`** (`1.23 ms` GPU / `28.5 ms` CLI) | **`1.64×`** | **`144.8×` hot** / `61.1×` CLI |
| **Render 544 Upazilas** (`77k` v) | `470.6 ms` (`164 MiB`) | `17.50 ms` | **`11.99 ms`** (`35.6 MiB`) | **`6.93 ms`** (`36.1 MiB`) | **`1.90 ms`** (`0.51 ms` GPU / `28.7 ms` CLI) | **`1.46×`** | **`248.4×` hot** / `67.9×` CLI |
| **Render 5,160 Unions** (`3.10M` v) | `1,630.5 ms` (`707 MiB`) | `34.91 ms` | **`15.12 ms`** (`59.0 MiB`) | **`8.08 ms`** (`59.5 MiB`) | **`4.29 ms`** (`2.22 ms` GPU / `34.4 ms` CLI) | **`2.31×`** | **`380.2×` hot** / `201.8×` CLI |
| **100k PIP × 64 Districts** | `417.3 ms` (`158 MiB`) | `33.67 ms` | **`17.22 ms`** (`2.81 MiB`) | **`4.24 ms`** (`3.12 MiB`) | **`6.51 ms`** (`6.00 ms` GPU / `27.5 ms` CLI) | **`1.96×`** | **`98.5×` CLI** (`56×` less RAM) |
| **100k PIP × 544 Upazilas** | `412.1 ms` (`160 MiB`) | `61.51 ms` | **`18.08 ms`** (`3.14 MiB`) | **`4.26 ms`** (`3.53 MiB`) | **`2.43 ms`** (`1.90 ms` GPU / `25.2 ms` CLI) | **`3.40×`** | **`169.4×` hot** / `96.8×` CLI |

<p align="center">
  <img src="assets/benchmark_gis_speedup.png" alt="5-Way Speedup and Memory: Metal GPU, 10-Core C, Raw ARM64+NEON, 1T C, GeoPandas" width="100%">
</p>

### Why Raw ARM64+NEON (`16.24 KiB`) Beats Single-Core `clang -O3` by `1.46×–3.40×`
Both `build/silicon_gis` and `build/c_gis` execute the exact same `BDGIS001` projection, active-edge scanline rasterizer, fixed-point `/256` 2×2 SSAA border resolve, and even-odd ray-casting algorithm (`100.000000%` byte-for-byte `0`-diff parity on all 3.2M pixels and 200k PIP points). Hand-encoded 128-bit NEON SIMD (`131` NEON instructions in `silicon/kernel_gis.py`) outperforms Clang's scalar auto-vectorization on five hotspots:
1. **128-bit NEON `feat_buf` init & scanline span fills:** `movi.16b` + 4×-unrolled `stp q0, q0, [ptr], #32` (64 subpixels/iter init, 16 subpixels/instruction span fill).
2. **Dual `2D` NEON FP64 Web Mercator projection + `c0 == c1` edge culling:** `ld2.4s` + `fcvtl`/`fcvtl2` + interleaved `fmla.2d`/`fmls.2d` Horner chains into L2-resident per-feature scratch (eliminating a 24.8 MB allocation on ADM4).
3. **8-pixel 128-bit NEON ocean & solid-interior 2×2 SSAA fast-path:** loads 16×2 subpixels via `ldp q0, q1` + `ldp q2, q3`, blasting precomputed 24-byte ocean/interior RGB runs in 2 stores (`stur q` + `stur d`) and skipping >95% of scalar edge-blending calls.
4. **4-wide NEON SoA BBox + 8-wide NEON edge-straddle screening in PIP:** packs feature BBoxes into L1-resident 4-wide SoA blocks (`fcmge.4s` ×4, zero branch mispredicts) and screens 8 edges/iter with `ld2.4s` + `fcmgt.4s` + `ext.16b` + `eor.16b`, running exact FP64 intersection only on straddling chunks.

### Honest Attribution & Methodology Notes
- **Fair algorithmic disclosure:** `build/c_gis` is a clean, readable single-core `-O3 -mcpu=native` C reference using scalar BBox/edge checks, whereas `build/silicon_gis` uses hand-written 128-bit NEON SoA/SIMD, and `build/c_gis_mt` / `build/metal_gis` additionally use a `64×64` spatial bbox grid and multi-core/GPU parallelism. Comparing a hand-tuned SIMD C port (`vld2q_f32`/`vcgeq_f32` intrinsics) against `silicon_gis` would narrow the 1T gap.
- **Cold CLI vs Hot GPU:** `build/metal_gis` runtime-compiles `metal/gis_metal.metal` via `[MTLDevice newLibraryWithSource:]` (zero Xcode CLI required), which adds `~22–26 ms` on one-shot cold CLI invocations. For single-shot CLI scripts, **`build/c_gis_mt` (`4.2–8.1 ms`)** or **`build/silicon_gis` (`9.4–18.1 ms`)** is fastest; for persistent map-tile servers / batch brief rendering, **`build/metal_gis` (`1.9–4.3 ms` hot)** is fastest.
- **GeoPandas comparison scope:** `GeoPandas` parses GeoJSON text and writes compressed PNG via Matplotlib/Agg, whereas native binaries read pre-packed `BDGIS001` binary polygons and write uncompressed `PPM P6`. On 100k PIP, all 4 native engines agree **`100.0%` (`0` diff)**; the `5` (ADM2) and `8` (ADM3) points differing from `Shapely` lie strictly within `<= 3.66e-6 deg` (`~40 cm`) of a polygon edge (`float32` vs `float64` vertex quantization).

---

## 3. Proof of Raw Silicon (`otool -tvj`, `nm -u`, `codesign`)

```text
$ nm -u build/silicon_gis
build/silicon_gis: no symbols

$ otool -tvj build/silicon_gis | grep -cE "stp\tq|ldp\tq|ldr\tq|stur\tq|movi\.16b|dup\.8h|ld2\.4s|st2\.2d|fcvtl|fmla\.2d|fmls\.2d|fcmge\.4s|fcmgt\.4s|ext\.16b|and\.16b|eor\.16b|orr\.16b"
131

$ codesign -vvv build/silicon_gis
build/silicon_gis: valid on disk
build/silicon_gis: satisfies its Designated Requirement
```

*(Note: macOS `dyld` on Apple Silicon requires an `LC_LOAD_DYLIB` header entry referencing `/usr/lib/libSystem.B.dylib` to launch user-space Mach-O executables; `build/silicon_gis` includes this load command while importing **zero** symbols and making **zero** calls into `libSystem`, `libc`, or `libm`.)*

---

## 4. Quick Start

Requires macOS on Apple Silicon (`arm64`) and Python 3.11+ (zero third-party packages required to emit or run `build/silicon_gis`).

```bash
# 1. Emit the signed 16.24 KiB raw ARM64+NEON engine (pure Python stdlib)
PYTHONPATH=. python3 silicon/kernel_gis.py

# 2. Render 64-district BBS Census 2022 map (1600x2000 2x2 SSAA, ~9.4 ms 1T)
./build/silicon_gis render data/bd_adm2_pop_density.bin /tmp/bd_pop.ppm

# 3. Compile 10-core C -O3 & Apple Silicon Metal GPU engines
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/gis_bench.c -lm -o build/c_gis
clang -O3 -mcpu=native -Wall -Wextra -Werror -pthread baselines/c/gis_bench_mt.c -lm -o build/c_gis_mt
clang++ -O3 -std=c++17 -fobjc-arc -Wall -Wextra -Werror -framework Metal -framework Foundation \
  metal/metal_gis_runner.mm -o build/metal_gis

# 4. Run 100k spatial join (~4.2 ms on 10-core CPU, ~2.4 ms hot on Metal GPU)
./build/c_gis_mt pip data/bd_adm3_544upazilas.bin data/bd_query_points_100k.bin /tmp/pip_ids.bin
./build/metal_gis --bench pip data/bd_adm3_544upazilas.bin data/bd_query_points_100k.bin /tmp/pip_ids.bin

# 5. Run all 6 local CI gates (zero workflows, zero path leaks, all 4 builds, ruff, 14 bit-exact pytest tests)
bash scripts/verify.sh
```

---

## 5. Repository Structure

```text
bd-gis-silicon/
├── silicon/
│   ├── arm64.py               # Pure-stdlib 32-bit ARM64 + 128-bit NEON instruction encoder
│   ├── macho.py               # Minimal Apple Silicon Mach-O + inline SHA-256 CS_CodeDirectory
│   ├── runtime_helpers.py     # Direct XNU svc #0x80 file/mmap/write/exit subroutines
│   └── kernel_gis.py          # Emits 16.24 KiB build/silicon_gis (131 NEON opcodes)
├── metal/
│   ├── gis_metal.metal        # 3 Metal GPU shaders (project_verts, ssaa_resolve, pip_100k)
│   └── metal_gis_runner.mm    # Zero-copy Unified Memory Metal GPU host + --bench runner
├── baselines/
│   ├── c/gis_bench.c          # Matched-algorithm 1T clang -O3 -mcpu=native reference
│   ├── c/gis_bench_mt.c       # 10-core work-stealing strip rasterizer + 64x64 grid PIP
│   └── python/bench_geopandas.py  # GeoPandas + Shapely STRtree + Matplotlib baseline
├── benchmarks/
│   ├── run_benchmarks.py      # 5-way timing, peak RSS & bit-exact parity harness
│   ├── plot_maps_and_bench.py # BPL editorial map compositor & 5-way chart generator
│   └── results_apple_m5.json  # Verified Apple M5 5-way telemetry
├── data/                      # Pre-packed ADM2 (3 layers), ADM3 (544 upazilas), 100k pts & manifest
├── scripts/
│   ├── build_gis_packs.py     # Rebuilds BDGIS001/BDPTS001 packs from GeoJSON + canonical JSON
│   └── verify.sh              # 6-gate local CI verification script
├── tests/
│   ├── test_gis_parity.py     # 100.0% 0-diff pixel & 100k PIP parity across all 4 native engines
│   └── test_binary_hygiene.py # Size <=32 KiB, codesign, nm -u, syscalls & path-leak tests
└── assets/                    # Header artwork, 3 BPL editorial map plates & 5-way benchmark chart
```

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen. See [LICENSE](LICENSE).
