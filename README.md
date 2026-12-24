# bd-gis-silicon

<p align="center">
  <img src="assets/header.jpg" alt="bd-gis-silicon — Zero-Dependency ARM64 Bangladesh GIS Cartography & Spatial Join Engine" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/binary-16.24_KiB_(928_ARM64_opcodes)-0F6B5E?style=for-the-badge" alt="16.24 KiB binary">
  <img src="https://img.shields.io/badge/runtime-zero_external_symbols_%C2%B7_39_XNU_syscalls-211F1B?style=for-the-badge" alt="Zero external symbols">
  <img src="https://img.shields.io/badge/vs_GeoPandas-16.7x%E2%80%9327.6x_render_%7C_up_to_56x_less_RAM-C78B2B?style=for-the-badge" alt="16.7x-27.6x faster than GeoPandas">
  <img src="https://img.shields.io/badge/parity-100.0%25_bit--exact_ADM2%2FADM4_vs_C_-O3-4C6A78?style=for-the-badge" alt="Bit-exact parity">
  <img src="https://img.shields.io/badge/license-MIT-5F594F?style=for-the-badge" alt="MIT License">
</p>

**High-resolution Bangladesh administrative cartography (`1600×2000`, `2×2` supersampled anti-aliasing) and `100,000`-point spatial joins compiled directly from pure Python standard library into a `16,632-byte` (`16.24 KiB`) signed Apple Silicon ARM64 executable — with zero compiler, zero linker, zero external symbol imports (`nm -u` empty), zero GDAL/GEOS/PROJ/Shapely/Matplotlib at runtime, and bit-exact verification against a matched-algorithm `clang -O3 -mcpu=native` C baseline.**

Built for **BDPolicyLab (BPL)** spatial policy briefs across Bangladesh's **64 districts (`36,053` vertices)**, **544 upazilas (`76,976` vertices)**, and **5,160 unions (`3,101,612` vertices)**, `build/silicon_gis` rasterizes a crisp, anti-aliased `3.20`-megapixel choropleth of **3.10 million real union vertices in `59.7 ms`** (`27.6×` faster and `8.6×` less RAM than `GeoPandas`/`Matplotlib`'s `1.65 s` and `707 MiB`) and executes a `100,000`-point district spatial join in **`37.5 ms`** using **`2.81 MiB` RAM** (`11.1×` faster and `56.2×` less RAM than `Shapely STRtree`).

---

## 1. Real BDPolicyLab Maps Rasterized Directly by Raw ARM64 Machine Code

All raster map interiors, coastlines, and polygon borders below are embedded **unmodified** from the raw `PPM P6` (`1600×2000`) files emitted directly by `./build/silicon_gis render` (`2×2` SSAA at `3200×4000`, automatic 45% shoreline glow and 55% interior border blending); a thin Python compositor (`benchmarks/plot_maps_and_bench.py`) adds only the outer title, colorbar, callout labels, and source footer.

### A. 64 Districts — BBS Census 2022 Population Density (`25.2 ms`, `36,053` vertices)
<p align="center">
  <img src="assets/map_bd_64_pop_density.png" alt="Bangladesh 64 Districts Population Density — Raw ARM64 Rasterization" width="88%">
</p>

### B. Dual-Panel Climate Risk vs. Banking Intermediation (`25.2 ms` per panel)
*Left: 100-year flood-exposed share (`%`). Right: Bangladesh Bank Scheduled Bank Statistics Q2 2026 Advance-to-Deposit Ratio (`ADR %`), highlighting regional credit concentration in Dhaka (`101.6%`) and Chattogram (`108.9%`) versus deposit-exporting districts like Chandpur (`18.8%`) and Brahmanbaria (`22.1%`).*
<p align="center">
  <img src="assets/map_bd_64_flood_and_adr.png" alt="Bangladesh 64 Districts 100-Yr Flood Exposure vs Q2 2026 Banking ADR" width="100%">
</p>

### C. 544 Upazilas — Sub-District Geometry (`23.5 ms`, `955` rings, `76,976` vertices)
<p align="center">
  <img src="assets/map_bd_544_upazilas.png" alt="Bangladesh 544 Upazilas Sub-District Geometry — Raw ARM64 Rasterization" width="88%">
</p>

---

## 2. Architecture: Command-to-Silicon GIS Pipeline

```mermaid
flowchart LR
    A["BDGIS001 Binary Pack<br/>(mmap via XNU svc #0x80)<br/>64 Districts · 544 Upazilas · 5,160 Unions"] --> B["Web Mercator EPSG:3857<br/>8-Term Euler Secant Polynomial<br/>(max err 3.09e-10 rad over BD)"]
    B --> C["Per-Feature BBox Scanline<br/>Active-Edge Intersection Fill<br/>3200x4000 int16 feat_id grid"]
    C --> D["2x2 SSAA + Edge Resolve<br/>45% Shoreline Glow · 55% Borders<br/>1600x2000 RGB24 PPM P6 (write)"]
    A --> E["BBox-Filtered Even-Odd<br/>Ray-Casting Point-in-Polygon<br/>100,000 GPS Points -> int32 IDs"]
```

---

## 3. Live Apple M5 Benchmarks (Matched-Algorithm C `-O3` + `GeoPandas`/`Shapely`)

Benchmarked on **Apple M5 (24 GiB unified memory, macOS 27.3.1, arm64)**. Every workload uses fresh subprocess launches after 1 warmup (`median` of 5 native runs / 3 GeoPandas runs; peak RSS via `/usr/bin/time -l`). **`baselines/c/gis_bench.c` implements the exact same `BDGIS001` binary format, scanline rasterizer, fixed-point `/256` blending, and BBox ray-casting algorithm** compiled with `clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`.

| Workload | `Raw ARM64` (`16.24 KiB`) | `Matched C -O3` (`33.68 KiB`) | `GeoPandas / Shapely` | ARM64 vs GeoPandas | ARM64 vs Matched C | Parity (ARM64 vs C / Shapely) |
|---|---:|---:|---:|---:|---:|---|
| **Render 64 Districts** (`36,053` verts, `1600×2000`) | **`25.17 ms`** (`35.5 MiB`) | `15.26 ms` (`35.5 MiB`) | `419.43 ms` (`156.0 MiB`) | **`16.67×`** (`4.4×` less RAM) | `0.61×` | **`100.000%` bit-exact** (`0` diff / 3.2M px) |
| **Render 544 Upazilas** (`76,976` verts, `1600×2000`) | **`23.51 ms`** (`36.2 MiB`) | `17.02 ms` (`35.8 MiB`) | `469.84 ms` (`163.6 MiB`) | **`19.98×`** (`4.5×` less RAM) | `0.72×` | **`99.99994%` exact** (`2` boundary px / 3.2M) |
| **Render 5,160 Unions** (`3,101,612` verts, `1600×2000`) | **`59.72 ms`** (`82.5 MiB`) | `34.69 ms` (`59.0 MiB`) | `1,648.85 ms` (`707.2 MiB`) | **`27.61×`** (`8.6×` less RAM) | `0.58×` | **`100.000%` bit-exact** (`0` diff / 3.2M px) |
| **100k PIP × 64 Districts** | **`37.51 ms`** (`2.81 MiB`) | `33.86 ms` (`2.91 MiB`) | `417.91 ms` (`158.1 MiB`) | **`11.14×`** (`56.2×` less RAM) | **`0.90×`** | **`100.0%` vs C** (`0` diff) · `99.995%` vs Shapely |
| **100k PIP × 544 Upazilas** | **`69.90 ms`** (`3.14 MiB`) | `59.30 ms` (`3.23 MiB`) | `401.32 ms` (`159.9 MiB`) | **`5.74×`** (`50.9×` less RAM) | **`0.85×`** | **`100.0%` vs C** (`0` diff) · `99.992%` vs Shapely |

<p align="center">
  <img src="assets/benchmark_gis_speedup.png" alt="Matched-Algorithm Speedup and Peak Memory: Raw ARM64 vs C -O3 vs GeoPandas/Shapely" width="100%">
</p>

### Honest Performance & Parity Notes
- **Against matched `clang -O3 -mcpu=native`:** our hand-assembled `16.24 KiB` zero-compiler binary achieves **`85%–90%`** of Apple Clang 21's speed on 100k Point-in-Polygon joins (`37.5 ms` vs `33.9 ms` on ADM2) and **`58%–72%`** on `3200×4000` scanline rasterization (where Clang auto-vectorizes the `int16_t` fill/resolve loops with NEON wide stores), while requiring **zero C compiler, zero external symbols, and `2.07×` smaller binary size** (`16,632 B` vs `34,488 B`).
- **Against `GeoPandas`/`Shapely`/`Matplotlib`:** note that `GeoPandas` reads raw GeoJSON text and writes compressed PNG via Matplotlib/Agg, whereas `build/silicon_gis` and `build/c_gis` read pre-packed `BDGIS001` binary polygons and write uncompressed `PPM P6` directly — illustrating the exact end-to-end latency advantage of pre-packed binary geometry + bare-metal rasterization for automated BPL brief pipelines.
- **Exact pixel & spatial parity:** ADM2 (`64` districts) and ADM4 (`5,160` unions) match `build/c_gis` on **all `3,200,000 / 3,200,000` pixels (`max_diff = 0`)**. On ADM3 (`544` upazilas), `3,199,998 / 3,200,000` pixels (`99.99994%`) are bit-identical; `2` boundary pixels (`mean_abs_diff = 1.1e-5`) flip a single subpixel due to `3.09e-10` rad difference between the 8-term Euler secant polynomial and `libm` `log(tan(...))`. On 100k PIP, ARM64 matches `build/c_gis` on **`100,000 / 100,000` points (`0` diffs)**; the `5` (ADM2) and `8` (ADM3) points differing from `Shapely` all lie within `<= 3.66e-6 deg` (`~40 cm`) of a polygon edge due to `float32` vs `float64` GeoJSON vertex precision.

---

## 4. Proof of Raw Silicon (`otool -tvj`, `nm -u`, `codesign`)

| Virtual Address | 32-bit Opcode | Disassembled ARM64 Instruction | Role |
|---|---|---|---|
| `0x100001000` | `aa0003f3` | `mov x19, x0` | Save `argc` from `LC_MAIN` |
| `0x100001008` | `f100127f` | `cmp x19, #0x4` | Require `argc >= 4` (exit `1` on usage error) |
| `0x100001018` | `940002f9` | `bl 0x100001bfc` | Internal `open`/`lseek`/`mmap` (`svc #0x80`) |
| `0x100001028` | `d288884a` | `mov x10, #0x4442` | Construct `"BDGIS001"` magic constant |
| `0x100001038` | `eb0a013f` | `cmp x9, x10` | Validate pack header magic + byte length |

```text
$ nm -u build/silicon_gis
build/silicon_gis: no symbols

$ otool -tvj build/silicon_gis | grep -c svc
39

$ codesign -dvv build/silicon_gis
Format=Mach-O thin (arm64)
CodeDirectory v=20400 size=228 flags=0x20002(adhoc,linker-signed) hashes=4+0 location=embedded
Signature=adhoc
```

*(Note: macOS `dyld` on Apple Silicon requires an `LC_LOAD_DYLIB` header entry referencing `/usr/lib/libSystem.B.dylib` to launch user-space Mach-O executables; `build/silicon_gis` includes this load command while importing **zero** symbols and making **zero** calls into `libSystem`, `libc`, or `libm`.)*

---

## 5. Quick Start

Requires macOS on Apple Silicon (`arm64`) and Python 3.11+ (zero third-party packages required to emit or run `build/silicon_gis`).

```bash
# 1. Emit the signed 16.24 KiB raw ARM64 GIS engine (pure Python stdlib)
PYTHONPATH=. python3 silicon/kernel_gis.py

# 2. Render 64-district BBS Census 2022 population density map (1600x2000, ~25 ms)
./build/silicon_gis render data/bd_adm2_pop_density.bin /tmp/bd_pop.ppm

# 3. Render 544-upazila geometry map (76,976 vertices, ~23.5 ms)
./build/silicon_gis render data/bd_adm3_544upazilas.bin /tmp/bd_upazilas.ppm

# 4. Run 100,000-point district spatial join (~37.5 ms, 2.81 MiB RAM)
./build/silicon_gis pip data/bd_adm2_pop_density.bin data/bd_query_points_100k.bin /tmp/pip_ids.bin

# 5. Run all 6 local CI gates (zero workflows, zero path leaks, emit, C -O3 compile, ruff, 12 pytest parity & hygiene tests)
bash scripts/verify.sh
```

---

## 6. Repository Structure

```text
bd-gis-silicon/
├── silicon/
│   ├── arm64.py               # Pure-stdlib 32-bit ARM64 instruction encoder
│   ├── macho.py               # Minimal Apple Silicon Mach-O + inline SHA-256 CS_CodeDirectory
│   ├── runtime_helpers.py     # Direct XNU svc #0x80 file/mmap/write/exit subroutines
│   └── kernel_gis.py          # Emits 16.24 KiB build/silicon_gis (render + pip)
├── baselines/
│   ├── c/gis_bench.c          # Matched-algorithm clang -O3 -mcpu=native reference
│   └── python/bench_geopandas.py  # GeoPandas + Shapely STRtree + Matplotlib baseline
├── benchmarks/
│   ├── run_benchmarks.py      # 3-way timing, peak RSS & bit/spatial parity harness
│   ├── plot_maps_and_bench.py # BPL editorial map compositor & benchmark chart generator
│   └── results_apple_m5.json  # Verified Apple M5 benchmark & parity telemetry
├── data/
│   ├── bd_adm2_pop_density.bin  # 64 districts, BBS Census 2022 density (291 KiB)
│   ├── bd_adm2_flood_rp100.bin  # 64 districts, 100-yr flood exposure % (291 KiB)
│   ├── bd_adm2_banking_adr.bin  # 64 districts, BB Q2 2026 ADR % (291 KiB)
│   ├── bd_adm3_544upazilas.bin  # 544 upazilas, 76,976 vertices (634 KiB)
│   ├── bd_query_points_100k.bin # 100,000 deterministic BD GPS query points (781 KiB)
│   └── manifest.json            # SHA-256 receipts, district metadata & provenance
├── scripts/
│   ├── build_gis_packs.py     # Rebuilds BDGIS001/BDPTS001 packs from GeoJSON + canonical JSON
│   └── verify.sh              # 6-gate local CI verification script
├── tests/
│   ├── test_gis_parity.py     # Bit-exact pixel parity, 100k PIP parity & CLI exit tests
│   └── test_binary_hygiene.py # Size <=32 KiB, codesign, nm -u, syscalls & path-leak tests
└── assets/                    # Header artwork, 3 BPL editorial map plates & benchmark chart
```

---

## 7. Data Sources & Scope Limitations

- **Administrative boundaries:** Bangladesh ADM2 (64 districts, 36,053 vertices), ADM3 (544 upazilas, 76,976 vertices), and ADM4 (5,160 unions, 3,101,612 vertices; `bd_adm4_5160unions.bin` is `24.5 MiB` and gitignored, rebuildable locally via `scripts/build_gis_packs.py`).
- **District policy indicators:** BDPolicyLab GovTwin canonical sync (`bpl_govtwin_to_bdfacts_dec2026`, newest vintage checked 2026-12-10) combining BBS Population & Housing Census 2022 (`census_pop2022`), Bangladesh Bank Scheduled Bank Statistics Q2 2026 (`adr_2026q2_pct`), and Copernicus/BPL 100-year flood exposure (`flood_rp100_exposed_share_pct`). Population density divides district Census 2022 counts by ring-projected polygon area (`km²`).
- **Scope limits:** Supports single-file `BDGIS001` polygon packs at fixed `1600×2000` (`2×2` SSAA) output with Web Mercator `EPSG:3857` projection accurate to `3.09e-10 rad` over Bangladesh latitudes (`20.7°–26.6° N`). Does not implement full GeoJSON parsing, vector tile clipping, or multi-CRS reprojection; target platform is Apple Silicon (`arm64`) macOS.

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen. See [LICENSE](LICENSE).
