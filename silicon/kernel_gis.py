"""Pure raw ARM64 machine-code GIS cartography rasterizer & spatial join engine.

Zero C/C++/Rust compiler, zero assembler, zero linker, zero libc/libm calls.
Emits a standalone ad-hoc signed macOS ARM64 Mach-O executable (`build/silicon_gis`, <= 32 KiB)
talking directly to the Apple Silicon XNU kernel via `svc #0x80`.

CLI:
  ./build/silicon_gis render <pack.bin> <out.ppm>
  ./build/silicon_gis pip <pack.bin> <points.bin> <out_ids.bin>
"""

from __future__ import annotations

import json
import math
import pathlib

from silicon.arm64 import SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_f64_subroutine,
    emit_print_newline,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

# Output and 2x2 SSAA dimensions
OUT_W = 1600
OUT_H = 2000
SW = OUT_W * 2  # 3200
SH = OUT_H * 2  # 4000
PAD_X = 128
PAD_Y = 160
SW_BYTES = SW * 2  # 6400 bytes per int16_t scanline
FEAT_BUF_BYTES = SW * SH * 2  # 25,600,000 bytes
PPM_HDR = b"P6\n1600 2000\n255\n"  # 17 bytes
PPM_BODY_BYTES = OUT_W * OUT_H * 3  # 9,600,000 bytes
PPM_TOTAL_BYTES = len(PPM_HDR) + PPM_BODY_BYTES  # 9,600,017 bytes

MAX_CROSSINGS = 1024

# Magic headers as little-endian uint64
MAGIC_BDGIS001 = int.from_bytes(b"BDGIS001", "little")
MAGIC_BDPTS001 = int.from_bytes(b"BDPTS001", "little")

# Physical constants
DEG2RAD = math.pi / 180.0
R_EARTH_KM = 6371.0088
HALF_DEG2KM_SQ = 0.5 * (DEG2RAD * R_EARTH_KM) ** 2

# 8-term Euler secant series for inverse Gudermannian:
# ln(tan(pi/4 + phi/2)) = sum_{n=0}^7 (E_{2n} / (2n+1)!) * phi^{2n+1}
# Max error over lat in [18, 28] deg is 3.09e-10 (exact to >9 decimal digits).
_EULER_SEC = [1, 1, 5, 61, 1385, 50521, 2702765, 199360981]
MERC_COEFFS = [_EULER_SEC[n] / math.factorial(2 * n + 1) for n in range(len(_EULER_SEC))]


def _add_rodata_constants(asm: Arm64Asm) -> None:
    """Register all FP64/FP32 constants and PPM header in rodata."""
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_half", 0.5)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_deg2rad", DEG2RAD)
    asm.add_f64_const("c_usable_w", float(SW - 2 * PAD_X))
    asm.add_f64_const("c_usable_h", float(SH - 2 * PAD_Y))
    asm.add_f64_const("c_sw", float(SW))
    asm.add_f64_const("c_sh", float(SH))
    asm.add_f64_const("c_area_k", HALF_DEG2KM_SQ)
    # Cosine Taylor coefficients: 1 - p2/2 + p2^2/24 - p2^3/720
    asm.add_f64_const("c_cos1", -0.5)
    asm.add_f64_const("c_cos2", 1.0 / 24.0)
    asm.add_f64_const("c_cos3", -1.0 / 720.0)
    # Inverse Gudermannian polynomial coefficients c1..c7 (c0 = 1.0 is c_one)
    for idx in range(1, len(MERC_COEFFS)):
        asm.add_f64_const(f"c_merc{idx}", MERC_COEFFS[idx])
    asm.add_f32_const("c_f32_half", 0.5)
    asm.add_rodata("c_ppm_hdr", PPM_HDR, align=4)


def _emit_merc_y_subroutine(asm: Arm64Asm) -> None:
    """Leaf subroutine `_merc_y_d0`: d0 (lat_deg FP64) -> d0 (Web Mercator y FP64).

    Clobbers ONLY d0-d3. Preserves all GP registers and d4-d31.
    """
    asm.label("_merc_y_d0")
    asm.ldr_d_lit(1, "c_deg2rad")
    asm.fmul_d(0, 0, 1)  # phi = lat_deg * deg2rad
    asm.fmul_d(1, 0, 0)  # p2 = phi * phi
    asm.ldr_d_lit(2, "c_merc7")
    for idx in (6, 5, 4, 3, 2, 1):
        asm.ldr_d_lit(3, f"c_merc{idx}")
        asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_one")
    asm.fmadd_d(2, 2, 1, 3)
    asm.fmul_d(0, 2, 0)  # my = phi * P(p2)
    asm.ret()


def _emit_eval_subpixel_subroutine(asm: Arm64Asm) -> None:
    """Leaf subroutine `_eval_subpixel`: resolve one subpixel with coastline & interior borders.

    Inputs:
      x0  = cell_ptr (&feat_buf[sy * 3200 + sx])
      x1  = sx (0..3199)
      x2  = sy (0..3999)
      x26 = feat_ptr (global read-only)
    Outputs:
      x0 = R (0..255), x1 = G (0..255), x2 = B (0..255)
      x3 = flags (0 = ocean, 1 = land interior, 3 = land + border)
    Clobbers ONLY x0-x3, x9-x15. Preserves x4-x8, x16-x28, LR.
    """
    asm.label("_eval_subpixel")
    asm.ldrsh(9, 0, 0)  # x9 = f = feat_buf[sy, sx]
    asm.tbnz(9, 63, "_ev_ocean")

    # Land subpixel: load color_rgb (0x00RRGGBB) from feat_ptr + f*32 + 28
    asm.add(10, 26, 9, shift_lsl=5)
    asm.ldr_w(10, 10, 28)
    asm.ubfx(11, 10, 16, 8)  # x11 = R
    asm.ubfx(12, 10, 8, 8)  # x12 = G
    asm.ubfx(13, 10, 0, 8)  # x13 = B

    # Check LEFT neighbor (sx - 1, sy) for ocean (-1)
    asm.cbz(1, "_ev_coast")
    asm.ldursh(14, 0, -2)
    asm.tbnz(14, 63, "_ev_coast")

    # Check RIGHT neighbor (sx + 1, sy); keep in x14 for interior check
    asm.movz(15, SW - 1)
    asm.cmp(1, 15)
    asm.b_cond("eq", "_ev_coast")
    asm.ldrsh(14, 0, 2)
    asm.tbnz(14, 63, "_ev_coast")

    # Check UP neighbor (sx, sy - 1)
    asm.cbz(2, "_ev_coast")
    asm.movz(15, SW_BYTES)
    asm.sub(10, 0, 15)
    asm.ldrsh(10, 10, 0)
    asm.tbnz(10, 63, "_ev_coast")

    # Check DOWN neighbor (sx, sy + 1); keep in x15 for interior check
    asm.movz(10, SH - 1)
    asm.cmp(2, 10)
    asm.b_cond("eq", "_ev_coast")
    asm.movz(15, SW_BYTES)
    asm.add(10, 0, 15)
    asm.ldrsh(15, 10, 0)
    asm.tbnz(15, 63, "_ev_coast")

    # Interior polygon border if right != f or down != f (both >= 0 already guaranteed)
    asm.cmp(14, 9)
    asm.b_cond("ne", "_ev_interior")
    asm.cmp(15, 9)
    asm.b_cond("ne", "_ev_interior")

    # Plain land subpixel
    asm.mov(0, 11)
    asm.mov(1, 12)
    asm.mov(2, 13)
    asm.movz(3, 1)
    asm.ret()

    # Ocean subpixel: RGB (15, 23, 34)
    asm.label("_ev_ocean")
    asm.movz(0, 15)
    asm.movz(1, 23)
    asm.movz(2, 34)
    asm.movz(3, 0)
    asm.ret()

    # Coastline glow: 45% (165, 205, 215) + 55% base -> (141*c + 115*border + 128) >> 8
    asm.label("_ev_coast")
    asm.movz(14, 141)
    asm.movz(15, 115 * 165 + 128)  # 19103
    asm.madd(0, 11, 14, 15)
    asm.lsr_imm(0, 0, 8)
    asm.movz(15, 115 * 205 + 128)  # 23703
    asm.madd(1, 12, 14, 15)
    asm.lsr_imm(1, 1, 8)
    asm.movz(15, 115 * 215 + 128)  # 24853
    asm.madd(2, 13, 14, 15)
    asm.lsr_imm(2, 2, 8)
    asm.movz(3, 3)
    asm.ret()

    # Interior border: 55% (18, 28, 38) + 45% base -> (115*c + 141*border + 128) >> 8
    asm.label("_ev_interior")
    asm.movz(14, 115)
    asm.movz(15, 141 * 18 + 128)  # 2666
    asm.madd(0, 11, 14, 15)
    asm.lsr_imm(0, 0, 8)
    asm.movz(15, 141 * 28 + 128)  # 4076
    asm.madd(1, 12, 14, 15)
    asm.lsr_imm(1, 1, 8)
    asm.movz(15, 141 * 38 + 128)  # 5486
    asm.madd(2, 13, 14, 15)
    asm.lsr_imm(2, 2, 8)
    asm.movz(3, 3)
    asm.ret()


def _emit_render_mode(asm: Arm64Asm) -> None:
    """Emit `_mode_render`: 3200x4000 scanline rasterizer + 2x2 SSAA + PPM P6 writer.

    Stack frame layout (4352 bytes = 256 locals + 4096 x_cross[1024]):
      [SP + 0]   proj_ptr      (float32[n_vertices * 2])
      [SP + 8]   feat_buf      (int16_t[SW * SH])
      [SP + 16]  ppm_buf       (uint8_t[PPM_TOTAL_BYTES])
      [SP + 24]  scale         (FP64)
      [SP + 32]  x_base        (FP64)
      [SP + 40]  lon_scale     (FP64)
      [SP + 48]  y_base        (FP64)
      [SP + 56]  area_km2      (FP64)
      [SP + 64]  land_pixels   (uint64)
      [SP + 72]  border_pixels (uint64)
      [SP + 80]  cur_feat      (uint64)
      [SP + 88]  ring_start    (uint64)
      [SP + 96]  ring_end      (uint64)
      [SP + 104] cur_y         (int64)
      [SP + 112] y1_end        (int64)
      [SP + 120] row_ptr       (uint64)
      [SP + 128..175] saved x22..x27 during SSAA pass
      [SP + 256..4351] float32 x_cross[1024]
    """
    asm.label("_mode_render")
    asm.sub_imm(SP, SP, 1, shift12=True)  # SP -= 4096
    asm.sub_imm(SP, SP, 256)  # SP -= 256 (total 4352, 16-byte aligned)

    # ---------------- Stage R1: Web Mercator -> Subpixel Transform ----------------
    asm.ldr_s(0, 21, 48)  # min_mx
    asm.fcvt_d_s(0, 0)
    asm.ldr_s(1, 21, 52)  # max_mx
    asm.fcvt_d_s(1, 1)
    asm.ldr_s(2, 21, 56)  # min_my
    asm.fcvt_d_s(2, 2)
    asm.ldr_s(3, 21, 60)  # max_my
    asm.fcvt_d_s(3, 3)

    asm.fsub_d(4, 1, 0)  # d4 = dx = max_mx - min_mx
    asm.fsub_d(5, 3, 2)  # d5 = dy = max_my - min_my
    asm.ldr_d_lit(6, "c_usable_w")
    asm.fdiv_d(6, 6, 4)  # scale_x = 2944 / dx
    asm.ldr_d_lit(7, "c_usable_h")
    asm.fdiv_d(7, 7, 5)  # scale_y = 3680 / dy

    # d8 = scale = min(scale_x, scale_y)
    asm.fmov_d(8, 6)
    asm.fcmp_d(6, 7)
    asm.b_cond("le", "_r_scale_ok")
    asm.fmov_d(8, 7)
    asm.label("_r_scale_ok")

    # x_off = 0.5 * (SW - scale * dx); y_off = 0.5 * (SH - scale * dy)
    asm.ldr_d_lit(9, "c_sw")
    asm.fmsub_d(9, 8, 4, 9)  # SW - scale * dx
    asm.ldr_d_lit(14, "c_half")
    asm.fmul_d(9, 9, 14)  # d9 = x_off

    asm.ldr_d_lit(10, "c_sh")
    asm.fmsub_d(10, 8, 5, 10)  # SH - scale * dy
    asm.fmul_d(10, 10, 14)  # d10 = y_off

    # x_base = x_off - min_mx * scale; lon_scale = scale * deg2rad; y_base = y_off + max_my * scale
    asm.fmsub_d(11, 0, 8, 9)  # d11 = x_base
    asm.ldr_d_lit(15, "c_deg2rad")
    asm.fmul_d(12, 8, 15)  # d12 = lon_scale
    asm.fmadd_d(13, 3, 8, 10)  # d13 = y_base

    asm.str_d(8, SP, 24)  # scale
    asm.str_d(11, SP, 32)  # x_base
    asm.str_d(12, SP, 40)  # lon_scale
    asm.str_d(13, SP, 48)  # y_base

    # ---------------- Stage R2: Pre-project All n_vertices Once ----------------
    # proj_size = max(16, n_vertices * 8)
    asm.lsl_imm(1, 25, 3)
    asm.cmp_imm(1, 16)
    asm.b_cond("hs", "_r_proj_sz_ok")
    asm.movz(1, 16)
    asm.label("_r_proj_sz_ok")
    emit_mmap_anon(asm, 1, 9)
    asm.str(9, SP, 0)  # [SP+0] = proj_ptr

    asm.cbz(25, "_r_proj_done")
    # Load all transform & polynomial constants into d16..d28 (zero loads inside loop!)
    asm.ldr_d_lit(16, "c_deg2rad")
    asm.ldr_d(17, SP, 24)  # scale
    asm.ldr_d(18, SP, 32)  # x_base
    asm.ldr_d(19, SP, 40)  # lon_scale
    asm.ldr_d(20, SP, 48)  # y_base
    asm.ldr_d_lit(21, "c_merc7")
    asm.ldr_d_lit(22, "c_merc6")
    asm.ldr_d_lit(23, "c_merc5")
    asm.ldr_d_lit(24, "c_merc4")
    asm.ldr_d_lit(25, "c_merc3")
    asm.ldr_d_lit(26, "c_merc2")
    asm.ldr_d_lit(27, "c_merc1")
    asm.ldr_d_lit(28, "c_one")

    asm.mov(10, 28)  # src = vert_ptr
    asm.mov(11, 9)  # dst = proj_ptr
    asm.mov(12, 25)  # cnt = n_vertices
    asm.label("_r_proj_loop")
    asm.ldr_s_post(0, 10, 4)  # lon_deg
    asm.ldr_s_post(1, 10, 4)  # lat_deg
    asm.fcvt_d_s(0, 0)
    asm.fcvt_d_s(1, 1)
    asm.fmadd_d(2, 0, 19, 18)  # sx = x_base + lon_deg * lon_scale
    asm.fmul_d(3, 1, 16)  # phi = lat_deg * deg2rad
    asm.fmul_d(4, 3, 3)  # p2 = phi * phi
    asm.fmadd_d(5, 21, 4, 22)
    asm.fmadd_d(5, 5, 4, 23)
    asm.fmadd_d(5, 5, 4, 24)
    asm.fmadd_d(5, 5, 4, 25)
    asm.fmadd_d(5, 5, 4, 26)
    asm.fmadd_d(5, 5, 4, 27)
    asm.fmadd_d(5, 5, 4, 28)
    asm.fmul_d(5, 5, 3)  # my = phi * P(p2)
    asm.fmsub_d(6, 5, 17, 20)  # sy = y_base - my * scale
    asm.fcvt_s_d(2, 2)
    asm.fcvt_s_d(6, 6)
    asm.str_s_post(2, 11, 4)
    asm.str_s_post(6, 11, 4)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_r_proj_loop")
    asm.label("_r_proj_done")

    # ---------------- Stage R3: Allocate & Fill feat_buf with -1 ----------------
    asm.mov_imm64(1, FEAT_BUF_BYTES)
    emit_mmap_anon(asm, 1, 9)
    asm.str(9, SP, 8)  # [SP+8] = feat_buf

    asm.movn(10, 0)  # 0xFFFFFFFFFFFFFFFF (-1 for all int16_t lanes)
    asm.mov(11, 9)
    asm.mov_imm64(12, FEAT_BUF_BYTES // 16)
    asm.label("_r_fill_neg1")
    asm.stp_post(10, 10, 11, 16)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_r_fill_neg1")

    # ---------------- Stage R4: Per-Feature Area + Scanline Rasterizer ----------------
    asm.ldr_d_lit(0, "c_zero")
    asm.str_d(0, SP, 56)  # area_km2 = 0.0

    asm.movz(9, 0)
    asm.str(9, SP, 80)  # cur_feat = 0
    asm.cbz(23, "_r_feat_done")

    asm.label("_r_feat_loop")
    asm.ldr(9, SP, 80)  # x9 = f
    asm.cmp(9, 23)
    asm.b_cond("hs", "_r_feat_done")

    # f_rec = feat_ptr + f * 32
    asm.add(10, 26, 9, shift_lsl=5)
    asm.ldr_w(11, 10, 0)  # ring_start
    asm.ldr_w(12, 10, 4)  # ring_count
    asm.cbz(12, "_r_feat_next")
    asm.add(12, 11, 12)  # ring_end = ring_start + ring_count
    asm.str(11, SP, 88)
    asm.str(12, SP, 96)

    # --- R4a: Accumulate geodesic area_km2 for feature f ---
    asm.ldr_s(0, 10, 16)  # f_min_lat
    asm.fcvt_d_s(0, 0)
    asm.ldr_s(1, 10, 20)  # f_max_lat
    asm.fcvt_d_s(1, 1)
    asm.fadd_d(2, 0, 1)
    asm.ldr_d_lit(3, "c_half")
    asm.fmul_d(2, 2, 3)  # lat_mid_deg
    asm.ldr_d_lit(3, "c_deg2rad")
    asm.fmul_d(2, 2, 3)  # lat_mid_rad
    asm.fmul_d(3, 2, 2)  # p2
    asm.ldr_d_lit(4, "c_cos3")
    asm.ldr_d_lit(5, "c_cos2")
    asm.fmadd_d(4, 4, 3, 5)
    asm.ldr_d_lit(5, "c_cos1")
    asm.fmadd_d(4, 4, 3, 5)
    asm.ldr_d_lit(5, "c_one")
    asm.fmadd_d(4, 4, 3, 5)  # d4 = cos(lat_mid)
    asm.ldr_d_lit(5, "c_area_k")
    asm.fmul_d(16, 4, 5)  # d16 = k_area

    asm.ldr_d(17, SP, 56)  # d17 = area_km2 accumulator
    asm.mov(13, 11)  # r = ring_start
    asm.label("_r_area_ring_loop")
    asm.cmp(13, 12)
    asm.b_cond("hs", "_r_area_done")
    asm.add(14, 27, 13, shift_lsl=4)  # ring_rec = ring_ptr + r*16
    asm.ldr_w(15, 14, 4)  # vs
    asm.ldr_w(14, 14, 8)  # vc
    asm.cmp_imm(14, 3)
    asm.b_cond("lo", "_r_area_ring_next")
    asm.add(15, 28, 15, shift_lsl=3)  # vptr = vert_ptr + vs*8
    asm.sub_imm(14, 14, 1)  # edges = vc - 1
    asm.ldr_d_lit(6, "c_zero")  # shoelace sum s = 0.0
    asm.ldr_s_post(0, 15, 4)
    asm.ldr_s_post(1, 15, 4)
    asm.fcvt_d_s(0, 0)  # x0
    asm.fcvt_d_s(1, 1)  # y0
    asm.label("_r_area_edge_loop")
    asm.ldr_s_post(2, 15, 4)
    asm.ldr_s_post(3, 15, 4)
    asm.fcvt_d_s(2, 2)  # x1
    asm.fcvt_d_s(3, 3)  # y1
    asm.fmadd_d(6, 0, 3, 6)  # s += x0 * y1
    asm.fmsub_d(6, 2, 1, 6)  # s -= x1 * y0
    asm.fmov_d(0, 2)
    asm.fmov_d(1, 3)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_r_area_edge_loop")
    asm.fabs_d(6, 6)
    asm.fmadd_d(17, 6, 16, 17)  # area_km2 += |s| * k_area
    asm.label("_r_area_ring_next")
    asm.add_imm(13, 13, 1)
    asm.b("_r_area_ring_loop")
    asm.label("_r_area_done")
    asm.str_d(17, SP, 56)

    # --- R4b: Project feature bbox [f_min_lat, f_max_lat] -> [y0 .. y1] ---
    asm.ldr(9, SP, 80)
    asm.add(10, 26, 9, shift_lsl=5)
    asm.ldr_d(16, SP, 24)  # scale
    asm.ldr_d(17, SP, 48)  # y_base

    # y0 = max(0, floor(y_base - merc_y(f_max_lat) * scale))
    asm.ldr_s(0, 10, 20)  # f_max_lat -> top
    asm.fcvt_d_s(0, 0)
    asm.bl("_merc_y_d0")
    asm.fmsub_d(0, 0, 16, 17)  # sy_top = y_base - my_max * scale
    asm.fcvtms_x_d(11, 0)  # floor(sy_top)
    asm.cmp_imm(11, 0)
    asm.b_cond("ge", "_r_y0_ok")
    asm.movz(11, 0)
    asm.label("_r_y0_ok")

    # y1 = min(SH - 1, ceil(y_base - merc_y(f_min_lat) * scale))
    asm.ldr_s(0, 10, 16)  # f_min_lat -> bottom
    asm.fcvt_d_s(0, 0)
    asm.bl("_merc_y_d0")
    asm.fmsub_d(0, 0, 16, 17)  # sy_bot = y_base - my_min * scale
    asm.fcvtps_x_d(12, 0)  # ceil(sy_bot)
    asm.movz(13, SH - 1)
    asm.cmp(12, 13)
    asm.b_cond("le", "_r_y1_ok")
    asm.mov(12, 13)
    asm.label("_r_y1_ok")

    asm.cmp(11, 12)
    asm.b_cond("gt", "_r_feat_next")
    asm.str(11, SP, 104)  # cur_y = y0
    asm.str(12, SP, 112)  # y1_end = y1

    # --- R4c: Scanline loop y = y0 .. y1 ---
    asm.ldr_d_lit(18, "c_half")  # d18 = 0.5 (FP64)
    asm.ldr_s_lit(19, "c_f32_half")  # s19 = 0.5 (FP32)
    asm.ldr(16, SP, 0)  # x16 = proj_ptr
    asm.add_imm(17, SP, 256)  # x17 = x_cross_base

    asm.label("_r_scan_loop")
    asm.ldr(0, SP, 104)  # x0 = y
    asm.ldr(1, SP, 112)  # x1 = y1_end
    asm.cmp(0, 1)
    asm.b_cond("gt", "_r_feat_next")

    # d20 = yc (FP64) = y + 0.5; s20 = (float32)yc
    asm.scvtf_d_x(20, 0)
    asm.fadd_d(20, 20, 18)
    asm.fcvt_s_d(21, 20)  # s21 = (float32)yc

    # Collect x-intersections across all rings of feature f
    asm.movz(12, 0)  # x12 = n_cross = 0
    asm.ldr(2, SP, 88)  # x2 = r = ring_start
    asm.ldr(3, SP, 96)  # x3 = ring_end

    asm.label("_r_ring_loop")
    asm.cmp(2, 3)
    asm.b_cond("hs", "_r_ring_done")
    asm.add(4, 27, 2, shift_lsl=4)  # ring_rec = ring_ptr + r*16
    asm.ldr_w(5, 4, 4)  # vs
    asm.ldr_w(6, 4, 8)  # vc
    asm.cmp_imm(6, 2)
    asm.b_cond("lo", "_r_ring_next")

    asm.add(5, 16, 5, shift_lsl=3)  # vptr = proj_ptr + vs*8
    asm.sub_imm(6, 6, 1)  # edges = vc - 1
    asm.ldr_s_post(0, 5, 4)  # s0 = sx0
    asm.ldr_s_post(1, 5, 4)  # s1 = sy0
    asm.fcmp_s(1, 21)
    asm.cset(14, "gt")  # x14 = above0 = (sy0 > yc)

    asm.label("_r_edge_loop")
    asm.ldr_s_post(2, 5, 4)  # s2 = sx1
    asm.ldr_s_post(3, 5, 4)  # s3 = sy1
    asm.fcmp_s(3, 21)
    asm.cset(15, "gt")  # x15 = above1 = (sy1 > yc)
    asm.cmp(14, 15)
    asm.b_cond("eq", "_r_edge_next")

    # Edge crosses yc! (sy1 != sy0 guaranteed)
    asm.cmp_imm(12, MAX_CROSSINGS)
    asm.b_cond("hs", "_r_edge_next")
    asm.fcvt_d_s(4, 0)  # sx0
    asm.fcvt_d_s(5, 1)  # sy0
    asm.fcvt_d_s(6, 2)  # sx1
    asm.fcvt_d_s(7, 3)  # sy1
    asm.fsub_d(8, 20, 5)  # yc - sy0
    asm.fsub_d(9, 6, 4)  # sx1 - sx0
    asm.fsub_d(10, 7, 5)  # sy1 - sy0
    asm.fmul_d(8, 8, 9)
    asm.fdiv_d(8, 8, 10)
    asm.fadd_d(8, 4, 8)  # x_int = sx0 + (yc - sy0)*(sx1 - sx0)/(sy1 - sy0)
    asm.fcvt_s_d(8, 8)
    asm.str_s_reg_lsl2(8, 17, 12)  # x_cross[n_cross] = (float32)x_int
    asm.add_imm(12, 12, 1)

    asm.label("_r_edge_next")
    asm.fmov_s(0, 2)
    asm.fmov_s(1, 3)
    asm.mov(14, 15)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_r_edge_loop")

    asm.label("_r_ring_next")
    asm.add_imm(2, 2, 1)
    asm.b("_r_ring_loop")

    asm.label("_r_ring_done")
    asm.cmp_imm(12, 2)
    asm.b_cond("lo", "_r_scan_next")

    # Insertion-sort x_cross[0 .. n_cross - 1]
    asm.movz(2, 1)  # i = 1
    asm.label("_r_sort_i")
    asm.cmp(2, 12)
    asm.b_cond("hs", "_r_sort_done")
    asm.ldr_s_reg_lsl2(0, 17, 2)  # key = x_cross[i]
    asm.sub_imm(3, 2, 1)  # j = i - 1
    asm.label("_r_sort_j")
    asm.tbnz(3, 63, "_r_sort_put")  # if j < 0: break
    asm.ldr_s_reg_lsl2(1, 17, 3)  # x_cross[j]
    asm.fcmp_s(1, 0)
    asm.b_cond("le", "_r_sort_put")
    asm.add_imm(4, 3, 1)
    asm.str_s_reg_lsl2(1, 17, 4)  # x_cross[j+1] = x_cross[j]
    asm.sub_imm(3, 3, 1)
    asm.b("_r_sort_j")
    asm.label("_r_sort_put")
    asm.add_imm(4, 3, 1)
    asm.str_s_reg_lsl2(0, 17, 4)  # x_cross[j+1] = key
    asm.add_imm(2, 2, 1)
    asm.b("_r_sort_i")
    asm.label("_r_sort_done")

    # Fill even-odd span pairs into feat_buf[y * SW + x] = f
    asm.ldr(0, SP, 104)  # y
    asm.movz(1, SW_BYTES)
    asm.ldr(2, SP, 8)  # feat_buf
    asm.madd(2, 0, 1, 2)  # row_ptr = feat_buf + y * 6400
    asm.ldr(8, SP, 80)  # x8 = f (int16 value to store)

    asm.movz(3, 0)  # k = 0
    asm.label("_r_pair_loop")
    asm.add_imm(4, 3, 1)
    asm.cmp(4, 12)
    asm.b_cond("hs", "_r_scan_next")

    asm.ldr_s_reg_lsl2(0, 17, 3)  # x_left
    asm.ldr_s_reg_lsl2(1, 17, 4)  # x_right
    asm.fsub_s(0, 0, 19)  # x_left - 0.5
    asm.fsub_s(1, 1, 19)  # x_right - 0.5
    asm.fcvtps_x_s(5, 0)  # x0 = ceil(x_left - 0.5)
    asm.fcvtms_x_s(6, 1)  # x1 = floor(x_right - 0.5)

    # Clamp x0 >= 0, x1 <= SW - 1
    asm.cmp_imm(5, 0)
    asm.b_cond("ge", "_r_x0_ok")
    asm.movz(5, 0)
    asm.label("_r_x0_ok")
    asm.movz(7, SW - 1)
    asm.cmp(6, 7)
    asm.b_cond("le", "_r_x1_ok")
    asm.mov(6, 7)
    asm.label("_r_x1_ok")

    asm.cmp(5, 6)
    asm.b_cond("gt", "_r_pair_next")
    asm.sub(7, 6, 5)
    asm.add_imm(7, 7, 1)  # count = x1 - x0 + 1
    asm.add(9, 2, 5, shift_lsl=1)  # cell_ptr = row_ptr + x0 * 2
    asm.label("_r_span_fill")
    asm.strh_post(8, 9, 2)
    asm.subs_imm(7, 7, 1)
    asm.b_cond("ne", "_r_span_fill")

    asm.label("_r_pair_next")
    asm.add_imm(3, 3, 2)
    asm.b("_r_pair_loop")

    asm.label("_r_scan_next")
    asm.ldr(0, SP, 104)
    asm.add_imm(0, 0, 1)
    asm.str(0, SP, 104)
    asm.b("_r_scan_loop")

    asm.label("_r_feat_next")
    asm.ldr(9, SP, 80)
    asm.add_imm(9, 9, 1)
    asm.str(9, SP, 80)
    asm.b("_r_feat_loop")

    asm.label("_r_feat_done")

    # ---------------- Stage R5: 2x2 SSAA + Crisp Border Resolve -> ppm_buf ----------------
    asm.mov_imm64(1, PPM_TOTAL_BYTES)
    emit_mmap_anon(asm, 1, 9)
    asm.str(9, SP, 16)  # [SP+16] = ppm_buf

    # Copy 17-byte "P6\n1600 2000\n255\n" header to ppm_buf[0..16]
    asm.adr(10, "c_ppm_hdr")
    asm.mov(11, 9)
    asm.movz(12, len(PPM_HDR))
    asm.label("_r_hdr_copy")
    asm.ldrb(13, 10, 0)
    asm.add_imm(10, 10, 1)
    asm.strb_post(13, 11, 1)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_r_hdr_copy")

    # Save x22..x27 on stack so SSAA loop gets 6 zero-spill callee-saved registers!
    # Keep x26 = feat_ptr untouched (needed by _eval_subpixel)!
    asm.stp(22, 23, SP, 128)
    asm.stp(24, 25, SP, 144)
    asm.stp(27, 28, SP, 160)

    # Register plan inside 2x2 SSAA loop (ALL preserved across _eval_subpixel):
    #   x22 = out_ptr (starts at ppm_buf + 17)
    #   x23 = land_pixels
    #   x24 = border_pixels
    #   x25 = feat_buf
    #   x27 = oy (0..OUT_H-1)
    #   x28 = ox (0..OUT_W-1)
    #   x8  = p00 (&feat_buf[(2*oy)*SW + 2*ox])
    #   x16 = sx (2*ox)
    #   x17 = sy (2*oy)
    #   x4, x5, x6, x7 = sumR, sumG, sumB, sumFlags
    asm.add_imm(22, 9, len(PPM_HDR))
    asm.movz(23, 0)  # land_pixels = 0
    asm.movz(24, 0)  # border_pixels = 0
    asm.ldr(25, SP, 8)  # feat_buf
    asm.movz(27, 0)  # oy = 0

    asm.label("_r_oy_loop")
    asm.movz(9, OUT_H)
    asm.cmp(27, 9)
    asm.b_cond("hs", "_r_ssaa_done")

    asm.lsl_imm(17, 27, 1)  # sy = oy * 2
    asm.movz(9, SW_BYTES)
    asm.madd(8, 17, 9, 25)  # p00 = feat_buf + sy * 6400
    asm.movz(28, 0)  # ox = 0

    asm.label("_r_ox_loop")
    asm.movz(9, OUT_W)
    asm.cmp(28, 9)
    asm.b_cond("hs", "_r_oy_next")

    # Ocean fast-path: if all 4 subpixels == -1 (bit 63 of bitwise AND is 1), emit (15, 23, 34)
    asm.movz(9, SW_BYTES)
    asm.add(10, 8, 9)  # p10 = p00 + 6400
    asm.ldrsh(11, 8, 0)
    asm.ldrsh(12, 8, 2)
    asm.and_reg(11, 11, 12)
    asm.ldrsh(12, 10, 0)
    asm.and_reg(11, 11, 12)
    asm.ldrsh(12, 10, 2)
    asm.and_reg(11, 11, 12)
    asm.tbz(11, 63, "_r_ssaa_general")

    # Fast ocean pixel!
    asm.movz(9, 15)
    asm.strb_post(9, 22, 1)
    asm.movz(9, 23)
    asm.strb_post(9, 22, 1)
    asm.movz(9, 34)
    asm.strb_post(9, 22, 1)
    asm.add_imm(8, 8, 4)  # advance p00 by 2 int16_t (4 bytes)
    asm.add_imm(28, 28, 1)
    asm.b("_r_ox_loop")

    # General 2x2 subpixel resolve (at least one subpixel is land)
    asm.label("_r_ssaa_general")
    asm.lsl_imm(16, 28, 1)  # sx = ox * 2

    # Subpixel (0, 0)
    asm.mov(0, 8)
    asm.mov(1, 16)
    asm.mov(2, 17)
    asm.bl("_eval_subpixel")
    asm.mov(4, 0)
    asm.mov(5, 1)
    asm.mov(6, 2)
    asm.mov(7, 3)

    # Subpixel (1, 0)
    asm.add_imm(0, 8, 2)
    asm.add_imm(1, 16, 1)
    asm.mov(2, 17)
    asm.bl("_eval_subpixel")
    asm.add(4, 4, 0)
    asm.add(5, 5, 1)
    asm.add(6, 6, 2)
    asm.orr_reg(7, 7, 3)

    # Subpixel (0, 1)
    asm.movz(0, SW_BYTES)
    asm.add(0, 8, 0)
    asm.mov(1, 16)
    asm.add_imm(2, 17, 1)
    asm.bl("_eval_subpixel")
    asm.add(4, 4, 0)
    asm.add(5, 5, 1)
    asm.add(6, 6, 2)
    asm.orr_reg(7, 7, 3)

    # Subpixel (1, 1)
    asm.movz(0, SW_BYTES + 2)
    asm.add(0, 8, 0)
    asm.add_imm(1, 16, 1)
    asm.add_imm(2, 17, 1)
    asm.bl("_eval_subpixel")
    asm.add(4, 4, 0)
    asm.add(5, 5, 1)
    asm.add(6, 6, 2)
    asm.orr_reg(7, 7, 3)

    # Average (c0 + c1 + c2 + c3 + 2) >> 2 and write RGB
    asm.add_imm(4, 4, 2)
    asm.lsr_imm(4, 4, 2)
    asm.strb_post(4, 22, 1)
    asm.add_imm(5, 5, 2)
    asm.lsr_imm(5, 5, 2)
    asm.strb_post(5, 22, 1)
    asm.add_imm(6, 6, 2)
    asm.lsr_imm(6, 6, 2)
    asm.strb_post(6, 22, 1)

    # Count land & border output pixels
    asm.tbz(7, 0, "_r_no_land_inc")
    asm.add_imm(23, 23, 1)
    asm.label("_r_no_land_inc")
    asm.tbz(7, 1, "_r_no_border_inc")
    asm.add_imm(24, 24, 1)
    asm.label("_r_no_border_inc")

    asm.add_imm(8, 8, 4)
    asm.add_imm(28, 28, 1)
    asm.b("_r_ox_loop")

    asm.label("_r_oy_next")
    asm.add_imm(27, 27, 1)
    asm.b("_r_oy_loop")

    asm.label("_r_ssaa_done")
    asm.str(23, SP, 64)  # land_pixels
    asm.str(24, SP, 72)  # border_pixels

    # Restore x22..x28
    asm.ldp(22, 23, SP, 128)
    asm.ldp(24, 25, SP, 144)
    asm.ldp(27, 28, SP, 160)

    # ---------------- Stage R6: Write PPM & Print Summary ----------------
    asm.ldr(0, 20, 24)  # argv[3] = out.ppm
    asm.ldr(1, SP, 16)  # ppm_buf
    asm.mov_imm64(2, PPM_TOTAL_BYTES)
    asm.bl("_write_file")

    emit_write_literal(asm, "s_r_mode", b"MODE=render\nN_FEATURES=")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_r_rings", b"\nN_RINGS=")
    asm.mov(0, 24)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_r_verts", b"\nN_VERTICES=")
    asm.mov(0, 25)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_r_wh", b"\nWIDTH=1600\nHEIGHT=2000\nLAND_PIXELS=")
    asm.ldr(0, SP, 64)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_r_border", b"\nBORDER_PIXELS=")
    asm.ldr(0, SP, 72)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_r_area", b"\nAREA_KM2=")
    asm.ldr_d(0, SP, 56)
    asm.bl("_print_f64")
    emit_print_newline(asm, "s_r_nl")

    asm.add_imm(SP, SP, 256)
    asm.add_imm(SP, SP, 1, shift12=True)
    emit_exit(asm, 0)


def _emit_pip_mode(asm: Arm64Asm) -> None:
    """Emit `_mode_pip`: BBox-accelerated exact even-odd ray-casting spatial join.

    CLI: ./build/silicon_gis pip <pack.bin> <points.bin> <out_ids.bin>
    Stack layout (64 bytes):
      [SP + 0]  pts_data   (float32[n_points * 2])
      [SP + 8]  n_points   (uint64)
      [SP + 16] out_ids    (int32_t[n_points])
      [SP + 24] matched    (uint64)
      [SP + 32] unmatched  (uint64)
    """
    asm.label("_mode_pip")
    asm.cmp_imm(19, 5)
    asm.b_cond("lt", "_err_exit2")

    asm.sub_imm(SP, SP, 64)

    # Open + lseek + mmap points.bin (argv[3]), min size 16
    asm.ldr(0, 20, 24)  # argv[3]
    asm.movz(1, 16)
    asm.bl("_open_mmap_ro")  # x0 = pts_ptr, x1 = pts_size

    # Verify BDPTS001 magic
    asm.ldr(9, 0, 0)
    asm.mov_imm64(10, MAGIC_BDPTS001)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_err_exit2")

    # Read n_points and verify file size >= 16 + n_points * 8
    asm.ldr_w(11, 0, 8)  # x11 = n_points
    asm.movz(12, 16)
    asm.add(12, 12, 11, shift_lsl=3)
    asm.cmp(1, 12)
    asm.b_cond("lo", "_err_exit2")

    asm.add_imm(9, 0, 16)  # pts_data = pts_ptr + 16
    asm.str(9, SP, 0)
    asm.str(11, SP, 8)

    # Allocate out_ids buffer: max(16, n_points * 4)
    asm.lsl_imm(1, 11, 2)
    asm.cmp_imm(1, 16)
    asm.b_cond("hs", "_pip_out_sz_ok")
    asm.movz(1, 16)
    asm.label("_pip_out_sz_ok")
    emit_mmap_anon(asm, 1, 10)
    asm.str(10, SP, 16)  # out_ids

    # Main point loop:
    #   x16 = pts_cur (advances +8 per point)
    #   x17 = out_cur (advances +4 per point)
    #   x0  = pt_rem  (counts down from n_points)
    #   x1  = matched
    #   x2  = unmatched
    #   x13 = constant 1 (for EOR toggle)
    asm.ldr(16, SP, 0)  # pts_cur
    asm.mov(17, 10)  # out_cur
    asm.ldr(0, SP, 8)  # pt_rem = n_points
    asm.movz(1, 0)  # matched = 0
    asm.movz(2, 0)  # unmatched = 0
    asm.movz(13, 1)  # constant 1

    asm.cbz(0, "_pip_done")

    asm.label("_pip_pt_loop")
    asm.ldr_s_post(19, 16, 4)  # s19 = px
    asm.ldr_s_post(20, 16, 4)  # s20 = py
    asm.fcvt_d_s(21, 19)  # d21 = (double)px
    asm.fcvt_d_s(22, 20)  # d22 = (double)py

    asm.movn(3, 0)  # x3 = best_id = -1
    asm.movz(4, 0)  # x4 = f = 0
    asm.mov(5, 26)  # x5 = f_rec = feat_ptr

    asm.label("_pip_feat_loop")
    asm.cmp(4, 23)
    asm.b_cond("hs", "_pip_feat_done")

    # Quick BBox reject in FP32
    asm.ldr_s(0, 5, 8)  # min_lon
    asm.fcmp_s(19, 0)
    asm.b_cond("lt", "_pip_feat_next")
    asm.ldr_s(1, 5, 12)  # max_lon
    asm.fcmp_s(19, 1)
    asm.b_cond("gt", "_pip_feat_next")
    asm.ldr_s(2, 5, 16)  # min_lat
    asm.fcmp_s(20, 2)
    asm.b_cond("lt", "_pip_feat_next")
    asm.ldr_s(3, 5, 20)  # max_lat
    asm.fcmp_s(20, 3)
    asm.b_cond("gt", "_pip_feat_next")

    # Inside BBox -> exact even-odd ray casting across all rings of feature f
    asm.movz(6, 0)  # x6 = inside = 0
    asm.ldr_w(7, 5, 0)  # r = ring_start
    asm.ldr_w(8, 5, 4)  # ring_count
    asm.add(8, 7, 8)  # ring_end

    asm.label("_pip_ring_loop")
    asm.cmp(7, 8)
    asm.b_cond("hs", "_pip_ring_done")
    asm.add(9, 27, 7, shift_lsl=4)  # ring_rec = ring_ptr + r*16
    asm.ldr_w(10, 9, 4)  # vs
    asm.ldr_w(11, 9, 8)  # vc
    asm.cmp_imm(11, 2)
    asm.b_cond("lo", "_pip_ring_next")

    asm.add(10, 28, 10, shift_lsl=3)  # vptr = vert_ptr + vs*8
    asm.sub_imm(11, 11, 1)  # edges = vc - 1
    asm.ldr_s_post(0, 10, 4)  # s0 = x0
    asm.ldr_s_post(1, 10, 4)  # s1 = y0
    asm.fcmp_s(1, 20)
    asm.cset(14, "gt")  # x14 = above0 = (y0 > py)

    asm.label("_pip_edge_loop")
    asm.ldr_s_post(2, 10, 4)  # s2 = x1
    asm.ldr_s_post(3, 10, 4)  # s3 = y1
    asm.fcmp_s(3, 20)
    asm.cset(15, "gt")  # x15 = above1 = (y1 > py)
    asm.cmp(14, 15)
    asm.b_cond("eq", "_pip_edge_next")

    # Edge straddles py: compute x_int in FP64 -> x0 + (py - y0)*(x1 - x0)/(y1 - y0)
    asm.fcvt_d_s(4, 0)  # x0
    asm.fcvt_d_s(5, 1)  # y0
    asm.fcvt_d_s(6, 2)  # x1
    asm.fcvt_d_s(7, 3)  # y1
    asm.fsub_d(8, 22, 5)  # py - y0
    asm.fsub_d(9, 6, 4)  # x1 - x0
    asm.fsub_d(10, 7, 5)  # y1 - y0
    asm.fmul_d(8, 8, 9)
    asm.fdiv_d(8, 8, 10)
    asm.fadd_d(8, 4, 8)  # x_int
    asm.fcmp_d(21, 8)  # px < x_int ?
    asm.b_cond("ge", "_pip_edge_next")
    asm.eor_reg(6, 6, 13)  # inside ^= 1

    asm.label("_pip_edge_next")
    asm.fmov_s(0, 2)
    asm.fmov_s(1, 3)
    asm.mov(14, 15)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_pip_edge_loop")

    asm.label("_pip_ring_next")
    asm.add_imm(7, 7, 1)
    asm.b("_pip_ring_loop")

    asm.label("_pip_ring_done")
    asm.cbz(6, "_pip_feat_next")
    asm.mov(3, 4)  # best_id = f
    asm.b("_pip_feat_done")

    asm.label("_pip_feat_next")
    asm.add_imm(4, 4, 1)
    asm.add_imm(5, 5, 32)
    asm.b("_pip_feat_loop")

    asm.label("_pip_feat_done")
    asm.str_w_post(3, 17, 4)  # out_ids[i] = (int32_t)best_id
    asm.tbnz(3, 63, "_pip_inc_unmatched")
    asm.add_imm(1, 1, 1)  # matched++
    asm.b("_pip_pt_next")
    asm.label("_pip_inc_unmatched")
    asm.add_imm(2, 2, 1)  # unmatched++

    asm.label("_pip_pt_next")
    asm.subs_imm(0, 0, 1)
    asm.b_cond("ne", "_pip_pt_loop")

    asm.label("_pip_done")
    asm.str(1, SP, 24)  # matched
    asm.str(2, SP, 32)  # unmatched

    # Write out_ids (n_points * 4 bytes) to argv[4]
    asm.ldr(0, 20, 32)  # argv[4] = out_ids.bin
    asm.ldr(1, SP, 16)  # out_ids
    asm.ldr(2, SP, 8)  # n_points
    asm.lsl_imm(2, 2, 2)  # n_points * 4
    asm.bl("_write_file")

    emit_write_literal(asm, "s_p_mode", b"MODE=pip\nN_FEATURES=")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_p_npts", b"\nN_POINTS=")
    asm.ldr(0, SP, 8)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_p_match", b"\nMATCHED_POINTS=")
    asm.ldr(0, SP, 24)
    asm.bl("_print_u64")
    emit_write_literal(asm, "s_p_unmatch", b"\nUNMATCHED_POINTS=")
    asm.ldr(0, SP, 32)
    asm.bl("_print_u64")
    emit_print_newline(asm, "s_p_nl")

    asm.add_imm(SP, SP, 64)
    emit_exit(asm, 0)


def build_gis_kernel(out_path: pathlib.Path | None = None) -> dict:
    """Assemble and emit the standalone signed macOS ARM64 `silicon_gis` binary."""
    root = pathlib.Path(__file__).resolve().parent.parent
    target = out_path or (root / "build" / "silicon_gis")

    asm = Arm64Asm()
    _add_rodata_constants(asm)

    # ---------------- Entry Point (_start at offset 0) ----------------
    # macOS LC_MAIN invokes entry with x0 = argc, x1 = argv
    asm.label("_start")
    asm.mov(19, 0)  # x19 = argc
    asm.mov(20, 1)  # x20 = argv

    # Validate argc >= 4
    asm.cmp_imm(19, 4)
    asm.b_cond("lt", "_err_exit1")

    # Open + lseek + mmap argv[2] (BDGIS001 pack), min size 64
    asm.ldr(0, 20, 16)  # argv[2]
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")
    asm.mov(21, 0)  # x21 = pack_ptr
    asm.mov(22, 1)  # x22 = pack_size

    # Validate magic b"BDGIS001"
    asm.ldr(9, 21, 0)
    asm.mov_imm64(10, MAGIC_BDGIS001)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_err_exit2")

    # Load header counts
    asm.ldr_w(23, 21, 8)  # x23 = n_features
    asm.ldr_w(24, 21, 12)  # x24 = n_rings
    asm.ldr_w(25, 21, 16)  # x25 = n_vertices

    # Validate pack_size >= 64 + n_features*32 + n_rings*16 + n_vertices*8 + 768
    asm.mov_imm64(9, 64 + 768)
    asm.add(9, 9, 23, shift_lsl=5)
    asm.add(9, 9, 24, shift_lsl=4)
    asm.add(9, 9, 25, shift_lsl=3)
    asm.cmp(22, 9)
    asm.b_cond("lo", "_err_exit2")

    # Compute section pointers
    asm.add_imm(26, 21, 64)  # x26 = feat_ptr
    asm.add(27, 26, 23, shift_lsl=5)  # x27 = ring_ptr
    asm.add(28, 27, 24, shift_lsl=4)  # x28 = vert_ptr

    # Dispatch on argv[1][0]: 'r' -> render, 'p' -> pip
    asm.ldr(9, 20, 8)  # argv[1]
    asm.ldrb(10, 9, 0)
    asm.cmp_imm(10, ord("r"))
    asm.b_cond("eq", "_mode_render")
    asm.cmp_imm(10, ord("p"))
    asm.b_cond("eq", "_mode_pip")

    asm.label("_err_exit1")
    emit_exit(asm, 1)

    asm.label("_err_exit2")
    emit_exit(asm, 2)

    # Mode bodies
    _emit_render_mode(asm)
    _emit_pip_mode(asm)

    # Helper subroutines
    _emit_merc_y_subroutine(asm)
    _emit_eval_subpixel_subroutine(asm)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_print_f64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    meta = emit_macho_arm64(machine_bytes, code_len, target, identifier="silicon_gis")
    return meta


if __name__ == "__main__":
    info = build_gis_kernel()
    print(json.dumps(info, indent=2))
