"""Pure raw ARM64 + 128-bit NEON SIMD machine-code GIS rasterizer & spatial join engine.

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
BUCKET_HEAD_BYTES = 16384  # >= SH * 4 (16,000), 16-byte aligned with 32B NEON clear headroom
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
    """Register all FP64/FP32 constants, NEON ocean vector, and PPM header in rodata."""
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
    asm.add_f32_const("c_f32_pinf", float("inf"))
    asm.add_f32_const("c_f32_ninf", float("-inf"))
    # Precomputed 24-byte NEON constant for 8 pure-ocean output pixels: RGB (15, 23, 34) x 8
    asm.add_rodata("c_ocean_24", bytes([15, 23, 34] * 8), align=16)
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
    Clobbers ONLY x0-x3, x9-x15. Preserves x4-x8, x16-x28, LR, and all V/D/Q registers.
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

    # Canvas boundary check: if sx in {0, SW-1} or sy in {0, SH-1}, out-of-bounds neighbor is ocean (-1) -> coast
    asm.sub_imm(10, 1, 1)
    asm.cmp_imm(10, SW - 2)
    asm.b_cond("hs", "_ev_coast")
    asm.sub_imm(10, 2, 1)
    asm.cmp_imm(10, SH - 2)
    asm.b_cond("hs", "_ev_coast")

    # Load all 4 neighbors in parallel and fuse all 4 ocean-sign checks into ONE branch:
    # (left | right | up | down) < 0 iff at least one neighbor == -1 (ocean).
    asm.ldursh(10, 0, -2)  # left
    asm.ldrsh(14, 0, 2)  # right
    asm.sub(15, 0, 19)  # x19 = SW_BYTES (6400)
    asm.ldrsh(15, 15, 0)  # up
    asm.orr_reg(10, 10, 14)
    asm.orr_reg(10, 10, 15)
    asm.add(15, 0, 19)
    asm.ldrsh(15, 15, 0)  # down
    asm.orr_reg(10, 10, 15)
    asm.tbnz(10, 63, "_ev_coast")

    # Fuse both interior-border checks into ONE branch: ((right ^ f) | (down ^ f)) != 0
    asm.eor_reg(14, 14, 9)
    asm.eor_reg(15, 15, 9)
    asm.orr_reg(14, 14, 15)
    asm.cbnz(14, "_ev_interior")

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
    """Emit `_mode_render`: NEON-accelerated AET scanline rasterizer + 8-pixel NEON SSAA resolve.

    Stack frame layout (4352 bytes = 256 locals + 4096 x_cross[1024]):
      [SP + 0]   bucket_head   (int32_t[4096], 16384 bytes)
      [SP + 8]   feat_buf      (int16_t[SW * SH])
      [SP + 16]  ppm_buf       (uint8_t[PPM_TOTAL_BYTES])
      [SP + 24]  edges_ptr     (Edge[max_feat_verts], 32B each: x0, y0, inv_dy, y_end, next)
      [SP + 32]  active_ptr    (int32_t[max_feat_verts])
      [SP + 40]  ring_proj_ptr (double[max_ring_verts * 2])
      [SP + 48]  edge_len      (uint64)
      [SP + 56]  area_km2      (FP64)
      [SP + 64]  land_pixels   (uint64)
      [SP + 72]  border_pixels (uint64)
      [SP + 80]  cur_feat      (uint64)
      [SP + 88]  ring_start    (uint64)
      [SP + 96]  ring_end      (uint64)
      [SP + 104] fy0           (int64)
      [SP + 112] fy1           (int64)
      [SP + 120] k_area        (FP64)
      [SP + 128..191] saved callee-saved regs during R5 SSAA pass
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

    # Pin all 2-wide NEON FP64 projection constants in v16..v30 for the entire R4 pass!
    # _merc_y_d0 only touches d0..d3, and R4 inner loops only use v0..v15.
    asm.dup_2d_elem0(16, 15)  # v16.2d = deg2rad
    asm.dup_2d_elem0(17, 8)  # v17.2d = scale
    asm.dup_2d_elem0(18, 11)  # v18.2d = x_base
    asm.dup_2d_elem0(19, 12)  # v19.2d = lon_scale
    asm.dup_2d_elem0(20, 13)  # v20.2d = y_base
    asm.ldr_d_lit(0, "c_merc7")
    asm.dup_2d_elem0(21, 0)
    asm.ldr_d_lit(0, "c_merc6")
    asm.dup_2d_elem0(22, 0)
    asm.ldr_d_lit(0, "c_merc5")
    asm.dup_2d_elem0(23, 0)
    asm.ldr_d_lit(0, "c_merc4")
    asm.dup_2d_elem0(24, 0)
    asm.ldr_d_lit(0, "c_merc3")
    asm.dup_2d_elem0(25, 0)
    asm.ldr_d_lit(0, "c_merc2")
    asm.dup_2d_elem0(26, 0)
    asm.ldr_d_lit(0, "c_merc1")
    asm.dup_2d_elem0(27, 0)
    asm.ldr_d_lit(0, "c_one")
    asm.dup_2d_elem0(28, 0)
    asm.dup_2d_elem0(29, 14)  # v29.2d = 0.5
    asm.movi_v16b(30, 0xFF)  # v30.16b = all 0xFF (-1 fill vector)

    # ---------------- Stage R2: Compute Per-Feature AET Scratch Sizes & Allocate ----------------
    # Single compact L2-resident mmap holds bucket_head + edges + active + ring_proj
    # (eliminates the 24.8 MB full-dataset proj_ptr allocation on ADM4!).
    asm.movz(9, 64)  # x9  = max_feat_verts (min 64)
    asm.movz(10, 64)  # x10 = max_ring_verts (min 64)
    asm.movz(11, 0)  # x11 = f = 0
    asm.label("_r_scan_max_f")
    asm.cmp(11, 23)
    asm.b_cond("hs", "_r_scan_max_done")
    asm.add(12, 26, 11, shift_lsl=5)
    asm.ldr_w(13, 12, 0)  # r = ring_start
    asm.ldr_w(14, 12, 4)  # rc = ring_count
    asm.add(14, 13, 14)  # ring_end
    asm.movz(15, 0)  # f_verts = 0
    asm.label("_r_scan_max_r")
    asm.cmp(13, 14)
    asm.b_cond("hs", "_r_scan_max_r_done")
    asm.add(0, 27, 13, shift_lsl=4)
    asm.ldr_w(1, 0, 8)  # vc
    asm.add(15, 15, 1)
    asm.cmp(1, 10)
    asm.b_cond("ls", "_r_scan_max_r_next")
    asm.mov(10, 1)
    asm.label("_r_scan_max_r_next")
    asm.add_imm(13, 13, 1)
    asm.b("_r_scan_max_r")
    asm.label("_r_scan_max_r_done")
    asm.cmp(15, 9)
    asm.b_cond("ls", "_r_scan_max_f_next")
    asm.mov(9, 15)
    asm.label("_r_scan_max_f_next")
    asm.add_imm(11, 11, 1)
    asm.b("_r_scan_max_f")
    asm.label("_r_scan_max_done")

    # Align max_feat_verts (x9) and max_ring_verts (x10) up to multiples of 16 (+4 pad)
    asm.add_imm(9, 9, 16)
    asm.add_imm(10, 10, 16)
    # Offsets inside single scratch buffer:
    #   bucket_head : 0 .. 16384
    #   edges_ptr   : +16384 .. +edges_bytes (x9 * 32)
    #   active_ptr  : +edges_bytes .. +active_bytes (x9 * 4, aligned 16 -> x9 * 8 safe)
    #   ring_proj   : +active_bytes .. +ring_bytes (x10 * 16)
    asm.lsl_imm(11, 9, 5)  # edges_bytes = x9 * 32
    asm.lsl_imm(12, 9, 3)  # active_bytes = x9 * 8 (16B aligned since x9 >= 80, round ok)
    asm.lsl_imm(13, 10, 4)  # ring_proj_bytes = x10 * 16
    asm.mov_imm64(1, BUCKET_HEAD_BYTES)
    asm.add(1, 1, 11)
    asm.add(1, 1, 12)
    asm.add(1, 1, 13)
    asm.add_imm(1, 1, 64)
    # Preserve x11, x12 across mmap syscall (emit_mmap_anon clobbers x0-x5, x16)
    emit_mmap_anon(asm, 1, 6)  # x6 = scratch base = bucket_head
    asm.str(6, SP, 0)  # [SP+0] = bucket_head
    asm.mov_imm64(7, BUCKET_HEAD_BYTES)
    asm.add(6, 6, 7)
    asm.str(6, SP, 24)  # [SP+24] = edges_ptr
    asm.add(6, 6, 11)
    asm.str(6, SP, 32)  # [SP+32] = active_ptr
    asm.add(6, 6, 12)
    asm.str(6, SP, 40)  # [SP+40] = ring_proj_ptr

    # ---------------- Stage R3: Allocate & 128-bit NEON Fill feat_buf with -1 ----------------
    asm.mov_imm64(1, FEAT_BUF_BYTES)
    emit_mmap_anon(asm, 1, 9)
    asm.str(9, SP, 8)  # [SP+8] = feat_buf

    # 128-bit NEON 4x-unrolled store-pair fill: 128 bytes (64 subpixels) per loop iteration (zero AGU chain!)
    asm.movi_v16b(0, 0xFF)
    asm.mov(11, 9)
    asm.mov_imm64(12, FEAT_BUF_BYTES // 128)
    asm.label("_r_fill_neg1")
    asm.stp_q(0, 0, 11, 0)
    asm.stp_q(0, 0, 11, 32)
    asm.stp_q(0, 0, 11, 64)
    asm.stp_q(0, 0, 11, 96)
    asm.add_imm(11, 11, 128)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_r_fill_neg1")

    # ---------------- Stage R4: Per-Feature NEON Projection + Area + AET Scanline Fill ----------------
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

    # Compute k_area = cos(lat_mid) * HALF_DEG2KM_SQ -> [SP + 120]
    asm.ldr_s(0, 10, 16)  # f_min_lat
    asm.fcvt_d_s(0, 0)
    asm.ldr_s(1, 10, 20)  # f_max_lat
    asm.fcvt_d_s(1, 1)
    asm.fadd_d(2, 0, 1)
    asm.fmul_d(2, 2, 29)  # lat_mid_deg (d29 = 0.5)
    asm.fmul_d(2, 2, 16)  # lat_mid_rad (d16 = deg2rad)
    asm.fmul_d(3, 2, 2)  # p2
    asm.ldr_d_lit(4, "c_cos3")
    asm.ldr_d_lit(5, "c_cos2")
    asm.fmadd_d(4, 4, 3, 5)
    asm.ldr_d_lit(5, "c_cos1")
    asm.fmadd_d(4, 4, 3, 5)
    asm.fmadd_d(4, 4, 3, 28)  # d4 = cos(lat_mid) (d28 = 1.0)
    asm.ldr_d_lit(5, "c_area_k")
    asm.fmul_d(4, 4, 5)  # k_area
    asm.str_d(4, SP, 120)

    # Project feature bbox [f_min_lat, f_max_lat] -> [fy0 .. fy1]
    # y0 = max(0, floor(y_base - merc_y(f_max_lat) * scale))
    asm.ldr_s(0, 10, 20)  # f_max_lat -> top
    asm.fcvt_d_s(0, 0)
    asm.bl("_merc_y_d0")
    asm.fmsub_d(0, 0, 17, 20)  # sy_top = y_base - my_max * scale
    asm.fcvtms_x_d(11, 0)  # floor(sy_top)
    asm.cmp_imm(11, 0)
    asm.b_cond("ge", "_r_y0_ok")
    asm.movz(11, 0)
    asm.label("_r_y0_ok")

    # y1 = min(SH - 1, ceil(y_base - merc_y(f_min_lat) * scale))
    asm.ldr_s(0, 10, 16)  # f_min_lat -> bottom
    asm.fcvt_d_s(0, 0)
    asm.bl("_merc_y_d0")
    asm.fmsub_d(0, 0, 17, 20)  # sy_bot = y_base - my_min * scale
    asm.fcvtps_x_d(12, 0)  # ceil(sy_bot)
    asm.movz(13, SH - 1)
    asm.cmp(12, 13)
    asm.b_cond("le", "_r_y1_ok")
    asm.mov(12, 13)
    asm.label("_r_y1_ok")

    asm.str(11, SP, 104)  # fy0
    asm.str(12, SP, 112)  # fy1

    # Clear bucket_head[0 .. bh-1] to -1 using 128-bit NEON stp q30, q30 (32 bytes = 8 buckets/iter)
    asm.cmp(11, 12)
    asm.b_cond("gt", "_r_skip_bclear")
    asm.sub(13, 12, 11)
    asm.add_imm(13, 13, 8)  # bh + 7 -> (bh + 7) // 8 chunks of 32 bytes
    asm.lsr_imm(13, 13, 3)
    asm.ldr(14, SP, 0)  # bucket_head
    asm.label("_r_bclear_loop")
    asm.stp_q_post(30, 30, 14, 32)
    asm.subs_imm(13, 13, 1)
    asm.b_cond("ne", "_r_bclear_loop")
    asm.label("_r_skip_bclear")

    # --- R4a: Loop over feature rings: fused 2x2D NEON projection + shoelace area + AET bucketing ---
    asm.movz(16, 0)  # x16 = edge_len = 0
    asm.ldr(15, SP, 88)  # x15 = r = ring_start
    asm.label("_r_ring_build_loop")
    asm.ldr(14, SP, 96)  # ring_end
    asm.cmp(15, 14)
    asm.b_cond("hs", "_r_ring_build_done")

    asm.add(0, 27, 15, shift_lsl=4)  # ring_rec = ring_ptr + r*16
    asm.ldr_w(1, 0, 4)  # vs
    asm.ldr_w(2, 0, 8)  # vc
    asm.cmp_imm(2, 3)
    asm.b_cond("lo", "_r_ring_build_next")

    asm.add(3, 28, 1, shift_lsl=3)  # x3 = vptr = vert_ptr + vs*8
    asm.ldr(4, SP, 40)  # x4 = pcur = ring_proj_ptr
    asm.mov(5, 2)  # x5 = rem = vc

    # Initialize shoelace vector v12 = [0, 0] (movi.2d #0 breaks false dependency on Apple Silicon)
    # and prev_lon/lat v13/v14 = [lon0, lon0]/[lat0, lat0]
    asm.movi_2d_zero(12)
    asm.ldp_s(0, 1, 3, 0)
    asm.fcvt_d_s(13, 0)
    asm.fcvt_d_s(14, 1)
    asm.dup_2d_elem0(13, 13)
    asm.dup_2d_elem0(14, 14)

    # 4-vertex (2x 128-bit NEON FP64) fused projection + shoelace loop (bottom-tested 1-branch!)
    asm.cmp_imm(5, 4)
    asm.b_cond("lo", "_r_proj1_prep")
    asm.label("_r_proj4_loop")
    asm.ld2_4s_post(0, 3)  # v0.4s = [lon0..3], v1.4s = [lat0..3], vptr += 32
    asm.fcvtl_2d_2s(2, 0)  # v2.2d = [lon0, lon1]
    asm.fcvtl2_2d_4s(3, 0)  # v3.2d = [lon2, lon3]
    asm.fcvtl_2d_2s(4, 1)  # v4.2d = [lat0, lat1]
    asm.fcvtl2_2d_4s(5, 1)  # v5.2d = [lat2, lat3]

    # Shoelace accumulation in v12.2d (4 edges in parallel!)
    asm.ext_v16b(6, 13, 2, 8)  # [prev_lon, lon0]
    asm.ext_v16b(7, 14, 4, 8)  # [prev_lat, lat0]
    asm.fmla_2d(12, 6, 4)
    asm.fmls_2d(12, 2, 7)
    asm.ext_v16b(6, 2, 3, 8)  # [lon1, lon2]
    asm.ext_v16b(7, 4, 5, 8)  # [lat1, lat2]
    asm.fmla_2d(12, 6, 5)
    asm.fmls_2d(12, 3, 7)
    asm.orr_v16b(13, 3, 3)  # lane 1 = lon3
    asm.orr_v16b(14, 5, 5)  # lane 1 = lat3

    # Projected X: sx01 -> v6, sx23 -> v8 (wait: place sx01 in v2, sy01 in v3; sx23 in v6, sy23 in v7!)
    asm.orr_v16b(6, 18, 18)  # x_base
    asm.fmla_2d(6, 3, 19)  # v6 = sx23 = x_base + lon23 * lon_scale
    asm.orr_v16b(0, 18, 18)  # x_base
    asm.fmla_2d(0, 2, 19)  # v0 = sx01
    asm.orr_v16b(2, 0, 0)  # v2 = sx01 (final position for st2 {v2, v3}!)

    # Projected Y: 2 independent 2D Horner chains (hides FMA latency on Apple Silicon!)
    asm.fmul_2d(4, 4, 16)  # v4 = phi01
    asm.fmul_2d(5, 5, 16)  # v5 = phi23
    asm.fmul_2d(8, 4, 4)  # v8 = p2_01
    asm.fmul_2d(9, 5, 5)  # v9 = p2_23

    asm.orr_v16b(10, 22, 22)  # c_merc6
    asm.orr_v16b(11, 22, 22)
    asm.fmla_2d(10, 21, 8)  # c6 + c7*p2
    asm.fmla_2d(11, 21, 9)

    asm.orr_v16b(0, 23, 23)  # c_merc5
    asm.orr_v16b(1, 23, 23)
    asm.fmla_2d(0, 10, 8)
    asm.fmla_2d(1, 11, 9)

    asm.orr_v16b(10, 24, 24)  # c_merc4
    asm.orr_v16b(11, 24, 24)
    asm.fmla_2d(10, 0, 8)
    asm.fmla_2d(11, 1, 9)

    asm.orr_v16b(0, 25, 25)  # c_merc3
    asm.orr_v16b(1, 25, 25)
    asm.fmla_2d(0, 10, 8)
    asm.fmla_2d(1, 11, 9)

    asm.orr_v16b(10, 26, 26)  # c_merc2
    asm.orr_v16b(11, 26, 26)
    asm.fmla_2d(10, 0, 8)
    asm.fmla_2d(11, 1, 9)

    asm.orr_v16b(0, 27, 27)  # c_merc1
    asm.orr_v16b(1, 27, 27)
    asm.fmla_2d(0, 10, 8)
    asm.fmla_2d(1, 11, 9)

    asm.orr_v16b(10, 28, 28)  # c_one
    asm.orr_v16b(11, 28, 28)
    asm.fmla_2d(10, 0, 8)
    asm.fmla_2d(11, 1, 9)

    asm.fmul_2d(10, 10, 4)  # my01 = phi01 * P(p2_01)
    asm.fmul_2d(11, 11, 5)  # my23 = phi23 * P(p2_23)

    asm.orr_v16b(3, 20, 20)  # y_base -> v3 (paired with v2 = sx01!)
    asm.orr_v16b(7, 20, 20)  # y_base -> v7 (paired with v6 = sx23!)
    asm.fmls_2d(3, 10, 17)  # v3 = sy01 = y_base - my01 * scale
    asm.fmls_2d(7, 11, 17)  # v7 = sy23 = y_base - my23 * scale

    asm.st2_2d_post(2, 4)  # store (sx0, sy0), (sx1, sy1) -> pcur += 32
    asm.st2_2d_post(6, 4)  # store (sx2, sy2), (sx3, sy3) -> pcur += 32
    asm.sub_imm(5, 5, 4)
    asm.cmp_imm(5, 4)
    asm.b_cond("hs", "_r_proj4_loop")

    # Reduce shoelace vector v12 -> scalar d12, extract (prev_lon, prev_lat) into (d13, d14)
    asm.label("_r_proj1_prep")
    asm.faddp_d(12, 12)
    asm.ext_v16b(13, 13, 13, 8)  # d13 = prev_lon (lane 1)
    asm.ext_v16b(14, 14, 14, 8)  # d14 = prev_lat (lane 1)

    # Scalar tail for remaining 0..3 vertices (bottom-tested 1-branch)
    asm.cbz(5, "_r_proj_ring_done")
    asm.label("_r_proj1_loop")
    asm.ldp_s_post(0, 1, 3, 8)
    asm.fcvt_d_s(0, 0)  # lon
    asm.fcvt_d_s(1, 1)  # lat
    asm.fmadd_d(12, 13, 1, 12)  # s += prev_lon * lat
    asm.fmsub_d(12, 0, 14, 12)  # s -= lon * prev_lat
    asm.fmov_d(13, 0)
    asm.fmov_d(14, 1)
    asm.fmadd_d(2, 0, 19, 18)  # sx = x_base + lon * lon_scale
    asm.fmul_d(3, 1, 16)  # phi
    asm.fmul_d(6, 3, 3)  # p2
    asm.fmadd_d(7, 21, 6, 22)
    asm.fmadd_d(7, 7, 6, 23)
    asm.fmadd_d(7, 7, 6, 24)
    asm.fmadd_d(7, 7, 6, 25)
    asm.fmadd_d(7, 7, 6, 26)
    asm.fmadd_d(7, 7, 6, 27)
    asm.fmadd_d(7, 7, 6, 28)
    asm.fmul_d(7, 7, 3)  # my
    asm.fmsub_d(7, 7, 17, 20)  # sy = y_base - my * scale
    asm.stp_d_post(2, 7, 4, 16)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_r_proj1_loop")

    # Accumulate ring's |s| * k_area into area_km2
    asm.label("_r_proj_ring_done")
    asm.fabs_d(12, 12)
    asm.ldr_d(0, SP, 120)  # k_area
    asm.ldr_d(1, SP, 56)  # area_km2
    asm.fmadd_d(1, 12, 0, 1)
    asm.str_d(1, SP, 56)

    # --- R4b: Bucket scanline-crossing edges from L1-cached ring_proj into AET ---
    asm.ldr(6, SP, 104)  # x6 = fy0
    asm.ldr(7, SP, 112)  # x7 = fy1
    asm.cmp(6, 7)
    asm.b_cond("gt", "_r_ring_build_next")

    asm.ldr(4, SP, 40)  # x4 = pcur = ring_proj_ptr
    asm.sub_imm(5, 2, 1)  # x5 = edges = vc - 1
    asm.ldr(8, SP, 24)  # x8 = edges_ptr
    asm.ldr(9, SP, 0)  # x9 = bucket_head

    asm.ldp_d_post(0, 1, 4, 16)  # d0 = px0, d1 = py0
    asm.fsub_d(4, 1, 29)  # py0 - 0.5
    asm.fcvtps_x_d(10, 4)  # x10 = c0 = ceil(py0 - 0.5)

    asm.label("_r_eb_loop")
    asm.ldp_d_post(2, 3, 4, 16)  # d2 = px1, d3 = py1
    asm.fsub_d(4, 3, 29)  # py1 - 0.5
    asm.fcvtps_x_d(11, 4)  # x11 = c1 = ceil(py1 - 0.5)
    asm.cmp(10, 11)
    asm.b_cond("eq", "_r_eb_next")  # >90% of ADM4 edges cross zero scanline centers!

    asm.b_cond("gt", "_r_eb_swap")
    # Case c0 < c1: ey0 < ey1 -> y_start = c0, y_end = c1 - 1
    asm.mov(12, 10)  # y_start
    asm.sub_imm(13, 11, 1)  # y_end
    asm.cmp(12, 6)
    asm.csel(12, 6, 12, "lt")  # max(y_start, fy0)
    asm.cmp(13, 7)
    asm.csel(13, 7, 13, "gt")  # min(y_end, fy1)
    asm.cmp(12, 13)
    asm.b_cond("gt", "_r_eb_next")
    asm.fsub_d(5, 2, 0)  # ex1 - ex0
    asm.fsub_d(6, 3, 1)  # ey1 - ey0
    asm.fdiv_d(5, 5, 6)  # inv_dy
    asm.add(14, 8, 16, shift_lsl=5)  # eptr = edges_ptr + edge_len * 32
    asm.stp_d(0, 1, 14, 0)  # e->x0, e->y0
    asm.b("_r_eb_store_rest")

    asm.label("_r_eb_swap")
    # Case c0 > c1: ey1 < ey0 -> y_start = c1, y_end = c0 - 1, swapped endpoints
    asm.mov(12, 11)  # y_start
    asm.sub_imm(13, 10, 1)  # y_end
    asm.cmp(12, 6)
    asm.csel(12, 6, 12, "lt")
    asm.cmp(13, 7)
    asm.csel(13, 7, 13, "gt")
    asm.cmp(12, 13)
    asm.b_cond("gt", "_r_eb_next")
    asm.fsub_d(5, 0, 2)  # ex1 - ex0 (swapped)
    asm.fsub_d(6, 1, 3)  # ey1 - ey0 (swapped)
    asm.fdiv_d(5, 5, 6)  # inv_dy
    asm.add(14, 8, 16, shift_lsl=5)
    asm.stp_d(2, 3, 14, 0)  # e->x0 = px1, e->y0 = py1

    asm.label("_r_eb_store_rest")
    asm.str_d(5, 14, 16)  # e->inv_dy
    asm.str_w(13, 14, 24)  # e->y_end
    asm.sub(12, 12, 6)  # bi = y_start - fy0
    asm.ldr_w_reg_lsl2(13, 9, 12)  # old_head = bucket_head[bi]
    asm.str_w(13, 14, 28)  # e->next = old_head
    asm.str_w_reg_lsl2(16, 9, 12)  # bucket_head[bi] = edge_len
    asm.add_imm(16, 16, 1)  # edge_len++

    asm.label("_r_eb_next")
    asm.fmov_d(0, 2)
    asm.fmov_d(1, 3)
    asm.mov(10, 11)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_r_eb_loop")

    asm.label("_r_ring_build_next")
    asm.add_imm(15, 15, 1)
    asm.b("_r_ring_build_loop")

    asm.label("_r_ring_build_done")
    asm.cbz(16, "_r_feat_next")  # zero crossing edges -> skip scanline sweep

    # --- R4c: Active Edge Table (AET) Scanline Sweep + 128-bit NEON Span Fill ---
    # Register plan inside AET sweep:
    #   x0  = y (fy0 .. fy1)
    #   x1  = fy1
    #   x2  = bucket_head_ptr (advances +4 per scanline!)
    #   x3  = edges_ptr
    #   x4  = active_ptr
    #   x5  = active_len
    #   x6  = feat_buf row_ptr (advances +6400 per scanline!)
    #   x7  = f (feature ID to fill)
    #   x17 = x_cross_base (SP + 256)
    #   v15.8h = dup(f) for 128-bit NEON span fill!
    asm.ldr(0, SP, 104)  # y = fy0
    asm.ldr(1, SP, 112)  # fy1
    asm.ldr(2, SP, 0)  # bucket_head_ptr
    asm.ldr(3, SP, 24)  # edges_ptr
    asm.ldr(4, SP, 32)  # active_ptr
    asm.movz(5, 0)  # active_len = 0
    asm.movz(9, SW_BYTES)
    asm.ldr(6, SP, 8)  # feat_buf
    asm.madd(6, 0, 9, 6)  # row_ptr = feat_buf + fy0 * SW_BYTES
    asm.ldr(7, SP, 80)  # x7 = f
    asm.dup_v8h_gp(15, 7)  # v15.8h = 8x (int16_t)f
    asm.add_imm(17, SP, 256)  # x_cross_base

    asm.cmp(0, 1)
    asm.b_cond("gt", "_r_feat_next")

    asm.label("_r_aet_y_loop")
    # Append newly entering edges from bucket_head[y - fy0] (bottom-tested 1-branch)
    asm.ldrsw(9, 2, 0)
    asm.tbnz(9, 63, "_r_aet_add_done")
    asm.label("_r_aet_add_loop")
    asm.str_w_reg_lsl2(9, 4, 5)  # active[active_len] = idx
    asm.add_imm(5, 5, 1)
    asm.add(10, 3, 9, shift_lsl=5)
    asm.ldrsw(9, 10, 28)  # idx = edges[idx].next
    asm.tbz(9, 63, "_r_aet_add_loop")
    asm.label("_r_aet_add_done")

    asm.cbz(5, "_r_aet_y_next")

    # yc = (double)y + 0.5
    asm.scvtf_d_x(8, 0)
    asm.fadd_d(8, 8, 29)  # d8 = yc

    # Sweep active edges: drop expired (y > y_end), compute FP64 x_int -> float32 x_cross[] (bottom-tested)
    asm.movz(12, 0)  # n_cross = 0
    asm.movz(13, 0)  # write_pos = 0
    asm.movz(14, 0)  # k = 0
    asm.label("_r_aet_eval_loop")
    asm.ldr_w_reg_lsl2(9, 4, 14)  # idx = active[k]
    asm.add(10, 3, 9, shift_lsl=5)  # eptr = edges_ptr + idx * 32
    asm.ldrsw(11, 10, 24)  # y_end
    asm.cmp(0, 11)
    asm.b_cond("gt", "_r_aet_eval_next")  # drop expired edge!
    asm.str_w_reg_lsl2(9, 4, 13)  # active[write_pos++] = idx
    asm.add_imm(13, 13, 1)
    asm.cmp_imm(12, MAX_CROSSINGS)
    asm.b_cond("hs", "_r_aet_eval_next")
    asm.ldp_d(0, 1, 10, 0)  # x0, y0
    asm.ldr_d(2, 10, 16)  # inv_dy
    asm.fsub_d(3, 8, 1)  # yc - y0
    asm.fmadd_d(3, 3, 2, 0)  # x_int = x0 + (yc - y0) * inv_dy
    asm.fcvt_s_d(3, 3)
    asm.str_s_reg_lsl2(3, 17, 12)  # x_cross[n_cross++] = (float32)x_int
    asm.add_imm(12, 12, 1)
    asm.label("_r_aet_eval_next")
    asm.add_imm(14, 14, 1)
    asm.cmp(14, 5)
    asm.b_cond("lo", "_r_aet_eval_loop")
    asm.mov(5, 13)  # active_len = write_pos

    asm.cmp_imm(12, 2)
    asm.b_cond("lo", "_r_aet_y_next")

    # Branchless 2-crossing fast path (~85% of scanlines; eliminates 50/50 sort branch mispredict!)
    asm.cmp_imm(12, 2)
    asm.b_cond("ne", "_r_sort_general")
    asm.ldp_s(0, 1, 17, 0)
    asm.fcmp_s(0, 1)
    asm.fcsel_s(2, 0, 1, "le")
    asm.fcsel_s(3, 1, 0, "le")
    asm.stp_s(2, 3, 17, 0)
    asm.b("_r_sort_done")

    # General insertion-sort x_cross[0 .. n_cross - 1] (n_cross > 2 guaranteed -> bottom-tested)
    asm.label("_r_sort_general")
    asm.movz(9, 1)  # i = 1
    asm.label("_r_sort_i")
    asm.ldr_s_reg_lsl2(0, 17, 9)  # key = x_cross[i]
    asm.sub_imm(10, 9, 1)  # j = i - 1
    asm.label("_r_sort_j")
    asm.tbnz(10, 63, "_r_sort_put")
    asm.ldr_s_reg_lsl2(1, 17, 10)
    asm.fcmp_s(1, 0)
    asm.b_cond("le", "_r_sort_put")
    asm.add_imm(11, 10, 1)
    asm.str_s_reg_lsl2(1, 17, 11)
    asm.sub_imm(10, 10, 1)
    asm.b("_r_sort_j")
    asm.label("_r_sort_put")
    asm.add_imm(11, 10, 1)
    asm.str_s_reg_lsl2(0, 17, 11)
    asm.add_imm(9, 9, 1)
    asm.cmp(9, 12)
    asm.b_cond("lo", "_r_sort_i")
    asm.label("_r_sort_done")

    # Fill even-odd span pairs into feat_buf[y * SW + x0..x1] = f using 128-bit NEON (bottom-tested)
    asm.movz(9, 0)  # k = 0
    asm.movz(10, 1)  # k + 1
    asm.label("_r_pair_loop")
    asm.ldr_s_reg_lsl2(0, 17, 9)  # x_left
    asm.ldr_s_reg_lsl2(1, 17, 10)  # x_right
    asm.fcvt_d_s(0, 0)
    asm.fcvt_d_s(1, 1)
    asm.fsub_d(0, 0, 29)  # (double)x_left - 0.5
    asm.fsub_d(1, 1, 29)  # (double)x_right - 0.5
    asm.fcvtps_x_d(11, 0)  # x0 = ceil(x_left - 0.5)
    asm.fcvtms_x_d(13, 1)  # x1 = floor(x_right - 0.5)

    # Clamp x0 >= 0, x1 <= SW - 1
    asm.cmp_imm(11, 0)
    asm.csel(11, 31, 11, "lt")  # 31 = XZR -> 0
    asm.movz(14, SW - 1)
    asm.cmp(13, 14)
    asm.csel(13, 14, 13, "gt")

    asm.cmp(11, 13)
    asm.b_cond("gt", "_r_pair_next")
    asm.sub(14, 13, 11)
    asm.add_imm(14, 14, 1)  # count = x1 - x0 + 1
    asm.add(15, 6, 11, shift_lsl=1)  # ptr = row_ptr + x0 * 2

    # 16 subpixels (32 bytes) per NEON stp q15, q15 (bottom-tested 1-branch!)
    asm.cmp_imm(14, 16)
    asm.b_cond("lo", "_r_span8")
    asm.label("_r_span16")
    asm.stp_q_post(15, 15, 15, 32)
    asm.sub_imm(14, 14, 16)
    asm.cmp_imm(14, 16)
    asm.b_cond("hs", "_r_span16")

    # 8 subpixels (16 bytes)
    asm.label("_r_span8")
    asm.cmp_imm(14, 8)
    asm.b_cond("lo", "_r_span4")
    asm.str_q_post(15, 15, 16)
    asm.sub_imm(14, 14, 8)

    # 4 subpixels (8 bytes)
    asm.label("_r_span4")
    asm.cmp_imm(14, 4)
    asm.b_cond("lo", "_r_span1")
    asm.str_d_post(15, 15, 8)
    asm.sub_imm(14, 14, 4)

    # Scalar tail (0..3 subpixels, bottom-tested)
    asm.label("_r_span1")
    asm.cbz(14, "_r_pair_next")
    asm.label("_r_span1_loop")
    asm.strh_post(7, 15, 2)
    asm.subs_imm(14, 14, 1)
    asm.b_cond("ne", "_r_span1_loop")

    asm.label("_r_pair_next")
    asm.add_imm(9, 9, 2)
    asm.add_imm(10, 9, 1)
    asm.cmp(10, 12)
    asm.b_cond("lo", "_r_pair_loop")

    asm.label("_r_aet_y_next")
    asm.add_imm(0, 0, 1)  # y++
    asm.add_imm(2, 2, 4)  # bucket_head_ptr += 4
    asm.movz(9, SW_BYTES)
    asm.add(6, 6, 9)  # row_ptr += SW_BYTES
    asm.cmp(0, 1)
    asm.b_cond("le", "_r_aet_y_loop")

    asm.label("_r_feat_next")
    asm.ldr(9, SP, 80)
    asm.add_imm(9, 9, 1)
    asm.str(9, SP, 80)
    asm.b("_r_feat_loop")

    asm.label("_r_feat_done")

    # ---------------- Stage R5: 128-bit NEON 8-Pixel Ocean + Solid-Interior 2x2 SSAA Resolve ----------------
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

    # Save x19, x21..x25, x27, x28 on stack (keep x20 = argv and x26 = feat_ptr live!)
    asm.stp(19, 21, SP, 128)
    asm.stp(22, 23, SP, 144)
    asm.stp(24, 25, SP, 160)
    asm.stp(27, 28, SP, 176)

    # Preload 24-byte ocean RGB vector into q30 (16B) + d31 (8B)
    asm.adr(10, "c_ocean_24")
    asm.ldr_q(30, 10, 0)
    asm.ldr_d(31, 10, 16)

    # Register plan inside 2x2 SSAA loop (ALL preserved across _eval_subpixel):
    #   x19 = SW_BYTES (6400)
    #   x21 = cached solid-interior feature ID (init -1); cached 24B RGB in d27, d28, d29
    #   x22 = out_ptr (starts at ppm_buf + 17)
    #   x23 = land_pixels
    #   x24 = border_pixels
    #   x25 = feat_buf
    #   x26 = feat_ptr (read-only)
    #   x27 = oy (0..OUT_H-1)
    #   x28 = ox (0..OUT_W-1, steps by 8)
    #   x8  = p00 (&feat_buf[(2*oy)*SW + 2*ox])
    #   x16 = p10 (p00 + SW_BYTES)
    #   x17 = sy0 (2*oy)
    asm.movz(19, SW_BYTES)
    asm.movn(21, 0)  # last_f = -1
    asm.add_imm(22, 9, len(PPM_HDR))
    asm.movz(23, 0)  # land_pixels = 0
    asm.movz(24, 0)  # border_pixels = 0
    asm.ldr(25, SP, 8)  # feat_buf
    asm.movz(27, 0)  # oy = 0

    asm.label("_r_oy_loop")
    asm.lsl_imm(17, 27, 1)  # sy0 = oy * 2
    asm.madd(8, 17, 19, 25)  # p00 = feat_buf + sy0 * 6400
    asm.add(16, 8, 19)  # p10 = p00 + 6400
    asm.movz(28, 0)  # ox = 0

    asm.label("_r_ox_loop")
    # Load 16 int16_t subpixels from row0 and 16 from row1 (covers 8 output pixels!)
    asm.ldp_q(0, 1, 8, 0)
    asm.ldp_q(2, 3, 16, 0)

    # --- Fast-Path A: 8-pixel pure ocean check (67% of canvas -> 1 FP->GP transfer + 2 stores!) ---
    asm.and_v16b(4, 0, 1)
    asm.and_v16b(5, 2, 3)
    asm.and_v16b(4, 4, 5)
    asm.dup_2d_elem1(5, 4)
    asm.and_v16b(4, 4, 5)
    asm.fmov_x_d(9, 4)
    asm.cmn_imm(9, 1)  # EQ iff all 32 subpixels == -1 (0xFFFF)
    asm.b_cond("ne", "_r_not_ocean8")

    asm.stur_q(30, 22, 0)  # 16 bytes of ocean RGB
    asm.stur_d(31, 22, 16)  # +8 bytes = 8 output pixels in 2 instructions!
    asm.add_imm(22, 22, 24)
    asm.add_imm(8, 8, 32)
    asm.add_imm(16, 16, 32)
    asm.add_imm(28, 28, 8)
    asm.cmp_imm(28, OUT_W)
    asm.b_cond("lo", "_r_ox_loop")
    asm.b("_r_oy_next")

    # --- Fast-Path B: 8-pixel pure solid-interior land block (eliminates ~90% of land calls!) ---
    asm.label("_r_not_ocean8")
    # Ensure safe 1-subpixel halo around the 16x2 block (not on canvas border)
    asm.cbz(27, "_r_mixed8")
    asm.cmp_imm(27, OUT_H - 1)
    asm.b_cond("eq", "_r_mixed8")
    asm.cbz(28, "_r_mixed8")
    asm.cmp_imm(28, OUT_W - 8)
    asm.b_cond("eq", "_r_mixed8")

    asm.ldrsh(9, 8, 0)  # x9 = f = feat_buf[sy0, sx]
    asm.tbnz(9, 63, "_r_mixed8")  # ocean subpixel at (0,0) -> mixed block
    asm.dup_v8h_gp(6, 9)  # v6.8h = 8x f

    # Verify all 32 subpixels (q0..q3) + row_up (16) + row_dn (16) + 4 side neighbors == f
    asm.eor_v16b(4, 0, 6)
    asm.eor_v16b(5, 1, 6)
    asm.orr_v16b(4, 4, 5)
    asm.eor_v16b(5, 2, 6)
    asm.orr_v16b(4, 4, 5)
    asm.eor_v16b(5, 3, 6)
    asm.orr_v16b(4, 4, 5)

    asm.sub(10, 8, 19)  # p_up = p00 - 6400
    asm.add(11, 16, 19)  # p_dn = p10 + 6400
    asm.ldp_q(0, 1, 10, 0)
    asm.ldp_q(2, 3, 11, 0)
    asm.eor_v16b(5, 0, 6)
    asm.orr_v16b(4, 4, 5)
    asm.eor_v16b(5, 1, 6)
    asm.orr_v16b(4, 4, 5)
    asm.eor_v16b(5, 2, 6)
    asm.orr_v16b(4, 4, 5)
    asm.eor_v16b(5, 3, 6)
    asm.orr_v16b(4, 4, 5)

    asm.dup_2d_elem1(5, 4)
    asm.orr_v16b(4, 4, 5)
    asm.fmov_x_d(12, 4)
    asm.ldursh(13, 8, -2)
    asm.eor_reg(13, 13, 9)
    asm.orr_reg(12, 12, 13)
    asm.ldrsh(13, 8, 32)
    asm.eor_reg(13, 13, 9)
    asm.orr_reg(12, 12, 13)
    asm.ldursh(13, 16, -2)
    asm.eor_reg(13, 13, 9)
    asm.orr_reg(12, 12, 13)
    asm.ldrsh(13, 16, 32)
    asm.eor_reg(13, 13, 9)
    asm.orr_reg(12, 12, 13)
    asm.cbnz(12, "_r_mixed8")

    # Pure solid interior of feature f! Check 1-entry color cache (x21 = last_f -> d27, d28, d29)
    asm.cmp(9, 21)
    asm.b_cond("eq", "_r_solid8_emit")
    asm.mov(21, 9)
    asm.add(10, 26, 9, shift_lsl=5)
    asm.ldr_w(10, 10, 28)  # 0x00RRGGBB
    asm.ubfx(11, 10, 16, 8)  # R
    asm.ubfx(12, 10, 8, 8)  # G
    asm.ubfx(13, 10, 0, 8)  # B
    # Pack 24-bit RGB into 3x 64-bit little-endian words (24 bytes = 8 pixels)
    asm.orr_reg(11, 11, 12, shift_lsl=8)
    asm.orr_reg(11, 11, 13, shift_lsl=16)  # c3 = R | (G<<8) | (B<<16)
    asm.orr_reg(12, 11, 11, shift_lsl=24)
    asm.orr_reg(12, 12, 11, shift_lsl=48)  # w0 = [R,G,B, R,G,B, R,G]
    asm.fmov_d_x(27, 12)
    asm.lsr_imm(12, 11, 16)
    asm.orr_reg(12, 12, 11, shift_lsl=8)
    asm.orr_reg(12, 12, 11, shift_lsl=32)
    asm.orr_reg(12, 12, 11, shift_lsl=56)  # w1 = [B, R,G,B, R,G,B, R]
    asm.fmov_d_x(28, 12)
    asm.lsr_imm(12, 11, 8)
    asm.orr_reg(12, 12, 11, shift_lsl=16)
    asm.orr_reg(12, 12, 11, shift_lsl=40)  # w2 = [G,B, R,G,B, R,G,B]
    asm.fmov_d_x(29, 12)

    asm.label("_r_solid8_emit")
    asm.stur_d(27, 22, 0)
    asm.stur_d(28, 22, 8)
    asm.stur_d(29, 22, 16)
    asm.add_imm(22, 22, 24)
    asm.add_imm(23, 23, 8)  # land_pixels += 8
    asm.add_imm(8, 8, 32)
    asm.add_imm(16, 16, 32)
    asm.add_imm(28, 28, 8)
    asm.cmp_imm(28, OUT_W)
    asm.b_cond("lo", "_r_ox_loop")
    asm.b("_r_oy_next")

    # --- Fast-Path C: Mixed / Border 8-pixel block (pixel-by-pixel for ox .. ox + 7) ---
    asm.label("_r_mixed8")
    asm.label("_r_pix1_loop")
    # 1-pixel ocean check: both 32-bit halfword pairs == 0xFFFFFFFF
    asm.ldr_w(11, 8, 0)
    asm.ldr_w(12, 16, 0)
    asm.and_w(13, 11, 12)
    asm.cmn_w_imm(13, 1)
    asm.b_cond("ne", "_r_pix1_chk_solid")

    asm.movz(9, 15)
    asm.strb_post(9, 22, 1)
    asm.movz(9, 23)
    asm.strb_post(9, 22, 1)
    asm.movz(9, 34)
    asm.strb_post(9, 22, 1)
    asm.b("_r_pix1_next")

    # 1-pixel solid interior check (avoids 4x _eval_subpixel calls on interior pixels in mixed 8-px blocks!)
    asm.label("_r_pix1_chk_solid")
    asm.cmp_w(11, 12)
    asm.b_cond("ne", "_r_pix1_general")
    asm.ldrsh(9, 8, 0)
    asm.tbnz(9, 63, "_r_pix1_general")
    asm.ldrsh(10, 8, 2)
    asm.cmp(9, 10)
    asm.b_cond("ne", "_r_pix1_general")
    asm.cbz(27, "_r_pix1_general")
    asm.cmp_imm(27, OUT_H - 1)
    asm.b_cond("eq", "_r_pix1_general")
    asm.cbz(28, "_r_pix1_general")
    asm.cmp_imm(28, OUT_W - 1)
    asm.b_cond("eq", "_r_pix1_general")

    # Verify all 8 halo neighbors == f (row_up pair, row_dn pair, left/right 4 halfwords)
    asm.sub(10, 8, 19)
    asm.ldr_w(13, 10, 0)
    asm.eor_w(13, 13, 11)
    asm.add(10, 16, 19)
    asm.ldr_w(14, 10, 0)
    asm.eor_w(14, 14, 11)
    asm.orr_w(13, 13, 14)
    asm.ldursh(14, 8, -2)
    asm.eor_reg(14, 14, 9)
    asm.orr_reg(13, 13, 14)
    asm.ldrsh(14, 8, 4)
    asm.eor_reg(14, 14, 9)
    asm.orr_reg(13, 13, 14)
    asm.ldursh(14, 16, -2)
    asm.eor_reg(14, 14, 9)
    asm.orr_reg(13, 13, 14)
    asm.ldrsh(14, 16, 4)
    asm.eor_reg(14, 14, 9)
    asm.orr_reg(13, 13, 14)
    asm.cbnz(13, "_r_pix1_general")

    # Plain interior pixel: emit RGB directly
    asm.add(10, 26, 9, shift_lsl=5)
    asm.ldr_w(10, 10, 28)
    asm.ubfx(11, 10, 16, 8)
    asm.strb_post(11, 22, 1)
    asm.ubfx(12, 10, 8, 8)
    asm.strb_post(12, 22, 1)
    asm.ubfx(13, 10, 0, 8)
    asm.strb_post(13, 22, 1)
    asm.add_imm(23, 23, 1)  # land_pixels++
    asm.b("_r_pix1_next")

    asm.label("_r_pix1_general")
    # Subpixel (0, 0)
    asm.mov(0, 8)
    asm.lsl_imm(1, 28, 1)  # sx = ox * 2
    asm.mov(2, 17)  # sy0
    asm.bl("_eval_subpixel")
    asm.mov(4, 0)
    asm.mov(5, 1)
    asm.mov(6, 2)
    asm.mov(7, 3)

    # Subpixel (1, 0)
    asm.add_imm(0, 8, 2)
    asm.lsl_imm(1, 28, 1)
    asm.add_imm(1, 1, 1)
    asm.mov(2, 17)
    asm.bl("_eval_subpixel")
    asm.add(4, 4, 0)
    asm.add(5, 5, 1)
    asm.add(6, 6, 2)
    asm.orr_reg(7, 7, 3)

    # Subpixel (0, 1)
    asm.mov(0, 16)
    asm.lsl_imm(1, 28, 1)
    asm.add_imm(2, 17, 1)
    asm.bl("_eval_subpixel")
    asm.add(4, 4, 0)
    asm.add(5, 5, 1)
    asm.add(6, 6, 2)
    asm.orr_reg(7, 7, 3)

    # Subpixel (1, 1)
    asm.add_imm(0, 16, 2)
    asm.lsl_imm(1, 28, 1)
    asm.add_imm(1, 1, 1)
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

    # Branchless land/border pixel count increments
    asm.ubfx(9, 7, 0, 1)
    asm.add(23, 23, 9)
    asm.ubfx(9, 7, 1, 1)
    asm.add(24, 24, 9)

    asm.label("_r_pix1_next")
    asm.add_imm(8, 8, 4)
    asm.add_imm(16, 16, 4)
    asm.add_imm(28, 28, 1)
    asm.ubfx(9, 28, 0, 3)  # loop until ox reaches next multiple of 8
    asm.cbnz(9, "_r_pix1_loop")
    asm.cmp_imm(28, OUT_W)
    asm.b_cond("lo", "_r_ox_loop")

    asm.label("_r_oy_next")
    asm.add_imm(27, 27, 1)
    asm.cmp_imm(27, OUT_H)
    asm.b_cond("lo", "_r_oy_loop")

    asm.label("_r_ssaa_done")
    asm.str(23, SP, 64)  # land_pixels
    asm.str(24, SP, 72)  # border_pixels

    # Restore x19, x21..x25, x27, x28
    asm.ldp(19, 21, SP, 128)
    asm.ldp(22, 23, SP, 144)
    asm.ldp(24, 25, SP, 160)
    asm.ldp(27, 28, SP, 176)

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


def _emit_pip_test_feat_subroutine(asm: Arm64Asm) -> None:
    """Leaf subroutine `_pip_test_feat`: 8-wide NEON ray-casting with exact FP64 crossings.

    Inputs:
      x14 = fid (candidate feature index)
      s20 = py (FP32), d21 = (double)px, d22 = (double)py, v24.4s = dup(py)
      x26 = feat_ptr, x27 = ring_ptr, x28 = vert_ptr
    Output:
      x6  = inside (0 or 1)
    Preserves: x0..x5, x12, x16, x17, x19..x28, v19..v31, LR.
    Clobbers:  x6..x11, x13..x15, v0..v18.
    """
    asm.label("_pip_test_feat")
    asm.movz(6, 0)  # inside = 0
    asm.add(9, 26, 14, shift_lsl=5)  # f_rec = feat_ptr + fid * 32
    asm.ldr_w(7, 9, 0)  # r = ring_start
    asm.ldr_w(8, 9, 4)  # ring_count
    asm.cbz(8, "_ptf_done")
    asm.add(8, 7, 8)  # ring_end

    asm.label("_ptf_ring_loop")
    asm.add(9, 27, 7, shift_lsl=4)  # ring_rec = ring_ptr + r * 16
    asm.ldr_w(10, 9, 4)  # vs
    asm.ldr_w(11, 9, 8)  # vc
    asm.cmp_imm(11, 2)
    asm.b_cond("lo", "_ptf_ring_next")

    asm.add(10, 28, 10, shift_lsl=3)  # vptr = vert_ptr + vs * 8
    asm.sub_imm(11, 11, 1)  # edges = vc - 1

    # Load v[0], advance vptr to v[1], seed v18.4s lane 3 with (y0 > py) mask
    asm.ldp_s_post(0, 1, 10, 8)
    asm.dup_v4s_elem0(18, 1)
    asm.fcmgt_4s(18, 18, 24)

    # 8-edge 128-bit NEON SIMD straddle rejection loop (parallel offset ldp_q + uzp2.4s, 1 FP->GP transfer!)
    asm.cmp_imm(11, 8)
    asm.b_cond("lo", "_ptf_tail_prep")
    asm.label("_ptf_e8_loop")
    asm.ldp_q(0, 1, 10, 0)  # (x1,y1,x2,y2), (x3,y3,x4,y4)
    asm.ldp_q(4, 5, 10, 32)  # (x5,y5,x6,y6), (x7,y7,x8,y8)
    asm.add_imm(10, 10, 64)
    asm.uzp2_4s(1, 0, 1)  # v1 = [y1, y2, y3, y4]
    asm.uzp2_4s(5, 4, 5)  # v5 = [y5, y6, y7, y8]
    asm.fcmgt_4s(2, 1, 24)  # v2 = [a1..a4]
    asm.ext_v16b(3, 18, 2, 12)  # v3 = [a0, a1, a2, a3]
    asm.fcmgt_4s(18, 5, 24)  # v18 = [a5..a8] (in-place update for next chunk!)
    asm.ext_v16b(7, 2, 18, 12)  # v7 = [a4, a5, a6, a7]
    asm.eor_v16b(3, 3, 2)  # v3 = straddle[0..3] (preserved for exact bitmask dispatch!)
    asm.eor_v16b(7, 7, 18)  # v7 = straddle[4..7] (preserved for exact bitmask dispatch!)
    asm.orr_v16b(6, 3, 7)  # combine all 8 edge masks into v6
    asm.dup_2d_elem1(2, 6)
    asm.orr_v16b(6, 6, 2)
    asm.fmov_x_d(14, 6)  # single FP->GP transfer
    asm.cbnz(14, "_ptf_e8_slow")

    asm.label("_ptf_e8_next")
    asm.sub_imm(11, 11, 8)
    asm.cmp_imm(11, 8)
    asm.b_cond("hs", "_ptf_e8_loop")
    asm.b("_ptf_tail_prep")

    # Exact bitmask-dispatched FP64 crossing pass: touches ONLY straddling edges (1-2 of 8), zero scalar fcmp_s!
    asm.label("_ptf_e8_slow")
    asm.uzp1_8h(6, 3, 7)  # v6.8h = 8x 16-bit straddle masks (0xFFFF or 0x0000)
    asm.xtn_8b(6, 6)  # d6    = 8x 8-bit straddle masks (byte k = 0xFF iff edge k straddles)
    asm.fmov_x_d(14, 6)  # x14   = 8-byte straddle bitmask
    asm.sub_imm(9, 10, 72)  # x9    = base = &v[chunk_start] (x10 was advanced +64)
    asm.label("_ptf_s8_hit")
    asm.rbit(15, 14)
    asm.clz(15, 15)  # x15 = lowest set bit = 8*k = exact byte offset of edge k from base!
    asm.movz(13, 0xFF)
    asm.lsl_reg(13, 13, 15)
    asm.bic_reg(14, 14, 13)  # clear byte k from mask
    asm.add(15, 9, 15)  # &v[chunk_start + k]
    asm.ldp_s(0, 1, 15, 0)  # x0, y0
    asm.ldp_s(2, 3, 15, 8)  # x1, y1
    asm.fcvt_d_s(4, 0)
    asm.fcvt_d_s(5, 1)
    asm.fcvt_d_s(6, 2)
    asm.fcvt_d_s(7, 3)
    asm.fsub_d(8, 22, 5)
    asm.fsub_d(9, 6, 4)
    asm.fsub_d(10, 7, 5)
    asm.fmul_d(8, 8, 9)
    asm.fdiv_d(8, 8, 10)
    asm.fadd_d(8, 4, 8)
    # Branchless crossing toggle: inside ^= (x_int > qx)
    asm.fcmp_d(8, 21)
    asm.cset(13, "gt")
    asm.eor_reg(6, 6, 13)
    asm.cbnz(14, "_ptf_s8_hit")
    asm.b("_ptf_e8_next")

    # Scalar tail for remaining 0..7 edges
    asm.label("_ptf_tail_prep")
    asm.cbz(11, "_ptf_ring_next")
    asm.sub_imm(9, 10, 8)
    asm.ldp_s(0, 1, 9, 0)  # v[k]
    asm.fcmp_s(1, 20)
    asm.cset(14, "gt")
    asm.label("_ptf_tail_loop")
    asm.ldp_s_post(2, 3, 10, 8)
    asm.fcmp_s(3, 20)
    asm.cset(15, "gt")
    asm.cmp(14, 15)
    asm.b_cond("eq", "_ptf_tail_next")
    asm.fcvt_d_s(4, 0)
    asm.fcvt_d_s(5, 1)
    asm.fcvt_d_s(6, 2)
    asm.fcvt_d_s(7, 3)
    asm.fsub_d(8, 22, 5)
    asm.fsub_d(9, 6, 4)
    asm.fsub_d(10, 7, 5)
    asm.fmul_d(8, 8, 9)
    asm.fdiv_d(8, 8, 10)
    asm.fadd_d(8, 4, 8)
    asm.fcmp_d(8, 21)
    asm.cset(13, "gt")
    asm.eor_reg(6, 6, 13)
    asm.label("_ptf_tail_next")
    asm.fmov_s(0, 2)
    asm.fmov_s(1, 3)
    asm.mov(14, 15)
    asm.subs_imm(11, 11, 1)
    asm.b_cond("ne", "_ptf_tail_loop")

    asm.label("_ptf_ring_next")
    asm.add_imm(7, 7, 1)
    asm.cmp(7, 8)
    asm.b_cond("lo", "_ptf_ring_loop")

    asm.label("_ptf_done")
    asm.ret()


def _emit_pip_mode(asm: Arm64Asm) -> None:
    """Emit `_mode_pip`: 8-feature (2x4-wide) NEON SoA BBox + 8-wide NEON exact ray-casting spatial join.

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

    # Build L1-resident 4-wide SoA BBox array padded to 8-feature (128B) chunks:
    #   64 bytes per 4 features: [min_lon[4], max_lon[4], min_lat[4], max_lat[4]]
    asm.add_imm(22, 23, 7)
    asm.lsr_imm(22, 22, 3)  # x22 = n_blk8 = ceil(n_features / 8)
    asm.lsl_imm(1, 22, 7)  # n_blk8 * 128 bytes
    asm.cmp_imm(1, 128)
    asm.b_cond("hs", "_pip_bbox_sz_ok")
    asm.movz(1, 128)
    asm.label("_pip_bbox_sz_ok")
    emit_mmap_anon(asm, 1, 21)  # x21 = bbox_soa

    asm.ldr_s_lit(10, "c_f32_pinf")
    asm.ldr_s_lit(11, "c_f32_ninf")
    asm.movz(4, 0)  # f = 0
    asm.mov(5, 21)  # dst = bbox_soa
    asm.lsl_imm(6, 22, 1)  # blk4_rem = n_blk8 * 2
    asm.cbz(6, "_pip_pack_done")

    asm.label("_pip_pack_blk")
    asm.movz(7, 0)  # lane = 0..3
    asm.label("_pip_pack_lane")
    asm.add(8, 4, 7)  # fid = f + lane
    asm.cmp(8, 23)
    asm.b_cond("hs", "_pip_pack_pad")
    asm.add(9, 26, 8, shift_lsl=5)  # feat_ptr + fid * 32
    asm.ldr_s(0, 9, 8)  # min_lon
    asm.ldr_s(1, 9, 12)  # max_lon
    asm.ldr_s(2, 9, 16)  # min_lat
    asm.ldr_s(3, 9, 20)  # max_lat
    asm.b("_pip_pack_store")
    asm.label("_pip_pack_pad")
    asm.fmov_s(0, 10)  # +inf
    asm.fmov_s(1, 11)  # -inf
    asm.fmov_s(2, 10)  # +inf
    asm.fmov_s(3, 11)  # -inf
    asm.label("_pip_pack_store")
    asm.add(9, 5, 7, shift_lsl=2)  # dst + lane * 4
    asm.str_s(0, 9, 0)
    asm.str_s(1, 9, 16)
    asm.str_s(2, 9, 32)
    asm.str_s(3, 9, 48)
    asm.add_imm(7, 7, 1)
    asm.cmp_imm(7, 4)
    asm.b_cond("lo", "_pip_pack_lane")
    asm.add_imm(4, 4, 4)
    asm.add_imm(5, 5, 64)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_pip_pack_blk")
    asm.label("_pip_pack_done")

    # Main point loop:
    #   x16 = pts_cur (advances +8 per point)
    #   x17 = out_cur (advances +4 per point)
    #   x0  = pt_rem  (counts down from n_points)
    #   x2  = unmatched (matched derived as n_points - unmatched at end)
    #   x21 = bbox_soa, x22 = n_blk8
    asm.ldr(16, SP, 0)  # pts_cur
    asm.ldr(17, SP, 16)  # out_cur
    asm.ldr(0, SP, 8)  # pt_rem = n_points
    asm.movz(2, 0)  # unmatched = 0

    asm.cbz(0, "_pip_done")

    asm.label("_pip_pt_loop")
    asm.ldp_s_post(19, 20, 16, 8)  # s19 = px, s20 = py
    asm.dup_v4s_elem0(23, 19)  # v23.4s = {px, px, px, px}
    asm.dup_v4s_elem0(24, 20)  # v24.4s = {py, py, py, py}
    asm.fcvt_d_s(21, 19)  # d21 = (double)px
    asm.fcvt_d_s(22, 20)  # d22 = (double)py

    asm.movn(3, 0)  # x3 = best_id = -1
    asm.mov(5, 21)  # x5 = bbox_cur = bbox_soa
    asm.mov(12, 22)  # x12 = blk8_rem = n_blk8
    asm.cbz(12, "_pip_feat_done")

    # 8-feature (2x4-wide) NEON SoA BBox filter: parallel offset loads, 1 FP->GP transfer & 1 branch per 8 features!
    asm.label("_pip_blk_loop")
    asm.ldp_q(0, 1, 5, 0)  # blk A: min_lon[0..3], max_lon[0..3]
    asm.ldp_q(2, 3, 5, 32)  # blk A: min_lat[0..3], max_lat[0..3]
    asm.ldp_q(4, 5, 5, 64)  # blk B: min_lon[4..7], max_lon[4..7]
    asm.ldp_q(6, 7, 5, 96)  # blk B: min_lat[4..7], max_lat[4..7]
    asm.add_imm(5, 5, 128)
    asm.fcmge_4s(0, 23, 0)  # px >= min_lon
    asm.fcmge_4s(1, 1, 23)  # max_lon >= px
    asm.fcmge_4s(2, 24, 2)  # py >= min_lat
    asm.fcmge_4s(3, 3, 24)  # max_lat >= py
    asm.fcmge_4s(4, 23, 4)
    asm.fcmge_4s(5, 5, 23)
    asm.fcmge_4s(6, 24, 6)
    asm.fcmge_4s(7, 7, 24)
    asm.and_v16b(0, 0, 1)
    asm.and_v16b(2, 2, 3)
    asm.and_v16b(4, 4, 5)
    asm.and_v16b(6, 6, 7)
    asm.and_v16b(0, 0, 2)  # v0 = maskA[0..3]
    asm.and_v16b(4, 4, 6)  # v4 = maskB[4..7]

    asm.orr_v16b(1, 0, 4)  # combined 8-feature mask
    asm.dup_2d_elem1(2, 1)
    asm.orr_v16b(1, 1, 2)
    asm.fmov_x_d(11, 1)  # single FP->GP transfer for 8 features!
    asm.cbnz(11, "_pip_blk8_hit")

    asm.label("_pip_blk_next")
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_pip_blk_loop")
    asm.b("_pip_feat_done")

    # At least one of the 8 features passed BBox -> exact 8-wide NEON ray-cast in feature order
    asm.label("_pip_blk8_hit")
    asm.sub(4, 22, 12)
    asm.lsl_imm(4, 4, 3)  # x4 = f_base = (n_blk8 - blk8_rem) * 8
    asm.orr_v16b(25, 4, 4)  # preserve maskB in callee-saved v25
    asm.fmov_x_d(24, 0)  # maskA lanes 0, 1
    asm.umov_x_d1(25, 0)  # maskA lanes 2, 3
    asm.orr_reg(11, 24, 25)
    asm.cbz(11, "_pip_blkB")

    asm.tbz(24, 0, "_pip_lane1")
    asm.mov(14, 4)
    asm.bl("_pip_test_feat")
    asm.cbz(6, "_pip_lane1")
    asm.mov(3, 4)
    asm.b("_pip_feat_done")

    asm.label("_pip_lane1")
    asm.tbz(24, 32, "_pip_lane2")
    asm.add_imm(14, 4, 1)
    asm.bl("_pip_test_feat")
    asm.cbz(6, "_pip_lane2")
    asm.add_imm(3, 4, 1)
    asm.b("_pip_feat_done")

    asm.label("_pip_lane2")
    asm.tbz(25, 0, "_pip_lane3")
    asm.add_imm(14, 4, 2)
    asm.bl("_pip_test_feat")
    asm.cbz(6, "_pip_lane3")
    asm.add_imm(3, 4, 2)
    asm.b("_pip_feat_done")

    asm.label("_pip_lane3")
    asm.tbz(25, 32, "_pip_blkB")
    asm.add_imm(14, 4, 3)
    asm.bl("_pip_test_feat")
    asm.cbz(6, "_pip_blkB")
    asm.add_imm(3, 4, 3)
    asm.b("_pip_feat_done")

    asm.label("_pip_blkB")
    asm.fmov_x_d(24, 25)  # maskB lanes 4, 5 (from v25)
    asm.umov_x_d1(25, 25)  # maskB lanes 6, 7 (from v25)
    asm.orr_reg(11, 24, 25)
    asm.cbz(11, "_pip_blk_next")
    asm.add_imm(4, 4, 4)  # f_base += 4

    asm.tbz(24, 0, "_pip_lane5")
    asm.mov(14, 4)
    asm.bl("_pip_test_feat")
    asm.cbz(6, "_pip_lane5")
    asm.mov(3, 4)
    asm.b("_pip_feat_done")

    asm.label("_pip_lane5")
    asm.tbz(24, 32, "_pip_lane6")
    asm.add_imm(14, 4, 1)
    asm.bl("_pip_test_feat")
    asm.cbz(6, "_pip_lane6")
    asm.add_imm(3, 4, 1)
    asm.b("_pip_feat_done")

    asm.label("_pip_lane6")
    asm.tbz(25, 0, "_pip_lane7")
    asm.add_imm(14, 4, 2)
    asm.bl("_pip_test_feat")
    asm.cbz(6, "_pip_lane7")
    asm.add_imm(3, 4, 2)
    asm.b("_pip_feat_done")

    asm.label("_pip_lane7")
    asm.tbz(25, 32, "_pip_blk_next")
    asm.add_imm(14, 4, 3)
    asm.bl("_pip_test_feat")
    asm.cbz(6, "_pip_blk_next")
    asm.add_imm(3, 4, 3)

    # Branchless unmatched count (eliminates 45/55 random branch mispredict across 100k GPS points!)
    asm.label("_pip_feat_done")
    asm.str_w_post(3, 17, 4)  # out_ids[i] = (int32_t)best_id
    asm.lsr_imm(9, 3, 63)  # 1 iff best_id == -1 else 0
    asm.add(2, 2, 9)  # unmatched += (best_id < 0)
    asm.subs_imm(0, 0, 1)
    asm.b_cond("ne", "_pip_pt_loop")

    asm.label("_pip_done")
    asm.ldr(1, SP, 8)  # n_points
    asm.sub(1, 1, 2)  # matched = n_points - unmatched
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
    _emit_pip_test_feat_subroutine(asm)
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
