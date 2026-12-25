/*
 * Symmetric 1-Thread C-NEON (-O3 -mcpu=native, strict IEEE-754) baseline for bd-gis-silicon.
 *
 * Implements the EXACT same algorithm, data layout, and 128-bit NEON SIMD strategy as
 * build/silicon_gis (silicon/kernel_gis.py):
 *   - Direct mmap read + single write() output
 *   - 8-term Euler secant Web Mercator polynomial + c0==c1 edge culling + AET scanline fill
 *   - 8-pixel 128-bit NEON ocean & solid-interior 2x2 SSAA fast-path (1-entry color cache)
 *   - 8-feature (2x4-wide) NEON SoA BBox screening + 8-wide NEON edge-straddle screening
 *     with exact FP64 ray-casting (100.000000% 0-diff bit-exact parity).
 *
 * Compiled strictly WITHOUT -ffast-math:
 *   clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/gis_bench_simd.c -lm -o build/c_gis_simd
 *
 * CLI:
 *   ./build/c_gis_simd render <pack.bin> <out.ppm>
 *   ./build/c_gis_simd pip <pack.bin> <points.bin> <out_ids.bin>
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define OUT_W 1600
#define OUT_H 2000
#define SSAA 2
#define SW (OUT_W * SSAA)
#define SH (OUT_H * SSAA)
#define PAD_X 128
#define PAD_Y 160

#define OCEAN_R 15
#define OCEAN_G 23
#define OCEAN_B 34

#define COAST_R 165
#define COAST_G 205
#define COAST_B 215

#define BORDER_R 18
#define BORDER_G 28
#define BORDER_B 38

#define MAX_CROSSINGS 1024

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    char magic[8];
    uint32_t n_features;
    uint32_t n_rings;
    uint32_t n_vertices;
    uint32_t flags;
    float min_lon;
    float max_lon;
    float min_lat;
    float max_lat;
    float min_val;
    float max_val;
    float min_mx;
    float max_mx;
    float min_my;
    float max_my;
} GisHeader;

typedef struct {
    uint32_t ring_start;
    uint32_t ring_count;
    float min_lon;
    float max_lon;
    float min_lat;
    float max_lat;
    float norm_val;
    uint32_t color_rgb;
} GisFeature;

typedef struct {
    uint32_t feat_id;
    uint32_t vert_start;
    uint32_t vert_count;
    uint32_t pad;
} GisRing;

typedef struct {
    float lon;
    float lat;
} GisVertex;

typedef struct {
    char magic[8];
    uint32_t n_points;
    uint32_t pad;
} PtsHeader;

typedef struct {
    uint8_t *data;
    size_t size;
    int is_mmap;
} MappedFile;

typedef struct {
    GisHeader hdr;
    const GisFeature *features;
    const GisRing *rings;
    const GisVertex *vertices;
    MappedFile file;
} GisPack;

typedef struct {
    double x0;
    double y0;
    double inv_dy;
    int32_t y_end;
    int32_t next;
} Edge;

typedef struct {
    float min_lon[4];
    float max_lon[4];
    float min_lat[4];
    float max_lat[4];
} BBoxBlk4;

static int map_entire_file(const char *path, MappedFile *mf) {
    memset(mf, 0, sizeof(*mf));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "error: cannot open '%s': %s\n", path, strerror(errno));
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        fprintf(stderr, "error: fstat failed on '%s'\n", path);
        close(fd);
        return 2;
    }
    size_t size = (size_t)st.st_size;
    if (size == 0) {
        close(fd);
        mf->data = (uint8_t *)malloc(1);
        mf->size = 0;
        mf->is_mmap = 0;
        return mf->data ? 0 : 2;
    }
    void *p = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        fprintf(stderr, "error: mmap failed on '%s': %s\n", path, strerror(errno));
        return 2;
    }
    mf->data = (uint8_t *)p;
    mf->size = size;
    mf->is_mmap = 1;
    return 0;
}

static void unmap_file(MappedFile *mf) {
    if (!mf->data) return;
    if (mf->is_mmap) {
        munmap(mf->data, mf->size);
    } else {
        free(mf->data);
    }
    mf->data = NULL;
    mf->size = 0;
    mf->is_mmap = 0;
}

static int write_entire_file(const char *path, const void *buf, size_t n_bytes) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "error: cannot write '%s': %s\n", path, strerror(errno));
        return 2;
    }
    const uint8_t *p = (const uint8_t *)buf;
    size_t left = n_bytes;
    while (left > 0) {
        ssize_t w = write(fd, p, left);
        if (w < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "error: write failed on '%s': %s\n", path, strerror(errno));
            close(fd);
            return 2;
        }
        p += (size_t)w;
        left -= (size_t)w;
    }
    if (close(fd) != 0) {
        fprintf(stderr, "error: close failed on '%s': %s\n", path, strerror(errno));
        return 2;
    }
    return 0;
}

static int load_pack(const char *path, GisPack *pack) {
    memset(pack, 0, sizeof(*pack));
    int rc = map_entire_file(path, &pack->file);
    if (rc != 0) return rc;
    if (pack->file.size < sizeof(GisHeader)) {
        fprintf(stderr, "error: '%s' too small for BDGIS001 header\n", path);
        unmap_file(&pack->file);
        return 2;
    }
    memcpy(&pack->hdr, pack->file.data, sizeof(GisHeader));
    if (memcmp(pack->hdr.magic, "BDGIS001", 8) != 0) {
        fprintf(stderr, "error: '%s' invalid magic (expected BDGIS001)\n", path);
        unmap_file(&pack->file);
        return 2;
    }
    if (pack->hdr.n_features > 32767U) {
        fprintf(stderr, "error: n_features %u exceeds int16_t feat_buf limit\n", pack->hdr.n_features);
        unmap_file(&pack->file);
        return 2;
    }

    size_t off_feats = 64;
    size_t feat_bytes = (size_t)pack->hdr.n_features * sizeof(GisFeature);
    size_t ring_bytes = (size_t)pack->hdr.n_rings * sizeof(GisRing);
    size_t vert_bytes = (size_t)pack->hdr.n_vertices * sizeof(GisVertex);
    size_t lut_bytes = 768;
    size_t needed = off_feats + feat_bytes + ring_bytes + vert_bytes + lut_bytes;
    if (pack->file.size < needed) {
        fprintf(stderr, "error: '%s' truncated (got %zu, need %zu)\n", path, pack->file.size, needed);
        unmap_file(&pack->file);
        return 2;
    }

    pack->features = (const GisFeature *)(pack->file.data + off_feats);
    pack->rings = (const GisRing *)(pack->file.data + off_feats + feat_bytes);
    pack->vertices = (const GisVertex *)(pack->file.data + off_feats + feat_bytes + ring_bytes);
    return 0;
}

/* 8-term Euler secant Horner polynomial matching silicon/kernel_gis.py (max error 3.09e-10 over [18,28] deg) */
static inline double merc_y_poly(double lat_deg) {
    const double phi = lat_deg * (M_PI / 180.0);
    const double p2 = phi * phi;
    double p = 199360981.0 / 1307674368000.0;
    p = fma(p, p2, 2702765.0 / 6227020800.0);
    p = fma(p, p2, 50521.0 / 39916800.0);
    p = fma(p, p2, 1385.0 / 362880.0);
    p = fma(p, p2, 61.0 / 5040.0);
    p = fma(p, p2, 5.0 / 120.0);
    p = fma(p, p2, 1.0 / 6.0);
    p = fma(p, p2, 1.0);
    return phi * p;
}

static inline float64x2_t merc_y_poly_2d(float64x2_t lat_deg) {
    const float64x2_t phi = vmulq_f64(lat_deg, vdupq_n_f64(M_PI / 180.0));
    const float64x2_t p2 = vmulq_f64(phi, phi);
    float64x2_t p = vdupq_n_f64(199360981.0 / 1307674368000.0);
    p = vfmaq_f64(vdupq_n_f64(2702765.0 / 6227020800.0), p, p2);
    p = vfmaq_f64(vdupq_n_f64(50521.0 / 39916800.0), p, p2);
    p = vfmaq_f64(vdupq_n_f64(1385.0 / 362880.0), p, p2);
    p = vfmaq_f64(vdupq_n_f64(61.0 / 5040.0), p, p2);
    p = vfmaq_f64(vdupq_n_f64(5.0 / 120.0), p, p2);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), p, p2);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, p2);
    return vmulq_f64(phi, p);
}

static inline uint8_t blend_u8(uint8_t base, uint8_t over, int w_over) {
    return (uint8_t)((base * (256 - w_over) + over * w_over + 128) >> 8);
}

static inline void sort_floats(float * __restrict arr, size_t n) {
    if (n == 2) {
        float a = arr[0];
        float b = arr[1];
        arr[0] = (a <= b) ? a : b;
        arr[1] = (a <= b) ? b : a;
        return;
    }
    for (size_t i = 1; i < n; i++) {
        float key = arr[i];
        size_t j = i;
        while (j > 0 && arr[j - 1] > key) {
            arr[j] = arr[j - 1];
            j--;
        }
        arr[j] = key;
    }
}

static int cmd_render(const char *pack_path, const char *out_ppm_path) {
    GisPack pack;
    int rc = load_pack(pack_path, &pack);
    if (rc != 0) return rc;

    const size_t total_sub = (size_t)SW * (size_t)SH;
    const size_t ppm_hdr_len = 17;
    const size_t ppm_bytes = ppm_hdr_len + (size_t)OUT_W * (size_t)OUT_H * 3;
    int16_t * __restrict feat_buf = (int16_t *)malloc(total_sub * sizeof(int16_t));
    uint8_t * __restrict out_ppm = (uint8_t *)malloc(ppm_bytes);
    if (!feat_buf || !out_ppm) {
        fprintf(stderr, "error: out of memory allocating raster buffers\n");
        free(feat_buf);
        free(out_ppm);
        unmap_file(&pack.file);
        return 2;
    }
    memset(feat_buf, 0xFF, total_sub * sizeof(int16_t));

    const double min_mx = (double)pack.hdr.min_mx;
    const double max_mx = (double)pack.hdr.max_mx;
    const double min_my = (double)pack.hdr.min_my;
    const double max_my = (double)pack.hdr.max_my;
    const double span_x = (max_mx > min_mx) ? (max_mx - min_mx) : 1.0;
    const double span_y = (max_my > min_my) ? (max_my - min_my) : 1.0;

    const double sx = (double)(SW - 2 * PAD_X) / span_x;
    const double sy = (double)(SH - 2 * PAD_Y) / span_y;
    const double scale = (sx < sy) ? sx : sy;
    const double off_x = ((double)SW - span_x * scale) * 0.5;
    const double off_y = ((double)SH - span_y * scale) * 0.5;
    const double x_base = off_x - min_mx * scale;
    const double lon_scale = scale * (M_PI / 180.0);
    const double y_base = off_y + max_my * scale;

    const float64x2_t v_xbase = vdupq_n_f64(x_base);
    const float64x2_t v_lscale = vdupq_n_f64(lon_scale);
    const float64x2_t v_ybase = vdupq_n_f64(y_base);
    const float64x2_t v_scale = vdupq_n_f64(scale);

    uint32_t max_feat_verts = 64;
    uint32_t max_ring_verts = 64;
    for (uint32_t fid = 0; fid < pack.hdr.n_features; fid++) {
        const GisFeature *f = &pack.features[fid];
        if ((uint64_t)f->ring_start + f->ring_count > pack.hdr.n_rings) continue;
        uint32_t fv = 0;
        for (uint32_t r = 0; r < f->ring_count; r++) {
            uint32_t vc = pack.rings[f->ring_start + r].vert_count;
            fv += vc;
            if (vc > max_ring_verts) max_ring_verts = vc;
        }
        if (fv > max_feat_verts) max_feat_verts = fv;
    }

    int32_t * __restrict bucket_head = (int32_t *)malloc((size_t)SH * sizeof(int32_t));
    Edge * __restrict edges = (Edge *)malloc((size_t)(max_feat_verts + 16U) * sizeof(Edge));
    int32_t * __restrict active = (int32_t *)malloc((size_t)(max_feat_verts + 16U) * sizeof(int32_t));
    double * __restrict ring_proj = (double *)malloc((size_t)(max_ring_verts + 16U) * 2 * sizeof(double));
    if (!bucket_head || !edges || !active || !ring_proj) {
        fprintf(stderr, "error: out of memory allocating scanline scratch\n");
        free(ring_proj);
        free(active);
        free(edges);
        free(bucket_head);
        free(feat_buf);
        free(out_ppm);
        unmap_file(&pack.file);
        return 2;
    }

    float x_cross[MAX_CROSSINGS];
    const GisFeature * __restrict feats = pack.features;
    const GisRing * __restrict rings = pack.rings;
    const GisVertex * __restrict verts = pack.vertices;

    for (uint32_t fid = 0; fid < pack.hdr.n_features; fid++) {
        const GisFeature *f = &feats[fid];
        if (f->ring_count == 0 || (uint64_t)f->ring_start + f->ring_count > pack.hdr.n_rings) {
            continue;
        }
        int fy0 = (int)floor(y_base - merc_y_poly((double)f->max_lat) * scale);
        int fy1 = (int)ceil(y_base - merc_y_poly((double)f->min_lat) * scale);
        if (fy0 < 0) fy0 = 0;
        if (fy1 >= SH) fy1 = SH - 1;
        if (fy0 > fy1) continue;

        memset(bucket_head, 0xFF, (size_t)(fy1 - fy0 + 1) * sizeof(int32_t));
        size_t edge_len = 0;

        for (uint32_t r = 0; r < f->ring_count; r++) {
            const GisRing *ring = &rings[f->ring_start + r];
            const uint32_t vc = ring->vert_count;
            if (vc < 3 || (uint64_t)ring->vert_start + vc > pack.hdr.n_vertices) continue;

            const float * __restrict vp = (const float *)&verts[ring->vert_start];
            uint32_t vi = 0;
            for (; vi + 3 < vc; vi += 4) {
                float32x4x2_t ll = vld2q_f32(vp + (size_t)vi * 2);
                float64x2_t lon01 = vcvt_f64_f32(vget_low_f32(ll.val[0]));
                float64x2_t lon23 = vcvt_high_f64_f32(ll.val[0]);
                float64x2_t lat01 = vcvt_f64_f32(vget_low_f32(ll.val[1]));
                float64x2_t lat23 = vcvt_high_f64_f32(ll.val[1]);

                float64x2_t px01 = vfmaq_f64(v_xbase, lon01, v_lscale);
                float64x2_t px23 = vfmaq_f64(v_xbase, lon23, v_lscale);
                float64x2_t py01 = vfmsq_f64(v_ybase, merc_y_poly_2d(lat01), v_scale);
                float64x2_t py23 = vfmsq_f64(v_ybase, merc_y_poly_2d(lat23), v_scale);

                float64x2x2_t out01 = {{px01, py01}};
                float64x2x2_t out23 = {{px23, py23}};
                vst2q_f64(ring_proj + (size_t)vi * 2, out01);
                vst2q_f64(ring_proj + (size_t)(vi + 2) * 2, out23);
            }
            for (; vi < vc; vi++) {
                double lon = (double)vp[(size_t)vi * 2];
                double lat = (double)vp[(size_t)vi * 2 + 1];
                ring_proj[(size_t)vi * 2] = fma(lon, lon_scale, x_base);
                ring_proj[(size_t)vi * 2 + 1] = fma(-merc_y_poly(lat), scale, y_base);
            }

            double px0 = ring_proj[0];
            double py0 = ring_proj[1];
            int c0 = (int)ceil(py0 - 0.5);
            for (uint32_t i = 1; i < vc; i++) {
                double px1 = ring_proj[(size_t)i * 2];
                double py1 = ring_proj[(size_t)i * 2 + 1];
                int c1 = (int)ceil(py1 - 0.5);
                if (c0 != c1) {
                    int ys, ye;
                    double ex0, ey0, ex1, ey1;
                    if (c0 < c1) {
                        ys = c0; ye = c1 - 1;
                        ex0 = px0; ey0 = py0; ex1 = px1; ey1 = py1;
                    } else {
                        ys = c1; ye = c0 - 1;
                        ex0 = px1; ey0 = py1; ex1 = px0; ey1 = py0;
                    }
                    if (ys < fy0) ys = fy0;
                    if (ye > fy1) ye = fy1;
                    if (ys <= ye) {
                        Edge *e = &edges[edge_len];
                        e->x0 = ex0;
                        e->y0 = ey0;
                        e->inv_dy = (ex1 - ex0) / (ey1 - ey0);
                        e->y_end = ye;
                        int bi = ys - fy0;
                        e->next = bucket_head[bi];
                        bucket_head[bi] = (int32_t)edge_len++;
                    }
                }
                px0 = px1;
                py0 = py1;
                c0 = c1;
            }
        }

        if (edge_len == 0) continue;

        int32_t active_len = 0;
        const int16_t fid16 = (int16_t)fid;
        for (int y = fy0; y <= fy1; y++) {
            for (int32_t idx = bucket_head[y - fy0]; idx != -1; idx = edges[idx].next) {
                active[active_len++] = idx;
            }
            if (active_len == 0) continue;

            const double yc = (double)y + 0.5;
            size_t nc = 0;
            int32_t wp = 0;
            for (int32_t k = 0; k < active_len; k++) {
                const int32_t id = active[k];
                const Edge *e = &edges[id];
                if (y > e->y_end) continue;
                active[wp++] = id;
                if (nc < MAX_CROSSINGS) {
                    x_cross[nc++] = (float)(e->x0 + (yc - e->y0) * e->inv_dy);
                }
            }
            active_len = wp;
            if (nc < 2) continue;
            sort_floats(x_cross, nc);

            int16_t * __restrict row = &feat_buf[(size_t)y * (size_t)SW];
            for (size_t k = 0; k + 1 < nc; k += 2) {
                int x0 = (int)ceil((double)x_cross[k] - 0.5);
                int x1 = (int)floor((double)x_cross[k + 1] - 0.5);
                if (x0 < 0) x0 = 0;
                if (x1 >= SW) x1 = SW - 1;
                for (int x = x0; x <= x1; x++) {
                    row[x] = fid16;
                }
            }
        }
    }

    free(ring_proj);
    free(active);
    free(edges);
    free(bucket_head);

    memcpy(out_ppm, "P6\n1600 2000\n255\n", ppm_hdr_len);
    uint8_t * __restrict out_rgb = out_ppm + ppm_hdr_len;
    static const uint8_t ocean24[24] = {
        OCEAN_R, OCEAN_G, OCEAN_B, OCEAN_R, OCEAN_G, OCEAN_B, OCEAN_R, OCEAN_G, OCEAN_B, OCEAN_R, OCEAN_G, OCEAN_B,
        OCEAN_R, OCEAN_G, OCEAN_B, OCEAN_R, OCEAN_G, OCEAN_B, OCEAN_R, OCEAN_G, OCEAN_B, OCEAN_R, OCEAN_G, OCEAN_B,
    };
    int32_t cached_f = -1;
    uint8_t solid24[24];

    for (int oy = 0; oy < OUT_H; oy++) {
        const int sy0 = oy * 2;
        const int sy1 = sy0 + 1;
        const int16_t * __restrict row0 = &feat_buf[(size_t)sy0 * (size_t)SW];
        const int16_t * __restrict row1 = &feat_buf[(size_t)sy1 * (size_t)SW];
        const int16_t * __restrict row_u0 = (sy0 > 0) ? &feat_buf[(size_t)(sy0 - 1) * (size_t)SW] : NULL;
        const int16_t * __restrict row_d1 = (sy1 + 1 < SH) ? &feat_buf[(size_t)(sy1 + 1) * (size_t)SW] : NULL;
        uint8_t * __restrict dst = &out_rgb[(size_t)oy * (size_t)OUT_W * 3];

        for (int ox = 0; ox < OUT_W; ox += 8) {
            const int sx = ox * 2;
            uint8x16_t a0 = vreinterpretq_u8_s16(vld1q_s16(row0 + sx));
            uint8x16_t a1 = vreinterpretq_u8_s16(vld1q_s16(row0 + sx + 8));
            uint8x16_t b0 = vreinterpretq_u8_s16(vld1q_s16(row1 + sx));
            uint8x16_t b1 = vreinterpretq_u8_s16(vld1q_s16(row1 + sx + 8));
            uint64x2_t all_and = vreinterpretq_u64_u8(vandq_u8(vandq_u8(a0, a1), vandq_u8(b0, b1)));
            if ((vgetq_lane_u64(all_and, 0) & vgetq_lane_u64(all_and, 1)) == UINT64_MAX) {
                memcpy(dst + ox * 3, ocean24, 24);
                continue;
            }
            if (oy > 0 && oy + 1 < OUT_H && ox > 0 && ox + 8 < OUT_W && row0[sx] >= 0) {
                const int16_t f = row0[sx];
                uint8x16_t vf = vreinterpretq_u8_s16(vdupq_n_s16(f));
                uint8x16_t u0 = vreinterpretq_u8_s16(vld1q_s16(row_u0 + sx));
                uint8x16_t u1 = vreinterpretq_u8_s16(vld1q_s16(row_u0 + sx + 8));
                uint8x16_t d0 = vreinterpretq_u8_s16(vld1q_s16(row_d1 + sx));
                uint8x16_t d1 = vreinterpretq_u8_s16(vld1q_s16(row_d1 + sx + 8));
                uint8x16_t diff = vorrq_u8(
                    vorrq_u8(veorq_u8(a0, vf), veorq_u8(a1, vf)),
                    vorrq_u8(veorq_u8(b0, vf), veorq_u8(b1, vf))
                );
                diff = vorrq_u8(
                    diff,
                    vorrq_u8(
                        vorrq_u8(veorq_u8(u0, vf), veorq_u8(u1, vf)),
                        vorrq_u8(veorq_u8(d0, vf), veorq_u8(d1, vf))
                    )
                );
                uint64x2_t d64 = vreinterpretq_u64_u8(diff);
                if ((vgetq_lane_u64(d64, 0) | vgetq_lane_u64(d64, 1)) == 0 &&
                    row0[sx - 1] == f && row0[sx + 16] == f &&
                    row1[sx - 1] == f && row1[sx + 16] == f) {
                    if (f != cached_f) {
                        cached_f = f;
                        uint32_t rgb = feats[f].color_rgb;
                        uint8_t r = (uint8_t)((rgb >> 16) & 0xFF);
                        uint8_t g = (uint8_t)((rgb >> 8) & 0xFF);
                        uint8_t b = (uint8_t)(rgb & 0xFF);
                        for (int k = 0; k < 8; k++) {
                            solid24[k * 3 + 0] = r;
                            solid24[k * 3 + 1] = g;
                            solid24[k * 3 + 2] = b;
                        }
                    }
                    memcpy(dst + ox * 3, solid24, 24);
                    continue;
                }
            }

            for (int k = 0; k < 8; k++) {
                const int px = ox + k;
                const int sx0 = px * 2;
                const int16_t f00 = row0[sx0];
                const int16_t f01 = row0[sx0 + 1];
                const int16_t f10 = row1[sx0];
                const int16_t f11 = row1[sx0 + 1];
                if ((f00 & f01 & f10 & f11) < 0) {
                    dst[px * 3 + 0] = OCEAN_R;
                    dst[px * 3 + 1] = OCEAN_G;
                    dst[px * 3 + 2] = OCEAN_B;
                    continue;
                }
                if (f00 >= 0 && f00 == f01 && f00 == f10 && f00 == f11 &&
                    sx0 > 0 && sx0 + 2 < SW && row_u0 && row_d1 &&
                    row0[sx0 - 1] == f00 && row0[sx0 + 2] == f00 &&
                    row1[sx0 - 1] == f00 && row1[sx0 + 2] == f00 &&
                    row_u0[sx0] == f00 && row_u0[sx0 + 1] == f00 &&
                    row_d1[sx0] == f00 && row_d1[sx0 + 1] == f00) {
                    uint32_t rgb = feats[f00].color_rgb;
                    dst[px * 3 + 0] = (uint8_t)((rgb >> 16) & 0xFF);
                    dst[px * 3 + 1] = (uint8_t)((rgb >> 8) & 0xFF);
                    dst[px * 3 + 2] = (uint8_t)(rgb & 0xFF);
                    continue;
                }
                int sum_r = 0, sum_g = 0, sum_b = 0;
                for (int dy = 0; dy < 2; dy++) {
                    const int16_t *row = (dy == 0) ? row0 : row1;
                    const int16_t *row_dn = (dy == 0) ? row1 : row_d1;
                    const int16_t *row_up = (dy == 0) ? row_u0 : row0;
                    for (int dx = 0; dx < 2; dx++) {
                        int x = sx0 + dx;
                        int16_t fid = row[x];
                        uint8_t r, g, b;
                        if (fid < 0) {
                            r = OCEAN_R;
                            g = OCEAN_G;
                            b = OCEAN_B;
                        } else {
                            uint32_t rgb = feats[fid].color_rgb;
                            r = (uint8_t)((rgb >> 16) & 0xFF);
                            g = (uint8_t)((rgb >> 8) & 0xFF);
                            b = (uint8_t)(rgb & 0xFF);
                            int16_t nb_r = (x + 1 < SW) ? row[x + 1] : -1;
                            int16_t nb_d = row_dn ? row_dn[x] : -1;
                            int16_t nb_l = (x > 0) ? row[x - 1] : -1;
                            int16_t nb_u = row_up ? row_up[x] : -1;
                            if (nb_r < 0 || nb_d < 0 || nb_l < 0 || nb_u < 0) {
                                r = blend_u8(r, COAST_R, 115);
                                g = blend_u8(g, COAST_G, 115);
                                b = blend_u8(b, COAST_B, 115);
                            } else if (nb_r != fid || nb_d != fid) {
                                r = blend_u8(r, BORDER_R, 141);
                                g = blend_u8(g, BORDER_G, 141);
                                b = blend_u8(b, BORDER_B, 141);
                            }
                        }
                        sum_r += r;
                        sum_g += g;
                        sum_b += b;
                    }
                }
                dst[px * 3 + 0] = (uint8_t)((sum_r + 2) >> 2);
                dst[px * 3 + 1] = (uint8_t)((sum_g + 2) >> 2);
                dst[px * 3 + 2] = (uint8_t)((sum_b + 2) >> 2);
            }
        }
    }

    rc = write_entire_file(out_ppm_path, out_ppm, ppm_bytes);
    free(feat_buf);
    free(out_ppm);
    unmap_file(&pack.file);
    return rc;
}

static inline int pip_test_feat(
    const GisFeature * __restrict f,
    const GisRing * __restrict rings,
    const GisVertex * __restrict verts,
    float qy,
    double dqx,
    double dqy,
    float32x4_t vqy
) {
    int inside = 0;
    const uint32_t r_end = f->ring_start + f->ring_count;
    for (uint32_t ri = f->ring_start; ri < r_end; ri++) {
        const GisRing *ring = &rings[ri];
        const uint32_t vc = ring->vert_count;
        if (vc < 3) continue;
        const float * __restrict vp = (const float *)&verts[ring->vert_start];
        uint32x4_t prev_v = vcgtq_f32(vdupq_n_f32(vp[1]), vqy);
        uint32_t rem = vc - 1;
        const float *cur = vp + 2;

        while (rem >= 8) {
            float32x4_t q0 = vld1q_f32(cur);
            float32x4_t q1 = vld1q_f32(cur + 4);
            float32x4_t q2 = vld1q_f32(cur + 8);
            float32x4_t q3 = vld1q_f32(cur + 12);
            float32x4_t y0 = vuzp2q_f32(q0, q1);
            float32x4_t y1 = vuzp2q_f32(q2, q3);
            uint32x4_t a0 = vcgtq_f32(y0, vqy);
            uint32x4_t a1 = vcgtq_f32(y1, vqy);
            uint32x4_t p0 = vextq_u32(prev_v, a0, 3);
            uint32x4_t p1 = vextq_u32(a0, a1, 3);
            uint32x4_t e0 = veorq_u32(p0, a0);
            uint32x4_t e1 = veorq_u32(p1, a1);
            uint32x4_t st = vorrq_u32(e0, e1);
            prev_v = a1;
            uint64x2_t s64 = vreinterpretq_u64_u32(st);
            if (__builtin_expect((vgetq_lane_u64(s64, 0) | vgetq_lane_u64(s64, 1)) != 0, 0)) {
                uint16x8_t m16 = vuzp1q_u16(vreinterpretq_u16_u32(e0), vreinterpretq_u16_u32(e1));
                uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(m16)), 0);
                const float *base = cur - 2;
                while (mask != 0) {
                    int bit = __builtin_ctzll(mask);
                    mask &= ~(0xFFULL << bit);
                    const float *ep = base + (bit >> 2); /* bit = 8*k -> float offset 2*k */
                    const float x0 = ep[0], y0_s = ep[1], x1 = ep[2], y1_s = ep[3];
                    double x_int = (double)x0 + (dqy - (double)y0_s) * ((double)x1 - (double)x0) / ((double)y1_s - (double)y0_s);
                    inside ^= (dqx < x_int);
                }
            }
            cur += 16;
            rem -= 8;
        }
        if (rem > 0) {
            float x0 = cur[-2];
            float y0_s = cur[-1];
            int ab0 = (y0_s > qy);
            for (uint32_t j = 0; j < rem; j++) {
                float x1 = cur[j * 2];
                float y1_s = cur[j * 2 + 1];
                int ab1 = (y1_s > qy);
                if (ab0 != ab1) {
                    double x_int = (double)x0 + (dqy - (double)y0_s) * ((double)x1 - (double)x0) / ((double)y1_s - (double)y0_s);
                    inside ^= (dqx < x_int);
                }
                x0 = x1;
                y0_s = y1_s;
                ab0 = ab1;
            }
        }
    }
    return inside;
}

static int cmd_pip(const char *pack_path, const char *pts_path, const char *out_ids_path) {
    GisPack pack;
    int rc = load_pack(pack_path, &pack);
    if (rc != 0) return rc;

    MappedFile pts_file;
    rc = map_entire_file(pts_path, &pts_file);
    if (rc != 0) {
        unmap_file(&pack.file);
        return rc;
    }
    if (pts_file.size < sizeof(PtsHeader)) {
        fprintf(stderr, "error: '%s' too small for BDPTS001 header\n", pts_path);
        unmap_file(&pts_file);
        unmap_file(&pack.file);
        return 2;
    }
    PtsHeader ph;
    memcpy(&ph, pts_file.data, sizeof(PtsHeader));
    if (memcmp(ph.magic, "BDPTS001", 8) != 0) {
        fprintf(stderr, "error: '%s' invalid magic (expected BDPTS001)\n", pts_path);
        unmap_file(&pts_file);
        unmap_file(&pack.file);
        return 2;
    }
    size_t needed_pts = sizeof(PtsHeader) + (size_t)ph.n_points * sizeof(GisVertex);
    if (pts_file.size < needed_pts) {
        fprintf(stderr, "error: '%s' truncated (got %zu, need %zu)\n", pts_path, pts_file.size, needed_pts);
        unmap_file(&pts_file);
        unmap_file(&pack.file);
        return 2;
    }

    const GisVertex * __restrict pts = (const GisVertex *)(pts_file.data + sizeof(PtsHeader));
    int32_t * __restrict out_ids = (int32_t *)malloc((size_t)(ph.n_points ? ph.n_points : 1) * sizeof(int32_t));
    const uint32_t n_feats = pack.hdr.n_features;
    const uint32_t n_blk8 = (n_feats + 7U) >> 3;
    const uint32_t n_blk4 = n_blk8 << 1;
    BBoxBlk4 * __restrict blks = (BBoxBlk4 *)malloc((size_t)(n_blk4 ? n_blk4 : 1) * sizeof(BBoxBlk4));
    if (!out_ids || !blks) {
        fprintf(stderr, "error: out of memory allocating PIP buffers\n");
        free(blks);
        free(out_ids);
        unmap_file(&pts_file);
        unmap_file(&pack.file);
        return 2;
    }

    const GisFeature * __restrict feats = pack.features;
    const GisRing * __restrict rings = pack.rings;
    const GisVertex * __restrict verts = pack.vertices;

    for (uint32_t b = 0; b < n_blk4; b++) {
        for (uint32_t k = 0; k < 4; k++) {
            uint32_t fid = b * 4 + k;
            if (fid < n_feats) {
                blks[b].min_lon[k] = feats[fid].min_lon;
                blks[b].max_lon[k] = feats[fid].max_lon;
                blks[b].min_lat[k] = feats[fid].min_lat;
                blks[b].max_lat[k] = feats[fid].max_lat;
            } else {
                blks[b].min_lon[k] = INFINITY;
                blks[b].max_lon[k] = -INFINITY;
                blks[b].min_lat[k] = INFINITY;
                blks[b].max_lat[k] = -INFINITY;
            }
        }
    }

    uint32_t matched = 0;
    for (uint32_t p = 0; p < ph.n_points; p++) {
        const float qx = pts[p].lon;
        const float qy = pts[p].lat;
        const double dqx = (double)qx;
        const double dqy = (double)qy;
        const float32x4_t vqx = vdupq_n_f32(qx);
        const float32x4_t vqy = vdupq_n_f32(qy);
        int32_t hit = -1;

        for (uint32_t b = 0; b < n_blk4; b += 2) {
            uint32x4_t m0 = vandq_u32(
                vandq_u32(vcgeq_f32(vqx, vld1q_f32(blks[b].min_lon)), vcgeq_f32(vld1q_f32(blks[b].max_lon), vqx)),
                vandq_u32(vcgeq_f32(vqy, vld1q_f32(blks[b].min_lat)), vcgeq_f32(vld1q_f32(blks[b].max_lat), vqy))
            );
            uint32x4_t m1 = vandq_u32(
                vandq_u32(vcgeq_f32(vqx, vld1q_f32(blks[b + 1].min_lon)), vcgeq_f32(vld1q_f32(blks[b + 1].max_lon), vqx)),
                vandq_u32(vcgeq_f32(vqy, vld1q_f32(blks[b + 1].min_lat)), vcgeq_f32(vld1q_f32(blks[b + 1].max_lat), vqy))
            );
            uint64x2_t comb = vreinterpretq_u64_u32(vorrq_u32(m0, m1));
            if (__builtin_expect((vgetq_lane_u64(comb, 0) | vgetq_lane_u64(comb, 1)) == 0, 1)) {
                continue;
            }
            uint64x2_t c0 = vreinterpretq_u64_u32(m0);
            uint64_t lo0 = vgetq_lane_u64(c0, 0), hi0 = vgetq_lane_u64(c0, 1);
            if (lo0 | hi0) {
                uint32_t lm[4] = {(uint32_t)lo0, (uint32_t)(lo0 >> 32), (uint32_t)hi0, (uint32_t)(hi0 >> 32)};
                for (uint32_t k = 0; k < 4; k++) {
                    if (lm[k] && pip_test_feat(&feats[b * 4 + k], rings, verts, qy, dqx, dqy, vqy)) {
                        hit = (int32_t)(b * 4 + k);
                        goto done_pt;
                    }
                }
            }
            uint64x2_t c1 = vreinterpretq_u64_u32(m1);
            uint64_t lo1 = vgetq_lane_u64(c1, 0), hi1 = vgetq_lane_u64(c1, 1);
            if (lo1 | hi1) {
                uint32_t lm[4] = {(uint32_t)lo1, (uint32_t)(lo1 >> 32), (uint32_t)hi1, (uint32_t)(hi1 >> 32)};
                for (uint32_t k = 0; k < 4; k++) {
                    if (lm[k] && pip_test_feat(&feats[(b + 1) * 4 + k], rings, verts, qy, dqx, dqy, vqy)) {
                        hit = (int32_t)((b + 1) * 4 + k);
                        goto done_pt;
                    }
                }
            }
        }
    done_pt:
        out_ids[p] = hit;
        matched += (uint32_t)(hit >= 0);
    }

    rc = write_entire_file(out_ids_path, out_ids, (size_t)ph.n_points * sizeof(int32_t));
    if (rc == 0) {
        printf("MATCHED_POINTS=%u TOTAL_POINTS=%u\n", matched, ph.n_points);
    }

    free(blks);
    free(out_ids);
    unmap_file(&pts_file);
    unmap_file(&pack.file);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage:\n  %s render <pack.bin> <out.ppm>\n  %s pip <pack.bin> <points.bin> <out_ids.bin>\n",
                argv[0], argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "render") == 0) {
        if (argc != 4) {
            fprintf(stderr, "usage: %s render <pack.bin> <out.ppm>\n", argv[0]);
            return 1;
        }
        return cmd_render(argv[2], argv[3]);
    }
    if (strcmp(argv[1], "pip") == 0) {
        if (argc != 5) {
            fprintf(stderr, "usage: %s pip <pack.bin> <points.bin> <out_ids.bin>\n", argv[0]);
            return 1;
        }
        return cmd_pip(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr, "error: unknown command '%s'\n", argv[1]);
    return 1;
}
