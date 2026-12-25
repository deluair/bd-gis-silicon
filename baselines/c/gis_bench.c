/*
 * Matched-algorithm C -O3 baseline for bd-gis-silicon.
 *
 * Implements the exact same BDGIS001/BDPTS001 binary parsing, Web Mercator
 * projection, 2x2 SSAA (3200x4000 -> 1600x2000) local-bbox scanline polygon
 * rasterizer, coastline/border blending, PPM P6 output, and bbox-filtered
 * even-odd ray-casting point-in-polygon (PIP) spatial join as silicon_gis.
 *
 * CLI:
 *   ./build/c_gis render <pack.bin> <out.ppm>
 *   ./build/c_gis pip <pack.bin> <points.bin> <out_ids.bin>
 */

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    GisHeader hdr;
    const GisFeature *features;
    const GisRing *rings;
    const GisVertex *vertices;
    uint8_t *raw;
    size_t raw_size;
} GisPack;

typedef struct {
    float *items;
    size_t len;
    size_t cap;
} FloatVec;

typedef struct {
    double x0;
    double y0;
    double x1;
    double y1;
    double inv_dy;
    int32_t next;
} Edge;

static uint8_t *read_entire_file(const char *path, size_t *out_size) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "error: cannot open '%s': %s\n", path, strerror(errno));
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "error: fseek failed on '%s'\n", path);
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0) {
        fprintf(stderr, "error: ftell failed on '%s'\n", path);
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "error: rewind failed on '%s'\n", path);
        fclose(fp);
        return NULL;
    }
    size_t size = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(size > 0 ? size : 1);
    if (!buf) {
        fprintf(stderr, "error: out of memory allocating %zu bytes\n", size);
        fclose(fp);
        return NULL;
    }
    if (size > 0 && fread(buf, 1, size, fp) != size) {
        fprintf(stderr, "error: short read on '%s'\n", path);
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_size = size;
    return buf;
}

static int load_pack(const char *path, GisPack *pack) {
    memset(pack, 0, sizeof(*pack));
    pack->raw = read_entire_file(path, &pack->raw_size);
    if (!pack->raw) {
        return 2;
    }
    if (pack->raw_size < sizeof(GisHeader)) {
        fprintf(stderr, "error: '%s' too small for BDGIS001 header\n", path);
        free(pack->raw);
        pack->raw = NULL;
        return 2;
    }
    memcpy(&pack->hdr, pack->raw, sizeof(GisHeader));
    if (memcmp(pack->hdr.magic, "BDGIS001", 8) != 0) {
        fprintf(stderr, "error: '%s' invalid magic (expected BDGIS001)\n", path);
        free(pack->raw);
        pack->raw = NULL;
        return 2;
    }
    if (pack->hdr.n_features > 32767U) {
        fprintf(stderr, "error: n_features %u exceeds int16_t feat_buf limit\n", pack->hdr.n_features);
        free(pack->raw);
        pack->raw = NULL;
        return 2;
    }

    size_t off_feats = 64;
    size_t feat_bytes = (size_t)pack->hdr.n_features * sizeof(GisFeature);
    size_t ring_bytes = (size_t)pack->hdr.n_rings * sizeof(GisRing);
    size_t vert_bytes = (size_t)pack->hdr.n_vertices * sizeof(GisVertex);
    size_t lut_bytes = 768;

    size_t needed = off_feats + feat_bytes + ring_bytes + vert_bytes + lut_bytes;
    if (pack->raw_size < needed) {
        fprintf(stderr, "error: '%s' truncated (got %zu, need %zu)\n", path, pack->raw_size, needed);
        free(pack->raw);
        pack->raw = NULL;
        return 2;
    }

    pack->features = (const GisFeature *)(pack->raw + off_feats);
    pack->rings = (const GisRing *)(pack->raw + off_feats + feat_bytes);
    pack->vertices = (const GisVertex *)(pack->raw + off_feats + feat_bytes + ring_bytes);
    return 0;
}

static inline double mercator_x(double lon_deg) {
    return lon_deg * (M_PI / 180.0);
}

static inline double mercator_y(double lat_deg) {
    if (lat_deg < -85.0) {
        lat_deg = -85.0;
    } else if (lat_deg > 85.0) {
        lat_deg = 85.0;
    }
    return log(tan((M_PI * 0.25) + lat_deg * (M_PI / 360.0)));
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

static inline void floatvec_push(FloatVec *v, float x) {
    if (v->len == v->cap) {
        size_t new_cap = v->cap ? v->cap * 2 : 64;
        float *p = (float *)realloc(v->items, new_cap * sizeof(float));
        if (!p) {
            fprintf(stderr, "error: out of memory growing intersection list\n");
            exit(2);
        }
        v->items = p;
        v->cap = new_cap;
    }
    v->items[v->len++] = x;
}

static inline uint8_t blend_u8(uint8_t base, uint8_t over, int alpha_pct) {
    /* Fixed-point /256 blend matching silicon/kernel_gis.py (45% -> 115/256, 55% -> 141/256). */
    int w_over = (alpha_pct == 45) ? 115 : 141;
    int w_base = 256 - w_over;
    return (uint8_t)((base * w_base + over * w_over + 128) >> 8);
}

static int cmd_render(const char *pack_path, const char *out_ppm_path) {
    GisPack pack;
    int rc = load_pack(pack_path, &pack);
    if (rc != 0) {
        return rc;
    }

    const size_t total_sub = (size_t)SW * (size_t)SH;
    int16_t * __restrict feat_buf = (int16_t *)malloc(total_sub * sizeof(int16_t));
    uint8_t * __restrict out_rgb = (uint8_t *)malloc((size_t)OUT_W * (size_t)OUT_H * 3);
    if (!feat_buf || !out_rgb) {
        fprintf(stderr, "error: out of memory allocating raster buffers\n");
        free(feat_buf);
        free(out_rgb);
        free(pack.raw);
        return 2;
    }
    memset(feat_buf, 0xFF, total_sub * sizeof(int16_t)); /* -1 everywhere */

    const double min_mx = (double)pack.hdr.min_mx;
    const double max_mx = (double)pack.hdr.max_mx;
    const double min_my = (double)pack.hdr.min_my;
    const double max_my = (double)pack.hdr.max_my;
    const double span_x = (max_mx > min_mx) ? (max_mx - min_mx) : 1.0;
    const double span_y = (max_my > min_my) ? (max_my - min_my) : 1.0;

    const double draw_w = (double)(SW - 2 * PAD_X);
    const double draw_h = (double)(SH - 2 * PAD_Y);
    const double sx = draw_w / span_x;
    const double sy = draw_h / span_y;
    const double scale = (sx < sy) ? sx : sy;
    const double off_x = ((double)SW - span_x * scale) * 0.5;
    const double off_y = ((double)SH - span_y * scale) * 0.5;

    /* Reusable edge-bucket and active-edge arrays for O(V + filled_pixels) local-bbox scanline fill */
    int32_t * __restrict bucket_head = (int32_t *)malloc((size_t)SH * sizeof(int32_t));
    size_t edge_cap = 1024;
    Edge *edges = (Edge *)malloc(edge_cap * sizeof(Edge));
    size_t active_cap = 1024;
    int32_t *active = (int32_t *)malloc(active_cap * sizeof(int32_t));
    FloatVec xs = {NULL, 0, 0};

    if (!bucket_head || !edges || !active) {
        fprintf(stderr, "error: out of memory allocating scanline scratch\n");
        free(active);
        free(xs.items);
        free(edges);
        free(bucket_head);
        free(feat_buf);
        free(out_rgb);
        free(pack.raw);
        return 2;
    }

    for (uint32_t fid = 0; fid < pack.hdr.n_features; fid++) {
        const GisFeature *f = &pack.features[fid];
        if (f->ring_count == 0) {
            continue;
        }
        if ((uint64_t)f->ring_start + f->ring_count > pack.hdr.n_rings) {
            continue;
        }

        /* Local bbox in subpixel coordinates */
        double bx0 = (mercator_x((double)f->min_lon) - min_mx) * scale + off_x;
        double bx1 = (mercator_x((double)f->max_lon) - min_mx) * scale + off_x;
        double by0 = (max_my - mercator_y((double)f->max_lat)) * scale + off_y;
        double by1 = (max_my - mercator_y((double)f->min_lat)) * scale + off_y;

        if (bx1 < 0.0 || bx0 >= (double)SW || by1 < 0.0 || by0 >= (double)SH) {
            continue;
        }

        int fy0 = (int)floor(by0);
        int fy1 = (int)ceil(by1);
        if (fy0 < 0) fy0 = 0;
        if (fy1 >= SH) fy1 = SH - 1;
        if (fy0 > fy1) continue;

        int bh = fy1 - fy0 + 1;
        memset(bucket_head, 0xFF, (size_t)bh * sizeof(int32_t));
        size_t edge_len = 0;

        /* Build edge list bucketed by first crossed scanline */
        for (uint32_t r = 0; r < f->ring_count; r++) {
            const GisRing *ring = &pack.rings[f->ring_start + r];
            if (ring->vert_count < 3) continue;
            if ((uint64_t)ring->vert_start + ring->vert_count > pack.hdr.n_vertices) continue;

            const GisVertex * __restrict verts = &pack.vertices[ring->vert_start];
            uint32_t vc = ring->vert_count;

            const double first_x = (mercator_x((double)verts[0].lon) - min_mx) * scale + off_x;
            const double first_y = (max_my - mercator_y((double)verts[0].lat)) * scale + off_y;
            double px0 = first_x;
            double py0 = first_y;

            for (uint32_t i = 0; i < vc; i++) {
                double px1, py1;
                if (i + 1 < vc) {
                    px1 = (mercator_x((double)verts[i + 1].lon) - min_mx) * scale + off_x;
                    py1 = (max_my - mercator_y((double)verts[i + 1].lat)) * scale + off_y;
                } else {
                    px1 = first_x;
                    py1 = first_y;
                }

                double ex0 = px0, ey0 = py0, ex1 = px1, ey1 = py1;
                px0 = px1;
                py0 = py1;

                if (ey0 == ey1) continue;
                if (ey0 > ey1) {
                    double tx = ex0; ex0 = ex1; ex1 = tx;
                    double ty = ey0; ey0 = ey1; ey1 = ty;
                }

                /* Half-open scanline rule at pixel centers y + 0.5: ey0 <= y + 0.5 < ey1 */
                int y_start = (int)ceil(ey0 - 0.5);
                int y_end = (int)ceil(ey1 - 0.5) - 1;
                if (y_start < fy0) y_start = fy0;
                if (y_end > fy1) y_end = fy1;
                if (y_start > y_end) continue;

                if (edge_len == edge_cap) {
                    edge_cap *= 2;
                    Edge *ne = (Edge *)realloc(edges, edge_cap * sizeof(Edge));
                    if (!ne) {
                        fprintf(stderr, "error: out of memory growing edge buffer\n");
                        free(active);
                        free(xs.items);
                        free(edges);
                        free(bucket_head);
                        free(feat_buf);
                        free(out_rgb);
                        free(pack.raw);
                        return 2;
                    }
                    edges = ne;
                }

                Edge *e = &edges[edge_len];
                e->x0 = ex0;
                e->y0 = ey0;
                e->x1 = ex1;
                e->y1 = ey1;
                e->inv_dy = (ex1 - ex0) / (ey1 - ey0);
                int bi = y_start - fy0;
                e->next = bucket_head[bi];
                bucket_head[bi] = (int32_t)edge_len;
                edge_len++;
            }
        }

        if (edge_len == 0) {
            continue;
        }

        /* Active edge scanline sweep inside [fy0, fy1] (reuse active buffer across features) */
        if (edge_len > active_cap) {
            active_cap = edge_len * 2;
            int32_t *na = (int32_t *)realloc(active, active_cap * sizeof(int32_t));
            if (!na) {
                fprintf(stderr, "error: out of memory allocating active edges\n");
                free(active);
                free(xs.items);
                free(edges);
                free(bucket_head);
                free(feat_buf);
                free(out_rgb);
                free(pack.raw);
                return 2;
            }
            active = na;
        }
        int32_t active_len = 0;

        for (int y = fy0; y <= fy1; y++) {
            int bi = y - fy0;
            for (int32_t idx = bucket_head[bi]; idx != -1; idx = edges[idx].next) {
                active[active_len++] = idx;
            }
            if (active_len == 0) continue;

            double yc = (double)y + 0.5;
            xs.len = 0;

            int32_t write_pos = 0;
            for (int32_t k = 0; k < active_len; k++) {
                const Edge *e = &edges[active[k]];
                if (yc >= e->y1) {
                    continue; /* Drop expired edge */
                }
                active[write_pos++] = active[k];
                float xi = (float)(e->x0 + (yc - e->y0) * e->inv_dy);
                floatvec_push(&xs, xi);
            }
            active_len = write_pos;

            if (xs.len < 2) continue;
            sort_floats(xs.items, xs.len);

            int16_t * __restrict row = &feat_buf[(size_t)y * (size_t)SW];
            int16_t fid16 = (int16_t)fid;
            for (size_t k = 0; k + 1 < xs.len; k += 2) {
                int x_start = (int)ceil((double)xs.items[k] - 0.5);
                int x_end = (int)floor((double)xs.items[k + 1] - 0.5);
                if (x_start < 0) x_start = 0;
                if (x_end >= SW) x_end = SW - 1;
                for (int x = x_start; x <= x_end; x++) {
                    row[x] = fid16;
                }
            }
        }
    }

    free(active);
    free(xs.items);
    free(edges);
    free(bucket_head);

    /* Resolve colors + coastline/interior border blending + 2x2 SSAA box filter */
    const GisFeature * __restrict feats = pack.features;
    for (int oy = 0; oy < OUT_H; oy++) {
        const int sy0 = oy * 2;
        const int sy1 = sy0 + 1;
        const int16_t * __restrict row0 = &feat_buf[(size_t)sy0 * (size_t)SW];
        const int16_t * __restrict row1 = &feat_buf[(size_t)sy1 * (size_t)SW];
        const int16_t * __restrict row_u0 = (sy0 > 0) ? &feat_buf[(size_t)(sy0 - 1) * (size_t)SW] : NULL;
        const int16_t * __restrict row_d1 = (sy1 + 1 < SH) ? &feat_buf[(size_t)(sy1 + 1) * (size_t)SW] : NULL;
        uint8_t * __restrict dst = &out_rgb[(size_t)oy * (size_t)OUT_W * 3];

        for (int ox = 0; ox < OUT_W; ox++) {
            const int sx0 = ox * 2;
            const int16_t f00 = row0[sx0];
            const int16_t f01 = row0[sx0 + 1];
            const int16_t f10 = row1[sx0];
            const int16_t f11 = row1[sx0 + 1];

            /* Fast path 1: pure ocean 2x2 block (~66% of pixels) */
            if ((f00 & f01 & f10 & f11) < 0) {
                dst[ox * 3 + 0] = OCEAN_R;
                dst[ox * 3 + 1] = OCEAN_G;
                dst[ox * 3 + 2] = OCEAN_B;
                continue;
            }

            /* Fast path 2: uniform interior 2x2 block (no boundary/coastline) */
            if (f00 >= 0 && f00 == f01 && f00 == f10 && f00 == f11 &&
                sx0 > 0 && sx0 + 2 < SW && row_u0 && row_d1) {
                if (row0[sx0 - 1] == f00 && row0[sx0 + 2] == f00 &&
                    row1[sx0 - 1] == f00 && row1[sx0 + 2] == f00 &&
                    row_u0[sx0] == f00 && row_u0[sx0 + 1] == f00 &&
                    row_d1[sx0] == f00 && row_d1[sx0 + 1] == f00) {
                    uint32_t rgb = feats[f00].color_rgb;
                    dst[ox * 3 + 0] = (uint8_t)((rgb >> 16) & 0xFF);
                    dst[ox * 3 + 1] = (uint8_t)((rgb >> 8) & 0xFF);
                    dst[ox * 3 + 2] = (uint8_t)(rgb & 0xFF);
                    continue;
                }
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
                            /* Coastline blend: 45% (165, 205, 215) */
                            r = blend_u8(r, COAST_R, 45);
                            g = blend_u8(g, COAST_G, 45);
                            b = blend_u8(b, COAST_B, 45);
                        } else if (nb_r != fid || nb_d != fid) {
                            /* Interior border blend: 55% (18, 28, 38) */
                            r = blend_u8(r, BORDER_R, 55);
                            g = blend_u8(g, BORDER_G, 55);
                            b = blend_u8(b, BORDER_B, 55);
                        }
                    }

                    sum_r += r;
                    sum_g += g;
                    sum_b += b;
                }
            }

            dst[ox * 3 + 0] = (uint8_t)((sum_r + 2) >> 2);
            dst[ox * 3 + 1] = (uint8_t)((sum_g + 2) >> 2);
            dst[ox * 3 + 2] = (uint8_t)((sum_b + 2) >> 2);
        }
    }

    FILE *fp = fopen(out_ppm_path, "wb");
    if (!fp) {
        fprintf(stderr, "error: cannot write '%s': %s\n", out_ppm_path, strerror(errno));
        free(feat_buf);
        free(out_rgb);
        free(pack.raw);
        return 2;
    }
    fprintf(fp, "P6\n%d %d\n255\n", OUT_W, OUT_H);
    size_t n_bytes = (size_t)OUT_W * (size_t)OUT_H * 3;
    if (fwrite(out_rgb, 1, n_bytes, fp) != n_bytes) {
        fprintf(stderr, "error: short write to '%s'\n", out_ppm_path);
        fclose(fp);
        free(feat_buf);
        free(out_rgb);
        free(pack.raw);
        return 2;
    }
    fclose(fp);

    free(feat_buf);
    free(out_rgb);
    free(pack.raw);
    return 0;
}

static int cmd_pip(const char *pack_path, const char *pts_path, const char *out_ids_path) {
    GisPack pack;
    int rc = load_pack(pack_path, &pack);
    if (rc != 0) {
        return rc;
    }

    size_t pts_size = 0;
    uint8_t *pts_raw = read_entire_file(pts_path, &pts_size);
    if (!pts_raw) {
        free(pack.raw);
        return 2;
    }
    if (pts_size < sizeof(PtsHeader)) {
        fprintf(stderr, "error: '%s' too small for BDPTS001 header\n", pts_path);
        free(pts_raw);
        free(pack.raw);
        return 2;
    }
    PtsHeader ph;
    memcpy(&ph, pts_raw, sizeof(PtsHeader));
    if (memcmp(ph.magic, "BDPTS001", 8) != 0) {
        fprintf(stderr, "error: '%s' invalid magic (expected BDPTS001)\n", pts_path);
        free(pts_raw);
        free(pack.raw);
        return 2;
    }
    size_t needed_pts = sizeof(PtsHeader) + (size_t)ph.n_points * sizeof(GisVertex);
    if (pts_size < needed_pts) {
        fprintf(stderr, "error: '%s' truncated (got %zu, need %zu)\n", pts_path, pts_size, needed_pts);
        free(pts_raw);
        free(pack.raw);
        return 2;
    }

    const GisVertex * __restrict pts = (const GisVertex *)(pts_raw + sizeof(PtsHeader));
    int32_t * __restrict out_ids = (int32_t *)malloc((size_t)ph.n_points * sizeof(int32_t));
    if (!out_ids) {
        fprintf(stderr, "error: out of memory allocating output IDs\n");
        free(pts_raw);
        free(pack.raw);
        return 2;
    }

    const uint32_t n_feats = pack.hdr.n_features;
    const GisFeature * __restrict feats = pack.features;
    const GisRing * __restrict rings = pack.rings;
    const GisVertex * __restrict verts = pack.vertices;
    uint32_t matched = 0;

    for (uint32_t p = 0; p < ph.n_points; p++) {
        const float qx = pts[p].lon;
        const float qy = pts[p].lat;
        int32_t hit = -1;

        for (uint32_t fid = 0; fid < n_feats; fid++) {
            const GisFeature *f = &feats[fid];
            if (qx < f->min_lon || qx > f->max_lon || qy < f->min_lat || qy > f->max_lat) {
                continue;
            }
            int inside = 0;
            const uint32_t r_end = f->ring_start + f->ring_count;
            for (uint32_t ri = f->ring_start; ri < r_end; ri++) {
                const GisRing *ring = &rings[ri];
                const uint32_t vc = ring->vert_count;
                if (vc < 3) continue;
                const GisVertex * __restrict rv = &verts[ring->vert_start];
                float x0 = rv[vc - 1].lon;
                float y0 = rv[vc - 1].lat;
                for (uint32_t vi = 0; vi < vc; vi++) {
                    const float x1 = rv[vi].lon;
                    const float y1 = rv[vi].lat;
                    if ((y0 > qy) != (y1 > qy)) {
                        double x_int = (double)x0 + ((double)qy - (double)y0) * ((double)x1 - (double)x0) / ((double)y1 - (double)y0);
                        if ((double)qx < x_int) {
                            inside ^= 1;
                        }
                    }
                    x0 = x1;
                    y0 = y1;
                }
            }
            if (inside) {
                hit = (int32_t)fid;
                matched++;
                break;
            }
        }
        out_ids[p] = hit;
    }

    FILE *fp = fopen(out_ids_path, "wb");
    if (!fp) {
        fprintf(stderr, "error: cannot write '%s': %s\n", out_ids_path, strerror(errno));
        free(out_ids);
        free(pts_raw);
        free(pack.raw);
        return 2;
    }
    size_t n_bytes = (size_t)ph.n_points * sizeof(int32_t);
    if (fwrite(out_ids, 1, n_bytes, fp) != n_bytes) {
        fprintf(stderr, "error: short write to '%s'\n", out_ids_path);
        fclose(fp);
        free(out_ids);
        free(pts_raw);
        free(pack.raw);
        return 2;
    }
    fclose(fp);

    printf("MATCHED_POINTS=%u TOTAL_POINTS=%u\n", matched, ph.n_points);

    free(out_ids);
    free(pts_raw);
    free(pack.raw);
    return 0;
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
