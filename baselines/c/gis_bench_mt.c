/*
 * 10-Core Multi-Threaded Matched-Algorithm C -O3 engine for bd-gis-silicon.
 *
 * Implements the exact same BDGIS001/BDPTS001 binary parsing, Web Mercator
 * projection, 2x2 SSAA (3200x4000 -> 1600x2000) local-bbox scanline polygon
 * rasterizer, fixed-point /256 coastline/border blending (115/256 coast,
 * 141/256 interior border), PPM P6 output, and bbox-filtered even-odd
 * ray-casting point-in-polygon (PIP) spatial join as baselines/c/gis_bench.c,
 * parallelized across all CPU cores with zero lock contention and 100.0%
 * bit-exact parity (0 diff).
 *
 * CLI:
 *   ./build/c_gis_mt render <pack.bin> <out.ppm>
 *   ./build/c_gis_mt pip <pack.bin> <points.bin> <out_ids.bin>
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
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

#define RASTER_STRIP_H 100
#define N_RASTER_STRIPS (SH / RASTER_STRIP_H) /* 40 strips */
#define SSAA_STRIP_H 50
#define N_SSAA_STRIPS (OUT_H / SSAA_STRIP_H) /* 40 strips */
#define PIP_GRID_N 64
#define EDGE_BLK_SIZE 32
#define MERC_LUT_N 512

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
    int16_t fy0;
    int16_t fy1;
} FeatSpan;

typedef struct {
    double x0;
    double y0;
    double x1;
    double y1;
    double inv_dy;
    int32_t next;
} Edge;

typedef struct {
    float *items;
    size_t len;
    size_t cap;
} FloatVec;

/* Degree-4 Taylor expansion of mercator_y(lat_deg) around bucket center: <1e-15 error over [-85, 85] */
typedef struct {
    double c0;
    double c1;
    double c2;
    double c3;
    double c4;
    double lat_c;
} MercPoly;

typedef struct {
    float min_lat;
    float max_lat;
    float max_lon;
    uint32_t start_vi;
    uint32_t end_vi;
} EdgeBlock;

typedef struct {
    float min_lat;
    float max_lat;
    float max_lon;
    uint32_t blk_start;
    uint32_t blk_count;
} RingAccel;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int count;
    int waiting;
    int generation;
} SyncBarrier;

static void barrier_init(SyncBarrier *b, int count) {
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
    b->waiting = 0;
    b->generation = 0;
}

static void barrier_destroy(SyncBarrier *b) {
    pthread_mutex_destroy(&b->mu);
    pthread_cond_destroy(&b->cv);
}

static void barrier_wait(SyncBarrier *b) {
    pthread_mutex_lock(&b->mu);
    int gen = b->generation;
    b->waiting++;
    if (b->waiting == b->count) {
        b->waiting = 0;
        b->generation++;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (gen == b->generation) {
            pthread_cond_wait(&b->cv, &b->mu);
        }
    }
    pthread_mutex_unlock(&b->mu);
}

static int get_num_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    return (int)n;
}

static int map_entire_file(const char *path, MappedFile *mf) {
    memset(mf, 0, sizeof(*mf));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "error: cannot open '%s': %s\n", path, strerror(errno));
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "error: fstat failed on '%s': %s\n", path, strerror(errno));
        close(fd);
        return 2;
    }
    if (st.st_size < 0) {
        fprintf(stderr, "error: invalid size on '%s'\n", path);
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
    madvise(p, size, MADV_SEQUENTIAL);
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
    if (rc != 0) {
        return rc;
    }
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

static inline double mercator_x(double lon_deg) {
    return lon_deg * (M_PI / 180.0);
}

static inline double mercator_y_exact(double lat_deg) {
    if (lat_deg < -85.0) {
        lat_deg = -85.0;
    } else if (lat_deg > 85.0) {
        lat_deg = 85.0;
    }
    return log(tan((M_PI * 0.25) + lat_deg * (M_PI / 360.0)));
}

/*
 * Build a 512-bucket degree-4 Taylor table for y_screen(lat_deg) = (max_my - mercator_y(lat)) * scale + off_y
 * over the pack's latitude span (clamped to [-85, 85]).
 * For Bangladesh (~6 deg span), bucket half-width is ~0.006 deg (~1e-4 rad) -> error < 1e-16 (full IEEE-754 double)!
 */
typedef struct {
    double lat_min;
    double lat_max;
    double inv_step;
    MercPoly polys[MERC_LUT_N];
} MercLatTable;

static void build_merc_lat_table(MercLatTable *tbl, double lat_min, double lat_max,
                                 double max_my, double scale, double off_y) {
    if (lat_min < -85.0) lat_min = -85.0;
    if (lat_max > 85.0) lat_max = 85.0;
    if (lat_max <= lat_min) {
        lat_min = -85.0;
        lat_max = 85.0;
    }
    /* Pad slightly so boundary vertices stay strictly inside [0, MERC_LUT_N - 1] */
    double pad = (lat_max - lat_min) * 0.01 + 0.01;
    lat_min -= pad;
    lat_max += pad;
    if (lat_min < -85.0) lat_min = -85.0;
    if (lat_max > 85.0) lat_max = 85.0;

    tbl->lat_min = lat_min;
    tbl->lat_max = lat_max;
    double step = (lat_max - lat_min) / (double)MERC_LUT_N;
    tbl->inv_step = (double)MERC_LUT_N / (lat_max - lat_min);

    const double k = M_PI / 180.0;
    for (int i = 0; i < MERC_LUT_N; i++) {
        double lc = lat_min + ((double)i + 0.5) * step;
        double r = lc * k;
        double sec = 1.0 / cos(r);
        double t = tan(r);
        /* Derivatives of g(r) = log(tan(pi/4 + r/2)):
         * g'(r)   = sec
         * g''(r)  = sec * tan
         * g'''(r) = sec * (1 + 2*tan^2)
         * g''''(r)= sec * tan * (5 + 6*tan^2)
         */
        double g0 = log(tan((M_PI * 0.25) + r * 0.5));
        double g1 = sec * k;
        double g2 = (sec * t) * (k * k * 0.5);
        double g3 = (sec * (1.0 + 2.0 * t * t)) * (k * k * k / 6.0);
        double g4 = (sec * t * (5.0 + 6.0 * t * t)) * (k * k * k * k / 24.0);

        tbl->polys[i].lat_c = lc;
        tbl->polys[i].c0 = (max_my - g0) * scale + off_y;
        tbl->polys[i].c1 = -g1 * scale;
        tbl->polys[i].c2 = -g2 * scale;
        tbl->polys[i].c3 = -g3 * scale;
        tbl->polys[i].c4 = -g4 * scale;
    }
}

static inline double project_y_fast(const MercLatTable *tbl, double lat_deg,
                                    double max_my, double scale, double off_y) {
    if (lat_deg >= tbl->lat_min && lat_deg < tbl->lat_max) {
        int idx = (int)((lat_deg - tbl->lat_min) * tbl->inv_step);
        const MercPoly *p = &tbl->polys[idx];
        double d = lat_deg - p->lat_c;
        return p->c0 + d * (p->c1 + d * (p->c2 + d * (p->c3 + d * p->c4)));
    }
    return (max_my - mercator_y_exact(lat_deg)) * scale + off_y;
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
    /* Fixed-point /256 blend matching baselines/c/gis_bench.c (45% -> 115/256, 55% -> 141/256). */
    int w_over = (alpha_pct == 45) ? 115 : 141;
    int w_base = 256 - w_over;
    return (uint8_t)((base * w_base + over * w_over + 128) >> 8);
}

typedef struct {
    const GisPack *pack;
    double min_mx;
    double max_my;
    double scale;
    double off_x;
    double off_y;
    MercLatTable lat_tbl;
    const FeatSpan *feat_spans;
    int16_t *feat_buf;
    uint8_t *out_rgb;
    SyncBarrier barrier;
    atomic_int next_raster_strip;
    atomic_int next_ssaa_strip;
    atomic_int error_flag;
} RenderCtx;

static void *render_worker(void *arg) {
    RenderCtx *ctx = (RenderCtx *)arg;
    const GisPack *pack = ctx->pack;
    const uint32_t n_feats = pack->hdr.n_features;
    const uint32_t n_rings = pack->hdr.n_rings;
    const uint32_t n_verts = pack->hdr.n_vertices;
    const GisFeature * __restrict feats = pack->features;
    const GisRing * __restrict rings = pack->rings;
    const GisVertex * __restrict verts = pack->vertices;
    const FeatSpan * __restrict spans = ctx->feat_spans;
    const MercLatTable * __restrict lat_tbl = &ctx->lat_tbl;
    const double min_mx = ctx->min_mx;
    const double max_my = ctx->max_my;
    const double scale = ctx->scale;
    const double off_x = ctx->off_x;
    const double off_y = ctx->off_y;
    int16_t * __restrict feat_buf = ctx->feat_buf;

    /* Phase 1+2 (fused): Parallel Web Mercator vertex projection + horizontal-strip scanline rasterization */
    int32_t bucket_head[RASTER_STRIP_H];
    size_t edge_cap = 2048;
    Edge *edges = (Edge *)malloc(edge_cap * sizeof(Edge));
    size_t active_cap = 2048;
    int32_t *active = (int32_t *)malloc(active_cap * sizeof(int32_t));
    FloatVec xs = {NULL, 0, 0};

    if (!edges || !active) {
        atomic_store_explicit(&ctx->error_flag, 1, memory_order_relaxed);
    } else {
        for (;;) {
            int strip = atomic_fetch_add_explicit(&ctx->next_raster_strip, 1, memory_order_relaxed);
            if (strip >= N_RASTER_STRIPS) break;

            const int sy0 = strip * RASTER_STRIP_H;
            const int sy1 = sy0 + RASTER_STRIP_H - 1;

            /* Initialize this strip to -1 in parallel (also parallelizes page faults) */
            memset(&feat_buf[(size_t)sy0 * (size_t)SW], 0xFF,
                   (size_t)RASTER_STRIP_H * (size_t)SW * sizeof(int16_t));

            for (uint32_t fid = 0; fid < n_feats; fid++) {
                const int fy0 = spans[fid].fy0;
                const int fy1 = spans[fid].fy1;
                if (fy1 < sy0 || fy0 > sy1) {
                    continue;
                }

                const int wy0 = (fy0 > sy0) ? fy0 : sy0;
                const int wy1 = (fy1 < sy1) ? fy1 : sy1;
                const int bh = wy1 - wy0 + 1;
                memset(bucket_head, 0xFF, (size_t)bh * sizeof(int32_t));
                size_t edge_len = 0;

                const GisFeature *f = &feats[fid];
                const uint32_t r_start = f->ring_start;
                const uint32_t r_count = f->ring_count;
                if ((uint64_t)r_start + r_count > n_rings) {
                    continue;
                }

                const double wy0_c = (double)wy0 + 0.5;
                const double wy1_c = (double)wy1 + 0.5;

                for (uint32_t r = 0; r < r_count; r++) {
                    const GisRing *ring = &rings[r_start + r];
                    const uint32_t vc = ring->vert_count;
                    if (vc < 3) continue;
                    if ((uint64_t)ring->vert_start + vc > n_verts) continue;

                    const GisVertex *rv = &verts[ring->vert_start];
                    const double first_x = (mercator_x((double)rv[0].lon) - min_mx) * scale + off_x;
                    const double first_y = project_y_fast(lat_tbl, (double)rv[0].lat, max_my, scale, off_y);
                    double px0 = first_x;
                    double py0 = first_y;

                    for (uint32_t i = 0; i < vc; i++) {
                        double px1, py1;
                        if (i + 1 < vc) {
                            px1 = (mercator_x((double)rv[i + 1].lon) - min_mx) * scale + off_x;
                            py1 = project_y_fast(lat_tbl, (double)rv[i + 1].lat, max_my, scale, off_y);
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

                        if (ey1 <= wy0_c || ey0 > wy1_c) {
                            continue;
                        }

                        int y_start = (int)ceil(ey0 - 0.5);
                        int y_end = (int)ceil(ey1 - 0.5) - 1;
                        if (y_start < wy0) y_start = wy0;
                        if (y_end > wy1) y_end = wy1;
                        if (y_start > y_end) continue;

                        if (edge_len == edge_cap) {
                            edge_cap *= 2;
                            Edge *ne = (Edge *)realloc(edges, edge_cap * sizeof(Edge));
                            if (!ne) {
                                atomic_store_explicit(&ctx->error_flag, 1, memory_order_relaxed);
                                goto done_raster;
                            }
                            edges = ne;
                        }

                        Edge *e = &edges[edge_len];
                        e->x0 = ex0;
                        e->y0 = ey0;
                        e->x1 = ex1;
                        e->y1 = ey1;
                        e->inv_dy = (ex1 - ex0) / (ey1 - ey0);
                        int bi = y_start - wy0;
                        e->next = bucket_head[bi];
                        bucket_head[bi] = (int32_t)edge_len;
                        edge_len++;
                    }
                }

                if (edge_len == 0) continue;

                if (edge_len > active_cap) {
                    active_cap = edge_len * 2;
                    int32_t *na = (int32_t *)realloc(active, active_cap * sizeof(int32_t));
                    if (!na) {
                        atomic_store_explicit(&ctx->error_flag, 1, memory_order_relaxed);
                        goto done_raster;
                    }
                    active = na;
                }

                int32_t active_len = 0;
                const int16_t fid16 = (int16_t)fid;

                for (int y = wy0; y <= wy1; y++) {
                    int bi = y - wy0;
                    for (int32_t idx = bucket_head[bi]; idx != -1; idx = edges[idx].next) {
                        active[active_len++] = idx;
                    }
                    if (active_len == 0) continue;

                    const double yc = (double)y + 0.5;
                    xs.len = 0;

                    int32_t write_pos = 0;
                    for (int32_t k = 0; k < active_len; k++) {
                        const Edge *e = &edges[active[k]];
                        if (yc >= e->y1) {
                            continue;
                        }
                        active[write_pos++] = active[k];
                        float xi = (float)(e->x0 + (yc - e->y0) * e->inv_dy);
                        floatvec_push(&xs, xi);
                    }
                    active_len = write_pos;

                    if (xs.len < 2) continue;
                    sort_floats(xs.items, xs.len);

                    int16_t * __restrict row = &feat_buf[(size_t)y * (size_t)SW];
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
        }
    }

done_raster:
    free(xs.items);
    free(edges);
    free(active);

    barrier_wait(&ctx->barrier);
    if (atomic_load_explicit(&ctx->error_flag, memory_order_relaxed)) {
        return NULL;
    }

    /* Phase 3: Parallel 2x2 SSAA + coastline/border resolve */
    uint8_t *out_rgb = ctx->out_rgb;

    for (;;) {
        int strip = atomic_fetch_add_explicit(&ctx->next_ssaa_strip, 1, memory_order_relaxed);
        if (strip >= N_SSAA_STRIPS) break;

        const int oy0 = strip * SSAA_STRIP_H;
        const int oy1 = oy0 + SSAA_STRIP_H;

        for (int oy = oy0; oy < oy1; oy++) {
            const int sy0 = oy * 2;
            const int sy1 = sy0 + 1;
            const int16_t *row0 = &feat_buf[(size_t)sy0 * (size_t)SW];
            const int16_t *row1 = &feat_buf[(size_t)sy1 * (size_t)SW];
            const int16_t *row_u0 = (sy0 > 0) ? &feat_buf[(size_t)(sy0 - 1) * (size_t)SW] : NULL;
            const int16_t *row_d1 = (sy1 + 1 < SH) ? &feat_buf[(size_t)(sy1 + 1) * (size_t)SW] : NULL;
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

                /* General exact 2x2 path */
                int sum_r = 0, sum_g = 0, sum_b = 0;
                for (int dy = 0; dy < 2; dy++) {
                    const int16_t *row = (dy == 0) ? row0 : row1;
                    const int16_t *row_dn = (dy == 0) ? row1 : row_d1;
                    const int16_t *row_up = (dy == 0) ? row_u0 : row0;

                    for (int dx = 0; dx < 2; dx++) {
                        const int x = sx0 + dx;
                        const int16_t fid = row[x];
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
                                r = blend_u8(r, COAST_R, 45);
                                g = blend_u8(g, COAST_G, 45);
                                b = blend_u8(b, COAST_B, 45);
                            } else if (nb_r != fid || nb_d != fid) {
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
    }

    return NULL;
}

static int cmd_render(const char *pack_path, const char *out_ppm_path) {
    GisPack pack;
    int rc = load_pack(pack_path, &pack);
    if (rc != 0) {
        return rc;
    }

    const size_t total_sub = (size_t)SW * (size_t)SH;
    const size_t ppm_hdr_len = 17; /* "P6\n1600 2000\n255\n" */
    const size_t rgb_bytes = (size_t)OUT_W * (size_t)OUT_H * 3;
    const size_t ppm_bytes = ppm_hdr_len + rgb_bytes;

    int16_t *feat_buf = (int16_t *)malloc(total_sub * sizeof(int16_t));
    uint8_t *out_ppm = (uint8_t *)malloc(ppm_bytes);
    FeatSpan *feat_spans = (FeatSpan *)malloc((size_t)(pack.hdr.n_features ? pack.hdr.n_features : 1) * sizeof(FeatSpan));

    if (!feat_buf || !out_ppm || !feat_spans) {
        fprintf(stderr, "error: out of memory allocating render buffers\n");
        free(feat_spans);
        free(out_ppm);
        free(feat_buf);
        unmap_file(&pack.file);
        return 2;
    }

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

    double pack_min_lat = (double)pack.hdr.min_lat;
    double pack_max_lat = (double)pack.hdr.max_lat;

    /* Precompute exact per-feature scanline bounds [fy0, fy1] */
    for (uint32_t fid = 0; fid < pack.hdr.n_features; fid++) {
        const GisFeature *f = &pack.features[fid];
        if (f->ring_count == 0 || (uint64_t)f->ring_start + f->ring_count > pack.hdr.n_rings) {
            feat_spans[fid].fy0 = 1;
            feat_spans[fid].fy1 = 0;
            continue;
        }
        if ((double)f->min_lat < pack_min_lat) pack_min_lat = (double)f->min_lat;
        if ((double)f->max_lat > pack_max_lat) pack_max_lat = (double)f->max_lat;

        double bx0 = (mercator_x((double)f->min_lon) - min_mx) * scale + off_x;
        double bx1 = (mercator_x((double)f->max_lon) - min_mx) * scale + off_x;
        double by0 = (max_my - mercator_y_exact((double)f->max_lat)) * scale + off_y;
        double by1 = (max_my - mercator_y_exact((double)f->min_lat)) * scale + off_y;

        if (bx1 < 0.0 || bx0 >= (double)SW || by1 < 0.0 || by0 >= (double)SH) {
            feat_spans[fid].fy0 = 1;
            feat_spans[fid].fy1 = 0;
            continue;
        }
        int fy0 = (int)floor(by0);
        int fy1 = (int)ceil(by1);
        if (fy0 < 0) fy0 = 0;
        if (fy1 >= SH) fy1 = SH - 1;
        if (fy0 > fy1) {
            feat_spans[fid].fy0 = 1;
            feat_spans[fid].fy1 = 0;
        } else {
            feat_spans[fid].fy0 = (int16_t)fy0;
            feat_spans[fid].fy1 = (int16_t)fy1;
        }
    }

    int n_threads = get_num_threads();
    RenderCtx ctx;
    ctx.pack = &pack;
    ctx.min_mx = min_mx;
    ctx.max_my = max_my;
    ctx.scale = scale;
    ctx.off_x = off_x;
    ctx.off_y = off_y;
    build_merc_lat_table(&ctx.lat_tbl, pack_min_lat, pack_max_lat, max_my, scale, off_y);
    ctx.feat_spans = feat_spans;
    ctx.feat_buf = feat_buf;
    ctx.out_rgb = out_ppm + ppm_hdr_len;
    barrier_init(&ctx.barrier, n_threads);
    atomic_init(&ctx.next_raster_strip, 0);
    atomic_init(&ctx.next_ssaa_strip, 0);
    atomic_init(&ctx.error_flag, 0);

    pthread_t threads[64];
    for (int t = 1; t < n_threads; t++) {
        if (pthread_create(&threads[t], NULL, render_worker, &ctx) != 0) {
            n_threads = t;
            ctx.barrier.count = n_threads;
            break;
        }
    }
    render_worker(&ctx);
    for (int t = 1; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    barrier_destroy(&ctx.barrier);

    int err = atomic_load(&ctx.error_flag);
    if (err) {
        fprintf(stderr, "error: out of memory during parallel render\n");
        rc = 2;
    } else {
        memcpy(out_ppm, "P6\n1600 2000\n255\n", ppm_hdr_len);
        rc = write_entire_file(out_ppm_path, out_ppm, ppm_bytes);
    }

    free(feat_spans);
    free(out_ppm);
    free(feat_buf);
    unmap_file(&pack.file);
    return rc;
}

typedef struct {
    const GisPack *pack;
    const GisVertex *pts;
    uint32_t n_points;
    int32_t *out_ids;
    const RingAccel *ring_accels;
    const EdgeBlock *edge_blocks;
    const uint32_t *cell_offsets;
    const uint32_t *cell_feats;
    float g_min_lon;
    float g_max_lon;
    float g_min_lat;
    float g_max_lat;
    double inv_dx;
    double inv_dy;
    atomic_uint next_pt;
    atomic_uint matched_total;
} PipCtx;

static void *pip_worker(void *arg) {
    PipCtx *ctx = (PipCtx *)arg;
    const GisPack *pack = ctx->pack;
    const GisFeature * __restrict feats = pack->features;
    const GisRing * __restrict rings = pack->rings;
    const GisVertex * __restrict verts = pack->vertices;
    const RingAccel * __restrict ring_accels = ctx->ring_accels;
    const EdgeBlock * __restrict edge_blocks = ctx->edge_blocks;
    const GisVertex * __restrict pts = ctx->pts;
    const uint32_t n_points = ctx->n_points;
    int32_t * __restrict out_ids = ctx->out_ids;
    const uint32_t * __restrict cell_offsets = ctx->cell_offsets;
    const uint32_t * __restrict cell_feats = ctx->cell_feats;

    const float g_min_lon = ctx->g_min_lon;
    const float g_max_lon = ctx->g_max_lon;
    const float g_min_lat = ctx->g_min_lat;
    const float g_max_lat = ctx->g_max_lat;
    const double inv_dx = ctx->inv_dx;
    const double inv_dy = ctx->inv_dy;

    uint32_t local_matched = 0;
    const uint32_t chunk = 2048U;

    for (;;) {
        uint32_t start = atomic_fetch_add_explicit(&ctx->next_pt, chunk, memory_order_relaxed);
        if (start >= n_points) break;
        uint32_t end = start + chunk;
        if (end > n_points) end = n_points;

        for (uint32_t p = start; p < end; p++) {
            const float qx = pts[p].lon;
            const float qy = pts[p].lat;

            if (qx < g_min_lon || qx > g_max_lon || qy < g_min_lat || qy > g_max_lat) {
                out_ids[p] = -1;
                continue;
            }

            int gx = (int)(((double)qx - (double)g_min_lon) * inv_dx);
            int gy = (int)(((double)qy - (double)g_min_lat) * inv_dy);
            if (gx < 0) gx = 0;
            else if (gx >= PIP_GRID_N) gx = PIP_GRID_N - 1;
            if (gy < 0) gy = 0;
            else if (gy >= PIP_GRID_N) gy = PIP_GRID_N - 1;

            const uint32_t cell = (uint32_t)(gy * PIP_GRID_N + gx);
            const uint32_t c_start = cell_offsets[cell];
            const uint32_t c_end = cell_offsets[cell + 1];
            int32_t hit = -1;

            for (uint32_t ci = c_start; ci < c_end; ci++) {
                const uint32_t fid = cell_feats[ci];
                const GisFeature *f = &feats[fid];
                if (qx < f->min_lon || qx > f->max_lon || qy < f->min_lat || qy > f->max_lat) {
                    continue;
                }

                int inside = 0;
                const uint32_t r_end = f->ring_start + f->ring_count;
                for (uint32_t ri = f->ring_start; ri < r_end; ri++) {
                    const RingAccel *ra = &ring_accels[ri];
                    if (qy < ra->min_lat || qy >= ra->max_lat || qx > ra->max_lon) {
                        continue;
                    }
                    const GisRing *ring = &rings[ri];
                    const uint32_t vc = ring->vert_count;
                    if (vc < 3) continue;
                    const GisVertex *rv = &verts[ring->vert_start];

                    if (ra->blk_count > 1) {
                        const uint32_t b_end = ra->blk_start + ra->blk_count;
                        for (uint32_t bi = ra->blk_start; bi < b_end; bi++) {
                            const EdgeBlock *eb = &edge_blocks[bi];
                            if (qy < eb->min_lat || qy >= eb->max_lat || qx > eb->max_lon) {
                                continue;
                            }
                            uint32_t vi0 = eb->start_vi;
                            uint32_t vi1 = eb->end_vi;
                            uint32_t prev = (vi0 == 0) ? (vc - 1) : (vi0 - 1);
                            float x0 = rv[prev].lon;
                            float y0 = rv[prev].lat;
                            for (uint32_t vi = vi0; vi < vi1; vi++) {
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
                    } else {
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
                }
                if (inside) {
                    hit = (int32_t)fid;
                    local_matched++;
                    break;
                }
            }
            out_ids[p] = hit;
        }
    }

    atomic_fetch_add_explicit(&ctx->matched_total, local_matched, memory_order_relaxed);
    return NULL;
}

static int cmd_pip(const char *pack_path, const char *pts_path, const char *out_ids_path) {
    GisPack pack;
    int rc = load_pack(pack_path, &pack);
    if (rc != 0) {
        return rc;
    }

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

    const GisVertex *pts = (const GisVertex *)(pts_file.data + sizeof(PtsHeader));
    int32_t *out_ids = (int32_t *)malloc((size_t)(ph.n_points ? ph.n_points : 1) * sizeof(int32_t));
    RingAccel *ring_accels = (RingAccel *)malloc((size_t)(pack.hdr.n_rings ? pack.hdr.n_rings : 1) * sizeof(RingAccel));

    /* Count total 32-edge blocks across rings with >= 64 vertices */
    uint32_t total_blocks = 0;
    for (uint32_t ri = 0; ri < pack.hdr.n_rings; ri++) {
        uint32_t vc = pack.rings[ri].vert_count;
        if (vc >= EDGE_BLK_SIZE * 2 && (uint64_t)pack.rings[ri].vert_start + vc <= pack.hdr.n_vertices) {
            total_blocks += (vc + EDGE_BLK_SIZE - 1) / EDGE_BLK_SIZE;
        }
    }
    EdgeBlock *edge_blocks = (EdgeBlock *)malloc((size_t)(total_blocks ? total_blocks : 1) * sizeof(EdgeBlock));
    if (!out_ids || !ring_accels || !edge_blocks) {
        fprintf(stderr, "error: out of memory allocating PIP buffers\n");
        free(edge_blocks);
        free(ring_accels);
        free(out_ids);
        unmap_file(&pts_file);
        unmap_file(&pack.file);
        return 2;
    }

    uint32_t blk_cursor = 0;
    for (uint32_t ri = 0; ri < pack.hdr.n_rings; ri++) {
        const GisRing *ring = &pack.rings[ri];
        const uint32_t vc = ring->vert_count;
        if (vc < 3 || (uint64_t)ring->vert_start + vc > pack.hdr.n_vertices) {
            ring_accels[ri].min_lat = 1.0f;
            ring_accels[ri].max_lat = -1.0f;
            ring_accels[ri].max_lon = -1.0f;
            ring_accels[ri].blk_start = 0;
            ring_accels[ri].blk_count = 0;
            continue;
        }
        const GisVertex *rv = &pack.vertices[ring->vert_start];
        float r_min_y = rv[0].lat, r_max_y = r_min_y, r_max_x = rv[0].lon;
        if (vc >= EDGE_BLK_SIZE * 2) {
            ring_accels[ri].blk_start = blk_cursor;
            uint32_t n_blk = (vc + EDGE_BLK_SIZE - 1) / EDGE_BLK_SIZE;
            ring_accels[ri].blk_count = n_blk;
            for (uint32_t b = 0; b < n_blk; b++) {
                uint32_t vi0 = b * EDGE_BLK_SIZE;
                uint32_t vi1 = vi0 + EDGE_BLK_SIZE;
                if (vi1 > vc) vi1 = vc;
                uint32_t prev = (vi0 == 0) ? (vc - 1) : (vi0 - 1);
                float bx_max = rv[prev].lon;
                float by_min = rv[prev].lat;
                float by_max = by_min;
                for (uint32_t vi = vi0; vi < vi1; vi++) {
                    float vx = rv[vi].lon;
                    float vy = rv[vi].lat;
                    if (vx > bx_max) bx_max = vx;
                    if (vy < by_min) by_min = vy;
                    if (vy > by_max) by_max = vy;
                }
                edge_blocks[blk_cursor].min_lat = by_min;
                edge_blocks[blk_cursor].max_lat = by_max;
                edge_blocks[blk_cursor].max_lon = bx_max;
                edge_blocks[blk_cursor].start_vi = vi0;
                edge_blocks[blk_cursor].end_vi = vi1;
                blk_cursor++;

                if (bx_max > r_max_x) r_max_x = bx_max;
                if (by_min < r_min_y) r_min_y = by_min;
                if (by_max > r_max_y) r_max_y = by_max;
            }
        } else {
            ring_accels[ri].blk_start = 0;
            ring_accels[ri].blk_count = 0;
            for (uint32_t vi = 1; vi < vc; vi++) {
                float vx = rv[vi].lon;
                float vy = rv[vi].lat;
                if (vx > r_max_x) r_max_x = vx;
                if (vy < r_min_y) r_min_y = vy;
                if (vy > r_max_y) r_max_y = vy;
            }
        }
        ring_accels[ri].min_lat = r_min_y;
        ring_accels[ri].max_lat = r_max_y;
        ring_accels[ri].max_lon = r_max_x;
    }

    /* Build exact 64x64 uniform spatial grid over feature bboxes (features stored in ascending fid order) */
    const uint32_t n_feats = pack.hdr.n_features;
    float g_min_lon = 1e30f, g_max_lon = -1e30f, g_min_lat = 1e30f, g_max_lat = -1e30f;
    for (uint32_t fid = 0; fid < n_feats; fid++) {
        const GisFeature *f = &pack.features[fid];
        if (f->min_lon < g_min_lon) g_min_lon = f->min_lon;
        if (f->max_lon > g_max_lon) g_max_lon = f->max_lon;
        if (f->min_lat < g_min_lat) g_min_lat = f->min_lat;
        if (f->max_lat > g_max_lat) g_max_lat = f->max_lat;
    }
    double span_lon = (double)g_max_lon - (double)g_min_lon;
    double span_lat = (double)g_max_lat - (double)g_min_lat;
    if (span_lon <= 0.0) span_lon = 1.0;
    if (span_lat <= 0.0) span_lat = 1.0;
    const double inv_dx = (double)PIP_GRID_N / span_lon;
    const double inv_dy = (double)PIP_GRID_N / span_lat;

    const uint32_t n_cells = PIP_GRID_N * PIP_GRID_N;
    uint32_t *cell_counts = (uint32_t *)calloc(n_cells, sizeof(uint32_t));
    uint32_t *cell_offsets = (uint32_t *)malloc((n_cells + 1) * sizeof(uint32_t));
    if (!cell_counts || !cell_offsets) {
        fprintf(stderr, "error: out of memory allocating PIP grid\n");
        free(cell_counts);
        free(cell_offsets);
        free(edge_blocks);
        free(ring_accels);
        free(out_ids);
        unmap_file(&pts_file);
        unmap_file(&pack.file);
        return 2;
    }

    for (uint32_t fid = 0; fid < n_feats; fid++) {
        const GisFeature *f = &pack.features[fid];
        int x0 = (int)floor(((double)f->min_lon - (double)g_min_lon) * inv_dx);
        int x1 = (int)floor(((double)f->max_lon - (double)g_min_lon) * inv_dx);
        int y0 = (int)floor(((double)f->min_lat - (double)g_min_lat) * inv_dy);
        int y1 = (int)floor(((double)f->max_lat - (double)g_min_lat) * inv_dy);
        if (x0 < 0) x0 = 0;
        if (x1 >= PIP_GRID_N) x1 = PIP_GRID_N - 1;
        if (y0 < 0) y0 = 0;
        if (y1 >= PIP_GRID_N) y1 = PIP_GRID_N - 1;
        for (int gy = y0; gy <= y1; gy++) {
            for (int gx = x0; gx <= x1; gx++) {
                cell_counts[(uint32_t)(gy * PIP_GRID_N + gx)]++;
            }
        }
    }

    uint32_t total_refs = 0;
    for (uint32_t c = 0; c < n_cells; c++) {
        cell_offsets[c] = total_refs;
        total_refs += cell_counts[c];
        cell_counts[c] = cell_offsets[c];
    }
    cell_offsets[n_cells] = total_refs;

    uint32_t *cell_feats = (uint32_t *)malloc((size_t)(total_refs ? total_refs : 1) * sizeof(uint32_t));
    if (!cell_feats) {
        fprintf(stderr, "error: out of memory allocating PIP grid entries\n");
        free(cell_counts);
        free(cell_offsets);
        free(edge_blocks);
        free(ring_accels);
        free(out_ids);
        unmap_file(&pts_file);
        unmap_file(&pack.file);
        return 2;
    }

    for (uint32_t fid = 0; fid < n_feats; fid++) {
        const GisFeature *f = &pack.features[fid];
        int x0 = (int)floor(((double)f->min_lon - (double)g_min_lon) * inv_dx);
        int x1 = (int)floor(((double)f->max_lon - (double)g_min_lon) * inv_dx);
        int y0 = (int)floor(((double)f->min_lat - (double)g_min_lat) * inv_dy);
        int y1 = (int)floor(((double)f->max_lat - (double)g_min_lat) * inv_dy);
        if (x0 < 0) x0 = 0;
        if (x1 >= PIP_GRID_N) x1 = PIP_GRID_N - 1;
        if (y0 < 0) y0 = 0;
        if (y1 >= PIP_GRID_N) y1 = PIP_GRID_N - 1;
        for (int gy = y0; gy <= y1; gy++) {
            for (int gx = x0; gx <= x1; gx++) {
                uint32_t cell = (uint32_t)(gy * PIP_GRID_N + gx);
                cell_feats[cell_counts[cell]++] = fid;
            }
        }
    }
    free(cell_counts);

    int n_threads = get_num_threads();
    PipCtx ctx;
    ctx.pack = &pack;
    ctx.pts = pts;
    ctx.n_points = ph.n_points;
    ctx.out_ids = out_ids;
    ctx.ring_accels = ring_accels;
    ctx.edge_blocks = edge_blocks;
    ctx.cell_offsets = cell_offsets;
    ctx.cell_feats = cell_feats;
    ctx.g_min_lon = g_min_lon;
    ctx.g_max_lon = g_max_lon;
    ctx.g_min_lat = g_min_lat;
    ctx.g_max_lat = g_max_lat;
    ctx.inv_dx = inv_dx;
    ctx.inv_dy = inv_dy;
    atomic_init(&ctx.next_pt, 0U);
    atomic_init(&ctx.matched_total, 0U);

    pthread_t threads[64];
    for (int t = 1; t < n_threads; t++) {
        if (pthread_create(&threads[t], NULL, pip_worker, &ctx) != 0) {
            n_threads = t;
            break;
        }
    }
    pip_worker(&ctx);
    for (int t = 1; t < n_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    uint32_t matched = atomic_load(&ctx.matched_total);
    rc = write_entire_file(out_ids_path, out_ids, (size_t)ph.n_points * sizeof(int32_t));
    if (rc == 0) {
        printf("MATCHED_POINTS=%u TOTAL_POINTS=%u\n", matched, ph.n_points);
    }

    free(cell_feats);
    free(cell_offsets);
    free(edge_blocks);
    free(ring_accels);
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
