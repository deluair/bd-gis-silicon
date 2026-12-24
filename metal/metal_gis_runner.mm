/*
 * Apple M5 Metal GPU Compute Engine for bd-gis-silicon.
 *
 * Runtime-compiles metal/gis_metal.metal via [MTLDevice newLibraryWithSource:]
 * (ZERO Xcode CLI required) and executes 3 real Metal compute shaders directly
 * on Apple Silicon Unified Memory (MTLResourceStorageModeShared, zero copies!):
 *   1. gis_project_verts_gpu : Parallel Web Mercator projection of all vertices
 *   2. gis_ssaa_resolve_gpu  : Parallel 1600x2000 2x2 SSAA + coastline/border /256 resolve
 *   3. gis_pip_100k_gpu      : 100,000-thread GPU Point-in-Polygon spatial join
 *
 * CLI:
 *   ./build/metal_gis render <pack.bin> <out.ppm> [--bench]
 *   ./build/metal_gis pip <pack.bin> <points.bin> <out_ids.bin> [--bench]
 *
 * Compile:
 *   clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
 *       metal/metal_gis_runner.mm -o build/metal_gis
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vector>

static constexpr int OUT_W = 1600;
static constexpr int OUT_H = 2000;
static constexpr int SSAA  = 2;
static constexpr int SW    = OUT_W * SSAA;
static constexpr int SH    = OUT_H * SSAA;
static constexpr int PAD_X = 128;
static constexpr int PAD_Y = 160;

static constexpr int RASTER_STRIP_H  = 100;
static constexpr int N_RASTER_STRIPS = SH / RASTER_STRIP_H; /* 40 strips */
static constexpr int PIP_GRID_N      = 64;
static constexpr uint32_t EDGE_BLK_SIZE = 32;
static constexpr uint32_t MERC_LUT_N    = 256;
static constexpr int BENCH_ITERS     = 10;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct GisHeader {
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
};

struct GisFeature {
    uint32_t ring_start;
    uint32_t ring_count;
    float min_lon;
    float max_lon;
    float min_lat;
    float max_lat;
    float norm_val;
    uint32_t color_rgb;
};

struct GisRing {
    uint32_t feat_id;
    uint32_t vert_start;
    uint32_t vert_count;
    uint32_t pad;
};

struct GisVertex {
    float lon;
    float lat;
};

struct PtsHeader {
    char magic[8];
    uint32_t n_points;
    uint32_t pad;
};

struct EdgeBlock {
    float min_lat;
    float max_lat;
    float max_lon;
    uint32_t start_vi;
    uint32_t end_vi;
    uint32_t pad;
};

struct RingAccel {
    float min_lat;
    float max_lat;
    float max_lon;
    uint32_t blk_start;
    uint32_t blk_count;
    uint32_t pad;
};

struct MercPolyGpu {
    float lat_c;
    float c0_hi;
    float c0_lo;
    float c1;
    float c2;
    float c3;
    float pad0;
    float pad1;
};

struct ProjectParams {
    uint32_t n_vertices;
    float lon_ref_hi;
    float lon_ref_lo;
    float kx_hi;
    float kx_lo;
    float off_x;
    float lat_min;
    float lat_max;
    float inv_lat_step;
    float max_my;
    float scale;
    float off_y;
};

struct PipParams {
    uint32_t n_points;
    uint32_t n_features;
    float g_min_lon;
    float g_max_lon;
    float g_min_lat;
    float g_max_lat;
    float inv_dx;
    float inv_dy;
};

struct MappedFile {
    uint8_t* data = nullptr;
    size_t size = 0;
    bool is_mmap = false;
};

struct GisPack {
    GisHeader hdr{};
    const GisFeature* features = nullptr;
    const GisRing* rings = nullptr;
    const GisVertex* vertices = nullptr;
    MappedFile file;
};

struct FeatSpan {
    int16_t fy0;
    int16_t fy1;
};

struct Edge {
    double x0;
    double y0;
    double x1;
    double y1;
    double inv_dy;
    int32_t next;
};

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1000.0 + static_cast<double>(ts.tv_nsec) * 1e-6;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int get_num_threads() {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 64) n = 64;
    return static_cast<int>(n);
}

static int map_entire_file(const char* path, MappedFile* mf) {
    mf->data = nullptr;
    mf->size = 0;
    mf->is_mmap = false;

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
    size_t size = static_cast<size_t>(st.st_size);
    if (size == 0) {
        close(fd);
        mf->data = static_cast<uint8_t*>(malloc(1));
        mf->size = 0;
        mf->is_mmap = false;
        return mf->data ? 0 : 2;
    }
    void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        fprintf(stderr, "error: mmap failed on '%s': %s\n", path, strerror(errno));
        return 2;
    }
    madvise(p, size, MADV_SEQUENTIAL);
    mf->data = static_cast<uint8_t*>(p);
    mf->size = size;
    mf->is_mmap = true;
    return 0;
}

static void unmap_file(MappedFile* mf) {
    if (!mf->data) return;
    if (mf->is_mmap) {
        munmap(mf->data, mf->size);
    } else {
        free(mf->data);
    }
    mf->data = nullptr;
    mf->size = 0;
    mf->is_mmap = false;
}

static int write_entire_file(const char* path, const void* buf, size_t n_bytes) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "error: cannot write '%s': %s\n", path, strerror(errno));
        return 2;
    }
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t left = n_bytes;
    while (left > 0) {
        ssize_t w = write(fd, p, left);
        if (w < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "error: write failed on '%s': %s\n", path, strerror(errno));
            close(fd);
            return 2;
        }
        p += static_cast<size_t>(w);
        left -= static_cast<size_t>(w);
    }
    if (close(fd) != 0) {
        fprintf(stderr, "error: close failed on '%s': %s\n", path, strerror(errno));
        return 2;
    }
    return 0;
}

static int load_pack(const char* path, GisPack* pack) {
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

    size_t off_feats  = 64;
    size_t feat_bytes = static_cast<size_t>(pack->hdr.n_features) * sizeof(GisFeature);
    size_t ring_bytes = static_cast<size_t>(pack->hdr.n_rings) * sizeof(GisRing);
    size_t vert_bytes = static_cast<size_t>(pack->hdr.n_vertices) * sizeof(GisVertex);
    size_t lut_bytes  = 768;

    size_t needed = off_feats + feat_bytes + ring_bytes + vert_bytes + lut_bytes;
    if (pack->file.size < needed) {
        fprintf(stderr, "error: '%s' truncated (got %zu, need %zu)\n", path, pack->file.size, needed);
        unmap_file(&pack->file);
        return 2;
    }

    pack->features = reinterpret_cast<const GisFeature*>(pack->file.data + off_feats);
    pack->rings    = reinterpret_cast<const GisRing*>(pack->file.data + off_feats + feat_bytes);
    pack->vertices = reinterpret_cast<const GisVertex*>(pack->file.data + off_feats + feat_bytes + ring_bytes);
    return 0;
}

static inline double mercator_x(double lon_deg) {
    return lon_deg * (M_PI / 180.0);
}

static inline double mercator_y(double lat_deg) {
    if (lat_deg < -85.0) lat_deg = -85.0;
    else if (lat_deg > 85.0) lat_deg = 85.0;
    return log(tan((M_PI * 0.25) + lat_deg * (M_PI / 360.0)));
}

static void build_gpu_merc_lat_lut(MercPolyGpu* lut, double lat_min, double lat_max,
                                   double max_my, double scale, double off_y,
                                   float& out_lat_min, float& out_lat_max, float& out_inv_step) {
    if (lat_min < -85.0) lat_min = -85.0;
    if (lat_max > 85.0) lat_max = 85.0;
    if (lat_max <= lat_min) {
        lat_min = -85.0;
        lat_max = 85.0;
    }
    double pad = (lat_max - lat_min) * 0.01 + 0.01;
    lat_min -= pad;
    lat_max += pad;
    if (lat_min < -85.0) lat_min = -85.0;
    if (lat_max > 85.0) lat_max = 85.0;

    out_lat_min  = static_cast<float>(lat_min);
    out_lat_max  = static_cast<float>(lat_max);
    double step  = (lat_max - lat_min) / static_cast<double>(MERC_LUT_N);
    out_inv_step = static_cast<float>(static_cast<double>(MERC_LUT_N) / (lat_max - lat_min));

    const double k = M_PI / 180.0;
    for (uint32_t i = 0; i < MERC_LUT_N; i++) {
        /* Anchor polynomial at exact float32 lat_c so (lat - lat_c) on GPU is exact */
        float lc_f = static_cast<float>(lat_min + (static_cast<double>(i) + 0.5) * step);
        double lc = static_cast<double>(lc_f);
        double r = lc * k;
        double sec = 1.0 / cos(r);
        double t = tan(r);

        double g0 = log(tan((M_PI * 0.25) + r * 0.5));
        double c0_d = (max_my - g0) * scale + off_y;
        double g1 = sec * k;
        double g2 = (sec * t) * (k * k * 0.5);
        double g3 = (sec * (1.0 + 2.0 * t * t)) * (k * k * k / 6.0);

        float c0_hi = static_cast<float>(c0_d);
        float c0_lo = static_cast<float>(c0_d - static_cast<double>(c0_hi));

        lut[i].lat_c = lc_f;
        lut[i].c0_hi = c0_hi;
        lut[i].c0_lo = c0_lo;
        lut[i].c1    = static_cast<float>(-g1 * scale);
        lut[i].c2    = static_cast<float>(-g2 * scale);
        lut[i].c3    = static_cast<float>(-g3 * scale);
        lut[i].pad0  = 0.0f;
        lut[i].pad1  = 0.0f;
    }
}

static inline void sort_floats(float* arr, size_t n) {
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

static NSString* resolve_metal_shader_source(std::string* out_path) {
    std::vector<std::string> candidates;

    char exe_buf[4096];
    uint32_t exe_sz = sizeof(exe_buf);
    if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
        char real_buf[PATH_MAX];
        const char* p = realpath(exe_buf, real_buf) ? real_buf : exe_buf;
        std::string exe_str(p);
        size_t slash = exe_str.find_last_of('/');
        if (slash != std::string::npos) {
            std::string dir = exe_str.substr(0, slash);
            candidates.push_back(dir + "/../metal/gis_metal.metal");
            candidates.push_back(dir + "/gis_metal.metal");
        }
    }
    candidates.push_back("metal/gis_metal.metal");
    candidates.push_back("/Users/ratna/bd-gis-silicon/metal/gis_metal.metal");

    for (const auto& cand : candidates) {
        NSString* nsPath = [NSString stringWithUTF8String:cand.c_str()];
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:nsPath
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (src != nil) {
            if (out_path) *out_path = cand;
            return src;
        }
    }
    return nil;
}

static id<MTLLibrary> compile_metal_library(id<MTLDevice> device) {
    std::string shader_path;
    NSString* src = resolve_metal_shader_source(&shader_path);
    if (!src) {
        fprintf(stderr, "error: cannot locate metal/gis_metal.metal\n");
        return nil;
    }

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }

    NSError* err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "error: Metal shader compile failed (%s): %s\n",
                shader_path.c_str(),
                err ? err.localizedDescription.UTF8String : "unknown error");
        return nil;
    }
    return lib;
}

/* Parallel CPU strip scanline rasterizer operating directly on Unified Memory buffers */
struct CpuRasterCtx {
    const GisPack* pack;
    const float* proj_xy; /* interleaved float2 from GPU gis_project_verts_gpu */
    const FeatSpan* feat_spans;
    int16_t* feat_buf;    /* MTLResourceStorageModeShared buffer */
    std::atomic<int> next_strip;
};

static void* cpu_raster_worker(void* arg) {
    CpuRasterCtx* ctx = static_cast<CpuRasterCtx*>(arg);
    const GisPack* pack = ctx->pack;
    const uint32_t n_feats = pack->hdr.n_features;
    const uint32_t n_rings = pack->hdr.n_rings;
    const uint32_t n_verts = pack->hdr.n_vertices;
    const GisFeature* feats = pack->features;
    const GisRing* rings = pack->rings;
    const float* proj_xy = ctx->proj_xy;
    const FeatSpan* spans = ctx->feat_spans;
    int16_t* feat_buf = ctx->feat_buf;

    int32_t bucket_head[RASTER_STRIP_H];
    std::vector<Edge> edges;
    edges.reserve(2048);
    std::vector<int32_t> active;
    active.reserve(2048);
    std::vector<float> xs;
    xs.reserve(128);

    for (;;) {
        int strip = ctx->next_strip.fetch_add(1, std::memory_order_relaxed);
        if (strip >= N_RASTER_STRIPS) break;

        const int sy0 = strip * RASTER_STRIP_H;
        const int sy1 = sy0 + RASTER_STRIP_H - 1;

        memset(&feat_buf[static_cast<size_t>(sy0) * SW], 0xFF,
               static_cast<size_t>(RASTER_STRIP_H) * SW * sizeof(int16_t));

        for (uint32_t fid = 0; fid < n_feats; fid++) {
            const int fy0 = spans[fid].fy0;
            const int fy1 = spans[fid].fy1;
            if (fy1 < sy0 || fy0 > sy1) continue;

            const int wy0 = (fy0 > sy0) ? fy0 : sy0;
            const int wy1 = (fy1 < sy1) ? fy1 : sy1;
            const int bh = wy1 - wy0 + 1;
            memset(bucket_head, 0xFF, static_cast<size_t>(bh) * sizeof(int32_t));
            edges.clear();

            const GisFeature* f = &feats[fid];
            if (static_cast<uint64_t>(f->ring_start) + f->ring_count > n_rings) continue;

            const double wy0_c = static_cast<double>(wy0) + 0.5;
            const double wy1_c = static_cast<double>(wy1) + 0.5;

            for (uint32_t r = 0; r < f->ring_count; r++) {
                const GisRing* ring = &rings[f->ring_start + r];
                const uint32_t vc = ring->vert_count;
                if (vc < 3) continue;
                if (static_cast<uint64_t>(ring->vert_start) + vc > n_verts) continue;

                const float* pv = &proj_xy[static_cast<size_t>(ring->vert_start) * 2];
                double px0 = static_cast<double>(pv[0]);
                double py0 = static_cast<double>(pv[1]);

                for (uint32_t i = 0; i < vc; i++) {
                    const uint32_t j = (i + 1 < vc) ? (i + 1) : 0;
                    const double px1 = static_cast<double>(pv[static_cast<size_t>(j) * 2]);
                    const double py1 = static_cast<double>(pv[static_cast<size_t>(j) * 2 + 1]);

                    double ex0 = px0, ey0 = py0, ex1 = px1, ey1 = py1;
                    px0 = px1;
                    py0 = py1;

                    if (ey0 == ey1) continue;
                    if (ey0 > ey1) {
                        std::swap(ex0, ex1);
                        std::swap(ey0, ey1);
                    }

                    if (ey1 <= wy0_c || ey0 > wy1_c) continue;

                    int y_start = static_cast<int>(ceil(ey0 - 0.5));
                    int y_end   = static_cast<int>(ceil(ey1 - 0.5)) - 1;
                    if (y_start < wy0) y_start = wy0;
                    if (y_end > wy1) y_end = wy1;
                    if (y_start > y_end) continue;

                    int bi = y_start - wy0;
                    int32_t edge_idx = static_cast<int32_t>(edges.size());
                    edges.push_back(Edge{ex0, ey0, ex1, ey1, (ex1 - ex0) / (ey1 - ey0), bucket_head[bi]});
                    bucket_head[bi] = edge_idx;
                }
            }

            if (edges.empty()) continue;

            active.clear();
            const int16_t fid16 = static_cast<int16_t>(fid);

            for (int y = wy0; y <= wy1; y++) {
                int bi = y - wy0;
                for (int32_t idx = bucket_head[bi]; idx != -1; idx = edges[idx].next) {
                    active.push_back(idx);
                }
                if (active.empty()) continue;

                const double yc = static_cast<double>(y) + 0.5;
                xs.clear();

                size_t write_pos = 0;
                for (size_t k = 0; k < active.size(); k++) {
                    const Edge& e = edges[active[k]];
                    if (yc >= e.y1) continue;
                    active[write_pos++] = active[k];
                    xs.push_back(static_cast<float>(e.x0 + (yc - e.y0) * e.inv_dy));
                }
                active.resize(write_pos);

                if (xs.size() < 2) continue;
                sort_floats(xs.data(), xs.size());

                int16_t* __restrict row = &feat_buf[static_cast<size_t>(y) * SW];
                for (size_t k = 0; k + 1 < xs.size(); k += 2) {
                    int x_start = static_cast<int>(ceil(static_cast<double>(xs[k]) - 0.5));
                    int x_end   = static_cast<int>(floor(static_cast<double>(xs[k + 1]) - 0.5));
                    if (x_start < 0) x_start = 0;
                    if (x_end >= SW) x_end = SW - 1;
                    for (int x = x_start; x <= x_end; x++) {
                        row[x] = fid16;
                    }
                }
            }
        }
    }
    return nullptr;
}

static void run_cpu_raster_mt(const GisPack* pack, const float* proj_xy,
                              const FeatSpan* feat_spans, int16_t* feat_buf, int n_threads) {
    CpuRasterCtx ctx;
    ctx.pack = pack;
    ctx.proj_xy = proj_xy;
    ctx.feat_spans = feat_spans;
    ctx.feat_buf = feat_buf;
    ctx.next_strip.store(0, std::memory_order_relaxed);

    pthread_t threads[64];
    int spawned = 0;
    for (int t = 1; t < n_threads; t++) {
        if (pthread_create(&threads[t], nullptr, cpu_raster_worker, &ctx) == 0) {
            spawned = t;
        } else {
            break;
        }
    }
    cpu_raster_worker(&ctx);
    for (int t = 1; t <= spawned; t++) {
        pthread_join(threads[t], nullptr);
    }
}

static int cmd_render(const char* pack_path, const char* out_ppm_path, bool bench_mode, double t_prog_start) {
    @autoreleasepool {
        GisPack pack;
        int rc = load_pack(pack_path, &pack);
        if (rc != 0) return rc;

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "error: no Metal GPU device available\n");
            unmap_file(&pack.file);
            return 2;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> lib = compile_metal_library(device);
        if (!queue || !lib) {
            unmap_file(&pack.file);
            return 2;
        }

        NSError* err = nil;
        id<MTLFunction> fnProj = [lib newFunctionWithName:@"gis_project_verts_gpu"];
        id<MTLFunction> fnSsaa = [lib newFunctionWithName:@"gis_ssaa_resolve_gpu"];
        if (!fnProj || !fnSsaa) {
            fprintf(stderr, "error: missing Metal compute kernels in gis_metal.metal\n");
            unmap_file(&pack.file);
            return 2;
        }

        id<MTLComputePipelineState> psoProj = [device newComputePipelineStateWithFunction:fnProj error:&err];
        if (!psoProj) {
            fprintf(stderr, "error: pipeline gis_project_verts_gpu failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            unmap_file(&pack.file);
            return 2;
        }
        id<MTLComputePipelineState> psoSsaa = [device newComputePipelineStateWithFunction:fnSsaa error:&err];
        if (!psoSsaa) {
            fprintf(stderr, "error: pipeline gis_ssaa_resolve_gpu failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            unmap_file(&pack.file);
            return 2;
        }

        const uint32_t n_verts = pack.hdr.n_vertices;
        const uint32_t n_feats = pack.hdr.n_features;
        const size_t total_sub = static_cast<size_t>(SW) * static_cast<size_t>(SH);
        const size_t ppm_hdr_len = 17;
        const size_t ppm_bytes = ppm_hdr_len + static_cast<size_t>(OUT_W) * static_cast<size_t>(OUT_H) * 3;

        /* Unified Memory shared buffers (zero host<->GPU copies on Apple M5!) */
        id<MTLBuffer> vertsBuf  = [device newBufferWithBytes:pack.vertices
                                                      length:std::max<size_t>(1, n_verts) * sizeof(GisVertex)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> projBuf   = [device newBufferWithLength:std::max<size_t>(1, n_verts) * sizeof(float) * 2
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> latLutBuf = [device newBufferWithLength:MERC_LUT_N * sizeof(MercPolyGpu)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> featBuf   = [device newBufferWithLength:total_sub * sizeof(int16_t)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> colorBuf  = [device newBufferWithLength:std::max<size_t>(1, n_feats) * sizeof(uint32_t)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> outPpmBuf = [device newBufferWithLength:ppm_bytes
                                                      options:MTLResourceStorageModeShared];
        if (!vertsBuf || !projBuf || !latLutBuf || !featBuf || !colorBuf || !outPpmBuf) {
            fprintf(stderr, "error: failed to allocate Metal shared buffers\n");
            unmap_file(&pack.file);
            return 2;
        }

        const double min_mx = static_cast<double>(pack.hdr.min_mx);
        const double max_mx = static_cast<double>(pack.hdr.max_mx);
        const double min_my = static_cast<double>(pack.hdr.min_my);
        const double max_my = static_cast<double>(pack.hdr.max_my);
        const double span_x = (max_mx > min_mx) ? (max_mx - min_mx) : 1.0;
        const double span_y = (max_my > min_my) ? (max_my - min_my) : 1.0;

        const double draw_w = static_cast<double>(SW - 2 * PAD_X);
        const double draw_h = static_cast<double>(SH - 2 * PAD_Y);
        const double sx = draw_w / span_x;
        const double sy = draw_h / span_y;
        const double scale = (sx < sy) ? sx : sy;
        const double off_x = (static_cast<double>(SW) - span_x * scale) * 0.5;
        const double off_y = (static_cast<double>(SH) - span_y * scale) * 0.5;

        double pack_min_lat = static_cast<double>(pack.hdr.min_lat);
        double pack_max_lat = static_cast<double>(pack.hdr.max_lat);

        /* Precompute per-feature vertical bounds and compact color LUT in Unified Memory */
        std::vector<FeatSpan> feat_spans(std::max<uint32_t>(1, n_feats));
        uint32_t* colors_ptr = static_cast<uint32_t*>([colorBuf contents]);
        for (uint32_t fid = 0; fid < n_feats; fid++) {
            const GisFeature* f = &pack.features[fid];
            colors_ptr[fid] = f->color_rgb;
            if (f->ring_count == 0 || static_cast<uint64_t>(f->ring_start) + f->ring_count > pack.hdr.n_rings) {
                feat_spans[fid] = FeatSpan{1, 0};
                continue;
            }
            if (static_cast<double>(f->min_lat) < pack_min_lat) pack_min_lat = static_cast<double>(f->min_lat);
            if (static_cast<double>(f->max_lat) > pack_max_lat) pack_max_lat = static_cast<double>(f->max_lat);

            double bx0 = (mercator_x(static_cast<double>(f->min_lon)) - min_mx) * scale + off_x;
            double bx1 = (mercator_x(static_cast<double>(f->max_lon)) - min_mx) * scale + off_x;
            double by0 = (max_my - mercator_y(static_cast<double>(f->max_lat))) * scale + off_y;
            double by1 = (max_my - mercator_y(static_cast<double>(f->min_lat))) * scale + off_y;
            if (bx1 < 0.0 || bx0 >= static_cast<double>(SW) || by1 < 0.0 || by0 >= static_cast<double>(SH)) {
                feat_spans[fid] = FeatSpan{1, 0};
                continue;
            }
            int fy0 = static_cast<int>(floor(by0));
            int fy1 = static_cast<int>(ceil(by1));
            if (fy0 < 0) fy0 = 0;
            if (fy1 >= SH) fy1 = SH - 1;
            feat_spans[fid] = (fy0 > fy1) ? FeatSpan{1, 0} : FeatSpan{static_cast<int16_t>(fy0), static_cast<int16_t>(fy1)};
        }

        const double lon_ref_d = min_mx * (180.0 / M_PI);
        const double kx_d      = (M_PI / 180.0) * scale;

        ProjectParams projParams{};
        projParams.n_vertices = n_verts;
        projParams.lon_ref_hi = static_cast<float>(lon_ref_d);
        projParams.lon_ref_lo = static_cast<float>(lon_ref_d - static_cast<double>(projParams.lon_ref_hi));
        projParams.kx_hi      = static_cast<float>(kx_d);
        projParams.kx_lo      = static_cast<float>(kx_d - static_cast<double>(projParams.kx_hi));
        projParams.off_x      = static_cast<float>(off_x);
        projParams.max_my     = static_cast<float>(max_my);
        projParams.scale      = static_cast<float>(scale);
        projParams.off_y      = static_cast<float>(off_y);

        build_gpu_merc_lat_lut(static_cast<MercPolyGpu*>([latLutBuf contents]),
                               pack_min_lat, pack_max_lat, max_my, scale, off_y,
                               projParams.lat_min, projParams.lat_max, projParams.inv_lat_step);

        const int n_threads = get_num_threads();
        const float* proj_ptr = static_cast<const float*>([projBuf contents]);
        int16_t* feat_ptr     = static_cast<int16_t*>([featBuf contents]);
        uint8_t* out_ppm_ptr  = static_cast<uint8_t*>([outPpmBuf contents]);
        memcpy(out_ppm_ptr, "P6\n1600 2000\n255\n", ppm_hdr_len);

        auto run_one_render = [&](double& gpu_proj_ms, double& cpu_raster_ms, double& gpu_ssaa_ms) {
            /* GPU Pass 1: Parallel Web Mercator vertex projection */
            id<MTLCommandBuffer> cbProj = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encProj = [cbProj computeCommandEncoder];
            [encProj setComputePipelineState:psoProj];
            [encProj setBuffer:vertsBuf  offset:0 atIndex:0];
            [encProj setBuffer:projBuf   offset:0 atIndex:1];
            [encProj setBytes:&projParams length:sizeof(ProjectParams) atIndex:2];
            [encProj setBuffer:latLutBuf offset:0 atIndex:3];
            NSUInteger tgProj = std::min<NSUInteger>(256, psoProj.maxTotalThreadsPerThreadgroup);
            NSUInteger nProjThreads = std::max<NSUInteger>(1, (n_verts + 3U) / 4U);
            [encProj dispatchThreads:MTLSizeMake(nProjThreads, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(tgProj, 1, 1)];
            [encProj endEncoding];
            [cbProj commit];
            [cbProj waitUntilCompleted];
            gpu_proj_ms = (cbProj.GPUEndTime - cbProj.GPUStartTime) * 1000.0;

            /* CPU Pass 2: 10-core parallel strip scanline fill on Unified Memory shared buffers */
            double tr0 = now_ms();
            run_cpu_raster_mt(&pack, proj_ptr, feat_spans.data(), feat_ptr, n_threads);
            cpu_raster_ms = now_ms() - tr0;

            /* GPU Pass 3: Parallel 1600x2000 2x2 SSAA + coastline/border /256 resolve */
            id<MTLCommandBuffer> cbSsaa = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encSsaa = [cbSsaa computeCommandEncoder];
            [encSsaa setComputePipelineState:psoSsaa];
            [encSsaa setBuffer:featBuf   offset:0 atIndex:0];
            [encSsaa setBuffer:colorBuf  offset:0 atIndex:1];
            [encSsaa setBuffer:outPpmBuf offset:0 atIndex:2];
            [encSsaa dispatchThreads:MTLSizeMake(OUT_W, OUT_H, 1)
               threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [encSsaa endEncoding];
            [cbSsaa commit];
            [cbSsaa waitUntilCompleted];
            gpu_ssaa_ms = (cbSsaa.GPUEndTime - cbSsaa.GPUStartTime) * 1000.0;
        };

        double gpu_proj_ms = 0.0, cpu_raster_ms = 0.0, gpu_ssaa_ms = 0.0;
        if (bench_mode) {
            /* 1 warmup + BENCH_ITERS measured iterations */
            run_one_render(gpu_proj_ms, cpu_raster_ms, gpu_ssaa_ms);

            std::vector<double> v_proj, v_raster, v_ssaa, v_gpu, v_hot;
            v_proj.reserve(BENCH_ITERS);
            v_raster.reserve(BENCH_ITERS);
            v_ssaa.reserve(BENCH_ITERS);
            v_gpu.reserve(BENCH_ITERS);
            v_hot.reserve(BENCH_ITERS);

            for (int it = 0; it < BENCH_ITERS; it++) {
                double th0 = now_ms();
                run_one_render(gpu_proj_ms, cpu_raster_ms, gpu_ssaa_ms);
                double hot_ms = now_ms() - th0;
                v_proj.push_back(gpu_proj_ms);
                v_raster.push_back(cpu_raster_ms);
                v_ssaa.push_back(gpu_ssaa_ms);
                v_gpu.push_back(gpu_proj_ms + gpu_ssaa_ms);
                v_hot.push_back(hot_ms);
            }

            rc = write_entire_file(out_ppm_path, out_ppm_ptr, ppm_bytes);
            double wall_ms = now_ms() - t_prog_start;
            if (rc == 0) {
                double med_gpu = median_of(v_gpu);
                double min_gpu = *std::min_element(v_gpu.begin(), v_gpu.end());
                double max_gpu = *std::max_element(v_gpu.begin(), v_gpu.end());
                printf("MODE=render\nDEVICE=%s\nBENCH_ITERS=%d\nN_FEATURES=%u\nN_RINGS=%u\nN_VERTICES=%u\n"
                       "GPU_PROJ_MS=%.3f\nCPU_RASTER_MS=%.3f\nGPU_SSAA_MS=%.3f\n"
                       "GPU_MS=%.3f\nGPU_MIN_MS=%.3f\nGPU_MAX_MS=%.3f\nHOT_RENDER_MS=%.3f\nWALL_MS=%.3f\n",
                       device.name.UTF8String, BENCH_ITERS, n_feats, pack.hdr.n_rings, n_verts,
                       median_of(v_proj), median_of(v_raster), median_of(v_ssaa),
                       med_gpu, min_gpu, max_gpu, median_of(v_hot), wall_ms);
            }
        } else {
            run_one_render(gpu_proj_ms, cpu_raster_ms, gpu_ssaa_ms);
            rc = write_entire_file(out_ppm_path, out_ppm_ptr, ppm_bytes);
            double wall_ms = now_ms() - t_prog_start;
            if (rc == 0) {
                printf("MODE=render\nDEVICE=%s\nN_FEATURES=%u\nN_RINGS=%u\nN_VERTICES=%u\n"
                       "GPU_PROJ_MS=%.3f\nCPU_RASTER_MS=%.3f\nGPU_SSAA_MS=%.3f\nGPU_MS=%.3f\nWALL_MS=%.3f\n",
                       device.name.UTF8String, n_feats, pack.hdr.n_rings, n_verts,
                       gpu_proj_ms, cpu_raster_ms, gpu_ssaa_ms, gpu_proj_ms + gpu_ssaa_ms, wall_ms);
            }
        }

        unmap_file(&pack.file);
        return rc;
    }
}

static int cmd_pip(const char* pack_path, const char* pts_path, const char* out_ids_path,
                   bool bench_mode, double t_prog_start) {
    @autoreleasepool {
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
        size_t needed_pts = sizeof(PtsHeader) + static_cast<size_t>(ph.n_points) * sizeof(GisVertex);
        if (pts_file.size < needed_pts) {
            fprintf(stderr, "error: '%s' truncated (got %zu, need %zu)\n", pts_path, pts_file.size, needed_pts);
            unmap_file(&pts_file);
            unmap_file(&pack.file);
            return 2;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "error: no Metal GPU device available\n");
            unmap_file(&pts_file);
            unmap_file(&pack.file);
            return 2;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLLibrary> lib = compile_metal_library(device);
        if (!queue || !lib) {
            unmap_file(&pts_file);
            unmap_file(&pack.file);
            return 2;
        }

        NSError* err = nil;
        id<MTLFunction> fnPip = [lib newFunctionWithName:@"gis_pip_100k_gpu"];
        if (!fnPip) {
            fprintf(stderr, "error: missing gis_pip_100k_gpu kernel\n");
            unmap_file(&pts_file);
            unmap_file(&pack.file);
            return 2;
        }
        id<MTLComputePipelineState> psoPip = [device newComputePipelineStateWithFunction:fnPip error:&err];
        if (!psoPip) {
            fprintf(stderr, "error: pipeline gis_pip_100k_gpu failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            unmap_file(&pts_file);
            unmap_file(&pack.file);
            return 2;
        }

        const uint32_t n_feats = pack.hdr.n_features;
        const uint32_t n_rings = pack.hdr.n_rings;
        const uint32_t n_verts = pack.hdr.n_vertices;
        const uint32_t n_pts   = ph.n_points;
        const GisVertex* pts   = reinterpret_cast<const GisVertex*>(pts_file.data + sizeof(PtsHeader));

        /* Count 32-edge blocks for large rings */
        uint32_t total_blocks = 0;
        for (uint32_t ri = 0; ri < n_rings; ri++) {
            uint32_t vc = pack.rings[ri].vert_count;
            if (vc >= EDGE_BLK_SIZE * 2 && static_cast<uint64_t>(pack.rings[ri].vert_start) + vc <= n_verts) {
                total_blocks += (vc + EDGE_BLK_SIZE - 1) / EDGE_BLK_SIZE;
            }
        }

        id<MTLBuffer> ringAccelBuf = [device newBufferWithLength:std::max<uint32_t>(1, n_rings) * sizeof(RingAccel)
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> edgeBlkBuf   = [device newBufferWithLength:std::max<uint32_t>(1, total_blocks) * sizeof(EdgeBlock)
                                                         options:MTLResourceStorageModeShared];
        if (!ringAccelBuf || !edgeBlkBuf) {
            fprintf(stderr, "error: failed to allocate ring/edge accel buffers\n");
            unmap_file(&pts_file);
            unmap_file(&pack.file);
            return 2;
        }

        RingAccel* r_accels = static_cast<RingAccel*>([ringAccelBuf contents]);
        EdgeBlock* e_blocks = static_cast<EdgeBlock*>([edgeBlkBuf contents]);
        uint32_t blk_cursor = 0;

        for (uint32_t ri = 0; ri < n_rings; ri++) {
            const GisRing& ring = pack.rings[ri];
            const uint32_t vc = ring.vert_count;
            if (vc < 3 || static_cast<uint64_t>(ring.vert_start) + vc > n_verts) {
                r_accels[ri] = RingAccel{1.0f, -1.0f, -1.0f, 0, 0, 0};
                continue;
            }
            const GisVertex* rv = &pack.vertices[ring.vert_start];
            float r_min_y = rv[0].lat, r_max_y = r_min_y, r_max_x = rv[0].lon;
            if (vc >= EDGE_BLK_SIZE * 2) {
                uint32_t blk_start = blk_cursor;
                uint32_t n_blk = (vc + EDGE_BLK_SIZE - 1) / EDGE_BLK_SIZE;
                for (uint32_t b = 0; b < n_blk; b++) {
                    uint32_t vi0 = b * EDGE_BLK_SIZE;
                    uint32_t vi1 = std::min(vi0 + EDGE_BLK_SIZE, vc);
                    uint32_t prev = (vi0 == 0) ? (vc - 1) : (vi0 - 1);
                    float bx_max = rv[prev].lon;
                    float by_min = rv[prev].lat;
                    float by_max = by_min;
                    for (uint32_t vi = vi0; vi < vi1; vi++) {
                        if (rv[vi].lon > bx_max) bx_max = rv[vi].lon;
                        if (rv[vi].lat < by_min) by_min = rv[vi].lat;
                        if (rv[vi].lat > by_max) by_max = rv[vi].lat;
                    }
                    e_blocks[blk_cursor++] = EdgeBlock{by_min, by_max, bx_max, vi0, vi1, 0};
                    if (bx_max > r_max_x) r_max_x = bx_max;
                    if (by_min < r_min_y) r_min_y = by_min;
                    if (by_max > r_max_y) r_max_y = by_max;
                }
                r_accels[ri] = RingAccel{r_min_y, r_max_y, r_max_x, blk_start, n_blk, 0};
            } else {
                for (uint32_t vi = 1; vi < vc; vi++) {
                    if (rv[vi].lon > r_max_x) r_max_x = rv[vi].lon;
                    if (rv[vi].lat < r_min_y) r_min_y = rv[vi].lat;
                    if (rv[vi].lat > r_max_y) r_max_y = rv[vi].lat;
                }
                r_accels[ri] = RingAccel{r_min_y, r_max_y, r_max_x, 0, 0, 0};
            }
        }

        /* Build 64x64 uniform bbox spatial grid in Unified Memory */
        float g_min_lon = 1e30f, g_max_lon = -1e30f, g_min_lat = 1e30f, g_max_lat = -1e30f;
        for (uint32_t fid = 0; fid < n_feats; fid++) {
            const GisFeature& f = pack.features[fid];
            if (f.min_lon < g_min_lon) g_min_lon = f.min_lon;
            if (f.max_lon > g_max_lon) g_max_lon = f.max_lon;
            if (f.min_lat < g_min_lat) g_min_lat = f.min_lat;
            if (f.max_lat > g_max_lat) g_max_lat = f.max_lat;
        }
        double span_lon = static_cast<double>(g_max_lon) - static_cast<double>(g_min_lon);
        double span_lat = static_cast<double>(g_max_lat) - static_cast<double>(g_min_lat);
        if (span_lon <= 0.0) span_lon = 1.0;
        if (span_lat <= 0.0) span_lat = 1.0;
        const double inv_dx_d = static_cast<double>(PIP_GRID_N) / span_lon;
        const double inv_dy_d = static_cast<double>(PIP_GRID_N) / span_lat;

        const uint32_t n_cells = PIP_GRID_N * PIP_GRID_N;
        std::vector<uint32_t> cell_counts(n_cells, 0);
        for (uint32_t fid = 0; fid < n_feats; fid++) {
            const GisFeature& f = pack.features[fid];
            int x0 = static_cast<int>(floor((static_cast<double>(f.min_lon) - static_cast<double>(g_min_lon)) * inv_dx_d - 1e-4));
            int x1 = static_cast<int>(floor((static_cast<double>(f.max_lon) - static_cast<double>(g_min_lon)) * inv_dx_d + 1e-4));
            int y0 = static_cast<int>(floor((static_cast<double>(f.min_lat) - static_cast<double>(g_min_lat)) * inv_dy_d - 1e-4));
            int y1 = static_cast<int>(floor((static_cast<double>(f.max_lat) - static_cast<double>(g_min_lat)) * inv_dy_d + 1e-4));
            x0 = std::max(0, std::min(PIP_GRID_N - 1, x0));
            x1 = std::max(0, std::min(PIP_GRID_N - 1, x1));
            y0 = std::max(0, std::min(PIP_GRID_N - 1, y0));
            y1 = std::max(0, std::min(PIP_GRID_N - 1, y1));
            for (int gy = y0; gy <= y1; gy++) {
                for (int gx = x0; gx <= x1; gx++) {
                    cell_counts[static_cast<uint32_t>(gy * PIP_GRID_N + gx)]++;
                }
            }
        }

        id<MTLBuffer> cellOffBuf = [device newBufferWithLength:(n_cells + 1) * sizeof(uint32_t)
                                                       options:MTLResourceStorageModeShared];
        uint32_t* cell_offsets = static_cast<uint32_t*>([cellOffBuf contents]);
        uint32_t total_refs = 0;
        for (uint32_t c = 0; c < n_cells; c++) {
            cell_offsets[c] = total_refs;
            total_refs += cell_counts[c];
            cell_counts[c] = cell_offsets[c];
        }
        cell_offsets[n_cells] = total_refs;

        id<MTLBuffer> cellFeatsBuf = [device newBufferWithLength:std::max<uint32_t>(1, total_refs) * sizeof(uint32_t)
                                                         options:MTLResourceStorageModeShared];
        uint32_t* cell_feats = static_cast<uint32_t*>([cellFeatsBuf contents]);
        for (uint32_t fid = 0; fid < n_feats; fid++) {
            const GisFeature& f = pack.features[fid];
            int x0 = static_cast<int>(floor((static_cast<double>(f.min_lon) - static_cast<double>(g_min_lon)) * inv_dx_d - 1e-4));
            int x1 = static_cast<int>(floor((static_cast<double>(f.max_lon) - static_cast<double>(g_min_lon)) * inv_dx_d + 1e-4));
            int y0 = static_cast<int>(floor((static_cast<double>(f.min_lat) - static_cast<double>(g_min_lat)) * inv_dy_d - 1e-4));
            int y1 = static_cast<int>(floor((static_cast<double>(f.max_lat) - static_cast<double>(g_min_lat)) * inv_dy_d + 1e-4));
            x0 = std::max(0, std::min(PIP_GRID_N - 1, x0));
            x1 = std::max(0, std::min(PIP_GRID_N - 1, x1));
            y0 = std::max(0, std::min(PIP_GRID_N - 1, y0));
            y1 = std::max(0, std::min(PIP_GRID_N - 1, y1));
            for (int gy = y0; gy <= y1; gy++) {
                for (int gx = x0; gx <= x1; gx++) {
                    uint32_t cell = static_cast<uint32_t>(gy * PIP_GRID_N + gx);
                    cell_feats[cell_counts[cell]++] = fid;
                }
            }
        }

        id<MTLBuffer> featsBuf  = [device newBufferWithBytes:pack.features
                                                      length:std::max<uint32_t>(1, n_feats) * sizeof(GisFeature)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> ringsBuf  = [device newBufferWithBytes:pack.rings
                                                      length:std::max<uint32_t>(1, n_rings) * sizeof(GisRing)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> vertsBuf  = [device newBufferWithBytes:pack.vertices
                                                      length:std::max<uint32_t>(1, n_verts) * sizeof(GisVertex)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> ptsBuf    = [device newBufferWithBytes:pts
                                                      length:std::max<uint32_t>(1, n_pts) * sizeof(GisVertex)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> outIdsBuf = [device newBufferWithLength:std::max<uint32_t>(1, n_pts) * sizeof(int32_t)
                                                      options:MTLResourceStorageModeShared];

        if (!featsBuf || !ringsBuf || !vertsBuf || !ptsBuf || !outIdsBuf || !cellOffBuf || !cellFeatsBuf) {
            fprintf(stderr, "error: failed to allocate Metal shared buffers for PIP\n");
            unmap_file(&pts_file);
            unmap_file(&pack.file);
            return 2;
        }

        PipParams pipParams{};
        pipParams.n_points   = n_pts;
        pipParams.n_features = n_feats;
        pipParams.g_min_lon  = g_min_lon;
        pipParams.g_max_lon  = g_max_lon;
        pipParams.g_min_lat  = g_min_lat;
        pipParams.g_max_lat  = g_max_lat;
        pipParams.inv_dx     = static_cast<float>(inv_dx_d);
        pipParams.inv_dy     = static_cast<float>(inv_dy_d);

        NSUInteger tgPip = std::min<NSUInteger>(256, psoPip.maxTotalThreadsPerThreadgroup);

        auto run_one_pip = [&]() -> double {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoPip];
            [enc setBuffer:featsBuf     offset:0 atIndex:0];
            [enc setBuffer:ringsBuf     offset:0 atIndex:1];
            [enc setBuffer:vertsBuf     offset:0 atIndex:2];
            [enc setBuffer:ptsBuf       offset:0 atIndex:3];
            [enc setBuffer:outIdsBuf    offset:0 atIndex:4];
            [enc setBuffer:cellOffBuf   offset:0 atIndex:5];
            [enc setBuffer:cellFeatsBuf offset:0 atIndex:6];
            [enc setBuffer:ringAccelBuf offset:0 atIndex:7];
            [enc setBuffer:edgeBlkBuf   offset:0 atIndex:8];
            [enc setBytes:&pipParams length:sizeof(PipParams) atIndex:9];
            [enc dispatchThreads:MTLSizeMake(std::max<uint32_t>(1, n_pts), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgPip, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        };

        double gpu_ms = 0.0;
        std::vector<double> v_gpu, v_hot;
        if (bench_mode) {
            (void)run_one_pip(); /* warmup */
            v_gpu.reserve(BENCH_ITERS);
            v_hot.reserve(BENCH_ITERS);
            for (int it = 0; it < BENCH_ITERS; it++) {
                double th0 = now_ms();
                double g = run_one_pip();
                v_hot.push_back(now_ms() - th0);
                v_gpu.push_back(g);
            }
            gpu_ms = median_of(v_gpu);
        } else {
            gpu_ms = run_one_pip();
        }

        const int32_t* out_ids = static_cast<const int32_t*>([outIdsBuf contents]);
        uint32_t matched = 0;
        for (uint32_t i = 0; i < n_pts; i++) {
            if (out_ids[i] >= 0) matched++;
        }

        rc = write_entire_file(out_ids_path, out_ids, static_cast<size_t>(n_pts) * sizeof(int32_t));
        double wall_ms = now_ms() - t_prog_start;
        if (rc == 0) {
            if (bench_mode) {
                double min_gpu = *std::min_element(v_gpu.begin(), v_gpu.end());
                double max_gpu = *std::max_element(v_gpu.begin(), v_gpu.end());
                printf("MATCHED_POINTS=%u TOTAL_POINTS=%u\nMODE=pip\nDEVICE=%s\nBENCH_ITERS=%d\n"
                       "GPU_MS=%.3f\nGPU_MIN_MS=%.3f\nGPU_MAX_MS=%.3f\nHOT_PIP_MS=%.3f\nWALL_MS=%.3f\n",
                       matched, n_pts, device.name.UTF8String, BENCH_ITERS,
                       gpu_ms, min_gpu, max_gpu, median_of(v_hot), wall_ms);
            } else {
                printf("MATCHED_POINTS=%u TOTAL_POINTS=%u\nMODE=pip\nDEVICE=%s\nGPU_MS=%.3f\nWALL_MS=%.3f\n",
                       matched, n_pts, device.name.UTF8String, gpu_ms, wall_ms);
            }
        }

        unmap_file(&pts_file);
        unmap_file(&pack.file);
        return rc;
    }
}

int main(int argc, char** argv) {
    const double t_prog_start = now_ms();

    bool bench_mode = false;
    std::vector<const char*> pos;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) {
            bench_mode = true;
        } else {
            pos.push_back(argv[i]);
        }
    }

    if (pos.empty()) {
        fprintf(stderr, "usage:\n  %s render <pack.bin> <out.ppm> [--bench]\n  %s pip <pack.bin> <points.bin> <out_ids.bin> [--bench]\n",
                argv[0], argv[0]);
        return 1;
    }

    if (strcmp(pos[0], "render") == 0) {
        if (pos.size() != 3) {
            fprintf(stderr, "usage: %s render <pack.bin> <out.ppm> [--bench]\n", argv[0]);
            return 1;
        }
        return cmd_render(pos[1], pos[2], bench_mode, t_prog_start);
    }
    if (strcmp(pos[0], "pip") == 0) {
        if (pos.size() != 4) {
            fprintf(stderr, "usage: %s pip <pack.bin> <points.bin> <out_ids.bin> [--bench]\n", argv[0]);
            return 1;
        }
        return cmd_pip(pos[1], pos[2], pos[3], bench_mode, t_prog_start);
    }

    fprintf(stderr, "error: unknown command '%s'\n", pos[0]);
    return 1;
}
