#ifndef OVERRIDE2_MELLISUGA_CORE_H
#define OVERRIDE2_MELLISUGA_CORE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Locked OVERRIDE-2 Mellisuga v0.1 architecture dimensions */
#define MEL_FS              500.0f
#define MEL_DT              (1.0f / 500.0f)
#define MEL_D_RAW           6
#define MEL_D_IN            24
#define MEL_D_RFF           18
#define MEL_N_OSC           32
#define MEL_D_CTX           64
#define MEL_D_HID           128
#define MEL_TEACHER_HALF    150
#define MEL_TEACHER_WIN     301   /* 2 * 150 + 1 */
#define MEL_HIST_CAP        512   /* power of 2 ring buffer >= 301 */
#define MEL_HIST_MASK       (MEL_HIST_CAP - 1)

#define MEL_N_RES_OSC       8
#define MEL_RES_IN          21
#define MEL_D_SDM           64
#define MEL_SDM_NSUB        16
#define MEL_SDM_SLOTS       256   /* 16 * 16 */
#define MEL_RES_HIST_CAP    128   /* power of 2 ring buffer >= 64 */
#define MEL_RES_HIST_MASK   (MEL_RES_HIST_CAP - 1)

typedef struct MellisugaEngine MellisugaEngine;

typedef struct {
    uint64_t total_steps;
    uint64_t sdm_activations;
    uint64_t ridge_updates;
    uint32_t clicks_learned;
    float    last_sdm_sim;
    int      last_sdm_fired;
    size_t   ram_bytes;
    int      simd_avx2;
} MellisugaStats;

/* Lifecycle */
MellisugaEngine *mellisuga_create(const char *model_path);
MellisugaEngine *mellisuga_create_from_memory(const void *data, size_t size);
void             mellisuga_destroy(MellisugaEngine *eng);

/* Personal profile persistence (saves/loads adapted tremor weights + PK-SDM click-jerk slots) */
int              mellisuga_save_profile(const MellisugaEngine *eng, const char *profile_path);
int              mellisuga_load_profile(MellisugaEngine *eng, const char *profile_path);

/* Reset transient filter/online state (keep_sdm=0 clears learned click-jerk slots too) */
void             mellisuga_reset(MellisugaEngine *eng, int keep_online_weights, int keep_sdm);

/* Runtime tuning & safety controls */
void             mellisuga_set_online_learning(MellisugaEngine *eng, int enabled);
void             mellisuga_set_learn_clicks_budget(MellisugaEngine *eng, int max_learn_clicks);
void             mellisuga_set_strength(MellisugaEngine *eng, float strength_0_to_1);
void             mellisuga_set_steady_click(MellisugaEngine *eng, int enabled);

/* Strictly causal 500 Hz hot-path step (ZERO heap allocations!) */
void             mellisuga_step(MellisugaEngine *eng, float raw_x, float raw_y,
                                float *out_x, float *out_y);

/* Notify engine of a left mouse button down event at the current step */
void             mellisuga_notify_click(MellisugaEngine *eng);

/* Query runtime diagnostics */
void             mellisuga_get_stats(const MellisugaEngine *eng, MellisugaStats *out);

/* Reference One-Euro Filter (Casiez et al., CHI 2012) for live A/B comparison */
typedef struct {
    float min_cutoff;
    float beta;
    float d_cutoff;
    float dt;
    float raw_prev[2];
    float x_prev[2];
    float dx_prev[2];
    int   initialized;
} OneEuro2D;

void one_euro_init(OneEuro2D *f, float min_cutoff, float beta, float d_cutoff, float dt);
void one_euro_reset(OneEuro2D *f);
void one_euro_step(OneEuro2D *f, float raw_x, float raw_y, float *out_x, float *out_y);

#ifdef __cplusplus
}
#endif

#endif /* OVERRIDE2_MELLISUGA_CORE_H */
