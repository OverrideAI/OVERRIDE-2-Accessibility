#define _POSIX_C_SOURCE 199309L
#include "mellisuga_core.h"
#include "mellisuga_weights.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_us(void) {
    static double scale = 0.0;
    LARGE_INTEGER li;
    if (scale == 0.0) {
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        scale = 1e6 / (double)freq.QuadPart;
    }
    QueryPerformanceCounter(&li);
    return (double)li.QuadPart * scale;
}
#else
#include <time.h>
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
#endif

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double estimate_lag_ms(const float *p_vol, const float *p_est, uint32_t n) {
    if (n < 100) return 0.0;
    const int min_lag = -10, max_lag = 60;
    const int n_lags = max_lag - min_lag + 1;
    double scores[72];

    for (int li = 0; li < n_lags; ++li) {
        int lag = min_lag + li;
        double num = 0.0, da = 0.0, db = 0.0;
        uint32_t i_start = (lag < 0) ? (uint32_t)(-lag) : 0;
        uint32_t i_end   = (lag >= 0) ? (n - 1 - (uint32_t)lag) : (n - 1);
        for (uint32_t i = i_start; i < i_end; ++i) {
            uint32_t j = (uint32_t)((int)i + lag);
            double vtx = (double)(p_vol[2*(i+1)]   - p_vol[2*i]);
            double vty = (double)(p_vol[2*(i+1)+1] - p_vol[2*i+1]);
            double vex = (double)(p_est[2*(j+1)]   - p_est[2*j]);
            double vey = (double)(p_est[2*(j+1)+1] - p_est[2*j+1]);
            num += vtx * vex + vty * vey;
            da  += vtx * vtx + vty * vty;
            db  += vex * vex + vey * vey;
        }
        scores[li] = num / (sqrt(da * db) + 1e-12);
    }

    int best = 0;
    for (int li = 1; li < n_lags; ++li) {
        if (scores[li] > scores[best]) best = li;
    }
    double best_lag = (double)(min_lag + best);
    if (best > 0 && best < n_lags - 1) {
        double y0 = scores[best - 1], y1 = scores[best], y2 = scores[best + 1];
        double denom = y0 - 2.0 * y1 + y2;
        if (fabs(denom) > 1e-12) best_lag += 0.5 * (y0 - y2) / denom;
    }
    return best_lag * (double)MEL_DT * 1000.0;
}

typedef struct {
    double rmse_all;
    double rmse_reach;
    double rmse_hover;
    double supp_db;
    double lag_ms;
    double hit_rate;
    double click_err;
} EvalMetrics;

static EvalMetrics evaluate(const float *p_est, const float *p_raw, const float *p_vol,
                            const float *targets, const uint8_t *is_hover,
                            const int32_t *clicks, uint32_t n_clicks,
                            uint32_t T, uint32_t eval_start, float btn_rad) {
    EvalMetrics m = {0};
    double s_all = 0.0, s_hov = 0.0, s_rch = 0.0, s_raw_hov = 0.0;
    uint32_t n_all = 0, n_hov = 0, n_rch = 0;

    for (uint32_t i = eval_start; i < T; ++i) {
        double ex = (double)(p_est[2*i]   - p_vol[2*i]);
        double ey = (double)(p_est[2*i+1] - p_vol[2*i+1]);
        double e2 = ex*ex + ey*ey;
        s_all += e2;
        n_all++;
        if (is_hover[i]) {
            s_hov += e2;
            n_hov++;
            double rx = (double)(p_raw[2*i]   - p_vol[2*i]);
            double ry = (double)(p_raw[2*i+1] - p_vol[2*i+1]);
            s_raw_hov += rx*rx + ry*ry;
        } else {
            s_rch += e2;
            n_rch++;
        }
    }
    m.rmse_all   = sqrt(s_all / (double)(n_all ? n_all : 1));
    m.rmse_hover = sqrt(s_hov / (double)(n_hov ? n_hov : 1));
    m.rmse_reach = sqrt(s_rch / (double)(n_rch ? n_rch : 1));
    m.supp_db    = 10.0 * log10((s_raw_hov + 1e-9) / (s_hov + 1e-9));
    m.lag_ms     = estimate_lag_ms(p_vol + 2 * eval_start, p_est + 2 * eval_start, T - eval_start);

    uint32_t hits = 0, n_eval_c = 0;
    double c_err = 0.0;
    for (uint32_t c = 2; c < n_clicks; ++c) {
        int32_t idx = clicks[c];
        double dx = (double)(p_est[2*idx]   - targets[2*idx]);
        double dy = (double)(p_est[2*idx+1] - targets[2*idx+1]);
        double d = sqrt(dx*dx + dy*dy);
        if (d <= (double)btn_rad) hits++;
        c_err += d;
        n_eval_c++;
    }
    m.hit_rate  = 100.0 * (double)hits / (double)(n_eval_c ? n_eval_c : 1);
    m.click_err = c_err / (double)(n_eval_c ? n_eval_c : 1);
    return m;
}

static void report_lat(const char *label, double *xs, int n) {
    qsort(xs, (size_t)n, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += xs[i];
    double avg = sum / (double)n;
    double p50 = xs[(int)(n * 0.50)];
    double p95 = xs[(int)(n * 0.95)];
    double p99 = xs[(int)(n * 0.99)];
    double pmax = xs[n - 1];
    printf("  %-30s | avg=%6.2f us | P50=%6.2f us | P95=%6.2f us | P99=%6.2f us | max=%7.1f us\n",
           label, avg, p50, p95, p99, pmax);
}

int main(int argc, char **argv) {
    const char *model_path  = (argc > 1) ? argv[1] : "dist/mellisuga.bin";
    const char *traces_path = (argc > 2) ? argv[2] : "internal/data/test_traces.bin";

    printf("================================================================================================\n");
    printf("  OVERRIDE-2 MELLISUGA v0.1 - NATIVE C11/AVX2 LATENCY & 7-PROFILE ACCURACY BENCHMARK\n");
    printf("================================================================================================\n");

    double t0 = now_us();
    MellisugaEngine *eng = (argc > 1) ? mellisuga_create(model_path)
                                      : mellisuga_create_from_memory(MELLISUGA_WEIGHTS_BIN, MELLISUGA_WEIGHTS_SIZE);
    double load_us = now_us() - t0;
    if (!eng) {
        fprintf(stderr, "ERROR: Failed to load %s\n", model_path);
        return 1;
    }

    MellisugaStats st;
    mellisuga_get_stats(eng, &st);
    printf("[Engine ] SIMD=%s | Cold load: %.1f us (%.3f ms) | Struct RAM: %.1f KB (zero hot-path malloc)\n",
           st.simd_avx2 ? "AVX2+FMA (_mm256_maddubs_epi16)" : "Portable Scalar",
           load_us, load_us / 1000.0, (double)st.ram_bytes / 1024.0);

    /* 1. Latency microbenchmark (10,000 samples: pure inference + full online Zero-Backprop) */
    const int N_BENCH = 10000;
    double *lat_inf = (double *)malloc(sizeof(double) * (size_t)N_BENCH);
    double *lat_onl = (double *)malloc(sizeof(double) * (size_t)N_BENCH);

    /* Warmup */
    float ox, oy;
    for (int i = 0; i < 600; ++i) {
        float t = (float)i * MEL_DT;
        mellisuga_step(eng, 960.0f + 12.0f * cosf(42.0f * t), 540.0f + 10.0f * sinf(42.0f * t), &ox, &oy);
    }

    /* Mode A: Inference + PK-SDM (online learning paused) */
    mellisuga_set_online_learning(eng, 0);
    for (int i = 0; i < N_BENCH; ++i) {
        float t = (float)(i + 600) * MEL_DT;
        float rx = 960.0f + 12.0f * cosf(42.0f * t);
        float ry = 540.0f + 10.0f * sinf(42.0f * t);
        double s = now_us();
        mellisuga_step(eng, rx, ry, &ox, &oy);
        lat_inf[i] = now_us() - s;
    }

    /* Mode B: Full Online Zero-Backprop (includes 301-tap Twicing teacher + 128x128 Cholesky solve every 0.3s) */
    mellisuga_reset(eng, 0, 0);
    mellisuga_set_online_learning(eng, 1);
    for (int i = 0; i < 400; ++i) {
        float t = (float)i * MEL_DT;
        mellisuga_step(eng, 960.0f + 12.0f * cosf(42.0f * t), 540.0f + 10.0f * sinf(42.0f * t), &ox, &oy);
    }
    for (int i = 0; i < N_BENCH; ++i) {
        float t = (float)(i + 400) * MEL_DT;
        float rx = 960.0f + 12.0f * cosf(42.0f * t);
        float ry = 540.0f + 10.0f * sinf(42.0f * t);
        double s = now_us();
        mellisuga_step(eng, rx, ry, &ox, &oy);
        lat_onl[i] = now_us() - s;
    }

    printf("\n--- LATENCY PROFILE (Budget @ 500 Hz = 2000 us | @ 1000 Hz = 1000 us) ---\n");
    report_lat("Hot-path inference + PK-SDM", lat_inf, N_BENCH);
    report_lat("Full online Zero-Backprop",   lat_onl, N_BENCH);
    free(lat_inf);
    free(lat_onl);

    /* 2. Full 7-Profile Accuracy & Click-Hit Verification in C11 */
    FILE *fp = fopen(traces_path, "rb");
    if (!fp) {
        printf("\n[Info   ] %s not found - skipping accuracy suite.\n", traces_path);
        mellisuga_destroy(eng);
        return 0;
    }

    char magic[4];
    uint32_t n_profiles = 0;
    if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "MTR1", 4) != 0 ||
        fread(&n_profiles, 4, 1, fp) != 1) {
        fprintf(stderr, "ERROR: Invalid trace file %s\n", traces_path);
        fclose(fp);
        mellisuga_destroy(eng);
        return 1;
    }

    printf("\n--- 7-PROFILE C11/AVX2 ACCURACY VERIFICATION (vs One-Euro Filter) ---\n");
    printf("%-30s | %7s | %8s | %7s | %7s | %7s | %7s | %6s | %5s\n",
           "Profile", "1E RMSE", "Mel RMSE", "1E Lag", "Mel Lag", "1E Hit", "Mel Hit", "ClkErr", "SDM");
    printf("------------------------------------------------------------------------------------------------\n");

    for (uint32_t p = 0; p < n_profiles; ++p) {
        char name[33] = {0};
        uint32_t T = 0, n_clicks = 0, eval_start = 0;
        float btn_rad = 12.0f;
        if (fread(name, 1, 32, fp) != 32 ||
            fread(&T, 4, 1, fp) != 1 ||
            fread(&n_clicks, 4, 1, fp) != 1 ||
            fread(&eval_start, 4, 1, fp) != 1 ||
            fread(&btn_rad, 4, 1, fp) != 1) break;

        float *p_raw   = (float *)malloc(sizeof(float) * 2 * T);
        float *p_vol   = (float *)malloc(sizeof(float) * 2 * T);
        float *targets = (float *)malloc(sizeof(float) * 2 * T);
        uint8_t *hov   = (uint8_t *)malloc(T);
        int32_t *clks  = (int32_t *)malloc(sizeof(int32_t) * n_clicks);
        float *p_1e    = (float *)malloc(sizeof(float) * 2 * T);
        float *p_mel   = (float *)malloc(sizeof(float) * 2 * T);

        size_t ok = 1;
        ok &= (fread(p_raw, sizeof(float), 2 * T, fp) == 2 * T);
        ok &= (fread(p_vol, sizeof(float), 2 * T, fp) == 2 * T);
        ok &= (fread(targets, sizeof(float), 2 * T, fp) == 2 * T);
        ok &= (fread(hov, 1, T, fp) == T);
        ok &= (fread(clks, sizeof(int32_t), n_clicks, fp) == n_clicks);
        if (!ok) break;

        /* Run One-Euro Filter */
        OneEuro2D oe;
        one_euro_init(&oe, 0.9f, 0.004f, 1.0f, MEL_DT);
        for (uint32_t i = 0; i < T; ++i) {
            one_euro_step(&oe, p_raw[2*i], p_raw[2*i+1], &p_1e[2*i], &p_1e[2*i+1]);
        }

        /* Run OVERRIDE-2 Mellisuga C11/AVX2 */
        mellisuga_reset(eng, 0, 0);
        mellisuga_set_online_learning(eng, 1);
        mellisuga_set_learn_clicks_budget(eng, 2);
        uint32_t clk_ptr = 0;
        for (uint32_t i = 0; i < T; ++i) {
            mellisuga_step(eng, p_raw[2*i], p_raw[2*i+1], &p_mel[2*i], &p_mel[2*i+1]);
            while (clk_ptr < n_clicks && (uint32_t)clks[clk_ptr] == i) {
                mellisuga_notify_click(eng);
                clk_ptr++;
            }
        }
        mellisuga_get_stats(eng, &st);

        EvalMetrics e1e  = evaluate(p_1e,  p_raw, p_vol, targets, hov, clks, n_clicks, T, eval_start, btn_rad);
        EvalMetrics emel = evaluate(p_mel, p_raw, p_vol, targets, hov, clks, n_clicks, T, eval_start, btn_rad);
        double sdm_pct = 100.0 * (double)st.sdm_activations / (double)T;

        printf("%-30s | %7.2f | %8.2f | %+6.1fms | %+6.1fms | %6.1f%% | %6.1f%% | %5.1fpx | %4.1f%%\n",
               name, e1e.rmse_all, emel.rmse_all, e1e.lag_ms, emel.lag_ms,
               e1e.hit_rate, emel.hit_rate, emel.click_err, sdm_pct);
        if (p == 0) {
            /* Verify Personal Profile Save -> Reset -> Reload -> Frozen-Inference retention */
            const char *tmp_prof = "tmp_profile_check.bin";
            if (mellisuga_save_profile(eng, tmp_prof) == 0) {
                mellisuga_reset(eng, 0, 0);
                if (mellisuga_load_profile(eng, tmp_prof) == 0) {
                    mellisuga_set_online_learning(eng, 0);
                    for (uint32_t i = 0; i < T; ++i) {
                        mellisuga_step(eng, p_raw[2*i], p_raw[2*i+1], &p_mel[2*i], &p_mel[2*i+1]);
                    }
                    EvalMetrics eprof = evaluate(p_mel, p_raw, p_vol, targets, hov, clks, n_clicks, T, eval_start, btn_rad);
                    printf("  -> [Profile Reload Frozen]   |   ---   | %8.2f |    ---  | %+6.1fms |    ---  | %6.1f%% | %5.1fpx | OK\n",
                           eprof.rmse_all, eprof.lag_ms, eprof.hit_rate, eprof.click_err);
                }
                remove(tmp_prof);
            }
        }

        free(p_raw); free(p_vol); free(targets); free(hov); free(clks); free(p_1e); free(p_mel);
    }
    printf("------------------------------------------------------------------------------------------------\n");

    fclose(fp);
    mellisuga_destroy(eng);
    return 0;
}
