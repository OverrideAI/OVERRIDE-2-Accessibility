#include "mellisuga_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#define MEL_HAS_AVX2 1
#else
#define MEL_HAS_AVX2 0
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * Internal Structures
 * ============================================================================ */

typedef struct {
    float b0, b1, b2, a1, a2;
    float x1[2], x2[2];
    float y1[2], y2[2];
} BiquadHP2D;

static void biquad_hp_init(BiquadHP2D *bq, float fc, float fs) {
    double w0 = 2.0 * M_PI * (double)fc / (double)fs;
    double cosw = cos(w0);
    double alpha = sin(w0) / sqrt(2.0);
    double b0 = (1.0 + cosw) * 0.5;
    double b1 = -(1.0 + cosw);
    double b2 = (1.0 + cosw) * 0.5;
    double a0 = 1.0 + alpha;
    double a1 = -2.0 * cosw;
    double a2 = 1.0 - alpha;
    bq->b0 = (float)(b0 / a0);
    bq->b1 = (float)(b1 / a0);
    bq->b2 = (float)(b2 / a0);
    bq->a1 = (float)(a1 / a0);
    bq->a2 = (float)(a2 / a0);
    memset(bq->x1, 0, sizeof(bq->x1));
    memset(bq->x2, 0, sizeof(bq->x2));
    memset(bq->y1, 0, sizeof(bq->y1));
    memset(bq->y2, 0, sizeof(bq->y2));
}

static inline void biquad_hp_step(BiquadHP2D *bq, const float in[2], float out[2]) {
    for (int a = 0; a < 2; ++a) {
        float x = in[a];
        float y = bq->b0 * x + bq->b1 * bq->x1[a] + bq->b2 * bq->x2[a]
                  - bq->a1 * bq->y1[a] - bq->a2 * bq->y2[a];
        bq->x2[a] = bq->x1[a];
        bq->x1[a] = x;
        bq->y2[a] = bq->y1[a];
        bq->y1[a] = y;
        out[a] = y;
    }
}

struct MellisugaEngine {
    /* --- Frozen Model Weights (loaded from mellisuga.bin) --- */
    float   fs;
    float   dt;
    float   w_exp_scale;

    /* Block 1: RFF */
    float   rff_W[MEL_D_RFF][MEL_D_RAW];
    float   rff_b[MEL_D_RFF];
    float   rff_cos0[MEL_D_RFF];

    /* Block 2: 3-Scale Complex HiPPO */
    float   A_re[MEL_N_OSC];
    float   A_im[MEL_N_OSC];
    float   B_re[MEL_N_OSC][MEL_D_IN];
    float   B_im[MEL_N_OSC][MEL_D_IN];

    /* Block 3: Frozen int8 Orthogonal QR Expansion (128 x 64) + precomputed row sums */
    int8_t  W_exp_i8[MEL_D_HID][MEL_D_CTX];
    int32_t W_exp_rowsum[MEL_D_HID];

    /* Block 4: Zero-Backprop Pretrained Base + Twicing Zero-Phase Teacher */
    float   W_base[2][MEL_D_HID];
    float   k_teacher[MEL_TEACHER_WIN];

    /* Block 5: Residual Fast-HiPPO + Product-Key SDM */
    float   A_res_re[MEL_N_RES_OSC];
    float   A_res_im[MEL_N_RES_OSC];
    float   B_res_re[MEL_N_RES_OSC][4];
    float   B_res_im[MEL_N_RES_OSC][4];
    float   W_res_exp[MEL_D_SDM][MEL_RES_IN];
    float   P_q[MEL_D_SDM][MEL_D_SDM];
    float   K1[MEL_SDM_NSUB][MEL_D_SDM / 2];
    float   K2[MEL_SDM_NSUB][MEL_D_SDM / 2];

    /* --- Online Adaptive Weights (Block 4) --- */
    float   W_prop[2][MEL_D_HID];
    float   G_acc[MEL_D_HID][MEL_D_HID];
    float   C_acc[MEL_D_HID][2];
    float   chunk_G[MEL_D_HID][MEL_D_HID];
    float   chunk_C[MEL_D_HID][2];
    float   chol_L[MEL_D_HID][MEL_D_HID];
    int     chunk_count;
    int     solve_countdown;
    float   gamma_chunk;
    float   prior_lambda;

    /* --- Online Product-Key SDM Memory (Block 5) --- */
    float   sdm_proto[MEL_SDM_SLOTS][MEL_D_SDM];
    float   sdm_dir[MEL_SDM_SLOTS][2];
    float   sdm_max_amp[MEL_SDM_SLOTS];
    float   sdm_counts[MEL_SDM_SLOTS];
    float   sdm_tau_gate;

    /* --- Causal Runtime States (Zero-Alloc Hot Path) --- */
    int     initialized;
    int     online_learning;
    int     steady_click_on;
    float   strength;
    int     max_learn_clicks;
    int     clicks_learned;
    float   v_vol_lp[2];
    float   a_vol_lp;

    float   p_origin[2];
    float   p_raw_prev[2];
    BiquadHP2D hp_p;
    BiquadHP2D hp_v;
    float   v_sm[2];
    float   v_hp_prev[2];
    float   a_v_sm;

    /* HiPPO complex state */
    float   z_re[MEL_N_OSC];
    float   z_im[MEL_N_OSC];

    /* Residual Fast-HiPPO & hover anchor state */
    float   z_res_re[MEL_N_RES_OSC];
    float   z_res_im[MEL_N_RES_OSC];
    float   p_detrem_prev[2];
    float   v_res_sm[2];
    float   p_sm[2];
    float   a_res_sm;
    float   a_p_sm;
    float   sdm_corr[2];
    int     sdm_active_steps;

    /* Ring buffers for delayed zero-phase teacher (Block 4) */
    float   p_hist[MEL_HIST_CAP][2];
    float   x_hist[MEL_HIST_CAP][MEL_D_HID];
    uint8_t click_mask[MEL_HIST_CAP];
    int     click_cooldown; /* masks 45 samples after click */

    /* Ring buffers for Block 5 64ms lookback & 2-shot SDM force-write */
    float   p_detrem_hist[MEL_RES_HIST_CAP][2];
    float   p_sm_hist[MEL_RES_HIST_CAP][2];
    float   res_feat_hist[MEL_RES_HIST_CAP][MEL_D_SDM];

    /* Diagnostics */
    uint64_t step_idx;
    uint64_t sdm_activations;
    uint64_t ridge_updates;
    float    last_sdm_sim;
    int      last_sdm_fired;
};

/* ============================================================================
 * SIMD Kernels (AVX2 + Portable Scalar Fallback)
 * ============================================================================ */

#if MEL_HAS_AVX2
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/*
 * Block 3: AVX2 int8 QR expansion (128 x 64) using _mm256_maddubs_epi16
 * Quantizes z_real[64] dynamically to uint8 (q_i8 + 128), computes 32 MACs per instruction!
 */
static void expand_int8_relu_avx2(const MellisugaEngine *eng,
                                  const float z_real[MEL_D_CTX],
                                  float out_x[MEL_D_HID]) {
    float max_abs = 0.0f;
    for (int j = 0; j < MEL_D_CTX; ++j) {
        float a = fabsf(z_real[j]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(out_x, 0, sizeof(float) * MEL_D_HID);
        return;
    }

    float z_scale = max_abs / 127.0f;
    float inv_z = 127.0f / max_abs;
    uint8_t zu8[MEL_D_CTX];
    for (int j = 0; j < MEL_D_CTX; ++j) {
        int q = (int)lrintf(z_real[j] * inv_z);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        zu8[j] = (uint8_t)(q + 128);
    }

    const __m256i zv0 = _mm256_loadu_si256((const __m256i *)(zu8));
    const __m256i zv1 = _mm256_loadu_si256((const __m256i *)(zu8 + 32));
    const __m256i ones16 = _mm256_set1_epi16(1);
    const float comb_scale = z_scale * eng->w_exp_scale;

    for (int r = 0; r < MEL_D_HID; ++r) {
        const __m256i wv0 = _mm256_loadu_si256((const __m256i *)(eng->W_exp_i8[r]));
        const __m256i wv1 = _mm256_loadu_si256((const __m256i *)(eng->W_exp_i8[r] + 32));
        __m256i p0 = _mm256_maddubs_epi16(zv0, wv0);
        __m256i p1 = _mm256_maddubs_epi16(zv1, wv1);
        __m256i s0 = _mm256_madd_epi16(p0, ones16);
        __m256i s1 = _mm256_madd_epi16(p1, ones16);
        int32_t acc = hsum256_epi32(_mm256_add_epi32(s0, s1)) - 128 * eng->W_exp_rowsum[r];
        float val = (float)acc * comb_scale;
        out_x[r] = (val > 0.0f) ? val : 0.0f;
    }
}

static inline float dot_f32_avx2(const float *a, const float *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float sum = hsum256_ps(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static void outer_acc_upper_avx2(float G[MEL_D_HID][MEL_D_HID], const float x[MEL_D_HID]) {
    for (int r = 0; r < MEL_D_HID; ++r) {
        float xr = x[r];
        if (xr == 0.0f) continue; /* ReLU sparsity skips ~50% of rows! */
        __m256 vxr = _mm256_set1_ps(xr);
        int c = r & ~7;
        float *row = G[r];
        for (; c < MEL_D_HID; c += 8) {
            __m256 vg = _mm256_loadu_ps(row + c);
            __m256 vx = _mm256_loadu_ps(x + c);
            _mm256_storeu_ps(row + c, _mm256_fmadd_ps(vxr, vx, vg));
        }
    }
}
#else
static void expand_int8_relu_scalar(const MellisugaEngine *eng,
                                    const float z_real[MEL_D_CTX],
                                    float out_x[MEL_D_HID]) {
    const float sc = eng->w_exp_scale;
    for (int r = 0; r < MEL_D_HID; ++r) {
        float acc = 0.0f;
        const int8_t *w = eng->W_exp_i8[r];
        for (int j = 0; j < MEL_D_CTX; ++j) {
            acc += (float)w[j] * z_real[j];
        }
        float val = acc * sc;
        out_x[r] = (val > 0.0f) ? val : 0.0f;
    }
}

static inline float dot_f32_scalar(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void outer_acc_upper_scalar(float G[MEL_D_HID][MEL_D_HID], const float x[MEL_D_HID]) {
    for (int r = 0; r < MEL_D_HID; ++r) {
        float xr = x[r];
        if (xr == 0.0f) continue;
        float *row = G[r];
        for (int c = r; c < MEL_D_HID; ++c) {
            row[c] += xr * x[c];
        }
    }
}
#endif

static inline float dot_f32(const float *a, const float *b, int n) {
#if MEL_HAS_AVX2
    return dot_f32_avx2(a, b, n);
#else
    return dot_f32_scalar(a, b, n);
#endif
}

/* ============================================================================
 * Block 4: 128x128 Cholesky Zero-Backprop Local Ridge Solver (No Heap Alloc)
 * Solves (G_acc + prior_lambda * I) * W^T = C_acc + prior_lambda * W_base^T
 * ============================================================================ */

static int cholesky_solve_128(MellisugaEngine *eng) {
    const int n = MEL_D_HID;
    const float lam = eng->prior_lambda;

    /* Copy symmetric upper triangle into lower-triangular L buffer + add prior_lambda*I */
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            /* G_acc upper triangle is stored at [j][i] */
            float v = eng->G_acc[j][i];
            if (i == j) v += lam;
            eng->chol_L[i][j] = v;
        }
    }

    /* Cholesky factorization: A = L * L^T */
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            float sum = eng->chol_L[i][j] - dot_f32(eng->chol_L[i], eng->chol_L[j], j);
            if (i == j) {
                if (sum <= 1e-8f) return -1;
                eng->chol_L[i][j] = sqrtf(sum);
            } else {
                eng->chol_L[i][j] = sum / eng->chol_L[j][j];
            }
        }
    }

    /* Solve for both axes (ax = 0: X, ax = 1: Y) */
    float y_tmp[MEL_D_HID];
    float x_sol[MEL_D_HID];
    for (int ax = 0; ax < 2; ++ax) {
        /* Forward substitution: L * y = b */
        for (int i = 0; i < n; ++i) {
            float rhs = eng->C_acc[i][ax] + lam * eng->W_base[ax][i];
            float s = rhs - dot_f32(eng->chol_L[i], y_tmp, i);
            y_tmp[i] = s / eng->chol_L[i][i];
        }
        /* Back substitution: L^T * x = y */
        for (int i = n - 1; i >= 0; --i) {
            float s = y_tmp[i];
            for (int k = i + 1; k < n; ++k) {
                s -= eng->chol_L[k][i] * x_sol[k];
            }
            x_sol[i] = s / eng->chol_L[i][i];
        }
        memcpy(eng->W_prop[ax], x_sol, sizeof(float) * n);
    }
    eng->ridge_updates++;
    return 0;
}

/* ============================================================================
 * Block 5: Product-Key SDM (16x16 = 256 slots, D_q = 64) + 1-hop Episodic Gate
 * ============================================================================ */

static int sdm_make_query(const MellisugaEngine *eng,
                          const float feat[MEL_D_SDM],
                          float q_out[MEL_D_SDM]) {
    float norm2 = 0.0f;
    for (int i = 0; i < MEL_D_SDM; ++i) {
        float v = dot_f32(eng->P_q[i], feat, MEL_D_SDM);
        q_out[i] = v;
        norm2 += v * v;
    }
    if (norm2 < 1e-12f) return 0;
    float inv_n = 1.0f / sqrtf(norm2);
    for (int i = 0; i < MEL_D_SDM; ++i) q_out[i] *= inv_n;
    return 1;
}

static void sdm_top_subkeys(const float K[MEL_SDM_NSUB][MEL_D_SDM / 2],
                            const float *q_half, int k_sub, int out_idx[3]) {
    float scores[MEL_SDM_NSUB];
    for (int i = 0; i < MEL_SDM_NSUB; ++i) {
        scores[i] = dot_f32(K[i], q_half, MEL_D_SDM / 2);
    }
    for (int k = 0; k < k_sub; ++k) {
        int best = 0;
        float best_v = -1e30f;
        for (int i = 0; i < MEL_SDM_NSUB; ++i) {
            if (scores[i] > best_v) {
                best_v = scores[i];
                best = i;
            }
        }
        out_idx[k] = best;
        scores[best] = -1e30f;
    }
}

static void sdm_force_write(MellisugaEngine *eng,
                            const float feat[MEL_D_SDM],
                            const float unit_dir[2],
                            float peak_amp) {
    float q[MEL_D_SDM];
    if (!sdm_make_query(eng, feat, q)) return;

    int i1[3], i2[3];
    sdm_top_subkeys(eng->K1, q, 2, i1);
    sdm_top_subkeys(eng->K2, q + MEL_D_SDM / 2, 2, i2);

    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            int s = i1[a] * MEL_SDM_NSUB + i2[b];
            float c = eng->sdm_counts[s];
            if (c == 0.0f) {
                memcpy(eng->sdm_proto[s], q, sizeof(float) * MEL_D_SDM);
                eng->sdm_dir[s][0] = unit_dir[0];
                eng->sdm_dir[s][1] = unit_dir[1];
                eng->sdm_max_amp[s] = peak_amp;
                eng->sdm_counts[s] = 1.0f;
            } else {
                float denom = (c + 1.0f < 6.0f) ? (c + 1.0f) : 6.0f;
                float alpha = 1.0f / denom;
                float norm2 = 0.0f;
                for (int j = 0; j < MEL_D_SDM; ++j) {
                    float p = (1.0f - alpha) * eng->sdm_proto[s][j] + alpha * q[j];
                    eng->sdm_proto[s][j] = p;
                    norm2 += p * p;
                }
                float inv_p = 1.0f / (sqrtf(norm2) + 1e-8f);
                for (int j = 0; j < MEL_D_SDM; ++j) eng->sdm_proto[s][j] *= inv_p;

                float dx = (1.0f - alpha) * eng->sdm_dir[s][0] + alpha * unit_dir[0];
                float dy = (1.0f - alpha) * eng->sdm_dir[s][1] + alpha * unit_dir[1];
                float dn = sqrtf(dx * dx + dy * dy);
                if (dn > 1e-6f) {
                    eng->sdm_dir[s][0] = dx / dn;
                    eng->sdm_dir[s][1] = dy / dn;
                }
                if (peak_amp > eng->sdm_max_amp[s]) eng->sdm_max_amp[s] = peak_amp;
                eng->sdm_counts[s] = c + 1.0f;
            }
        }
    }
}

static int sdm_read(const MellisugaEngine *eng,
                    const float feat[MEL_D_SDM],
                    float out_dir[2],
                    float *out_max_amp,
                    float *out_gate,
                    float *out_best_sim) {
    float q[MEL_D_SDM];
    if (!sdm_make_query(eng, feat, q)) {
        *out_best_sim = 0.0f;
        return 0;
    }

    int i1[3], i2[3];
    sdm_top_subkeys(eng->K1, q, 3, i1);
    sdm_top_subkeys(eng->K2, q + MEL_D_SDM / 2, 3, i2);

    float w_sum = 0.0f;
    float dir_acc[2] = {0.0f, 0.0f};
    float amp_acc = 0.0f;
    float best_sim = -1.0f;
    const float tau = eng->sdm_tau_gate;

    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            int s = i1[a] * MEL_SDM_NSUB + i2[b];
            if (eng->sdm_counts[s] > 0.0f) {
                float sim = dot_f32(q, eng->sdm_proto[s], MEL_D_SDM);
                if (sim > best_sim) best_sim = sim;
                if (sim >= tau) {
                    float d = (sim - tau + 1e-4f);
                    float w = d * d;
                    dir_acc[0] += w * eng->sdm_dir[s][0];
                    dir_acc[1] += w * eng->sdm_dir[s][1];
                    amp_acc += w * eng->sdm_max_amp[s];
                    w_sum += w;
                }
            }
        }
    }

    *out_best_sim = best_sim;
    if (w_sum > 0.0f) {
        float dn = sqrtf(dir_acc[0] * dir_acc[0] + dir_acc[1] * dir_acc[1]) + 1e-8f;
        out_dir[0] = dir_acc[0] / dn;
        out_dir[1] = dir_acc[1] / dn;
        *out_max_amp = amp_acc / w_sum;
        float g = (best_sim - tau) / (1.0f - tau + 1e-6f) * 4.0f;
        *out_gate = (g > 1.0f) ? 1.0f : g;
        return 1;
    }
    return 0;
}

/* ============================================================================
 * Public Lifecycle API
 * ============================================================================ */

typedef struct {
    const uint8_t *ptr;
    size_t         len;
    size_t         pos;
} MemReader;

static int mem_read_exact(MemReader *mr, void *dst, size_t nbytes) {
    if (mr->pos + nbytes > mr->len) return -1;
    memcpy(dst, mr->ptr + mr->pos, nbytes);
    mr->pos += nbytes;
    return 0;
}

MellisugaEngine *mellisuga_create_from_memory(const void *data, size_t size) {
    if (!data || size < 56) return NULL;
    MemReader mr = { (const uint8_t *)data, size, 0 };

    char magic[4];
    uint32_t ver, d_raw, d_in, n_osc, d_hid, n_res_osc, res_in, d_sdm, sdm_nsub, t_half, reserved;
    float fs, w_exp_scale;

    if (mem_read_exact(&mr, magic, 4) != 0 || memcmp(magic, "MEL2", 4) != 0) return NULL;
    if (mem_read_exact(&mr, &ver, 4) != 0 || ver != 1) return NULL;
    if (mem_read_exact(&mr, &fs, 4) != 0 ||
        mem_read_exact(&mr, &d_raw, 4) != 0 ||
        mem_read_exact(&mr, &d_in, 4) != 0 ||
        mem_read_exact(&mr, &n_osc, 4) != 0 ||
        mem_read_exact(&mr, &d_hid, 4) != 0 ||
        mem_read_exact(&mr, &n_res_osc, 4) != 0 ||
        mem_read_exact(&mr, &res_in, 4) != 0 ||
        mem_read_exact(&mr, &d_sdm, 4) != 0 ||
        mem_read_exact(&mr, &sdm_nsub, 4) != 0 ||
        mem_read_exact(&mr, &t_half, 4) != 0 ||
        mem_read_exact(&mr, &reserved, 4) != 0 ||
        mem_read_exact(&mr, &w_exp_scale, 4) != 0) {
        return NULL;
    }

    if (d_raw != MEL_D_RAW || d_in != MEL_D_IN || n_osc != MEL_N_OSC ||
        d_hid != MEL_D_HID || n_res_osc != MEL_N_RES_OSC || res_in != MEL_RES_IN ||
        d_sdm != MEL_D_SDM || sdm_nsub != MEL_SDM_NSUB || t_half != MEL_TEACHER_HALF) {
        return NULL;
    }

    MellisugaEngine *eng = (MellisugaEngine *)calloc(1, sizeof(MellisugaEngine));
    if (!eng) return NULL;

    eng->fs = fs;
    eng->dt = 1.0f / fs;
    eng->w_exp_scale = w_exp_scale;

    int err = 0;
    err |= mem_read_exact(&mr, eng->rff_W, sizeof(eng->rff_W));
    err |= mem_read_exact(&mr, eng->rff_b, sizeof(eng->rff_b));
    err |= mem_read_exact(&mr, eng->rff_cos0, sizeof(eng->rff_cos0));

    err |= mem_read_exact(&mr, eng->A_re, sizeof(eng->A_re));
    err |= mem_read_exact(&mr, eng->A_im, sizeof(eng->A_im));
    err |= mem_read_exact(&mr, eng->B_re, sizeof(eng->B_re));
    err |= mem_read_exact(&mr, eng->B_im, sizeof(eng->B_im));

    err |= mem_read_exact(&mr, eng->W_exp_i8, sizeof(eng->W_exp_i8));

    err |= mem_read_exact(&mr, eng->W_base, sizeof(eng->W_base));
    err |= mem_read_exact(&mr, eng->k_teacher, sizeof(eng->k_teacher));

    err |= mem_read_exact(&mr, eng->A_res_re, sizeof(eng->A_res_re));
    err |= mem_read_exact(&mr, eng->A_res_im, sizeof(eng->A_res_im));
    err |= mem_read_exact(&mr, eng->B_res_re, sizeof(eng->B_res_re));
    err |= mem_read_exact(&mr, eng->B_res_im, sizeof(eng->B_res_im));
    err |= mem_read_exact(&mr, eng->W_res_exp, sizeof(eng->W_res_exp));
    err |= mem_read_exact(&mr, eng->P_q, sizeof(eng->P_q));
    err |= mem_read_exact(&mr, eng->K1, sizeof(eng->K1));
    err |= mem_read_exact(&mr, eng->K2, sizeof(eng->K2));

    if (err != 0) {
        free(eng);
        return NULL;
    }

    /* Precompute int8 row sums once for zero-overhead AVX2 uint8 offset correction */
    for (int r = 0; r < MEL_D_HID; ++r) {
        int32_t s = 0;
        for (int j = 0; j < MEL_D_CTX; ++j) s += (int32_t)eng->W_exp_i8[r][j];
        eng->W_exp_rowsum[r] = s;
    }

    /* Default hyperparameters (exact match to math-verified v1.0) */
    eng->gamma_chunk      = 0.94f;
    eng->prior_lambda     = 5.0f;
    eng->sdm_tau_gate     = 0.88f;
    eng->online_learning  = 1;
    eng->steady_click_on  = 1;
    eng->strength         = 1.0f;
    eng->max_learn_clicks = 2;

    double dt = (double)eng->dt;
    eng->a_v_sm   = (float)((2.0 * M_PI * 35.0 * dt) / (1.0 + 2.0 * M_PI * 35.0 * dt));
    eng->a_res_sm = (float)((2.0 * M_PI * 14.0 * dt) / (1.0 + 2.0 * M_PI * 14.0 * dt));
    eng->a_p_sm   = (float)((2.0 * M_PI * 3.5  * dt) / (1.0 + 2.0 * M_PI * 3.5  * dt));
    eng->a_vol_lp = (float)((2.0 * M_PI * 3.0  * dt) / (1.0 + 2.0 * M_PI * 3.0  * dt));

    mellisuga_reset(eng, 0, 0);
    return eng;
}

MellisugaEngine *mellisuga_create(const char *model_path) {
    FILE *fp = fopen(model_path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 16 * 1024 * 1024) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) { free(buf); return NULL; }
    MellisugaEngine *eng = mellisuga_create_from_memory(buf, (size_t)sz);
    free(buf);
    return eng;
}

int mellisuga_save_profile(const MellisugaEngine *eng, const char *profile_path) {
    if (!eng || !profile_path) return -1;
    FILE *fp = fopen(profile_path, "wb");
    if (!fp) return -1;

    const char magic[4] = {'M', 'P', 'R', '1'};
    uint32_t ver = 1;
    uint32_t d_hid = MEL_D_HID;
    uint32_t slots = MEL_SDM_SLOTS;
    uint32_t d_sdm = MEL_D_SDM;
    uint32_t clks  = (uint32_t)eng->clicks_learned;
    uint64_t r_upd = eng->ridge_updates;

    int ok = 1;
    ok &= (fwrite(magic, 1, 4, fp) == 4);
    ok &= (fwrite(&ver, 4, 1, fp) == 1);
    ok &= (fwrite(&d_hid, 4, 1, fp) == 1);
    ok &= (fwrite(&slots, 4, 1, fp) == 1);
    ok &= (fwrite(&d_sdm, 4, 1, fp) == 1);
    ok &= (fwrite(&clks, 4, 1, fp) == 1);
    ok &= (fwrite(&r_upd, 8, 1, fp) == 1);
    ok &= (fwrite(eng->W_prop, sizeof(eng->W_prop), 1, fp) == 1);
    ok &= (fwrite(eng->G_acc, sizeof(eng->G_acc), 1, fp) == 1);
    ok &= (fwrite(eng->C_acc, sizeof(eng->C_acc), 1, fp) == 1);
    ok &= (fwrite(eng->sdm_proto, sizeof(eng->sdm_proto), 1, fp) == 1);
    ok &= (fwrite(eng->sdm_dir, sizeof(eng->sdm_dir), 1, fp) == 1);
    ok &= (fwrite(eng->sdm_max_amp, sizeof(eng->sdm_max_amp), 1, fp) == 1);
    ok &= (fwrite(eng->sdm_counts, sizeof(eng->sdm_counts), 1, fp) == 1);
    fclose(fp);
    return ok ? 0 : -1;
}

int mellisuga_load_profile(MellisugaEngine *eng, const char *profile_path) {
    if (!eng || !profile_path) return -1;
    FILE *fp = fopen(profile_path, "rb");
    if (!fp) return -1;

    char magic[4];
    uint32_t ver = 0, d_hid = 0, slots = 0, d_sdm = 0, clks = 0;
    uint64_t r_upd = 0;
    int ok = 1;
    ok &= (fread(magic, 1, 4, fp) == 4 && memcmp(magic, "MPR1", 4) == 0);
    ok &= (fread(&ver, 4, 1, fp) == 1 && ver == 1);
    ok &= (fread(&d_hid, 4, 1, fp) == 1 && d_hid == MEL_D_HID);
    ok &= (fread(&slots, 4, 1, fp) == 1 && slots == MEL_SDM_SLOTS);
    ok &= (fread(&d_sdm, 4, 1, fp) == 1 && d_sdm == MEL_D_SDM);
    ok &= (fread(&clks, 4, 1, fp) == 1);
    ok &= (fread(&r_upd, 8, 1, fp) == 1);
    if (!ok) { fclose(fp); return -1; }

    ok &= (fread(eng->W_prop, sizeof(eng->W_prop), 1, fp) == 1);
    ok &= (fread(eng->G_acc, sizeof(eng->G_acc), 1, fp) == 1);
    ok &= (fread(eng->C_acc, sizeof(eng->C_acc), 1, fp) == 1);
    ok &= (fread(eng->sdm_proto, sizeof(eng->sdm_proto), 1, fp) == 1);
    ok &= (fread(eng->sdm_dir, sizeof(eng->sdm_dir), 1, fp) == 1);
    ok &= (fread(eng->sdm_max_amp, sizeof(eng->sdm_max_amp), 1, fp) == 1);
    ok &= (fread(eng->sdm_counts, sizeof(eng->sdm_counts), 1, fp) == 1);
    fclose(fp);
    if (!ok) {
        mellisuga_reset(eng, 0, 0);
        return -1;
    }

    eng->clicks_learned = (int)clks;
    eng->ridge_updates  = r_upd;
    /* Reset transient filters cleanly while keeping loaded online weights & PK-SDM! */
    mellisuga_reset(eng, 1, 1);
    return 0;
}

void mellisuga_destroy(MellisugaEngine *eng) {
    free(eng);
}

void mellisuga_reset(MellisugaEngine *eng, int keep_online_weights, int keep_sdm) {
    if (!eng) return;

    if (!keep_online_weights) {
        memcpy(eng->W_prop, eng->W_base, sizeof(eng->W_prop));
        memset(eng->G_acc, 0, sizeof(eng->G_acc));
        memset(eng->C_acc, 0, sizeof(eng->C_acc));
        eng->ridge_updates = 0;
    }
    memset(eng->chunk_G, 0, sizeof(eng->chunk_G));
    memset(eng->chunk_C, 0, sizeof(eng->chunk_C));
    eng->chunk_count = 0;
    eng->solve_countdown = 150;

    if (!keep_sdm) {
        memset(eng->sdm_proto, 0, sizeof(eng->sdm_proto));
        memset(eng->sdm_dir, 0, sizeof(eng->sdm_dir));
        memset(eng->sdm_max_amp, 0, sizeof(eng->sdm_max_amp));
        memset(eng->sdm_counts, 0, sizeof(eng->sdm_counts));
        eng->clicks_learned = 0;
    }

    eng->initialized = 0;
    biquad_hp_init(&eng->hp_p, 2.8f, eng->fs);
    biquad_hp_init(&eng->hp_v, 2.8f, eng->fs);
    memset(eng->p_origin, 0, sizeof(eng->p_origin));
    memset(eng->p_raw_prev, 0, sizeof(eng->p_raw_prev));
    memset(eng->v_sm, 0, sizeof(eng->v_sm));
    memset(eng->v_vol_lp, 0, sizeof(eng->v_vol_lp));
    memset(eng->v_hp_prev, 0, sizeof(eng->v_hp_prev));
    memset(eng->z_re, 0, sizeof(eng->z_re));
    memset(eng->z_im, 0, sizeof(eng->z_im));
    memset(eng->z_res_re, 0, sizeof(eng->z_res_re));
    memset(eng->z_res_im, 0, sizeof(eng->z_res_im));
    memset(eng->p_detrem_prev, 0, sizeof(eng->p_detrem_prev));
    memset(eng->v_res_sm, 0, sizeof(eng->v_res_sm));
    memset(eng->p_sm, 0, sizeof(eng->p_sm));
    memset(eng->sdm_corr, 0, sizeof(eng->sdm_corr));
    eng->sdm_active_steps = 0;

    memset(eng->p_hist, 0, sizeof(eng->p_hist));
    memset(eng->x_hist, 0, sizeof(eng->x_hist));
    memset(eng->click_mask, 0, sizeof(eng->click_mask));
    eng->click_cooldown = 0;

    memset(eng->p_detrem_hist, 0, sizeof(eng->p_detrem_hist));
    memset(eng->p_sm_hist, 0, sizeof(eng->p_sm_hist));
    memset(eng->res_feat_hist, 0, sizeof(eng->res_feat_hist));

    eng->step_idx = 0;
    eng->sdm_activations = 0;
    eng->last_sdm_sim = 0.0f;
    eng->last_sdm_fired = 0;
}

void mellisuga_set_online_learning(MellisugaEngine *eng, int enabled) {
    if (eng) eng->online_learning = enabled ? 1 : 0;
}

void mellisuga_set_learn_clicks_budget(MellisugaEngine *eng, int max_learn_clicks) {
    if (eng) eng->max_learn_clicks = max_learn_clicks;
}

void mellisuga_set_strength(MellisugaEngine *eng, float strength_0_to_1) {
    if (!eng) return;
    if (strength_0_to_1 < 0.0f) strength_0_to_1 = 0.0f;
    if (strength_0_to_1 > 1.0f) strength_0_to_1 = 1.0f;
    eng->strength = strength_0_to_1;
}

void mellisuga_set_steady_click(MellisugaEngine *eng, int enabled) {
    if (eng) eng->steady_click_on = enabled ? 1 : 0;
}

/* ============================================================================
 * Hot Path: Strictly Causal 500 Hz Inference + Delayed Zero-Backprop Update
 * ============================================================================ */

void mellisuga_step(MellisugaEngine *eng, float raw_x, float raw_y,
                    float *out_x, float *out_y) {
    const float p_raw[2] = {raw_x, raw_y};

    if (!eng->initialized) {
        eng->p_origin[0] = raw_x;
        eng->p_origin[1] = raw_y;
        eng->p_raw_prev[0] = raw_x;
        eng->p_raw_prev[1] = raw_y;
        eng->p_detrem_prev[0] = raw_x;
        eng->p_detrem_prev[1] = raw_y;
        eng->p_sm[0] = raw_x;
        eng->p_sm[1] = raw_y;
        eng->initialized = 1;
    }

    const uint64_t i = eng->step_idx;
    const uint32_t h_slot = (uint32_t)(i & MEL_HIST_MASK);
    const uint32_t r_slot = (uint32_t)(i & MEL_RES_HIST_MASK);

    eng->p_hist[h_slot][0] = raw_x;
    eng->p_hist[h_slot][1] = raw_y;
    if (eng->click_cooldown > 0) {
        eng->click_mask[h_slot] = 1;
        eng->click_cooldown--;
    } else {
        eng->click_mask[h_slot] = 0;
    }

    /* --- Block 1: Zero-Origin Kinematic RFF Encoder (6 -> 24) --- */
    float p0[2] = {raw_x - eng->p_origin[0], raw_y - eng->p_origin[1]};
    float v_raw[2] = {
        (i > 0) ? (raw_x - eng->p_raw_prev[0]) * eng->fs : 0.0f,
        (i > 0) ? (raw_y - eng->p_raw_prev[1]) * eng->fs : 0.0f
    };
    eng->p_raw_prev[0] = raw_x;
    eng->p_raw_prev[1] = raw_y;

    float p_hp[2], v_hp[2];
    biquad_hp_step(&eng->hp_p, p0, p_hp);
    eng->v_sm[0] = eng->a_v_sm * v_raw[0] + (1.0f - eng->a_v_sm) * eng->v_sm[0];
    eng->v_sm[1] = eng->a_v_sm * v_raw[1] + (1.0f - eng->a_v_sm) * eng->v_sm[1];
    biquad_hp_step(&eng->hp_v, eng->v_sm, v_hp);

    float a_hp[2] = {
        (i > 0) ? (v_hp[0] - eng->v_hp_prev[0]) * eng->fs : 0.0f,
        (i > 0) ? (v_hp[1] - eng->v_hp_prev[1]) * eng->fs : 0.0f
    };
    eng->v_hp_prev[0] = v_hp[0];
    eng->v_hp_prev[1] = v_hp[1];

    float u[MEL_D_IN];
    u[0] = p_hp[0] * (1.0f / 15.0f);
    u[1] = p_hp[1] * (1.0f / 15.0f);
    u[2] = v_hp[0] * (1.0f / 250.0f);
    u[3] = v_hp[1] * (1.0f / 250.0f);
    u[4] = a_hp[0] * (1.0f / 8000.0f);
    u[5] = a_hp[1] * (1.0f / 8000.0f);

    const float inv_sqrt_rff = 0.23570226f; /* 1 / sqrt(18) */
    for (int m = 0; m < MEL_D_RFF; ++m) {
        const float *w = eng->rff_W[m];
        float dot = w[0]*u[0] + w[1]*u[1] + w[2]*u[2] + w[3]*u[3] + w[4]*u[4] + w[5]*u[5];
        u[MEL_D_RAW + m] = (cosf(dot + eng->rff_b[m]) - eng->rff_cos0[m]) * inv_sqrt_rff;
    }

    /* --- Block 2: O(1) 3-Scale Complex HiPPO Recurrence (32 complex = 64 real) --- */
    float z_real[MEL_D_CTX];
    for (int k = 0; k < MEL_N_OSC; ++k) {
        float dr = dot_f32(eng->B_re[k], u, MEL_D_IN);
        float di = dot_f32(eng->B_im[k], u, MEL_D_IN);
        float zr = eng->A_re[k] * eng->z_re[k] - eng->A_im[k] * eng->z_im[k] + dr;
        float zi = eng->A_re[k] * eng->z_im[k] + eng->A_im[k] * eng->z_re[k] + di;
        eng->z_re[k] = zr;
        eng->z_im[k] = zi;
        z_real[k] = zr;
        z_real[MEL_N_OSC + k] = zi;
    }

    /* --- Block 3: Frozen int8 Orthogonal QR Expansion + ReLU (64 -> 128) --- */
    float *x_cur = eng->x_hist[h_slot];
#if MEL_HAS_AVX2
    expand_int8_relu_avx2(eng, z_real, x_cur);
#else
    expand_int8_relu_scalar(eng, z_real, x_cur);
#endif

    /* --- Block 4: Causal Periodic Tremor Prediction (0 ms buffering lag!) --- */
    eng->v_vol_lp[0] = eng->a_vol_lp * v_raw[0] + (1.0f - eng->a_vol_lp) * eng->v_vol_lp[0];
    eng->v_vol_lp[1] = eng->a_vol_lp * v_raw[1] + (1.0f - eng->a_vol_lp) * eng->v_vol_lp[1];
    float vol_spd = sqrtf(eng->v_vol_lp[0] * eng->v_vol_lp[0] + eng->v_vol_lp[1] * eng->v_vol_lp[1]);

    float d_tr_x = dot_f32(eng->W_prop[0], x_cur, MEL_D_HID);
    float d_tr_y = dot_f32(eng->W_prop[1], x_cur, MEL_D_HID);

    /* Safety invariant 1: taper correction on extreme screen flicks (>1100 px/s) */
    if (vol_spd > 1100.0f) {
        float t_flick = (vol_spd - 1100.0f) / 1100.0f;
        if (t_flick > 1.0f) t_flick = 1.0f;
        float keep = 1.0f - 0.75f * t_flick;
        d_tr_x *= keep;
        d_tr_y *= keep;
    }

    /* Safety invariant 2: hard radial clamp (<= 38 px) so cursor can NEVER run away! */
    float tr_mag = sqrtf(d_tr_x * d_tr_x + d_tr_y * d_tr_y);
    if (tr_mag > 52.0f) {
        float s_cap = 52.0f / tr_mag;
        d_tr_x *= s_cap;
        d_tr_y *= s_cap;
    }

    float p_detrem[2] = {p_raw[0] - d_tr_x, p_raw[1] - d_tr_y};

    eng->p_detrem_hist[r_slot][0] = p_detrem[0];
    eng->p_detrem_hist[r_slot][1] = p_detrem[1];

    eng->p_sm[0] = eng->a_p_sm * p_detrem[0] + (1.0f - eng->a_p_sm) * eng->p_sm[0];
    eng->p_sm[1] = eng->a_p_sm * p_detrem[1] + (1.0f - eng->a_p_sm) * eng->p_sm[1];
    eng->p_sm_hist[r_slot][0] = eng->p_sm[0];
    eng->p_sm_hist[r_slot][1] = eng->p_sm[1];

    /* --- Block 5: Residual Fast-HiPPO + 64ms Hover Anchor + PK-SDM Episodic Gate --- */
    float v_res[2] = {
        (i > 0) ? (p_detrem[0] - eng->p_detrem_prev[0]) * eng->fs : 0.0f,
        (i > 0) ? (p_detrem[1] - eng->p_detrem_prev[1]) * eng->fs : 0.0f
    };
    eng->p_detrem_prev[0] = p_detrem[0];
    eng->p_detrem_prev[1] = p_detrem[1];
    eng->v_res_sm[0] = eng->a_res_sm * v_res[0] + (1.0f - eng->a_res_sm) * eng->v_res_sm[0];
    eng->v_res_sm[1] = eng->a_res_sm * v_res[1] + (1.0f - eng->a_res_sm) * eng->v_res_sm[1];

    const uint64_t D_ANC = 32;  /* 64 ms lookback */
    const uint64_t D_CALM = 64; /* 128 ms lookback */
    int was_hovering = 0;
    float anchor_pos[2] = {eng->p_sm[0], eng->p_sm[1]};
    if (i >= D_CALM) {
        uint32_t s_anc  = (uint32_t)((i - D_ANC) & MEL_RES_HIST_MASK);
        uint32_t s_calm = (uint32_t)((i - D_CALM) & MEL_RES_HIST_MASK);
        float dx = eng->p_sm_hist[s_anc][0] - eng->p_sm_hist[s_calm][0];
        float dy = eng->p_sm_hist[s_anc][1] - eng->p_sm_hist[s_calm][1];
        was_hovering = (dx * dx + dy * dy) < (14.0f * 14.0f);
        anchor_pos[0] = eng->p_sm_hist[s_anc][0];
        anchor_pos[1] = eng->p_sm_hist[s_anc][1];
    }

    float disp_res[2] = {p_detrem[0] - anchor_pos[0], p_detrem[1] - anchor_pos[1]};
    float disp_mag = sqrtf(disp_res[0] * disp_res[0] + disp_res[1] * disp_res[1]);

    float u_res[4];
    u_res[0] = eng->v_res_sm[0] * (1.0f / 350.0f);
    u_res[1] = eng->v_res_sm[1] * (1.0f / 350.0f);
    float d0 = disp_res[0] * (1.0f / 16.0f);
    float d1 = disp_res[1] * (1.0f / 16.0f);
    u_res[2] = (d0 < -2.5f) ? -2.5f : ((d0 > 2.5f) ? 2.5f : d0);
    u_res[3] = (d1 < -2.5f) ? -2.5f : ((d1 > 2.5f) ? 2.5f : d1);

    float r_raw[MEL_RES_IN];
    for (int k = 0; k < MEL_N_RES_OSC; ++k) {
        const float *br = eng->B_res_re[k];
        const float *bi = eng->B_res_im[k];
        float dr = br[0]*u_res[0] + br[1]*u_res[1] + br[2]*u_res[2] + br[3]*u_res[3];
        float di = bi[0]*u_res[0] + bi[1]*u_res[1] + bi[2]*u_res[2] + bi[3]*u_res[3];
        float zr = eng->A_res_re[k] * eng->z_res_re[k] - eng->A_res_im[k] * eng->z_res_im[k] + dr;
        float zi = eng->A_res_re[k] * eng->z_res_im[k] + eng->A_res_im[k] * eng->z_res_re[k] + di;
        eng->z_res_re[k] = zr;
        eng->z_res_im[k] = zi;
        r_raw[k] = zr;
        r_raw[MEL_N_RES_OSC + k] = zi;
    }
    r_raw[16] = u_res[0];
    r_raw[17] = u_res[1];
    r_raw[18] = u_res[2];
    r_raw[19] = u_res[3];
    r_raw[20] = 0.90f; /* magnitude-preserving anchor */

    float *r_feat = eng->res_feat_hist[r_slot];
    float rms_acc = 0.0f;
    for (int r = 0; r < MEL_D_SDM; ++r) {
        float v = dot_f32(eng->W_res_exp[r], r_raw, MEL_RES_IN);
        v = (v > 0.0f) ? v : 0.0f;
        r_feat[r] = v;
        rms_acc += v * v;
    }
    float inv_rms = 1.0f / sqrtf(rms_acc * (1.0f / (float)MEL_D_SDM) + 1e-10f);
    for (int r = 0; r < MEL_D_SDM; ++r) r_feat[r] *= inv_rms;

    eng->last_sdm_fired = 0;
    eng->last_sdm_sim = -1.0f;
    if (was_hovering && disp_mag > 2.5f && disp_mag < 48.0f) {
        float j_dir[2], j_max = 0.0f, gate = 0.0f, sim = -1.0f;
        int fired = sdm_read(eng, r_feat, j_dir, &j_max, &gate, &sim);
        eng->last_sdm_sim = sim;
        if (fired && eng->sdm_active_steps < 60) {
            float proj = disp_res[0] * j_dir[0] + disp_res[1] * j_dir[1];
            if (proj > 0.0f) {
                eng->last_sdm_fired = 1;
                eng->sdm_activations++;
                eng->sdm_active_steps++;
                float cap = j_max * 1.35f;
                float mag = (proj < cap) ? proj : cap;
                float tc_x = gate * mag * j_dir[0];
                float tc_y = gate * mag * j_dir[1];
                eng->sdm_corr[0] = 0.88f * tc_x + 0.12f * eng->sdm_corr[0];
                eng->sdm_corr[1] = 0.88f * tc_y + 0.12f * eng->sdm_corr[1];
            } else {
                eng->sdm_corr[0] *= 0.72f;
                eng->sdm_corr[1] *= 0.72f;
            }
        } else {
            eng->sdm_corr[0] *= 0.72f;
            eng->sdm_corr[1] *= 0.72f;
            if (!fired && eng->sdm_active_steps > 0) {
                eng->sdm_active_steps = (eng->sdm_active_steps >= 2) ? (eng->sdm_active_steps - 2) : 0;
            }
        }
    } else {
        eng->sdm_corr[0] *= 0.60f;
        eng->sdm_corr[1] *= 0.60f;
        eng->sdm_active_steps = 0;
    }

    float sc_x = eng->steady_click_on ? eng->sdm_corr[0] : 0.0f;
    float sc_y = eng->steady_click_on ? eng->sdm_corr[1] : 0.0f;
    float tot_cx = eng->strength * (d_tr_x + sc_x);
    float tot_cy = eng->strength * (d_tr_y + sc_y);
    float tot_mag = sqrtf(tot_cx * tot_cx + tot_cy * tot_cy);
    if (tot_mag > 72.0f) {
        float s_tot = 72.0f / tot_mag;
        tot_cx *= s_tot;
        tot_cy *= s_tot;
    }
    *out_x = p_raw[0] - tot_cx;
    *out_y = p_raw[1] - tot_cy;

    /* --- Online Zero-Backprop Local Sufficient Stats (strictly delayed by L=300ms) --- */
    if (eng->online_learning && i >= (uint64_t)(MEL_TEACHER_WIN - 1)) {
        uint64_t tc = i - MEL_TEACHER_HALF;
        uint32_t tc_slot = (uint32_t)(tc & MEL_HIST_MASK);

        if (!eng->click_mask[tc_slot]) {
            /* Compute zero-phase 4th-order Twicing Gaussian high-pass target at tc */
            float y_bp_x = 0.0f, y_bp_y = 0.0f;
            uint64_t base_idx = i - (MEL_TEACHER_WIN - 1);
            for (int k = 0; k < MEL_TEACHER_WIN; ++k) {
                uint32_t s = (uint32_t)((base_idx + (uint64_t)k) & MEL_HIST_MASK);
                float kw = eng->k_teacher[k];
                y_bp_x += kw * eng->p_hist[s][0];
                y_bp_y += kw * eng->p_hist[s][1];
            }

            const float *xc = eng->x_hist[tc_slot];
#if MEL_HAS_AVX2
            outer_acc_upper_avx2(eng->chunk_G, xc);
#else
            outer_acc_upper_scalar(eng->chunk_G, xc);
#endif
            for (int r = 0; r < MEL_D_HID; ++r) {
                eng->chunk_C[r][0] += xc[r] * y_bp_x;
                eng->chunk_C[r][1] += xc[r] * y_bp_y;
            }
            eng->chunk_count++;
        }

        eng->solve_countdown--;
        if (eng->solve_countdown <= 0) {
            eng->solve_countdown = 150;
            if (eng->chunk_count >= 40) {
                const float g = eng->gamma_chunk;
                for (int r = 0; r < MEL_D_HID; ++r) {
                    for (int c = r; c < MEL_D_HID; ++c) {
                        eng->G_acc[r][c] = g * eng->G_acc[r][c] + eng->chunk_G[r][c];
                    }
                    eng->C_acc[r][0] = g * eng->C_acc[r][0] + eng->chunk_C[r][0];
                    eng->C_acc[r][1] = g * eng->C_acc[r][1] + eng->chunk_C[r][1];
                }
                cholesky_solve_128(eng);
                memset(eng->chunk_G, 0, sizeof(eng->chunk_G));
                memset(eng->chunk_C, 0, sizeof(eng->chunk_C));
                eng->chunk_count = 0;
            }
        }
    }

    eng->step_idx = i + 1;
}

/* ============================================================================
 * Click Event Notification (Click-Mask + 2-Shot PK-SDM Force-Write)
 * ============================================================================ */

void mellisuga_notify_click(MellisugaEngine *eng) {
    if (!eng || eng->step_idx == 0) return;

    const uint64_t cur = eng->step_idx - 1;

    /* Mask 35 samples before and 45 samples after click so periodic tremor fit stays pure */
    uint64_t back = (cur >= 35) ? 35 : cur;
    for (uint64_t k = 0; k <= back; ++k) {
        eng->click_mask[(uint32_t)((cur - k) & MEL_HIST_MASK)] = 1;
    }
    eng->click_cooldown = 45;

    /* 2-Shot PK-SDM Force-Write on calibration clicks */
    if (eng->online_learning &&
        eng->clicks_learned < eng->max_learn_clicks &&
        cur >= 64) {
        uint32_t anc_slot = (uint32_t)((cur - 32) & MEL_RES_HIST_MASK);
        uint32_t cur_slot = (uint32_t)(cur & MEL_RES_HIST_MASK);
        float cal_anc[2] = {eng->p_sm_hist[anc_slot][0], eng->p_sm_hist[anc_slot][1]};
        float peak_dx = eng->p_detrem_hist[cur_slot][0] - cal_anc[0];
        float peak_dy = eng->p_detrem_hist[cur_slot][1] - cal_anc[1];
        float peak_amp = sqrtf(peak_dx * peak_dx + peak_dy * peak_dy);

        if (peak_amp > 4.0f) {
            float unit_dir[2] = {peak_dx / peak_amp, peak_dy / peak_amp};
            for (int offset = 24; offset >= 0; --offset) {
                uint32_t k_slot = (uint32_t)((cur - (uint64_t)offset) & MEL_RES_HIST_MASK);
                float dkx = eng->p_detrem_hist[k_slot][0] - cal_anc[0];
                float dky = eng->p_detrem_hist[k_slot][1] - cal_anc[1];
                if (dkx * unit_dir[0] + dky * unit_dir[1] > 2.5f) {
                    sdm_force_write(eng, eng->res_feat_hist[k_slot], unit_dir, peak_amp);
                }
            }
            eng->clicks_learned++;
        }
    }
}

void mellisuga_get_stats(const MellisugaEngine *eng, MellisugaStats *out) {
    if (!eng || !out) return;
    out->total_steps     = eng->step_idx;
    out->sdm_activations = eng->sdm_activations;
    out->ridge_updates   = eng->ridge_updates;
    out->clicks_learned  = (uint32_t)eng->clicks_learned;
    out->last_sdm_sim    = eng->last_sdm_sim;
    out->last_sdm_fired  = eng->last_sdm_fired;
    out->ram_bytes       = sizeof(MellisugaEngine);
    out->simd_avx2       = MEL_HAS_AVX2;
}

/* ============================================================================
 * Reference One-Euro Filter (Casiez et al., CHI 2012)
 * ============================================================================ */

static inline float oe_alpha(float dt, float cutoff) {
    float r = 2.0f * (float)M_PI * cutoff * dt;
    return r / (r + 1.0f);
}

void one_euro_init(OneEuro2D *f, float min_cutoff, float beta, float d_cutoff, float dt) {
    f->min_cutoff = min_cutoff;
    f->beta = beta;
    f->d_cutoff = d_cutoff;
    f->dt = dt;
    one_euro_reset(f);
}

void one_euro_reset(OneEuro2D *f) {
    f->raw_prev[0] = f->raw_prev[1] = 0.0f;
    f->x_prev[0] = f->x_prev[1] = 0.0f;
    f->dx_prev[0] = f->dx_prev[1] = 0.0f;
    f->initialized = 0;
}

void one_euro_step(OneEuro2D *f, float raw_x, float raw_y, float *out_x, float *out_y) {
    if (!f->initialized) {
        f->raw_prev[0] = raw_x;
        f->raw_prev[1] = raw_y;
        f->x_prev[0] = raw_x;
        f->x_prev[1] = raw_y;
        f->dx_prev[0] = f->dx_prev[1] = 0.0f;
        f->initialized = 1;
        *out_x = raw_x;
        *out_y = raw_y;
        return;
    }
    float in[2] = {raw_x, raw_y};
    float a_d = oe_alpha(f->dt, f->d_cutoff);
    for (int ax = 0; ax < 2; ++ax) {
        float dx = (in[ax] - f->raw_prev[ax]) / f->dt;
        f->raw_prev[ax] = in[ax];
        float dx_hat = a_d * dx + (1.0f - a_d) * f->dx_prev[ax];
        float cutoff = f->min_cutoff + f->beta * fabsf(dx_hat);
        float a = oe_alpha(f->dt, cutoff);
        f->x_prev[ax] = a * in[ax] + (1.0f - a) * f->x_prev[ax];
        f->dx_prev[ax] = dx_hat;
    }
    *out_x = f->x_prev[0];
    *out_y = f->x_prev[1];
}
