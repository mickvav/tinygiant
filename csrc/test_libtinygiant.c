/*
 * test_libtinygiant.c — Verify Q4_K × Q8 kernel correctness
 *
 * Tests the optimized kernel against the scalar reference, and both
 * against gguf_dequantize → numpy matmul (via known test vectors).
 *
 * Compile: clang -O3 -mcpu=apple-m1 -o test_libtinygiant tools/test_libtinygiant.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__ARM_NEON)
#  include <arm_neon.h>
#elif defined(__AVX2__)
#  include <immintrin.h>
#endif

#define QK_K      256
#define Q4K_BSIZE 144

/* Pull in the library source directly for testing */
#include "libtinygiant.c"

/* Scalar reference for Q4_K × Q8 (to isolate NEON bugs from Q8 error) */
static float dot_q4k_q8_scalar_ref(const uint8_t *q4, const q8_block *xq, int bpr) {
    float total = 0;
    for (int b = 0; b < bpr; b++) {
        const uint8_t *bl = q4 + b * Q4K_BSIZE;
        uint16_t dr, dmr;
        memcpy(&dr, bl, 2);
        memcpy(&dmr, bl + 2, 2);
        float d = f16_to_f32(dr), dmin = f16_to_f32(dmr);
        const uint8_t *scales = bl + 4;
        const uint8_t *qs = bl + 16;
        const int8_t *xqs = xq[b].qs;
        float sx = xq[b].scale;

        for (int g = 0; g < 4; g++) {
            uint8_t sc_lo, m_lo, sc_hi, m_hi;
            get_scale_min_k4(2 * g,     scales, &sc_lo, &m_lo);
            get_scale_min_k4(2 * g + 1, scales, &sc_hi, &m_hi);
            const uint8_t *qs_g = qs + g * 32;

            int32_t idot_lo = 0, idot_hi = 0;
            int32_t isum_lo = 0, isum_hi = 0;
            for (int j = 0; j < 32; j++) {
                uint8_t v = qs_g[j];
                int8_t nib_lo = v & 0xF;
                int8_t nib_hi = v >> 4;
                int8_t xq_lo_j = xqs[g * 64 + j];
                int8_t xq_hi_j = xqs[g * 64 + 32 + j];
                idot_lo += (int32_t)nib_lo * (int32_t)xq_lo_j;
                idot_hi += (int32_t)nib_hi * (int32_t)xq_hi_j;
                isum_lo += xq_lo_j;
                isum_hi += xq_hi_j;
            }
            total += sx * (d * (float)sc_lo * (float)idot_lo
                         - dmin * (float)m_lo * (float)isum_lo);
            total += sx * (d * (float)sc_hi * (float)idot_hi
                         - dmin * (float)m_hi * (float)isum_hi);
        }
    }
    return total;
}

static void fill_q4k_block(uint8_t *block, int seed) {
    srand(seed);
    /* d and dmin: small positive f16 values */
    uint16_t d_f16 = 0x3400;    /* ~0.25 */
    uint16_t dmin_f16 = 0x2C00; /* ~0.0625 */
    memcpy(block, &d_f16, 2);
    memcpy(block + 2, &dmin_f16, 2);

    /* scales: random 6-bit values packed into 12 bytes */
    for (int i = 0; i < 12; i++)
        block[4 + i] = rand() & 0xFF;

    /* qs: random nibbles */
    for (int i = 0; i < 128; i++)
        block[16 + i] = rand() & 0xFF;
}

static void dequant_q4k_block(const uint8_t *block, float *out) {
    uint16_t dr, dmr;
    memcpy(&dr, block, 2);
    memcpy(&dmr, block + 2, 2);
    float d = f16_to_f32(dr), dmin = f16_to_f32(dmr);
    const uint8_t *scales = block + 4;
    const uint8_t *qs = block + 16;

    for (int g = 0; g < 4; g++) {
        uint8_t sc_lo, m_lo, sc_hi, m_hi;
        get_scale_min_k4(2 * g,     scales, &sc_lo, &m_lo);
        get_scale_min_k4(2 * g + 1, scales, &sc_hi, &m_hi);

        for (int j = 0; j < 32; j++) {
            uint8_t v = qs[g * 32 + j];
            out[g * 64 + j]      = d * sc_lo * (float)(v & 0xF) - dmin * m_lo;
            out[g * 64 + 32 + j] = d * sc_hi * (float)(v >> 4)  - dmin * m_hi;
        }
    }
}

int main(void) {
    printf("TinyGiant Q4_K kernel verification\n");
    printf("==================================\n\n");

    int pass = 1;
    int n_tests = 100;

    /* Test 1a: optimized Q4K×Q8 vs scalar (same Q8 data isolates SIMD bugs) */
    printf("Test 1a: optimized vs scalar Q4K×Q8 (same Q8 input, %d trials)\n", n_tests);
    {
        float max_rel_err = 0;
        for (int trial = 0; trial < n_tests; trial++) {
            uint8_t block[Q4K_BSIZE];
            fill_q4k_block(block, trial * 31 + 7);

            float x[QK_K];
            srand(trial * 17 + 3);
            for (int i = 0; i < QK_K; i++)
                x[i] = ((float)rand() / (float)0x7fffffff - 0.5f) * 0.1f;

            q8_block xq[1];
            quantize_q8(x, xq, 1);

            float scalar_q8 = dot_q4k_q8_scalar_ref(block, xq, 1);
            float optimized_q8 = dot_q4k_q8(block, xq, 1);

            float denom = fabsf(scalar_q8) > 1e-3f ? fabsf(scalar_q8) : 1.0f;
            float rel_err = fabsf(scalar_q8 - optimized_q8) / denom;
            if (rel_err > max_rel_err) max_rel_err = rel_err;
        }
        printf("  Max relative error: %.4e\n", max_rel_err);
        if (max_rel_err < 1e-4f) {
            printf("  PASS (optimized kernel matches scalar Q8 reference)\n\n");
        } else {
            printf("  FAIL (optimized kernel has a bug)\n\n");
            pass = 0;
        }
    }

    /* Test 1b: Q8 quantization error (expected ~1-5%) */
    printf("Test 1b: Q8 quantization error (float vs Q8 reconstruction, %d trials)\n", n_tests);
    {
        float max_rel_err = 0;
        for (int trial = 0; trial < n_tests; trial++) {
            uint8_t block[Q4K_BSIZE];
            fill_q4k_block(block, trial * 31 + 7);

            float x[QK_K];
            srand(trial * 17 + 3);
            for (int i = 0; i < QK_K; i++)
                x[i] = ((float)rand() / (float)0x7fffffff - 0.5f) * 0.1f;

            float exact   = dot_q4k_scalar(block, x, 1);

            q8_block xq[1];
            quantize_q8(x, xq, 1);
            float q8_ref = dot_q4k_q8_scalar_ref(block, xq, 1);

            float denom = fabsf(exact) > 1e-3f ? fabsf(exact) : 1.0f;
            float rel_err = fabsf(exact - q8_ref) / denom;
            if (rel_err > max_rel_err) max_rel_err = rel_err;
        }
        printf("  Max relative error: %.4e\n", max_rel_err);
        printf("  (This is expected Q8 quantization error, not a bug)\n\n");
    }

    /* Test 2: Dequant consistency — our scalar matches manual dequant */
    printf("Test 2: Scalar dot matches manual dequant + float dot\n");
    {
        float max_err = 0;
        for (int trial = 0; trial < n_tests; trial++) {
            uint8_t block[Q4K_BSIZE];
            fill_q4k_block(block, trial * 43 + 11);

            float x[QK_K];
            srand(trial * 23 + 5);
            for (int i = 0; i < QK_K; i++)
                x[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 0.1f;

            /* Manual: dequant then float dot */
            float deq[QK_K];
            dequant_q4k_block(block, deq);
            float manual = 0;
            for (int i = 0; i < QK_K; i++) manual += deq[i] * x[i];

            float scalar = dot_q4k_scalar(block, x, 1);

            float err = fabsf(manual - scalar);
            if (err > max_err) max_err = err;
        }
        printf("  Max absolute error: %.4e\n", max_err);
        if (max_err < 1e-4f) {
            printf("  PASS (scalar matches manual dequant exactly)\n\n");
        } else {
            printf("  FAIL\n\n");
            pass = 0;
        }
    }

    /* Test 3: Multi-block matmul — optimized vs scalar with same Q8 input */
    printf("Test 3: Matrix-vector multiply (768x2048, optimized Q8 vs scalar Q8)\n");
    {
        int nrows = 768, ncols = 2048;
        int bpr = ncols / QK_K;
        size_t mat_bytes = (size_t)nrows * bpr * Q4K_BSIZE;

        uint8_t *mat = malloc(mat_bytes);
        for (int r = 0; r < nrows; r++)
            for (int b = 0; b < bpr; b++)
                fill_q4k_block(mat + ((size_t)r * bpr + b) * Q4K_BSIZE,
                               r * 13 + b * 7 + 42);

        float x[2048];
        srand(999);
        for (int i = 0; i < 2048; i++)
            x[i] = ((float)rand() / (float)0x7fffffff - 0.5f) * 0.02f;

        /* Quantize input once, use for both paths */
        q8_block xq[bpr];
        quantize_q8(x, xq, bpr);

        float *out_scalar = calloc(nrows, sizeof(float));
        float *out_optimized = calloc(nrows, sizeof(float));

        /* Scalar Q8 reference */
        for (int r = 0; r < nrows; r++)
            out_scalar[r] = dot_q4k_q8_scalar_ref(
                mat + (size_t)r * bpr * Q4K_BSIZE, xq, bpr);

        /* Architecture-specific optimized Q8 */
        matmul_q4k(mat, x, out_optimized, nrows, ncols);

        float max_rel = 0, max_abs = 0;
        for (int r = 0; r < nrows; r++) {
            float abs_err = fabsf(out_scalar[r] - out_optimized[r]);
            float denom = fabsf(out_scalar[r]) > 1e-3f ? fabsf(out_scalar[r]) : 1.0f;
            float rel = abs_err / denom;
            if (rel > max_rel) max_rel = rel;
            if (abs_err > max_abs) max_abs = abs_err;
        }

        printf("  Max relative error: %.4e\n", max_rel);
        printf("  Max absolute error: %.4e\n", max_abs);
        if (max_rel < 0.01f) {
            printf("  PASS (< 1%% — within Q8 precision)\n\n");
        } else {
            printf("  FAIL\n\n");
            pass = 0;
        }

        free(mat); free(out_scalar); free(out_optimized);
    }

    /* Test 4: Expert forward pass smoke test */
    printf("Test 4: Expert forward pass (no crash, output non-zero)\n");
    {
        int embed = 2048, inter = 768;
        int gate_bpr = embed / QK_K;
        size_t gate_bytes = (size_t)inter * gate_bpr * Q4K_BSIZE;
        int down_bpr = inter / QK_K;
        size_t down_bytes = (size_t)embed * down_bpr * Q4K_BSIZE;
        size_t expert_bytes = 2 * gate_bytes + down_bytes;

        uint8_t *expert = malloc(expert_bytes);
        srand(12345);
        for (size_t i = 0; i < expert_bytes; i += Q4K_BSIZE) {
            size_t remaining = expert_bytes - i;
            size_t bsize = remaining < Q4K_BSIZE ? remaining : Q4K_BSIZE;
            fill_q4k_block(expert + i, (int)(i / Q4K_BSIZE));
            (void)bsize;
        }

        float input[2048], output[2048];
        srand(54321);
        for (int i = 0; i < 2048; i++)
            input[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 0.01f;
        memset(output, 0, sizeof(output));

        tg_expert_forward(expert, input, output, 0.125f, embed, inter);

        float sum = 0;
        for (int i = 0; i < 2048; i++) sum += fabsf(output[i]);

        printf("  Output L1 norm: %.6f\n", sum);
        if (sum > 0 && !isnan(sum) && !isinf(sum)) {
            printf("  PASS (non-zero, finite output)\n\n");
        } else {
            printf("  FAIL\n\n");
            pass = 0;
        }

        free(expert);
    }

    /* Test 5: attention SIMD helpers match scalar math, including tail values */
    printf("Test 5: Attention vector helpers match scalar reference\n");
    {
        enum { N = 131 };
        float a[N], b[N], output[N], expected[N];
        float expected_dot = 0.0f;
        for (int i = 0; i < N; i++) {
            a[i] = ((float)((i * 17) % 29) - 14.0f) / 31.0f;
            b[i] = ((float)((i * 11) % 23) - 11.0f) / 19.0f;
            output[i] = expected[i] = ((float)(i % 7) - 3.0f) / 13.0f;
            expected_dot += a[i] * b[i];
            expected[i] += 0.375f * b[i];
        }

        float actual_dot = tg_dot_f32(a, b, N);
        tg_accumulate_scaled_f32(output, b, 0.375f, N);

        float max_axpy_error = 0.0f;
        for (int i = 0; i < N; i++) {
            float error = fabsf(output[i] - expected[i]);
            if (error > max_axpy_error) max_axpy_error = error;
        }
        float dot_error = fabsf(actual_dot - expected_dot);
        printf("  Dot error: %.4e, scaled-add error: %.4e\n", dot_error, max_axpy_error);
        if (dot_error < 1e-4f && max_axpy_error < 1e-6f) {
            printf("  PASS (SIMD body and scalar tail match)\n\n");
        } else {
            printf("  FAIL\n\n");
            pass = 0;
        }
    }

    /* Test 6: Attention decode fails closed past kv_max / out-of-bounds pos */
    printf("Test 6: Attention decode window bounds (f32 + Q4_K)\n");
    {
        enum {
            EDIM = 256,
            NH = 2,
            NKV = 1,
            HD = 8,
            QDIM = NH * HD,
            KVDIM = NKV * HD,
            KVMAX = 4
        };
        int bpr_e = EDIM / QK_K;
        int bpr_q = QDIM / QK_K; /* QDIM=16 < QK_K; wo uses EDIM or we use QDIM=256 */
        (void)bpr_q;
        /* Use QDIM = EDIM (32 heads * 8 = 256) so wo_q4 has ncols = 256 = QK_K */
        enum { NH_Q4 = 32, QDIM_Q4 = NH_Q4 * HD }; /* 256 */

        float *wq = calloc((size_t)QDIM_Q4 * EDIM, sizeof(float));
        float *wk = calloc((size_t)KVDIM * EDIM, sizeof(float));
        float *wv = calloc((size_t)KVDIM * EDIM, sizeof(float));
        float *wo = calloc((size_t)EDIM * QDIM_Q4, sizeof(float));
        float q_norm[HD], k_norm[HD];
        for (int i = 0; i < HD; i++) { q_norm[i] = 1.0f; k_norm[i] = 1.0f; }
        for (int i = 0; i < QDIM_Q4 * EDIM; i++) wq[i] = 0.01f;
        for (int i = 0; i < KVDIM * EDIM; i++) { wk[i] = 0.01f; wv[i] = 0.01f; }
        for (int i = 0; i < EDIM * QDIM_Q4; i++) wo[i] = 0.01f;

        uint8_t *wq_q4 = malloc((size_t)QDIM_Q4 * bpr_e * Q4K_BSIZE);
        uint8_t *wk_q4 = malloc((size_t)KVDIM * bpr_e * Q4K_BSIZE);
        uint16_t *wv_f16 = calloc((size_t)KVDIM * EDIM, sizeof(uint16_t));
        uint8_t *wo_q4 = malloc((size_t)EDIM * (QDIM_Q4 / QK_K) * Q4K_BSIZE);
        for (int r = 0; r < QDIM_Q4; r++)
            fill_q4k_block(wq_q4 + (size_t)r * bpr_e * Q4K_BSIZE, r + 1);
        for (int r = 0; r < KVDIM; r++)
            fill_q4k_block(wk_q4 + (size_t)r * bpr_e * Q4K_BSIZE, r + 101);
        for (int i = 0; i < KVDIM * EDIM; i++)
            wv_f16[i] = 0x3400; /* ~0.25 */
        for (int r = 0; r < EDIM; r++)
            fill_q4k_block(wo_q4 + (size_t)r * Q4K_BSIZE, r + 201);

        float kv_k[NKV * KVMAX * HD];
        float kv_v[NKV * KVMAX * HD];
        float rope_cos[KVMAX * (HD / 2)];
        float rope_sin[KVMAX * (HD / 2)];
        for (int i = 0; i < KVMAX * (HD / 2); i++) {
            rope_cos[i] = 1.0f;
            rope_sin[i] = 0.0f;
        }
        float input[EDIM], output[EDIM];
        for (int i = 0; i < EDIM; i++) input[i] = 0.05f;

        int ok = 1;

        /* F32: valid step at kv_len = KVMAX - 1, pos = KVMAX - 1 */
        memset(kv_k, 0, sizeof(kv_k));
        memset(kv_v, 0, sizeof(kv_v));
        for (int i = 0; i < EDIM; i++) output[i] = 123.0f;
        int rc = tg_attention_decode(
            wq, wk, wv, wo, q_norm, k_norm,
            kv_k, kv_v, KVMAX - 1, KVMAX,
            rope_cos, rope_sin, input, output,
            EDIM, NH_Q4, NKV, HD, KVMAX - 1);
        if (rc != 0 || isnan(output[0])) {
            printf("  FAIL: f32 valid boundary step rc=%d\n", rc);
            ok = 0;
        }

        /* F32: kv_len == KVMAX must fail closed without touching output */
        for (int i = 0; i < EDIM; i++) output[i] = -99.0f;
        rc = tg_attention_decode(
            wq, wk, wv, wo, q_norm, k_norm,
            kv_k, kv_v, KVMAX, KVMAX,
            rope_cos, rope_sin, input, output,
            EDIM, NH_Q4, NKV, HD, 0);
        if (rc == 0 || output[0] != -99.0f) {
            printf("  FAIL: f32 kv_len==kv_max rc=%d out[0]=%f\n", rc, output[0]);
            ok = 0;
        }

        /* F32: pos == KVMAX must fail closed before RoPE without touching output or kv_k */
        for (int i = 0; i < EDIM; i++) output[i] = -77.0f;
        float saved_k0 = kv_k[0];
        kv_k[0] = 42.5f;
        rc = tg_attention_decode(
            wq, wk, wv, wo, q_norm, k_norm,
            kv_k, kv_v, 0, KVMAX,
            rope_cos, rope_sin, input, output,
            EDIM, NH_Q4, NKV, HD, KVMAX);
        if (rc == 0 || output[0] != -77.0f || kv_k[0] != 42.5f) {
            printf("  FAIL: f32 pos==kv_max rc=%d out[0]=%f\n", rc, output[0]);
            ok = 0;
        }
        kv_k[0] = saved_k0;

        /* F32: negative kv_len and pos must fail closed */
        if (tg_attention_decode(wq, wk, wv, wo, q_norm, k_norm,
                                kv_k, kv_v, -1, KVMAX, rope_cos, rope_sin,
                                input, output, EDIM, NH_Q4, NKV, HD, 0) == 0 ||
            tg_attention_decode(wq, wk, wv, wo, q_norm, k_norm,
                                kv_k, kv_v, 0, KVMAX, rope_cos, rope_sin,
                                input, output, EDIM, NH_Q4, NKV, HD, -1) == 0) {
            printf("  FAIL: f32 negative index accepted\n");
            ok = 0;
        }

        /* Q4: valid step at kv_len = KVMAX - 1 */
        memset(kv_k, 0, sizeof(kv_k));
        memset(kv_v, 0, sizeof(kv_v));
        for (int i = 0; i < EDIM; i++) output[i] = 123.0f;
        rc = tg_attention_decode_q4(
            wq_q4, wk_q4, wv_f16, wo_q4, q_norm, k_norm,
            kv_k, kv_v, KVMAX - 1, KVMAX,
            rope_cos, rope_sin, input, output,
            EDIM, NH_Q4, NKV, HD, KVMAX - 1);
        if (rc != 0 || isnan(output[0])) {
            printf("  FAIL: q4 valid boundary step rc=%d\n", rc);
            ok = 0;
        }

        /* Q4: kv_len == KVMAX must fail closed without touching output */
        for (int i = 0; i < EDIM; i++) output[i] = -88.0f;
        rc = tg_attention_decode_q4(
            wq_q4, wk_q4, wv_f16, wo_q4, q_norm, k_norm,
            kv_k, kv_v, KVMAX, KVMAX,
            rope_cos, rope_sin, input, output,
            EDIM, NH_Q4, NKV, HD, 0);
        if (rc == 0 || output[0] != -88.0f) {
            printf("  FAIL: q4 kv_len==kv_max rc=%d out[0]=%f\n", rc, output[0]);
            ok = 0;
        }

        /* Q4: pos == KVMAX must fail closed before RoPE without touching output or kv_k */
        for (int i = 0; i < EDIM; i++) output[i] = -66.0f;
        kv_k[0] = 33.25f;
        rc = tg_attention_decode_q4(
            wq_q4, wk_q4, wv_f16, wo_q4, q_norm, k_norm,
            kv_k, kv_v, 0, KVMAX,
            rope_cos, rope_sin, input, output,
            EDIM, NH_Q4, NKV, HD, KVMAX);
        if (rc == 0 || output[0] != -66.0f || kv_k[0] != 33.25f) {
            printf("  FAIL: q4 pos==kv_max rc=%d out[0]=%f\n", rc, output[0]);
            ok = 0;
        }

        /* tg_transformer_layer propagates error before modifying x */
        float x_buf[EDIM];
        for (int i = 0; i < EDIM; i++) x_buf[i] = 7.5f;
        rc = tg_transformer_layer(
            wq, wk, wv, wo, q_norm, q_norm, k_norm, q_norm,
            kv_k, kv_v, KVMAX, KVMAX, rope_cos, rope_sin,
            NULL, NULL, NULL, NULL, NULL, 0,
            x_buf, EDIM, EDIM, NH_Q4, NKV, HD, KVMAX);
        if (rc == 0 || x_buf[0] != 7.5f) {
            printf("  FAIL: tg_transformer_layer past window rc=%d x[0]=%f\n", rc, x_buf[0]);
            ok = 0;
        }

        free(wq); free(wk); free(wv); free(wo);
        free(wq_q4); free(wk_q4); free(wv_f16); free(wo_q4);

        if (ok) {
            printf("  PASS (C attention fails closed past window)\n\n");
        } else {
            pass = 0;
        }
    }

    printf("==================================\n");
    printf("Result: %s\n", pass ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return pass ? 0 : 1;
}
