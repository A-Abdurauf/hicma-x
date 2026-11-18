/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file testing_mx_native.cu
 * @brief Native block-scaled GEMMs of the MX formats (hicma_mx_gemm) on one
 *        GPU of compute capability 10.0, against their emulation:
 *        cublasSgemm on the output of hicma_mx_quantize_GPU. The two multiply
 *        the same values and differ by the order of the FP32 accumulation.
 *
 *        Every format is run with every kernel that has it (cuBLASLt for
 *        mxfp8, CUTLASS in HICMA_PARSEC_MX_CUTLASS builds), on full tiles and
 *        on the edge tiles of a Cholesky trailing update, from FP64, FP32 and
 *        FP16 sources.
 *
 * Usage: testing_mx_native [--time [N]] [--seed S] [--scale_rule R]
 *   --time        also time the GEMMs of an N x N x N tile (default 2048 and 4096)
 *   --scale_rule  0 (default, OCP rule) or 1 (no saturation): see hicma_mx_set_scale_rule
 */
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include "hicma_parsec_mx.h"

#define CUDA_OK(call) do {                                                  \
        cudaError_t err_ = (call);                                          \
        if( cudaSuccess != err_ ) {                                         \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(2);                                                        \
        }                                                                   \
    } while(0)

#define BLAS_OK(call) do {                                                  \
        cublasStatus_t st_ = (call);                                        \
        if( CUBLAS_STATUS_SUCCESS != st_ ) {                                \
            fprintf(stderr, "%s:%d: cublas status %d\n", __FILE__, __LINE__, (int)st_); \
            exit(2);                                                        \
        }                                                                   \
    } while(0)

static int nb_failed = 0;

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static double urand(void)
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}

/**
 * An nrows x ncols operand, column major, whose magnitude changes with the
 * row and the block of 32 columns over 24 binades, and within a block over 4:
 * a GEMM that misplaces a scale or a code is wrong by orders of magnitude.
 */
static std::vector<double> operand(int nrows, int ncols)
{
    std::vector<double> X((size_t)nrows * ncols);
    for( int i = 0; i < nrows; i++ ) {
        for( int c0 = 0; c0 < ncols; c0 += HICMA_MX_BLOCK ) {
            const int e = (int)floor(urand() * 25.0) - 12;
            for( int j = c0; j < c0 + HICMA_MX_BLOCK && j < ncols; j++ ) {
                const double v = ldexp((0.5 + 0.5 * urand()) * ldexp(1.0, -(int)(urand() * 4.0)), e);
                X[(size_t)j * nrows + i] = (urand() < 0.5) ? -v : v;
            }
        }
    }
    return X;
}

/** Upload X with entries of elem_size bytes (8, 4 or 2) */
static void *upload(const std::vector<double> &X, int elem_size)
{
    void *d = NULL;
    CUDA_OK(cudaMalloc(&d, X.size() * elem_size));
    if( 8 == elem_size ) {
        CUDA_OK(cudaMemcpy(d, X.data(), X.size() * 8, cudaMemcpyHostToDevice));
    } else if( 4 == elem_size ) {
        std::vector<float> f(X.begin(), X.end());
        CUDA_OK(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    } else {
        std::vector<__half> h(X.size());
        for( size_t i = 0; i < X.size(); i++ ) h[i] = __float2half((float)X[i]);
        CUDA_OK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    }
    return d;
}

/**
 * C(m x n, ldc) = C0 - A B^T natively and emulated; the rows of C past m must
 * stay as they were.
 */
static void check_gemm(cublasHandle_t cb, cudaStream_t stream, hicma_mx_gemm_t *plan,
        int format, int backend, int m, int n, int k, int ldc, int a_size, int b_size)
{
    const std::vector<double> A = operand(m, k), B = operand(n, k);
    std::vector<float> C0((size_t)ldc * n);
    for( float &c : C0 ) c = (float)(urand() - 0.5);

    void *dA = upload(A, a_size), *dB = upload(B, b_size);
    float *dAq, *dBq, *dCn, *dCe;
    CUDA_OK(cudaMalloc((void **)&dAq, A.size() * 4));
    CUDA_OK(cudaMalloc((void **)&dBq, B.size() * 4));
    CUDA_OK(cudaMalloc((void **)&dCn, C0.size() * 4));
    CUDA_OK(cudaMalloc((void **)&dCe, C0.size() * 4));
    CUDA_OK(cudaMemcpy(dCn, C0.data(), C0.size() * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dCe, C0.data(), C0.size() * 4, cudaMemcpyHostToDevice));

    /* Emulation */
    hicma_mx_quantize_GPU(format, a_size, m, k, dA, m, dAq, m, stream);
    hicma_mx_quantize_GPU(format, b_size, n, k, dB, n, dBq, n, stream);
    const float alpha = -1.0f, beta = 1.0f;
    BLAS_OK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &alpha, dAq, m, dBq, n, &beta, dCe, ldc));

    /* Native */
    const int rc = hicma_mx_gemm(plan, m, n, k, alpha, dA, a_size, m, dB, b_size, n, beta, dCn, ldc, stream);
    CUDA_OK(cudaStreamSynchronize(stream));

    std::vector<float> Cn(C0.size()), Ce(C0.size());
    CUDA_OK(cudaMemcpy(Cn.data(), dCn, C0.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(Ce.data(), dCe, C0.size() * 4, cudaMemcpyDeviceToHost));
    double diff = 0.0, prod = 0.0;
    bool pad_ok = true;
    for( int j = 0; j < n; j++ ) {
        for( int i = 0; i < ldc; i++ ) {
            const size_t l = (size_t)j * ldc + i;
            if( i < m ) {
                const double d = (double)Cn[l] - Ce[l], p = (double)Ce[l] - C0[l];
                diff += d * d; prod += p * p;
            } else if( Cn[l] != C0[l] ) {
                pad_ok = false;
            }
        }
    }
    /* FP32 accumulation of k products in two orders */
    const double err = sqrt(diff / prod);
    const bool ok = (0 == rc) && pad_ok && err <= 1.0e-5;
    printf("%-4s %-10s %-8s m=%-5d n=%-5d k=%-5d ldc=%-5d A:%d B:%d bytes  ||native-emulated||/||A B^T|| = %.3e%s%s\n",
            ok ? "PASS" : "FAIL", hicma_mx_formats[format].name, hicma_mx_gemm_backend_name(backend),
            m, n, k, ldc, a_size, b_size, err, 0 == rc ? "" : "  (GEMM failed)", pad_ok ? "" : "  (wrote past the rows of C)");
    if( !ok ) nb_failed++;

    cudaFree(dA); cudaFree(dB); cudaFree(dAq); cudaFree(dBq); cudaFree(dCn); cudaFree(dCe);
}

/**
 * The native encoding (packed codes, SM100 layout of the scales) against
 * hicma_mx_encode_GPU (one code per byte, scales by row), bit for bit. Needs
 * no block-scaled tensor cores.
 */
static void check_encode(cudaStream_t stream, int format, int nrows, int ncols, int elem_size, int rule)
{
    std::vector<double> X = operand(nrows, ncols);
    /* A block of zeros, zeros, and entries at and above fmax times the OCP
     * scale of their block: ties, the top of the format, saturation */
    for( int j = 0; j < HICMA_MX_BLOCK && j < ncols; j++ ) X[(size_t)j * nrows + 1 % nrows] = 0.0;
    for( int i = 0; i < nrows; i += 7 ) X[(size_t)(i % ncols) * nrows + i] = 0.0;
    for( int i = 2; i < nrows; i += 5 ) {
        const int j = (i * 13) % ncols;
        const double v[] = { 1.75, 1.875, 1.9375, 1.999, 1.5, 1.0, 1.0625, 1.8125 };
        X[(size_t)j * nrows + i] = ldexp(v[i % 8], 14) * ((i % 3) ? 1.0 : -1.0);
    }
    hicma_mx_set_scale_rule(rule);
    void *dX = upload(X, elem_size);
    const int bits = hicma_mx_elem_bits(format);
    const int ld32 = hicma_mx_ld(ncols), ldk = hicma_mx_native_ld(ncols);
    const int nb32 = ld32 / HICMA_MX_BLOCK, nblk = ldk / HICMA_MX_BLOCK;
    const size_t nc_bytes = hicma_mx_native_code_bytes(format, nrows, ldk), ns_bytes = hicma_mx_native_scale_bytes(nrows, ldk);
    uint8_t *c0, *s0, *c1, *s1;
    CUDA_OK(cudaMalloc((void **)&c0, (size_t)nrows * ld32)); CUDA_OK(cudaMalloc((void **)&s0, (size_t)nrows * nb32));
    CUDA_OK(cudaMalloc((void **)&c1, nc_bytes)); CUDA_OK(cudaMalloc((void **)&s1, ns_bytes));
    CUDA_OK(cudaMemset(c1, 0xAA, nc_bytes)); CUDA_OK(cudaMemset(s1, 0, ns_bytes));
    hicma_mx_encode_GPU(format, elem_size, nrows, ncols, dX, nrows, c0, ld32, s0, stream);
    hicma_mx_encode_native_GPU(format, elem_size, nrows, ncols, dX, nrows, c1, ldk, s1, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> hc0((size_t)nrows * ld32), hs0((size_t)nrows * nb32), hc1(nc_bytes), hs1(ns_bytes);
    CUDA_OK(cudaMemcpy(hc0.data(), c0, hc0.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hs0.data(), s0, hs0.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hc1.data(), c1, hc1.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(hs1.data(), s1, hs1.size(), cudaMemcpyDeviceToHost));

    size_t bad_codes = 0, bad_scales = 0, bad_pad = 0;
    const size_t rowbytes = (size_t)ldk / 8 * bits;
    for( int i = 0; i < nrows; i++ ) {
        for( int j = 0; j < ldk; j++ ) {
            const size_t bit = (size_t)j * bits;
            const uint8_t *q = &hc1[rowbytes * i + bit / 8];
            unsigned v = q[0] >> (bit % 8);
            if( bit % 8 + bits > 8 ) v |= (unsigned)q[1] << (8 - bit % 8);
            v &= (1u << bits) - 1u;
            if( j < ncols ) { if( v != hc0[(size_t)i * ld32 + j] ) bad_codes++; }
            else if( 0 != v ) bad_pad++;
        }
        for( int b = 0; b < nb32; b++ ) {
            const size_t off = ((size_t)(b / 4) + (size_t)(i / 128) * (nblk / 4)) * 512
                + (i % 32) * 16 + ((i % 128) / 32) * 4 + b % 4;
            if( hs1[off] != hs0[(size_t)i * nb32 + b] ) bad_scales++;
        }
    }
    const bool ok = 0 == bad_codes && 0 == bad_scales && 0 == bad_pad;
    printf("%-4s %-10s encode   %d x %d, %d-byte entries, scale rule %d: %zu codes, %zu scales, %zu padding codes differ\n",
            ok ? "PASS" : "FAIL", hicma_mx_formats[format].name, nrows, ncols, elem_size, rule, bad_codes, bad_scales, bad_pad);
    if( !ok ) nb_failed++;
    /* The codes in the layout of the tile (8-bit formats), with a leading
     * dimension above the rows: same codes, same scales, the rest untouched */
    if( 8 == bits ) {
        const int ldr = nrows + 3;
        uint8_t *c2, *s2;
        CUDA_OK(cudaMalloc((void **)&c2, (size_t)ldr * ldk)); CUDA_OK(cudaMalloc((void **)&s2, ns_bytes));
        CUDA_OK(cudaMemset(c2, 0xAA, (size_t)ldr * ldk)); CUDA_OK(cudaMemset(s2, 0, ns_bytes));
        hicma_mx_encode_cols_GPU(format, elem_size, nrows, ncols, dX, nrows, c2, ldr, ldk, s2, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> hc2((size_t)ldr * ldk), hs2(ns_bytes);
        CUDA_OK(cudaMemcpy(hc2.data(), c2, hc2.size(), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hs2.data(), s2, hs2.size(), cudaMemcpyDeviceToHost));
        size_t bad2 = 0, out2 = 0;
        for( int j = 0; j < ldk; j++ ) {
            for( int i = 0; i < ldr; i++ ) {
                const uint8_t v = hc2[(size_t)j * ldr + i];
                if( i < nrows ) { if( v != hc1[rowbytes * i + j] ) bad2++; }
                else if( 0xAA != v ) out2++;
            }
        }
        const bool ok2 = 0 == bad2 && 0 == out2 && hs2 == hs1;
        printf("%-4s %-10s encode   %d x %d, %d-byte entries, scale rule %d, codes in the layout of the tile: %zu codes differ, %zu written outside, scales %s\n",
                ok2 ? "PASS" : "FAIL", hicma_mx_formats[format].name, nrows, ncols, elem_size, rule, bad2, out2, hs2 == hs1 ? "equal" : "differ");
        if( !ok2 ) nb_failed++;
        cudaFree(c2); cudaFree(s2);
    }
    cudaFree(dX); cudaFree(c0); cudaFree(s0); cudaFree(c1); cudaFree(s1);
}

/**
 * The cast to MXFP16: its values against hicma_mx_quantize_GPU, the rounding
 * by value in FP64 arithmetic, and its elements and scales against its values.
 */
static void check_cast16(cudaStream_t stream, int nrows, int ncols, int elem_size, int rule)
{
    std::vector<double> X = operand(nrows, ncols);
    for( int i = 0; i < nrows; i += 7 ) X[(size_t)(i % ncols) * nrows + i] = 0.0;
    for( int i = 2; i < nrows; i += 5 ) X[(size_t)((i * 13) % ncols) * nrows + i] = ldexp(1.0 + (2 * (i % 512) + 1) / 2048.0, 14) * ((i % 3) ? 1.0 : -1.0);   /* Ties of binary16 */
    for( int i = 3; i < nrows; i += 11 ) X[(size_t)((i * 5) % ncols) * nrows + i] = ldexp(1.99999, 14);   /* Above 65504 times the OCP scale */
    hicma_mx_set_scale_rule(rule);
    void *dX = upload(X, elem_size);
    const size_t n = (size_t)nrows * ncols;
    const int nblk = hicma_mx_ld(ncols) / HICMA_MX_BLOCK;
    float *dV, *dQ; uint16_t *dc; uint8_t *ds;
    CUDA_OK(cudaMalloc((void **)&dV, n * 4)); CUDA_OK(cudaMalloc((void **)&dQ, n * 4));
    CUDA_OK(cudaMalloc((void **)&dc, n * 2)); CUDA_OK(cudaMalloc((void **)&ds, (size_t)nrows * nblk));
    hicma_mx_cast16_GPU(elem_size, nrows, ncols, dX, nrows, dV, nrows, dc, nrows, ds, stream);
    hicma_mx_quantize_GPU(HICMA_MX_FP16, elem_size, nrows, ncols, dX, nrows, dQ, nrows, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<float> V(n), Q(n); std::vector<uint16_t> c(n); std::vector<uint8_t> s((size_t)nrows * nblk);
    CUDA_OK(cudaMemcpy(V.data(), dV, n * 4, cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(Q.data(), dQ, n * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(c.data(), dc, n * 2, cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(s.data(), ds, s.size(), cudaMemcpyDeviceToHost));
    size_t bad_values = 0, bad_codes = 0;
    for( int j = 0; j < ncols; j++ ) {
        for( int i = 0; i < nrows; i++ ) {
            const size_t k = (size_t)j * nrows + i;
            if( V[k] != Q[k] ) bad_values++;
            __half h; memcpy(&h, &c[k], 2);
            if( (float)ldexp((double)__half2float(h), (int)s[(size_t)(j / HICMA_MX_BLOCK) * nrows + i] - 127) != V[k] ) bad_codes++;
        }
    }
    const bool ok = 0 == bad_values && 0 == bad_codes;
    printf("%-4s %-10s cast     %d x %d, %d-byte entries, scale rule %d: %zu values differ from the rounding by value, %zu elements times their scale from the values\n",
            ok ? "PASS" : "FAIL", "mxfp16", nrows, ncols, elem_size, rule, bad_values, bad_codes);
    if( !ok ) nb_failed++;
    cudaFree(dX); cudaFree(dV); cudaFree(dQ); cudaFree(dc); cudaFree(ds);
}

/* ---- Timing ---- */

template <class F>
static double time_ms(cudaStream_t stream, F &&f)
{
    f();                                   /* Warm up */
    CUDA_OK(cudaStreamSynchronize(stream));
    const int reps = 10;
    const auto t0 = std::chrono::steady_clock::now();
    for( int r = 0; r < reps; r++ ) f();
    CUDA_OK(cudaStreamSynchronize(stream));
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}

static void report_time(const char *what, int n, double ms)
{
    printf("  %-44s %9.3f ms  %8.1f Tflop/s\n", what, ms, 2.0 * n * (double)n * n / (ms * 1.0e-3) / 1.0e12);
}

/** Times of the tiers of the dense GEMM on an n x n x n tile, FP32 operands in, FP32 C */
static void time_gemms(cublasHandle_t cb, cudaStream_t stream, int n, int cc_major, int cc_minor)
{
    printf("\nTiming, C(%d x %d) -= A B^T, k = %d, FP32 operands and FP32 C, mean of 10:\n", n, n, n);
    const std::vector<double> A = operand(n, n), B = operand(n, n);
    float *dA = (float *)upload(A, 4), *dB = (float *)upload(B, 4), *dC;
    __half *hA = (__half *)upload(A, 2), *hB = (__half *)upload(B, 2);
    CUDA_OK(cudaMalloc((void **)&dC, (size_t)n * n * 4));
    CUDA_OK(cudaMemset(dC, 0, (size_t)n * n * 4));
    const float alpha = -1.0f, beta = 1.0f;

    report_time("FP64 cublasDgemm", n, [&] {
            double *gA = (double *)upload(A, 8), *gB = (double *)upload(B, 8), *gC;
            CUDA_OK(cudaMalloc((void **)&gC, (size_t)n * n * 8));
            CUDA_OK(cudaMemset(gC, 0, (size_t)n * n * 8));
            const double da = -1.0, db = 1.0;
            const double ms = time_ms(stream, [&] {
                    BLAS_OK(cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &da, gA, n, gB, n, &db, gC, n)); });
            cudaFree(gA); cudaFree(gB); cudaFree(gC);
            return ms; }());
    report_time("FP32 cublasSgemm", n, time_ms(stream, [&] {
            BLAS_OK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n)); }));
    report_time("FP16 cublasGemmEx (FP16 operands ready)", n, time_ms(stream, [&] {
            BLAS_OK(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &alpha, hA, CUDA_R_16F, n, hB, CUDA_R_16F, n,
                        &beta, dC, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); }));

    /* The cast alone: one operand, by type of the source. The rate counts the
     * bytes read and written (entries, codes, scales). */
    {
        double *gA = (double *)upload(A, 8);
        const void *src[3] = { gA, dA, hA };
        const int size[3] = { 8, 4, 2 };
        for( int f = 1; f < HICMA_MX_NB_FORMATS; f++ ) {
            const int b = hicma_mx_gemm_backend(f, HICMA_MX_BACKEND_AUTO, cc_major, cc_minor);
            hicma_mx_gemm_t *plan;
            if( b < 0 || 0 != hicma_mx_gemm_create(&plan, f, b, n, n) ) continue;
            for( int s = 0; s < 3; s++ ) {
                const double ms = time_ms(stream, [&] { hicma_mx_gemm_set_operand(plan, 0, size[s], n, n, src[s], n, stream); });
                const double bytes = (double)n * n * (size[s] + hicma_mx_elem_bits(f) / 8.0 + 1.0 / 32.0);
                char what[96];
                snprintf(what, sizeof(what), "%s, encode one FP%d operand", hicma_mx_formats[f].name, 8 * size[s]);
                printf("  %-44s %9.3f ms  %8.2f TB/s\n", what, ms, bytes / (ms * 1.0e-3) / 1.0e12);
            }
            CUDA_OK(cudaStreamSynchronize(stream));
            hicma_mx_gemm_destroy(plan);
        }
        cudaFree(gA);
    }

    for( int f = 1; f < HICMA_MX_NB_FORMATS; f++ ) {
        for( int b = HICMA_MX_BACKEND_CUBLASLT; b <= HICMA_MX_BACKEND_TF32; b++ ) {
            if( b != hicma_mx_gemm_backend(f, b, cc_major, cc_minor) ) continue;
            hicma_mx_gemm_t *plan;
            if( 0 != hicma_mx_gemm_create(&plan, f, b, n, n) ) { nb_failed++; continue; }
            char what[96];
            hicma_mx_gemm_set_operand(plan, 0, 4, n, n, dA, n, stream);
            hicma_mx_gemm_set_operand(plan, 1, 4, n, n, dB, n, stream);
            snprintf(what, sizeof(what), "%s %s, GEMM alone", hicma_mx_formats[f].name, hicma_mx_gemm_backend_name(b));
            report_time(what, n, time_ms(stream, [&] { hicma_mx_gemm_run(plan, alpha, beta, dC, n, stream); }));
            snprintf(what, sizeof(what), "%s %s, encode A and B + GEMM", hicma_mx_formats[f].name, hicma_mx_gemm_backend_name(b));
            report_time(what, n, time_ms(stream, [&] {
                    hicma_mx_gemm(plan, n, n, n, alpha, dA, 4, n, dB, 4, n, beta, dC, n, stream); }));
            CUDA_OK(cudaStreamSynchronize(stream));
            hicma_mx_gemm_destroy(plan);
        }
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(hA); cudaFree(hB);
}

int main(int argc, char **argv)
{
    bool timing = false;
    int time_n = 0;
    int scale_rule = HICMA_MX_SCALE_OCP;
    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--time") ) {
            timing = true;
            if( i + 1 < argc && argv[i + 1][0] != '-' ) time_n = atoi(argv[++i]);
        } else if( 0 == strcmp(argv[i], "--scale_rule") && i + 1 < argc ) {
            scale_rule = atoi(argv[++i]);
            hicma_mx_set_scale_rule(scale_rule);
        } else if( 0 == strcmp(argv[i], "--seed") && i + 1 < argc ) {
            rng_state ^= (uint64_t)atoll(argv[++i]) * 0x2545F4914F6CDD1Dull;
        } else {
            fprintf(stderr, "Usage: %s [--time [N]] [--seed S] [--scale_rule R]\n", argv[0]);
            return 2;
        }
    }

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU 0: %s, compute capability %d.%d\n", prop.name, prop.major, prop.minor);

    /* Native encoding, on any GPU */
    for( int f = 1; f < HICMA_MX_NB_FORMATS; f++ ) {
        for( int rule = HICMA_MX_SCALE_OCP; rule <= HICMA_MX_SCALE_NOSAT; rule++ ) {
            if( hicma_mx_elem_bits(f) > 8 ) {
                check_cast16(stream, 1000, 1000, 8, rule);
                check_cast16(stream, 384, 1024, 4, rule);
                check_cast16(stream, 300, 200, 2, rule);
                continue;
            }
            check_encode(stream, f, 1000, 1000, 8, rule);
            check_encode(stream, f, 384, 1024, 4, rule);
            check_encode(stream, f, 300, 200, 2, rule);
        }
    }
    hicma_mx_set_scale_rule(scale_rule);

    int nb_kernels = 0;
    for( int f = 1; f < HICMA_MX_NB_FORMATS; f++ ) {
        printf("%-10s native kernels:", hicma_mx_formats[f].name);
        for( int b = HICMA_MX_BACKEND_CUBLASLT; b <= HICMA_MX_BACKEND_TF32; b++ ) {
            if( b == hicma_mx_gemm_backend(f, b, prop.major, prop.minor) ) {
                printf(" %s", hicma_mx_gemm_backend_name(b));
                nb_kernels++;
            }
        }
        printf("%s\n", 0 == hicma_mx_gemm_backend(f, HICMA_MX_BACKEND_AUTO, prop.major, prop.minor) ? " none" : "");
    }
    if( 0 == nb_kernels ) {
        printf("SKIPPED: no native MX GEMM on this device or in this build\n");
        return 0;
    }

    cublasHandle_t cb;
    BLAS_OK(cublasCreate(&cb));
    BLAS_OK(cublasSetStream(cb, stream));

    /* Tiles of mb = 1024 (full, last row, last column, corner), a tile size
     * that is no multiple of 128, and a small one; {m, n, k, ldc} */
    const int cases[][4] = {
        { 1024, 1024, 1024, 1024 }, {  384, 1024, 1024, 1024 }, {  384,  384, 1024, 1024 },
        { 1024,  200, 1024, 1024 }, { 1000, 1000, 1000, 1000 }, {  520, 1000, 1000, 1000 },
        { 2048, 2048, 2048, 2048 }, {  100,   60,   40,  100 },
        /* B with rows that are no multiple of 4: cuBLASLt takes it packed, next
         * to an A in the layout of its tile (it has no algorithm when the
         * rows of A, those of C, are no multiple of 4) */
        { 1000,  999, 1000, 1000 }, {  384,  201, 1024, 1024 },
    };
    const int sizes[][2] = { {8, 8}, {4, 4}, {8, 4}, {2, 4} };   /* Bytes of the entries of A and B */
    for( int f = 1; f < HICMA_MX_NB_FORMATS; f++ ) {
        for( int b = HICMA_MX_BACKEND_CUBLASLT; b <= HICMA_MX_BACKEND_TF32; b++ ) {
            if( b != hicma_mx_gemm_backend(f, b, prop.major, prop.minor) ) continue;
            hicma_mx_gemm_t *plan;
            /* One state for every shape, as a stream of the factorization has */
            if( 0 != hicma_mx_gemm_create(&plan, f, b, 2048, 2048) ) { nb_failed++; continue; }
            int ic = 0;
            for( const auto &c : cases ) {
                const int *sz = sizes[ic++ % 4];
                if( HICMA_MX_BACKEND_CUTLASS == b && (0 != c[0] % 4 || 0 != c[1] % 4) ) continue;
                check_gemm(cb, stream, plan, f, b, c[0], c[1], c[2], c[3], sz[0], sz[1]);
            }
            hicma_mx_gemm_destroy(plan);
        }
    }

    if( timing ) {
        if( time_n > 0 ) {
            time_gemms(cb, stream, time_n, prop.major, prop.minor);
        } else {
            time_gemms(cb, stream, 2048, prop.major, prop.minor);
            time_gemms(cb, stream, 4096, prop.major, prop.minor);
        }
    }

    cublasDestroy(cb);
    cudaStreamDestroy(stream);
    printf("\n%s: %d failed\n", 0 == nb_failed ? "ALL PASSED" : "FAILED", nb_failed);
    return 0 == nb_failed ? 0 : 1;
}
