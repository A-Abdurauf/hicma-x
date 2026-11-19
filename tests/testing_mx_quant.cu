/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file testing_mx_quant.cu
 * @brief Tests of the MX formats of hicma_parsec_mx.h on one GPU, against a
 *        CPU reference that enumerates the values of each format:
 *          1. rounding by value;
 *          2. encode then decode gives the rounded values, bit for bit;
 *          3. the statistics of the admissibility test;
 *          4. ||fl(B) - B|| is within the bound of the admissibility test;
 *          5. the error of the emulated GEMM is within the bound that follows.
 *        Needs no block-scaled tensor cores: runs on any CUDA GPU.
 *
 * Usage: testing_mx_quant [seed]
 */
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include "hicma_parsec_mx.h"

#define CUDA_OK(call) do {                                                  \
        cudaError_t err_ = (call);                                          \
        if( cudaSuccess != err_ ) {                                         \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(2);                                                        \
        }                                                                   \
    } while(0)

static int nb_failed = 0;

static void report(const char *test, const char *format, const char *what, bool ok, const char *detail)
{
    printf("%-4s %-10s %-11s %-34s %s\n", ok ? "PASS" : "FAIL", format, what, test, detail);
    if( !ok ) nb_failed++;
}

/* ---- CPU reference, from the definition of the formats ---- */

/** The non-negative values of a format, in increasing order: the index is the code */
static std::vector<double> ref_values(int format)
{
    const hicma_mx_format_params_t *p = &hicma_mx_formats[format];
    std::vector<double> v;
    for( int e = 0; e < (1 << p->ebits); e++ ) {
        for( int m = 0; m < (1 << p->mbits); m++ ) {
            /* E4M3: the last code is NaN */
            if( HICMA_MX_FP8_E4M3 == format && e == 15 && m == 7 ) continue;
            /* binary16: the last exponent is infinity and NaN */
            if( HICMA_MX_FP16 == format && e == 31 ) continue;
            double frac = (double)m / (double)(1 << p->mbits);
            v.push_back( 0 == e ? std::ldexp(frac, p->emin) : std::ldexp(1.0 + frac, e - 1 + p->emin) );
        }
    }
    return v;
}

/** Nearest value of the format to y >= 0, ties to the even code, saturating */
static double ref_round(const std::vector<double> &v, double y)
{
    if( y >= v.back() ) return v.back();
    size_t hi = std::upper_bound(v.begin(), v.end(), y) - v.begin();
    size_t lo = hi - 1;
    double dlo = y - v[lo], dhi = v[hi] - y;
    if( dlo < dhi ) return v[lo];
    if( dhi < dlo ) return v[hi];
    return (0 == lo % 2) ? v[lo] : v[hi];
}

static int ref_scale_exp(double amax, int emax)
{
    if( !(amax > 0.0) ) return 0;
    return std::max(-127, std::min(127, std::ilogb(amax) - emax));
}

/**
 * Reference rounding of a column-major tile B (nrows x ncols, ld) and the
 * statistics of the admissibility test for this format.
 */
static void ref_quantize(int format, int nrows, int ncols, const std::vector<double> &B, int ld,
        std::vector<float> &Q, double *sumsq, double *lost)
{
    const hicma_mx_format_params_t *p = &hicma_mx_formats[format];
    const std::vector<double> v = ref_values(format);
    *sumsq = 0.0;
    *lost = 0.0;
    for( int i = 0; i < nrows; i++ ) {
        for( int c0 = 0; c0 < ncols; c0 += HICMA_MX_BLOCK ) {
            int c1 = std::min(c0 + HICMA_MX_BLOCK, ncols);
            double amax = 0.0;
            for( int j = c0; j < c1; j++ ) amax = std::max(amax, std::fabs(B[(size_t)j * ld + i]));
            double X = std::ldexp(1.0, ref_scale_exp(amax, p->emax));
            for( int j = c0; j < c1; j++ ) {
                double x = B[(size_t)j * ld + i], a = std::fabs(x), y = a / X;
                double q = ref_round(v, y) * X;
                Q[(size_t)j * ld + i] = (float)(x < 0.0 ? -q : q);
                *sumsq += a * a;
                double e = 0.0;
                if( y > p->fmax ) e = a - p->fmax * X;
                else if( y < p->fmin ) e = std::min(a, p->u * p->fmin * X);
                *lost += e * e;
            }
        }
    }
}

/* ---- Data ---- */

static double urand(void) { return (double)rand() / ((double)RAND_MAX + 1.0); }

/**
 * kind 0: entries over 24 binades, some zeros, one block of zeros
 * kind 1: uniform in [-1, 1]
 * kind 2: smooth decay away from the diagonal, like a covariance tile
 * Entries of an FP32 source are rounded to FP32 here, so that the reference
 * sees what the GPU reads.
 */
static void fill(std::vector<double> &B, int nrows, int ncols, int ld, int kind, int elem_size)
{
    for( int j = 0; j < ncols; j++ ) {
        for( int i = 0; i < nrows; i++ ) {
            double x;
            if( 0 == kind ) {
                x = (2.0 * urand() - 1.0) * std::ldexp(1.0, (int)(24.0 * urand()) - 12);
                if( urand() < 0.02 ) x = 0.0;
                if( 3 == i && j < HICMA_MX_BLOCK ) x = 0.0;
            } else if( 1 == kind ) {
                x = 2.0 * urand() - 1.0;
            } else {
                double d = (double)(i - j) / (double)nrows;
                x = std::exp(-8.0 * d * d) * (1.0 + 0.05 * (2.0 * urand() - 1.0));
            }
            B[(size_t)j * ld + i] = (4 == elem_size) ? (double)(float)x : x;
        }
    }
}

static double fro(const std::vector<double> &B, int nrows, int ncols, int ld)
{
    double s = 0.0;
    for( int j = 0; j < ncols; j++ )
        for( int i = 0; i < nrows; i++ ) s += B[(size_t)j * ld + i] * B[(size_t)j * ld + i];
    return std::sqrt(s);
}

/** Copy a tile to the device, as doubles or floats */
static void *to_device(const std::vector<double> &B, int elem_size)
{
    void *d = NULL;
    CUDA_OK(cudaMalloc(&d, B.size() * elem_size));
    if( 8 == elem_size ) {
        CUDA_OK(cudaMemcpy(d, B.data(), B.size() * sizeof(double), cudaMemcpyHostToDevice));
    } else {
        std::vector<float> Bf(B.begin(), B.end());
        CUDA_OK(cudaMemcpy(d, Bf.data(), Bf.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    return d;
}

/* ---- Tests 1 to 4 on one tile ---- */

static void test_tile(int format, int elem_size, int kind, int nrows, int ncols, int ld)
{
    const hicma_mx_format_params_t *p = &hicma_mx_formats[format];
    char what[32], detail[160];
    snprintf(what, sizeof(what), "fp%d data%d", 8 * elem_size, kind);

    std::vector<double> B((size_t)ld * ncols, 0.0);
    fill(B, nrows, ncols, ld, kind, elem_size);
    std::vector<float> Qref((size_t)ld * ncols, 0.0f), Q((size_t)ld * ncols, 0.0f), D((size_t)ld * ncols, 0.0f);
    double sumsq_ref, lost_ref;
    ref_quantize(format, nrows, ncols, B, ld, Qref, &sumsq_ref, &lost_ref);

    const int ldk = hicma_mx_ld(ncols);
    void *dB = to_device(B, elem_size);
    float *dQ, *dD;
    uint8_t *dcodes, *dscales;
    double *dstats;
    CUDA_OK(cudaMalloc((void **)&dQ, Q.size() * sizeof(float)));
    CUDA_OK(cudaMalloc((void **)&dD, D.size() * sizeof(float)));
    CUDA_OK(cudaMalloc((void **)&dcodes, (size_t)nrows * ldk));
    CUDA_OK(cudaMalloc((void **)&dscales, (size_t)nrows * (ldk / HICMA_MX_BLOCK)));
    CUDA_OK(cudaMalloc((void **)&dstats, HICMA_MX_NB_STATS * sizeof(double)));
    CUDA_OK(cudaMemset(dQ, 0, Q.size() * sizeof(float)));
    CUDA_OK(cudaMemset(dD, 0, D.size() * sizeof(float)));

    hicma_mx_quantize_GPU(format, elem_size, nrows, ncols, dB, ld, dQ, ld, 0);
    if( hicma_mx_elem_bits(format) > 8 ) {
        /* MXFP16 has its own cast: its values against the rounding by value */
        CUDA_OK(cudaMemset(dcodes, 0, (size_t)nrows * ldk));
        hicma_mx_cast16_GPU(elem_size, nrows, ncols, dB, ld, dD, ld, NULL, 0, NULL, 0);
    } else {
        hicma_mx_encode_GPU(format, elem_size, nrows, ncols, dB, ld, dcodes, ldk, dscales, 0);
        hicma_mx_decode_GPU(format, nrows, ncols, dcodes, ldk, dscales, dD, ld, 0);
    }
    hicma_mx_scan_GPU(elem_size, nrows, ncols, dB, ld, dstats, 0);
    CUDA_OK(cudaDeviceSynchronize());

    double stats[HICMA_MX_NB_STATS];
    std::vector<uint8_t> codes((size_t)nrows * ldk);
    CUDA_OK(cudaMemcpy(Q.data(), dQ, Q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(D.data(), dD, D.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(stats, dstats, sizeof(stats), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(codes.data(), dcodes, codes.size(), cudaMemcpyDeviceToHost));

    /* 1. Rounding by value */
    size_t nb_diff = 0;
    for( size_t i = 0; i < Q.size(); i++ ) nb_diff += (Q[i] != Qref[i]);
    snprintf(detail, sizeof(detail), "%zu of %d entries differ", nb_diff, nrows * ncols);
    report("round by value = reference", p->name, what, 0 == nb_diff, detail);

    /* 2. Encode, decode; the codes fit the format and the padding is zero */
    bool same = 0 == memcmp(Q.data(), D.data(), Q.size() * sizeof(float));
    unsigned code_max = 0, pad_max = 0;
    for( int i = 0; i < nrows; i++ )
        for( int j = 0; j < ldk; j++ ) {
            unsigned c = codes[(size_t)i * ldk + j];
            if( j < ncols ) code_max = std::max(code_max, c); else pad_max = std::max(pad_max, c);
        }
    bool fits = code_max < (1u << (p->ebits + p->mbits + 1)) && 0 == pad_max;
    snprintf(detail, sizeof(detail), "largest code 0x%02x in %d bits", code_max, p->ebits + p->mbits + 1);
    report("decode(encode) = round by value", p->name, what, same && fits, detail);

    /* 3. Statistics */
    double err_sumsq = std::fabs(stats[HICMA_MX_STAT_SUMSQ] - sumsq_ref) / std::max(sumsq_ref, 1e-300);
    double err_lost = std::fabs(stats[format] - lost_ref) / std::max(lost_ref, 1e-300);
    if( 0.0 == lost_ref && 0.0 == stats[format] ) err_lost = 0.0;
    snprintf(detail, sizeof(detail), "||B||^2 rel err %.1e, ||F||^2 rel err %.1e", err_sumsq, err_lost);
    report("scan statistics = reference", p->name, what, err_sumsq < 1e-12 && err_lost < 1e-12, detail);

    /* 4. Error of the representation within the admissibility bound */
    double err = 0.0;
    for( int j = 0; j < ncols; j++ )
        for( int i = 0; i < nrows; i++ ) {
            double d = (double)Q[(size_t)j * ld + i] - B[(size_t)j * ld + i];
            err += d * d;
        }
    err = std::sqrt(err);
    double bound = hicma_mx_error_bound(format, stats);
    double normB = std::sqrt(sumsq_ref);
    snprintf(detail, sizeof(detail), "error %.2e <= bound %.2e (u||B|| %.2e, ||F|| %.2e), relative %.2e",
            err, bound, p->u * normB, std::sqrt(stats[format]), err / normB);
    report("||fl(B)-B|| <= u||B|| + ||F||", p->name, what, err <= bound, detail);

    cudaFree(dB); cudaFree(dQ); cudaFree(dD); cudaFree(dcodes); cudaFree(dscales); cudaFree(dstats);
}

/* ---- Test 5: C = A * B^T with A and B rounded to the format, in FP32 ---- */

static void test_gemm(cublasHandle_t handle, int format, int kind, int n)
{
    const hicma_mx_format_params_t *p = &hicma_mx_formats[format];
    char what[32], detail[200];
    snprintf(what, sizeof(what), "fp64 data%d", kind);

    std::vector<double> A((size_t)n * n), B((size_t)n * n), C((size_t)n * n, 0.0);
    fill(A, n, n, n, kind, 8);
    fill(B, n, n, n, kind, 8);
    for( int j = 0; j < n; j++ )
        for( int k = 0; k < n; k++ ) {
            double b = B[(size_t)k * n + j];
            for( int i = 0; i < n; i++ ) C[(size_t)j * n + i] += A[(size_t)k * n + i] * b;
        }

    void *dA = to_device(A, 8), *dB = to_device(B, 8);
    float *dAq, *dBq, *dC;
    double *dstats;
    CUDA_OK(cudaMalloc((void **)&dAq, (size_t)n * n * sizeof(float)));
    CUDA_OK(cudaMalloc((void **)&dBq, (size_t)n * n * sizeof(float)));
    CUDA_OK(cudaMalloc((void **)&dC, (size_t)n * n * sizeof(float)));
    CUDA_OK(cudaMalloc((void **)&dstats, 2 * HICMA_MX_NB_STATS * sizeof(double)));

    hicma_mx_quantize_GPU(format, 8, n, n, dA, n, dAq, n, 0);
    hicma_mx_quantize_GPU(format, 8, n, n, dB, n, dBq, n, 0);
    hicma_mx_scan_GPU(8, n, n, dA, n, dstats, 0);
    hicma_mx_scan_GPU(8, n, n, dB, n, dstats + HICMA_MX_NB_STATS, 0);
    const float one = 1.0f, zero = 0.0f;
    if( CUBLAS_STATUS_SUCCESS != cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n,
                &one, dAq, n, dBq, n, &zero, dC, n) ) {
        fprintf(stderr, "cublasSgemm failed\n");
        exit(2);
    }
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<float> Cq((size_t)n * n);
    double stats[2 * HICMA_MX_NB_STATS];
    CUDA_OK(cudaMemcpy(Cq.data(), dC, Cq.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(stats, dstats, sizeof(stats), cudaMemcpyDeviceToHost));

    double err = 0.0;
    for( size_t i = 0; i < Cq.size(); i++ ) err += ((double)Cq[i] - C[i]) * ((double)Cq[i] - C[i]);
    err = std::sqrt(err);
    double nA = fro(A, n, n, n), nB = fro(B, n, n, n), nC = fro(C, n, n, n);
    double eA = hicma_mx_error_bound(format, stats), eB = hicma_mx_error_bound(format, stats + HICMA_MX_NB_STATS);
    /* Operands: eA ||B|| + ||A|| eB + eA eB; the FP32 GEMM: n u32 ||A|| ||B|| */
    double bound = eA * nB + nA * eB + eA * eB + n * 6e-8 * nA * nB;
    snprintf(detail, sizeof(detail), "error %.2e <= bound %.2e, relative to ||C|| %.2e, to ||A||||B|| %.2e",
            err, bound, err / nC, err / (nA * nB));
    report("emulated GEMM within bound", p->name, what, err <= bound, detail);

    cudaFree(dA); cudaFree(dB); cudaFree(dAq); cudaFree(dBq); cudaFree(dC); cudaFree(dstats);
}

int main(int argc, char **argv)
{
    srand(argc > 1 ? (unsigned)atoi(argv[1]) : 2026u);

    /* The table against Table 1 of the paper and the definition of the formats */
    for( int f = 1; f < HICMA_MX_NVFP4; f++ ) {   /* The formats with blocks of 32; nvfp4: testing_mx_native */
        const hicma_mx_format_params_t *p = &hicma_mx_formats[f];
        std::vector<double> v = ref_values(f);
        bool ok = v.back() == p->fmax && p->fmin == std::ldexp(1.0, p->emin)
            && p->u == std::ldexp(1.0, -(p->mbits + 1)) && p->emax == std::ilogb(p->fmax)
            && f == hicma_mx_format_from_name(p->name);
        char detail[120];
        snprintf(detail, sizeof(detail), "u %.4g fmin %.6g fmax %g, %zu values", p->u, p->fmin, p->fmax, 2 * v.size() - 1);
        report("format parameters", p->name, "", ok, detail);
    }

    cublasHandle_t handle;
    if( CUBLAS_STATUS_SUCCESS != cublasCreate(&handle) ) {
        fprintf(stderr, "cublasCreate failed\n");
        return 2;
    }

    for( int f = 1; f < HICMA_MX_NVFP4; f++ ) {   /* The formats with blocks of 32; nvfp4: testing_mx_native */
        /* 67 x 100 with a leading dimension of 71: a partial last block */
        for( int kind = 0; kind < 3; kind++ ) {
            test_tile(f, 8, kind, 67, 100, 71);
            test_tile(f, 4, kind, 67, 100, 71);
        }
        test_tile(f, 8, 0, 256, 256, 256);
        test_gemm(handle, f, 1, 256);
        test_gemm(handle, f, 2, 256);
    }

    cublasDestroy(handle);
    printf("\n%s: %d failed\n", 0 == nb_failed ? "ALL PASSED" : "FAILED", nb_failed);
    return 0 == nb_failed ? 0 : 1;
}
