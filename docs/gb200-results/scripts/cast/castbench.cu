// Cast experiments for the low-precision GEMM tiers, with S CUDA streams submitting at once as the PaRSEC GPU manager does
// (one host thread, round-robin; microseconds = wall / tasks). Links the experiment tree ~/hicma-x-castexp:
//   1. both operands encoded by one kernel launch, and operand B encoded on a second stream
//   2. the bound of encoding a tile once: the GEMM alone, operands already encoded
//   3. the MXFP8 codes with integer operations only, and with the conversion of cuda_fp8.h
// usage: castbench [n = 2048] [tasks per stream = 300]
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include "hicma_parsec_mx.h"
extern "C" {
int hicma_mx_gemm_set_operand_variant( hicma_mx_gemm_t *plan, int which, int variant, int nrows, int ncols, const float *S, int lds, cudaStream_t stream );
int hicma_mx_gemm_set_operands_pair( hicma_mx_gemm_t *plan, int elem_size, int m, int n, int k, const void *A, int lda, const void *B, int ldb, cudaStream_t stream );
const uint8_t *hicma_mx_gemm_codes( hicma_mx_gemm_t *plan, int which );
const uint8_t *hicma_mx_gemm_scales( hicma_mx_gemm_t *plan, int which );
void float2half_GPU( int nrows, int ncols, const float *F, int ldf, void *H, int ldh, cudaStream_t stream );
}
#define OK(x) do { if( 0 != (int)(x) ) { printf("error line %d: %d\n", __LINE__, (int)(x)); exit(1); } } while(0)
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static double urand() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }

int main(int argc, char **argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 2048, R = argc > 2 ? atoi(argv[2]) : 300, SMAX = 8;
    const size_t nn = (size_t)n * n; cudaDeviceProp p; OK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s. Tile %d x %d, FP32 source, k = %d. Microseconds per task (wall / tasks), %d tasks per stream.\n", p.name, n, n, n, R);
    std::vector<cudaStream_t> st(SMAX), hs(SMAX); std::vector<cudaEvent_t> ev(SMAX); std::vector<cublasHandle_t> cb(SMAX); std::vector<hicma_mx_gemm_t *> pl(SMAX);
    std::vector<float *> A(SMAX), B(SMAX), C(SMAX); std::vector<__half *> HA(SMAX), HB(SMAX);
    std::vector<float> h(nn);
    for( int j = 0; j < n; j++ ) for( int i = 0; i < n; i++ ) {      // magnitudes over 20 binades by row and block, zeros and both signs
        const double v = ldexp(0.5 + 0.5 * urand(), (int)(((i * 7 + (j / 32) * 13) % 21) - 10));
        h[(size_t)j * n + i] = (float)((urand() < 0.02) ? 0.0 : (urand() < 0.5 ? -v : v));
    }
    for( int s = 0; s < SMAX; s++ ) {
        OK(cudaStreamCreate(&st[s])); OK(cudaStreamCreate(&hs[s])); OK(cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming)); OK(cublasCreate(&cb[s])); OK(cublasSetStream(cb[s], st[s]));
        for( float **q : {&A[s], &B[s], &C[s]} ) { OK(cudaMalloc(q, nn * 4)); OK(cudaMemcpy(*q, h.data(), nn * 4, cudaMemcpyHostToDevice)); }
        OK(cudaMalloc(&HA[s], nn * 2)); OK(cudaMalloc(&HB[s], nn * 2)); OK(cudaMemset(HA[s], 0, nn * 2)); OK(cudaMemset(HB[s], 0, nn * 2));
        OK(hicma_mx_gemm_create(&pl[s], HICMA_MX_FP8_E4M3, n, n));
    }
    const float alpha = -1e-9f, beta = 1.0f;
    // ---- the encoders give the same codes and scales as the one of the PR ----
    { const size_t cb_ = (size_t)((n + 127) / 128 * 128) * hicma_mx_native_ld(n), sb = hicma_mx_native_scale_bytes(n, hicma_mx_native_ld(n));
      auto grab = [&](std::vector<uint8_t> &c, std::vector<uint8_t> &sc, int w) { OK(cudaStreamSynchronize(st[0])); c.resize(cb_); sc.resize(sb);
          OK(cudaMemcpy(c.data(), hicma_mx_gemm_codes(pl[0], w), cb_, cudaMemcpyDeviceToHost)); OK(cudaMemcpy(sc.data(), hicma_mx_gemm_scales(pl[0], w), sb, cudaMemcpyDeviceToHost)); };
      std::vector<uint8_t> c0, s0, c1, s1;
      OK(hicma_mx_gemm_set_operand(pl[0], 0, 4, n, n, A[0], n, st[0])); grab(c0, s0, 0);
      const char *names[] = { "", "integer operations only", "conversion of cuda_fp8.h" };
      for( int v = 1; v <= 2; v++ ) { OK(hicma_mx_gemm_set_operand_variant(pl[0], 0, v, n, n, A[0], n, st[0])); grab(c1, s1, 0);
          size_t dc = 0, ds = 0; for( size_t e = 0; e < cb_; e++ ) dc += c0[e] != c1[e]; for( size_t e = 0; e < sb; e++ ) ds += s0[e] != s1[e];
          printf("encoder with %-26s: %zu of %zu codes and %zu of %zu scales differ from the encoder of the PR\n", names[v], dc, (size_t)nn, ds, sb); }
      OK(hicma_mx_gemm_set_operands_pair(pl[0], 4, n, n, n, A[0], n, B[0], n, st[0])); grab(c1, s1, 0);
      size_t dc = 0, ds = 0; for( size_t e = 0; e < cb_; e++ ) dc += c0[e] != c1[e]; for( size_t e = 0; e < sb; e++ ) ds += s0[e] != s1[e];
      printf("both operands in one launch          : %zu codes and %zu scales of operand A differ\n\n", dc, ds); }
    auto hgemm = [&](int s) { OK(cublasGemmEx(cb[s], CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &alpha, HA[s], CUDA_R_16F, n, HB[s], CUDA_R_16F, n, &beta, C[s], CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); };
    struct V { const char *name; std::function<void(int)> f; };
    std::vector<V> v = {
        {"MXFP8 as in the PR: encode A, encode B, GEMM",   [&](int s) { OK(hicma_mx_gemm(pl[s], n, n, n, alpha, A[s], 4, n, B[s], 4, n, beta, C[s], n, st[s])); }},
        {"  1. A and B in one launch, GEMM",               [&](int s) { OK(hicma_mx_gemm_set_operands_pair(pl[s], 4, n, n, n, A[s], n, B[s], n, st[s])); OK(hicma_mx_gemm_run(pl[s], alpha, beta, C[s], n, st[s])); }},
        {"  1. B encoded on a second stream, GEMM",        [&](int s) { OK(hicma_mx_gemm_set_operand(pl[s], 1, 4, n, n, B[s], n, hs[s])); OK(cudaEventRecord(ev[s], hs[s]));
                                                                        OK(hicma_mx_gemm_set_operand(pl[s], 0, 4, n, n, A[s], n, st[s])); OK(cudaStreamWaitEvent(st[s], ev[s], 0)); OK(hicma_mx_gemm_run(pl[s], alpha, beta, C[s], n, st[s])); }},
        {"  2. GEMM alone (operands encoded once)",        [&](int s) { OK(hicma_mx_gemm_run(pl[s], alpha, beta, C[s], n, st[s])); }},
        {"  3. integer-only encodes, GEMM",                [&](int s) { hicma_mx_gemm_set_operand_variant(pl[s], 0, 1, n, n, A[s], n, st[s]); hicma_mx_gemm_set_operand_variant(pl[s], 1, 1, n, n, B[s], n, st[s]); OK(hicma_mx_gemm_run(pl[s], alpha, beta, C[s], n, st[s])); }},
        {"  3. cuda_fp8.h encodes, GEMM",                  [&](int s) { hicma_mx_gemm_set_operand_variant(pl[s], 0, 2, n, n, A[s], n, st[s]); hicma_mx_gemm_set_operand_variant(pl[s], 1, 2, n, n, B[s], n, st[s]); OK(hicma_mx_gemm_run(pl[s], alpha, beta, C[s], n, st[s])); }},
        {"two encodes alone, as in the PR",                [&](int s) { OK(hicma_mx_gemm_set_operand(pl[s], 0, 4, n, n, A[s], n, st[s])); OK(hicma_mx_gemm_set_operand(pl[s], 1, 4, n, n, B[s], n, st[s])); }},
        {"  1. two encodes in one launch",                 [&](int s) { OK(hicma_mx_gemm_set_operands_pair(pl[s], 4, n, n, n, A[s], n, B[s], n, st[s])); }},
        {"  3. two integer-only encodes",                  [&](int s) { hicma_mx_gemm_set_operand_variant(pl[s], 0, 1, n, n, A[s], n, st[s]); hicma_mx_gemm_set_operand_variant(pl[s], 1, 1, n, n, B[s], n, st[s]); }},
        {"  3. two cuda_fp8.h encodes",                    [&](int s) { hicma_mx_gemm_set_operand_variant(pl[s], 0, 2, n, n, A[s], n, st[s]); hicma_mx_gemm_set_operand_variant(pl[s], 1, 2, n, n, B[s], n, st[s]); }},
        {"FP16 as in the PR: cast A, cast B, GEMM",        [&](int s) { float2half_GPU(n, n, A[s], n, HA[s], n, st[s]); float2half_GPU(n, n, B[s], n, HB[s], n, st[s]); hgemm(s); }},
        {"  1. B cast on a second stream, GEMM",           [&](int s) { float2half_GPU(n, n, B[s], n, HB[s], n, hs[s]); OK(cudaEventRecord(ev[s], hs[s])); float2half_GPU(n, n, A[s], n, HA[s], n, st[s]); OK(cudaStreamWaitEvent(st[s], ev[s], 0)); hgemm(s); }},
        {"  2. FP16 GEMM alone (operands cast once)",      [&](int s) { hgemm(s); }},
        {"two FP16 casts alone",                           [&](int s) { float2half_GPU(n, n, A[s], n, HA[s], n, st[s]); float2half_GPU(n, n, B[s], n, HB[s], n, st[s]); }},
    };
    printf("%-50s", "streams submitting at once"); for( int S : {1, 2, 4, 8} ) printf("%9d", S); printf("\n");
    for( auto &x : v ) {
        printf("%-50s", x.name);
        for( int S : {1, 2, 4, 8} ) {
            double best = 1e30;
            for( int rep = 0; rep < 3; rep++ ) {
                for( int s = 0; s < S; s++ ) for( int r = 0; r < 5; r++ ) x.f(s);
                for( int s = 0; s < S; s++ ) { OK(cudaStreamSynchronize(st[s])); OK(cudaStreamSynchronize(hs[s])); }
                auto t0 = std::chrono::steady_clock::now();
                for( int r = 0; r < R; r++ ) for( int s = 0; s < S; s++ ) x.f(s);
                for( int s = 0; s < S; s++ ) { OK(cudaStreamSynchronize(st[s])); OK(cudaStreamSynchronize(hs[s])); }
                const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / ((double)R * S);
                if( us < best ) best = us;
            }
            printf("%9.1f", best);
        }
        printf("\n"); fflush(stdout);
    }
    return 0;
}
