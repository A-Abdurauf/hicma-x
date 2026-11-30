// Rounding error of the FP32 kernels of a tile Cholesky on this GPU, against FP64 on the same FP32 inputs.
// Unit: u = 2^-24. GEMM and SYRK: ||fl(A B^T) - A B^T||_F / || |A| |B|^T ||_F. TRSM: ||X - Xref||_F / ||Xref||_F.
// A kernel that sums its k products in another order has another constant, so the numbers of two GPUs
// (or two cuBLAS versions) compare directly.   Any CUDA GPU:
//     nvcc -O2 -std=c++14 fp32_kernels2.cu -o fp32_kernels2 -lcublas -lcusolver
// add -DHAVE_CBLAS and a CBLAS library (OpenBLAS, MKL) for the CPU columns.
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#ifdef HAVE_CBLAS
#include <cblas.h>
#endif
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static double urand() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }
#define OK(x) do { if( 0 != (int)(x) ) { fprintf(stderr, "line %d: status %d\n", __LINE__, (int)(x)); exit(2); } } while(0)
static const double U = ldexp(1.0, -24);
template <typename T> static T *up(const std::vector<T> &h) { T *d; OK(cudaMalloc(&d, h.size() * sizeof(T))); OK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <typename T> static std::vector<T> down(const T *d, size_t n) { std::vector<T> h(n); OK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
static double rel(const std::vector<float> &X, const std::vector<double> &R, const std::vector<double> &S, size_t n) {
    double a = 0, b = 0; for( size_t e = 0; e < n; e++ ) { const double x = (double)X[e] - R[e]; a += x * x; b += S[e] * S[e]; } return sqrt(a / b) / U; }

int main() {
    int dev = 0; cudaDeviceProp p; OK(cudaGetDevice(&dev)); OK(cudaGetDeviceProperties(&p, dev));
    cublasHandle_t cb; OK(cublasCreate(&cb)); int ver = 0; cublasGetVersion(cb, &ver);
    printf("GPU: %s, compute capability %d.%d, cuBLAS %d, CUDA runtime %d\n", p.name, p.major, p.minor, ver, CUDART_VERSION);
    printf("unit u = 2^-24; products C = A B^T of n x k tiles, n = k\n\n");
    const float o1 = 1.0f, z1 = 0.0f; const double od = 1.0, zd = 0.0;
    const int sizes[] = { 512, 1024, 2048, 4096 }; const char *kinds[] = { "signed [-1,1]", "positive [0,1]", "decaying, positive" };
    for( int kind = 0; kind < 3; kind++ ) for( int n : sizes ) {
        const size_t nn = (size_t)n * n; std::vector<float> A(nn), B(nn); std::vector<double> Ad(nn), Bd(nn), aA(nn), aB(nn);
        for( int j = 0; j < n; j++ ) for( int i = 0; i < n; i++ ) { const size_t e = (size_t)j * n + i;
            // kind 2: entries that decay with the column (the summed index) over 4 orders of magnitude, as the tiles of a covariance factor do
            const double sc = (2 == kind) ? exp(-9.2 * j / n) : 1.0;
            A[e] = (float)(sc * (kind ? urand() : 2 * urand() - 1)); B[e] = (float)(sc * (kind ? urand() : 2 * urand() - 1));
            Ad[e] = A[e]; Bd[e] = B[e]; aA[e] = fabs(Ad[e]); aB[e] = fabs(Bd[e]); }
        float *gA = up(A), *gB = up(B), *gC; double *gAd = up(Ad), *gBd = up(Bd), *gaA = up(aA), *gaB = up(aB), *gR, *gS;
        OK(cudaMalloc(&gC, nn * 4)); OK(cudaMalloc(&gR, nn * 8)); OK(cudaMalloc(&gS, nn * 8));
        OK(cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &od, gAd, n, gBd, n, &zd, gR, n));
        OK(cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &od, gaA, n, gaB, n, &zd, gS, n));
        std::vector<double> R = down(gR, nn), S = down(gS, nn);
        printf("%-18s n = %4d  SGEMM:", kinds[kind], n);
        OK(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
        OK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &o1, gA, n, gB, n, &z1, gC, n)); printf(" cuBLAS %6.2f", rel(down(gC, nn), R, S, nn));
        OK(cublasSetMathMode(cb, CUBLAS_PEDANTIC_MATH));
        OK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &o1, gA, n, gB, n, &z1, gC, n)); printf("  pedantic %6.2f", rel(down(gC, nn), R, S, nn));
        OK(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
        { const size_t part = (size_t)n * 32; std::vector<float> X(part), Y(part), Z(part);     // first 32 columns on the host: what the order alone does
          for( int j = 0; j < 32; j++ ) for( int i = 0; i < n; i++ ) { float s = 0, t[8] = {0,0,0,0,0,0,0,0}; std::vector<float> q(n);
              for( int k = 0; k < n; k++ ) { const float a = A[(size_t)k * n + i], b = B[(size_t)k * n + j]; s = fmaf(a, b, s); t[k & 7] = fmaf(a, b, t[k & 7]); q[k] = a * b; }
              for( int w = n; w > 1; w /= 2 ) for( int k = 0; k < w / 2; k++ ) q[k] = q[2 * k] + q[2 * k + 1];
              X[(size_t)j * n + i] = s; Y[(size_t)j * n + i] = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])); Z[(size_t)j * n + i] = q[0]; }
          printf("  | in order, 1 accumulator %6.2f  8 accumulators %5.2f  pairwise %5.2f", rel(X, R, S, part), rel(Y, R, S, part), rel(Z, R, S, part)); }
#ifdef HAVE_CBLAS
        { std::vector<float> X(nn); cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans, n, n, n, 1.0f, A.data(), n, B.data(), n, 0.0f, X.data(), n); printf("  | CPU %5.2f", rel(X, R, S, nn)); }
#endif
        { std::vector<__half> Ah(nn), Bh(nn); std::vector<double> Ar(nn), Br(nn), aAr(nn), aBr(nn);
          for( size_t e = 0; e < nn; e++ ) { Ah[e] = __float2half(A[e]); Bh[e] = __float2half(B[e]); Ar[e] = (double)__half2float(Ah[e]); Br[e] = (double)__half2float(Bh[e]); aAr[e] = fabs(Ar[e]); aBr[e] = fabs(Br[e]); }
          __half *gAh = up(Ah), *gBh = up(Bh); double *g1 = up(Ar), *g2 = up(Br), *g3 = up(aAr), *g4 = up(aBr);
          OK(cublasGemmEx(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &o1, gAh, CUDA_R_16F, n, gBh, CUDA_R_16F, n, &z1, gC, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
          OK(cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &od, g1, n, g2, n, &zd, gR, n)); OK(cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &od, g3, n, g4, n, &zd, gS, n));
          printf("  | FP16 operands %7.2f", rel(down(gC, nn), down(gR, nn), down(gS, nn), nn)); cudaFree(gAh); cudaFree(gBh); cudaFree(g1); cudaFree(g2); cudaFree(g3); cudaFree(g4); }
        // SYRK (lower)
        OK(cublasSsyrk(cb, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &o1, gA, n, &z1, gC, n)); OK(cublasDsyrk(cb, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &od, gAd, n, &zd, gR, n));
        OK(cublasDsyrk(cb, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &od, gaA, n, &zd, gS, n));
        { std::vector<float> X = down(gC, nn), Xl; std::vector<double> R2 = down(gR, nn), S2 = down(gS, nn), Rl, Sl;
          for( int j = 0; j < n; j++ ) for( int i = j; i < n; i++ ) { Xl.push_back(X[(size_t)j * n + i]); Rl.push_back(R2[(size_t)j * n + i]); Sl.push_back(S2[(size_t)j * n + i]); }
          printf("  | SSYRK %5.2f", rel(Xl, Rl, Sl, Xl.size())); }
        // TRSM of the panel: X = B L^-T, L the FP32-rounded Cholesky factor of A A^T / n + I
        { std::vector<double> M(nn, 0.0); double *gM = up(M); OK(cublasDsyrk(cb, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &od, gAd, n, &zd, gM, n)); M = down(gM, nn);
          double tr = 0; for( int i = 0; i < n; i++ ) tr += M[(size_t)i * n + i]; tr /= n;
          for( size_t e = 0; e < nn; e++ ) M[e] /= tr; for( int i = 0; i < n; i++ ) M[(size_t)i * n + i] += 1.0;
          OK(cudaMemcpy(gM, M.data(), nn * 8, cudaMemcpyHostToDevice));
          cusolverDnHandle_t cs; OK(cusolverDnCreate(&cs)); int lw = 0, *info; OK(cudaMalloc(&info, sizeof(int)));
          OK(cusolverDnDpotrf_bufferSize(cs, CUBLAS_FILL_MODE_LOWER, n, gM, n, &lw)); double *w; OK(cudaMalloc(&w, (size_t)lw * 8));
          OK(cusolverDnDpotrf(cs, CUBLAS_FILL_MODE_LOWER, n, gM, n, w, lw, info)); std::vector<double> L = down(gM, nn); std::vector<float> Lf(nn);
          for( int j = 0; j < n; j++ ) for( int i = 0; i < n; i++ ) { const size_t e = (size_t)j * n + i; if( i < j ) L[e] = 0.0; Lf[e] = (float)L[e]; L[e] = Lf[e]; }
          float *gL = up(Lf); double *gLd = up(L);
          OK(cudaMemcpy(gR, Bd.data(), nn * 8, cudaMemcpyHostToDevice)); OK(cublasDtrsm(cb, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, n, &od, gLd, n, gR, n));
          std::vector<double> R2 = down(gR, nn);
          for( int mode = 0; mode < 2; mode++ ) { OK(cublasSetMathMode(cb, mode ? CUBLAS_PEDANTIC_MATH : CUBLAS_DEFAULT_MATH)); OK(cudaMemcpy(gC, B.data(), nn * 4, cudaMemcpyHostToDevice));
              OK(cublasStrsm(cb, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, n, &o1, gL, n, gC, n));
              printf(mode ? "  pedantic %6.2f" : "  | STRSM cuBLAS %6.2f", rel(down(gC, nn), R2, R2, nn)); }
          OK(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
#ifdef HAVE_CBLAS
          { std::vector<float> Y = B; cblas_strsm(CblasColMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit, n, n, 1.0f, Lf.data(), n, Y.data(), n); printf("  CPU %6.2f", rel(Y, R2, R2, nn)); }
#endif
          cudaFree(gM); cudaFree(w); cudaFree(info); cudaFree(gL); cudaFree(gLd); cusolverDnDestroy(cs); }
        printf("\n");
        cudaFree(gA); cudaFree(gB); cudaFree(gC); cudaFree(gAd); cudaFree(gBd); cudaFree(gaA); cudaFree(gaB); cudaFree(gR); cudaFree(gS);
    }
    return 0;
}
