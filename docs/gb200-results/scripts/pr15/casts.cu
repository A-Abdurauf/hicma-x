// Casts between FP64, FP32 and FP16 of PR #15 (hicma_cast_GPU: 16-byte loads, 4 rows per thread) against
// one thread per entry with the same intrinsics, which is what upstream main runs. Bit for bit, on aligned
// and unaligned tiles, with leading dimensions that are and are not multiples of 4, and nothing written
// outside the nrows x ncols entries. Links src/core/hicma_parsec.cu of the PR.
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
extern "C" void float2double_GPU( int nrows, int ncols, const float *F, int ldf, double *D, int ldh, cudaStream_t stream );
extern "C" void double2float_GPU( int nrows, int ncols, const double *D, int ldh, float *F, int ldf, cudaStream_t stream );
extern "C" void float2half_GPU( int nrows, int ncols, const float *F, int ldf, void *H, int ldh, cudaStream_t stream );
extern "C" void double2half_GPU( int nrows, int ncols, const double *F, int ldf, void *H, int ldh, cudaStream_t stream );

__device__ void ref1( const float *s, __half *d )  { *d = __float2half_rn(*s); }
__device__ void ref1( const double *s, __half *d ) { *d = __double2half(*s); }
__device__ void ref1( const double *s, float *d )  { *d = __double2float_rn(*s); }
__device__ void ref1( const float *s, double *d )  { *d = (double)*s; }
template <typename S, typename D>
__global__ void ref_kernel( int nrows, int ncols, const S *src, int lds, D *dst, int ldd ) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    if( i < nrows && j < ncols ) ref1( src + (size_t)j * lds + i, dst + (size_t)j * ldd + i );
}
static void lib( int m, int n, const float *s, int lds, double *d, int ldd, cudaStream_t st )  { float2double_GPU(m, n, s, lds, d, ldd, st); }
static void lib( int m, int n, const double *s, int lds, float *d, int ldd, cudaStream_t st )  { double2float_GPU(m, n, s, lds, d, ldd, st); }
static void lib( int m, int n, const float *s, int lds, __half *d, int ldd, cudaStream_t st )  { float2half_GPU(m, n, s, lds, d, ldd, st); }
static void lib( int m, int n, const double *s, int lds, __half *d, int ldd, cudaStream_t st ) { double2half_GPU(m, n, s, lds, d, ldd, st); }

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static double urand() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }
static double value( size_t e ) {
    switch( e % 37 ) {                     /* specials among values over 60 binades */
        case 0: return 0.0;  case 1: return -0.0; case 2: return INFINITY; case 3: return -INFINITY; case 4: return NAN;
        case 5: return 65504.0; case 6: return 65520.0; case 7: return 5.9604644775390625e-08; case 8: return 2.98023223876953125e-08;
        case 9: return 1.0 + ldexp(1.0, -11); case 10: return 1.0 + 3.0 * ldexp(1.0, -11); case 11: return 3.4028235677973366e+38;
        case 12: return 1e-320; case 13: return 1.401298464324817e-45;
    }
    const double v = ldexp(0.5 + 0.5 * urand(), (int)(urand() * 60.0) - 40);
    return urand() < 0.5 ? -v : v;
}
static int failed = 0;
template <typename S, typename D>
static void check( const char *name, int m, int n, int lds, int ldd, int soff, int doff, cudaStream_t st ) {
    const size_t ns = (size_t)lds * n + 8, nd = (size_t)ldd * n + 8;
    std::vector<S> hs(ns); for( size_t e = 0; e < ns; e++ ) hs[e] = (S)value(e);
    S *src; D *out, *ref; cudaMalloc(&src, (ns + 4) * sizeof(S)); cudaMalloc(&out, (nd + 4) * sizeof(D)); cudaMalloc(&ref, (nd + 4) * sizeof(D));
    cudaMemcpy(src + soff, hs.data(), ns * sizeof(S), cudaMemcpyHostToDevice);
    cudaMemset(out, 0xA5, (nd + 4) * sizeof(D)); cudaMemset(ref, 0xA5, (nd + 4) * sizeof(D));
    lib(m, n, src + soff, lds, out + doff, ldd, st);
    ref_kernel<S, D><<<dim3((m + 31) / 32, (n + 31) / 32), dim3(32, 32), 0, st>>>(m, n, src + soff, lds, ref + doff, ldd);
    if( cudaSuccess != cudaStreamSynchronize(st) ) { printf("FAIL %s: CUDA error\n", name); failed++; return; }
    std::vector<D> ho(nd + 4), hr(nd + 4);
    cudaMemcpy(ho.data(), out, (nd + 4) * sizeof(D), cudaMemcpyDeviceToHost); cudaMemcpy(hr.data(), ref, (nd + 4) * sizeof(D), cudaMemcpyDeviceToHost);
    const size_t diff_bytes = memcmp(ho.data(), hr.data(), (nd + 4) * sizeof(D)) ? 1 : 0;
    size_t differ = 0, outside = 0; std::vector<char> in((nd + 4), 0);
    for( int j = 0; j < n; j++ ) for( int i = 0; i < m; i++ ) {
        const size_t e = (size_t)doff + (size_t)j * ldd + i; in[e] = 1;
        if( memcmp(&ho[e], &hr[e], sizeof(D)) ) differ++;
    }
    D pad; memset(&pad, 0xA5, sizeof(D));
    for( size_t e = 0; e < nd + 4; e++ ) if( !in[e] && memcmp(&ho[e], &pad, sizeof(D)) ) outside++;
    const bool ok = 0 == differ && 0 == outside && 0 == diff_bytes;
    if( !ok ) failed++;
    printf("%s %-12s %4d x %-4d ld %4d -> %4d, offsets %d %d: %zu entries differ from one thread per entry, %zu written outside\n",
           ok ? "PASS" : "FAIL", name, m, n, lds, ldd, soff, doff, differ, outside);
    cudaFree(src); cudaFree(out); cudaFree(ref);
}
int main() {
    cudaStream_t st; cudaStreamCreate(&st);
    const int shapes[][4] = { {2048, 2048, 2048, 2048}, {1024, 1024, 1024, 1024}, {1000, 999, 1000, 1000}, {384, 1024, 1024, 1024},
                              {70, 96, 100, 96}, {33, 50, 33, 40}, {5, 7, 5, 6}, {1, 1, 1, 1}, {129, 3, 132, 130}, {2, 2048, 2048, 2048}, {4, 4, 4, 4}, {1023, 17, 1024, 1024} };
    for( const auto &s : shapes ) for( int off = 0; off < 2; off++ ) {
        check<double, float>("FP64 to FP32", s[0], s[1], s[2], s[3], off, 0, st);
        check<float, double>("FP32 to FP64", s[0], s[1], s[2], s[3], 0, off, st);
        check<float, __half>("FP32 to FP16", s[0], s[1], s[2], s[3], off, off, st);
        check<double, __half>("FP64 to FP16", s[0], s[1], s[2], s[3], off, 3 * off, st);
    }
    printf("\n%s: %d failed\n", 0 == failed ? "ALL PASSED" : "FAILED", failed);
    return 0 != failed;
}
