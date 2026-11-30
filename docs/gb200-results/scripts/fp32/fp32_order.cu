// In which order does cublasSgemm of this GPU sum the k products of an entry? C = A B^T (n x n, k = n, FP32) on the GPU,
// against candidate orders computed on the host for the first 16 columns: the share of entries that are equal bit for
// bit, and the error against the exact product (unit u = 2^-24, relative to |A||B|^T). An order that matches every
// entry is the order of the kernel.   Any CUDA GPU:   nvcc -O2 -std=c++14 fp32_order.cu -o fp32_order -lcublas
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static double urand() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; }
#define OK(x) do { if( 0 != (int)(x) ) { fprintf(stderr, "line %d: status %d\n", __LINE__, (int)(x)); exit(2); } } while(0)
#if defined(__GNUC__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif
// a * b + c without contraction into an FMA
static NOINLINE float mul(float a, float b) { volatile float p = a * b; return p; }
struct Model { std::string name; std::vector<float> v; };
int main() {
    int dev = 0; cudaDeviceProp p; OK(cudaGetDevice(&dev)); OK(cudaGetDeviceProperties(&p, dev));
    cublasHandle_t cb; OK(cublasCreate(&cb)); int ver = 0; cublasGetVersion(cb, &ver);
    printf("GPU: %s, compute capability %d.%d, cuBLAS %d\n", p.name, p.major, p.minor, ver);
    const int NC = 16; const double U = ldexp(1.0, -24);
    for( int n : { 1024, 2048 } ) for( int kind = 0; kind < 2; kind++ ) {
        const size_t nn = (size_t)n * n; std::vector<float> A(nn), B(nn);
        for( size_t e = 0; e < nn; e++ ) { A[e] = (float)(kind ? urand() : 2 * urand() - 1); B[e] = (float)(kind ? urand() : 2 * urand() - 1); }
        float *gA, *gB, *gC; OK(cudaMalloc(&gA, nn * 4)); OK(cudaMalloc(&gB, nn * 4)); OK(cudaMalloc(&gC, nn * 4));
        OK(cudaMemcpy(gA, A.data(), nn * 4, cudaMemcpyHostToDevice)); OK(cudaMemcpy(gB, B.data(), nn * 4, cudaMemcpyHostToDevice));
        const float o1 = 1.0f, z1 = 0.0f; std::vector<float> G(nn);
        OK(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &o1, gA, n, gB, n, &z1, gC, n)); OK(cudaMemcpy(G.data(), gC, nn * 4, cudaMemcpyDeviceToHost));
        const size_t part = (size_t)n * NC; std::vector<double> R(part), S(part); std::vector<Model> M;
        auto add = [&](const std::string &name) -> std::vector<float> & { M.push_back({name, std::vector<float>(part)}); return M.back().v; };
        std::vector<float> &m_fwd = add("one pass, k ascending, FMA"), &m_bwd = add("one pass, k descending, FMA"), &m_nof = add("one pass, k ascending, multiply then add");
        std::vector<int> chunks = { 8, 16, 32, 64, 128, 256, 512 }, accs = { 2, 4, 8, 16, 32 };
        std::vector<std::vector<float>*> m_ch, m_ac, m_acp;
        for( int c : chunks ) m_ch.push_back(&add("chunks of " + std::to_string(c) + " (each from 0, FMA), added in order"));
        for( int a : accs ) m_ac.push_back(&add(std::to_string(a) + " interleaved accumulators (FMA), added in order"));
        for( int a : accs ) m_acp.push_back(&add(std::to_string(a) + " interleaved accumulators (FMA), added pairwise"));
        // re-fetch references: vectors of M may have moved
        for( int j = 0; j < NC; j++ ) for( int i = 0; i < n; i++ ) {
            const size_t e = (size_t)j * n + i; double r = 0, s = 0; float f = 0, b = 0, q = 0;
            for( int k = 0; k < n; k++ ) { const float x = A[(size_t)k * n + i], y = B[(size_t)k * n + j]; r += (double)x * y; s += fabs((double)x * y); f = fmaf(x, y, f); q = q + mul(x, y); }
            for( int k = n - 1; k >= 0; k-- ) b = fmaf(A[(size_t)k * n + i], B[(size_t)k * n + j], b);
            R[e] = r; S[e] = s; M[0].v[e] = f; M[1].v[e] = b; M[2].v[e] = q;
            for( size_t ci = 0; ci < chunks.size(); ci++ ) { float tot = 0; for( int k0 = 0; k0 < n; k0 += chunks[ci] ) { float t = 0; for( int k = k0; k < k0 + chunks[ci] && k < n; k++ ) t = fmaf(A[(size_t)k * n + i], B[(size_t)k * n + j], t); tot += t; } M[3 + ci].v[e] = tot; }
            for( size_t ai = 0; ai < accs.size(); ai++ ) { const int a = accs[ai]; float t[32]; for( int w = 0; w < a; w++ ) t[w] = 0;
                for( int k = 0; k < n; k++ ) t[k % a] = fmaf(A[(size_t)k * n + i], B[(size_t)k * n + j], t[k % a]);
                float tot = 0; for( int w = 0; w < a; w++ ) tot += t[w]; M[3 + chunks.size() + ai].v[e] = tot;
                for( int w = a; w > 1; w /= 2 ) for( int z = 0; z < w / 2; z++ ) t[z] = t[2 * z] + t[2 * z + 1]; M[3 + chunks.size() + accs.size() + ai].v[e] = t[0]; }
        }
        (void)m_fwd; (void)m_bwd; (void)m_nof;
        auto errv = [&](const float *X) { double a = 0, d = 0; for( size_t e = 0; e < part; e++ ) { a += ((double)X[e] - R[e]) * ((double)X[e] - R[e]); d += S[e] * S[e]; } return sqrt(a / d) / U; };
        printf("\nn = k = %d, entries in %s: cuBLAS SGEMM error %.2f u\n", n, kind ? "[0,1]" : "[-1,1]", errv(G.data()));
        size_t best = 0; double bestsh = -1;
        for( size_t mi = 0; mi < M.size(); mi++ ) { size_t same = 0; for( size_t e = 0; e < part; e++ ) same += (0 == memcmp(&M[mi].v[e], &G[e], 4));
            const double sh = 100.0 * same / part; if( sh > bestsh ) { bestsh = sh; best = mi; }
            printf("   %-58s error %6.2f u   equal to cuBLAS bit for bit: %6.2f %%\n", M[mi].name.c_str(), errv(M[mi].v.data()), sh); }
        printf("   closest order: %s (%.2f %% of the entries)\n", M[best].name.c_str(), bestsh);
        cudaFree(gA); cudaFree(gB); cudaFree(gC);
    }
    return 0;
}
