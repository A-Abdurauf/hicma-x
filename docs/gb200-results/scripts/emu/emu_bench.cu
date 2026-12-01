// cuBLAS's own emulated GEMMs against the native ones at tile size, on 1 and on 8 streams (one handle per stream, as PaRSEC drives a GPU).
// FP64: native, fixed-point emulation (default strategy), the same with the eager strategy. FP32: native, 3 x BF16 emulation.
// Prints microseconds per GEMM and the largest entry-wise error relative to the largest entry of the native result.
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
template <class T> static cublasStatus_t gemm(cublasHandle_t h, int n, const T *A, const T *B, T *C);
template <> cublasStatus_t gemm<double>(cublasHandle_t h, int n, const double *A, const double *B, double *C) { double a = -1.0, b = 1.0; return cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &a, A, n, B, n, &b, C, n); }
template <> cublasStatus_t gemm<float>(cublasHandle_t h, int n, const float *A, const float *B, float *C) { float a = -1.0f, b = 1.0f; return cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &a, A, n, B, n, &b, C, n); }
template <class T> static void run(const char *name, int n, int mode, int eager, int ns, const std::vector<T> &ha, const std::vector<T> &hb, const std::vector<T> &hc, std::vector<T> *ref) {
    size_t sz = (size_t)n * n * sizeof(T); const int reps = 40;
    std::vector<cudaStream_t> st(ns); std::vector<cublasHandle_t> hd(ns); std::vector<T*> A(ns), B(ns), C(ns);
    cublasStatus_t s1 = CUBLAS_STATUS_SUCCESS, s2 = CUBLAS_STATUS_SUCCESS, sg = CUBLAS_STATUS_SUCCESS;
    for (int i = 0; i < ns; i++) {
        cudaStreamCreate(&st[i]); cublasCreate(&hd[i]); cublasSetStream(hd[i], st[i]);
        if (mode) s1 = cublasSetMathMode(hd[i], (cublasMath_t)mode);
        if (eager) s2 = cublasSetEmulationStrategy(hd[i], CUBLAS_EMULATION_STRATEGY_EAGER);
        cudaMalloc(&A[i], sz); cudaMalloc(&B[i], sz); cudaMalloc(&C[i], sz);
        cudaMemcpy(A[i], ha.data(), sz, cudaMemcpyHostToDevice); cudaMemcpy(B[i], hb.data(), sz, cudaMemcpyHostToDevice); cudaMemcpy(C[i], hc.data(), sz, cudaMemcpyHostToDevice);
    }
    for (int i = 0; i < ns; i++) sg = gemm<T>(hd[i], n, A[i], B[i], C[i]);          // warm-up, and the result that is checked
    cudaDeviceSynchronize();
    std::vector<T> out((size_t)n * n); cudaMemcpy(out.data(), C[0], sz, cudaMemcpyDeviceToHost);
    double err = 0, mx = 0;
    if (ref->empty()) *ref = out; else { for (size_t k = 0; k < out.size(); k++) { err = fmax(err, fabs((double)out[k] - (double)(*ref)[k])); mx = fmax(mx, fabs((double)(*ref)[k])); } err /= mx; }
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) for (int i = 0; i < ns; i++) gemm<T>(hd[i], n, A[i], B[i], C[i]);
    cudaDeviceSynchronize();
    double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / (reps * ns);
    printf("%-34s n=%d streams=%d  %9.1f us per GEMM  %7.1f Tflop/s  error vs native %.3e  (status mode %d strategy %d gemm %d)\n", name, n, ns, us, 2.0 * n * (double)n * n / us / 1e6, err, (int)s1, (int)s2, (int)sg);
    for (int i = 0; i < ns; i++) { cudaFree(A[i]); cudaFree(B[i]); cudaFree(C[i]); cublasDestroy(hd[i]); cudaStreamDestroy(st[i]); }
}
template <class T> static void fill(std::vector<T> &v, unsigned seed, double scale) { unsigned x = seed; for (auto &e : v) { x = x * 1664525u + 1013904223u; e = (T)(scale * ((double)(x >> 8) / 16777216.0 - 0.5)); } }
int main() {
    for (int n : {2048, 4096}) {
        std::vector<double> a((size_t)n * n), b((size_t)n * n), c((size_t)n * n), ref; fill(a, 1, 1.0); fill(b, 2, 1.0); fill(c, 3, 100.0);
        std::vector<float> fa(a.begin(), a.end()), fb(b.begin(), b.end()), fc(c.begin(), c.end()), fref;
        for (int ns : {1, 8}) {
            ref.clear(); fref.clear();
            run<double>("FP64 native", n, 0, 0, ns, a, b, c, &ref);
            run<double>("FP64 fixed-point emulation", n, (int)CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, 0, ns, a, b, c, &ref);
            run<double>("FP64 fixed-point emulation, eager", n, (int)CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, 1, ns, a, b, c, &ref);
            run<float>("FP32 native", n, 0, 0, ns, fa, fb, fc, &fref);
            run<float>("FP32 BF16x9 emulation", n, (int)CUBLAS_FP32_EMULATED_BF16X9_MATH, 0, ns, fa, fb, fc, &fref);
            run<float>("FP32 BF16x9 emulation, eager", n, (int)CUBLAS_FP32_EMULATED_BF16X9_MATH, 1, ns, fa, fb, fc, &fref);
        }
    }
    return 0;
}
