// FP64 GEMM rate of one GPU with cuBLAS at n = 16,384 (best of 5), the "FP64 peak" line of the weak-scaling figure.
#include <cstdio>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
int main() {
    const int n = 16384; size_t sz = (size_t)n * n * sizeof(double);
    double *A, *B, *C; cudaMalloc(&A, sz); cudaMalloc(&B, sz); cudaMalloc(&C, sz);
    std::vector<double> h((size_t)n * n); for (size_t i = 0; i < h.size(); i++) h[i] = (double)((i * 2654435761u) % 1000) / 1000.0 - 0.5;
    cudaMemcpy(A, h.data(), sz, cudaMemcpyHostToDevice); cudaMemcpy(B, h.data(), sz, cudaMemcpyHostToDevice);
    cublasHandle_t hd; cublasCreate(&hd); double one = 1.0, zero = 0.0, best = 1e30;
    for (int r = 0; r < 6; r++) {
        cudaDeviceSynchronize(); auto t0 = std::chrono::steady_clock::now();
        cublasDgemm(hd, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, n, B, n, &zero, C, n);
        cudaDeviceSynchronize(); double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r > 0 && t < best) best = t;
    }
    printf("dgemm n=%d best_s=%.4f Tflops=%.2f\n", n, best, 2.0 * n * (double)n * n / best / 1e12);
    return 0;
}
