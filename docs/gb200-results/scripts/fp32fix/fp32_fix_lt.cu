// FP32 GEMM C = A * B^T through cuBLASLt: every algorithm the library lists, with its split of the sum along k (split-K) where it has one.
// A split inside the kernel changes the order of the sum as the chunked cublasSgemm does, possibly at no cost. Error against the exact product.
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cublas_v2.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    cublasLtHandle_t lt; cublasLtCreate(&lt); cublasHandle_t h; cublasCreate(&h); const int reps = 20;
    for (int n : {2048, 1024}) {
        size_t nn = (size_t)n * n; std::vector<float> ha(nn), hb(nn), hc(nn); std::vector<double> da(nn), db(nn), ref(nn);
        unsigned x = 7; for (size_t i = 0; i < nn; i++) { x = x * 1664525u + 1013904223u; ha[i] = (float)((double)(x >> 8) / 16777216.0); x = x * 1664525u + 1013904223u; hb[i] = (float)((double)(x >> 8) / 16777216.0); da[i] = ha[i]; db[i] = hb[i]; }
        float *A, *B, *C; double *DA, *DB, *DC; void *ws; size_t wsmax = (size_t)1 << 30;
        cudaMalloc(&A, nn * 4); cudaMalloc(&B, nn * 4); cudaMalloc(&C, nn * 4); cudaMalloc(&DA, nn * 8); cudaMalloc(&DB, nn * 8); cudaMalloc(&DC, nn * 8); cudaMalloc(&ws, wsmax);
        cudaMemcpy(A, ha.data(), nn * 4, cudaMemcpyHostToDevice); cudaMemcpy(B, hb.data(), nn * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(DA, da.data(), nn * 8, cudaMemcpyHostToDevice); cudaMemcpy(DB, db.data(), nn * 8, cudaMemcpyHostToDevice);
        double done = 1.0, dzero = 0.0; cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &done, DA, n, DB, n, &dzero, DC, n); cudaDeviceSynchronize();
        cudaMemcpy(ref.data(), DC, nn * 8, cudaMemcpyDeviceToHost);
        cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t tb = CUBLAS_OP_T; cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        cublasLtMatrixLayout_t la, lb, lc; cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, n, n, n); cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, n, n, n); cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, n, n, n);
        int ids[256], nids = 0;
        cublasStatus_t sg = cublasLtMatmulAlgoGetIds(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, 256, ids, &nids);
        printf("n=%d: %d cuBLASLt algorithms for FP32 (status %d)\n", n, nids, (int)sg);
        float one = 1.0f, zero = 0.0f;
        for (int i = 0; i < nids; i++) {
            cublasLtMatmulAlgo_t algo;
            if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, ids[i], &algo) != CUBLAS_STATUS_SUCCESS) continue;
            int32_t splitk = 0; uint32_t redmask = 0; size_t w = 0;
            cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &splitk, sizeof(splitk), &w);
            cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, &redmask, sizeof(redmask), &w);
            for (int32_t sk : {1, 2, 4, 8, 16}) {
                if (sk > 1 && !splitk) break;
                for (uint32_t scheme : {0u, 1u, 2u, 4u}) {
                    if ((sk == 1) != (scheme == 0)) continue;
                    if (scheme && !(redmask & scheme)) continue;
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &scheme, sizeof(scheme));
                    cublasLtMatmulHeuristicResult_t res;
                    if (cublasLtMatmulAlgoCheck(lt, op, la, lb, lc, lc, &algo, &res) != CUBLAS_STATUS_SUCCESS || res.state != CUBLAS_STATUS_SUCCESS || res.workspaceSize > wsmax) continue;
                    cublasStatus_t st = CUBLAS_STATUS_SUCCESS; double t = 0;
                    for (int r = 0; r <= reps; r++) { if (r == 1) { cudaDeviceSynchronize(); t = now(); } st = cublasLtMatmul(lt, op, &one, A, la, B, lb, &zero, C, lc, C, lc, &res.algo, ws, wsmax, 0); }
                    cudaDeviceSynchronize(); double us = (now() - t) * 1e6 / reps;
                    if (st != CUBLAS_STATUS_SUCCESS) continue;
                    cudaMemcpy(hc.data(), C, nn * 4, cudaMemcpyDeviceToHost);
                    double m = 0, mr = 0, s = 0, sr = 0; for (size_t q = 0; q < nn; q++) { double d = (double)hc[q] - ref[q]; m = fmax(m, fabs(d)); mr = fmax(mr, fabs(ref[q])); s += d * d; sr += ref[q] * ref[q]; }
                    printf("n=%d algo %3d split-K %2d reduction %u  %9.1f us  max err %.3e  fro err %.3e\n", n, ids[i], (int)sk, scheme, us, m / mr, sqrt(s / sr)); fflush(stdout);
                }
            }
        }
        cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(DA); cudaFree(DB); cudaFree(DC); cudaFree(ws);
    }
    return 0;
}
