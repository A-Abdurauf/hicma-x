// FP32 GEMM C = A * B^T (n = k) on one GB200: error against the exact product (FP64 of the same FP32 inputs) and time, for
//   cublasSgemm as it is; the sum split in 2, 4, 8 chunks along k (separate GEMMs); cuBLAS's FP32 emulation by 3 x BF16; TF32;
//   and FP64 fixed-point emulation of the promoted operands with the mantissa capped at 24 and 32 bits (integer accumulation is exact).
// Data: positive entries (all products of one sign: the worst case for a sum in one pass) and signed entries.
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void fill(std::vector<float> &v, unsigned seed, bool positive) { unsigned x = seed; for (auto &e : v) { x = x * 1664525u + 1013904223u; double u = (double)(x >> 8) / 16777216.0; e = (float)(positive ? u : u - 0.5); } }
struct Err { double mx, fro; };
static Err err(const std::vector<float> &c, const std::vector<double> &r) { double m = 0, mr = 0, s = 0, sr = 0; for (size_t i = 0; i < c.size(); i++) { double d = (double)c[i] - r[i]; m = fmax(m, fabs(d)); mr = fmax(mr, fabs(r[i])); s += d * d; sr += r[i] * r[i]; } return {m / mr, sqrt(s / sr)}; }
int main() {
    cublasHandle_t h; cublasCreate(&h); const int reps = 30;
    for (int n : {1024, 2048, 4096}) for (int positive = 1; positive >= 0; positive--) {
        size_t nn = (size_t)n * n; std::vector<float> ha(nn), hb(nn), hc(nn); std::vector<double> da(nn), db(nn), ref(nn);
        fill(ha, 11, positive); fill(hb, 23, positive); for (size_t i = 0; i < nn; i++) { da[i] = ha[i]; db[i] = hb[i]; }
        float *A, *B, *C, *T; double *DA, *DB, *DC;
        cudaMalloc(&A, nn * 4); cudaMalloc(&B, nn * 4); cudaMalloc(&C, nn * 4); cudaMalloc(&T, nn * 4); cudaMalloc(&DA, nn * 8); cudaMalloc(&DB, nn * 8); cudaMalloc(&DC, nn * 8);
        cudaMemcpy(A, ha.data(), nn * 4, cudaMemcpyHostToDevice); cudaMemcpy(B, hb.data(), nn * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(DA, da.data(), nn * 8, cudaMemcpyHostToDevice); cudaMemcpy(DB, db.data(), nn * 8, cudaMemcpyHostToDevice);
        float one = 1.0f, zero = 0.0f; double done = 1.0, dzero = 0.0;
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &done, DA, n, DB, n, &dzero, DC, n); cudaDeviceSynchronize();
        cudaMemcpy(ref.data(), DC, nn * 8, cudaMemcpyDeviceToHost);
        auto report = [&](const char *name, double us, cublasStatus_t st) {
            cudaMemcpy(hc.data(), C, nn * 4, cudaMemcpyDeviceToHost); Err e = err(hc, ref);
            printf("n=%d %-8s %-44s %9.1f us  max err %.3e  fro err %.3e  (status %d)\n", n, positive ? "positive" : "signed", name, us, e.mx, e.fro, (int)st); fflush(stdout); };
        // one or several chunks along k with cublasSgemm in a given math mode
        auto sg = [&](const char *name, int mode, int eager, int chunks) {
            cublasSetMathMode(h, (cublasMath_t)mode); cublasSetEmulationStrategy(h, eager ? CUBLAS_EMULATION_STRATEGY_EAGER : CUBLAS_EMULATION_STRATEGY_DEFAULT);
            cublasStatus_t st = CUBLAS_STATUS_SUCCESS; double t = 0;
            for (int r = 0; r <= reps; r++) {
                if (r == 1) { cudaDeviceSynchronize(); t = now(); }
                int kc = n / chunks;
                for (int c = 0; c < chunks; c++) st = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, kc, &one, A + (size_t)c * kc * n, n, B + (size_t)c * kc * n, n, c ? &one : &zero, C, n);
            }
            cudaDeviceSynchronize(); report(name, (now() - t) * 1e6 / reps, st);
            cublasSetMathMode(h, CUBLAS_DEFAULT_MATH); cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT); };
        sg("cublasSgemm as it is", (int)CUBLAS_DEFAULT_MATH, 0, 1);
        sg("cublasSgemm, 2 chunks along k", (int)CUBLAS_DEFAULT_MATH, 0, 2);
        sg("cublasSgemm, 4 chunks along k", (int)CUBLAS_DEFAULT_MATH, 0, 4);
        sg("cublasSgemm, 8 chunks along k", (int)CUBLAS_DEFAULT_MATH, 0, 8);
        sg("FP32 emulated by 3 x BF16", (int)CUBLAS_FP32_EMULATED_BF16X9_MATH, 0, 1);
        sg("FP32 emulated by 3 x BF16, eager", (int)CUBLAS_FP32_EMULATED_BF16X9_MATH, 1, 1);
        sg("FP32 emulated by 3 x BF16, eager, 2 chunks", (int)CUBLAS_FP32_EMULATED_BF16X9_MATH, 1, 2);
        sg("TF32 tensor cores", (int)CUBLAS_TF32_TENSOR_OP_MATH, 0, 1);
        // FP64 GEMM of the promoted operands: native, and fixed-point emulation with the mantissa capped; the result is rounded to FP32 on the host
        auto dg = [&](const char *name, int mode, int eager, int bits) {
            cublasSetMathMode(h, (cublasMath_t)mode); cublasSetEmulationStrategy(h, eager ? CUBLAS_EMULATION_STRATEGY_EAGER : CUBLAS_EMULATION_STRATEGY_DEFAULT);
            cublasStatus_t sb = bits ? cublasSetFixedPointEmulationMaxMantissaBitCount(h, bits) : CUBLAS_STATUS_SUCCESS, st = CUBLAS_STATUS_SUCCESS; double t = 0;
            for (int r = 0; r <= reps; r++) { if (r == 1) { cudaDeviceSynchronize(); t = now(); } st = cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &done, DA, n, DB, n, &dzero, DC, n); }
            cudaDeviceSynchronize(); double us = (now() - t) * 1e6 / reps;
            std::vector<double> o(nn); cudaMemcpy(o.data(), DC, nn * 8, cudaMemcpyDeviceToHost); for (size_t i = 0; i < nn; i++) hc[i] = (float)o[i];
            Err e = err(hc, ref); printf("n=%d %-8s %-44s %9.1f us  max err %.3e  fro err %.3e  (status %d, bits status %d)\n", n, positive ? "positive" : "signed", name, us, e.mx, e.fro, (int)st, (int)sb); fflush(stdout);
            cublasSetMathMode(h, CUBLAS_DEFAULT_MATH); cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT); };
        dg("FP64 native, rounded to FP32", (int)CUBLAS_DEFAULT_MATH, 0, 0);
        dg("FP64 fixed-point emulation, eager", (int)CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, 1, 0);
        dg("FP64 fixed-point emulation, eager, 32 bits", (int)CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, 1, 32);
        dg("FP64 fixed-point emulation, eager, 24 bits", (int)CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH, 1, 24);
        cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(T); cudaFree(DA); cudaFree(DB); cudaFree(DC);
    }
    return 0;
}
