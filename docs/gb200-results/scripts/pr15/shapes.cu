// Which shapes of C = A B^T does hicma_mx_gemm (PR #15) run? Links the PR's hicma_parsec_mx.cu and hicma_parsec_mx_gemm.cu.
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "hicma_parsec_mx.h"
int main(int argc, char **argv)
{
    const int mb = (argc > 1) ? atoi(argv[1]) : 1024;
    cudaStream_t stream; cudaStreamCreate(&stream);
    std::vector<float> h((size_t)mb * mb);
    for( size_t i = 0; i < h.size(); i++ ) h[i] = (float)((i * 2654435761u) % 1000) / 500.0f - 1.0f;
    float *A, *B, *C;
    cudaMalloc(&A, h.size() * 4); cudaMalloc(&B, h.size() * 4); cudaMalloc(&C, h.size() * 4);
    cudaMemcpy(A, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(B, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(C, 0, h.size() * 4);
    const int ms[] = { 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 30, 31, 32, 33, 34, 36, 100, 126, 127, 128, 129, 130, 132, mb - 4, mb - 3, mb - 2, mb - 1, mb };
    for( int f = 1; f < HICMA_MX_NB_FORMATS; f++ ) {
        hicma_mx_gemm_t *plan;
        if( 0 != hicma_mx_gemm_create(&plan, f, mb, mb) ) return 1;
        for( int which = 0; which < 2; which++ ) {       /* 0: vary the rows of A (= rows of C); 1: vary the rows of B (= columns of C) */
            printf("%s, %s varies:", hicma_mx_formats[f].name, which ? "n (rows of B)" : "m (rows of A and C)");
            for( int v : ms ) {
                const int m = which ? mb : v, n = which ? v : mb;
                FILE *save = stderr; (void)save;
                fflush(stderr); freopen("/dev/null", "w", stderr);
                int rc = hicma_mx_gemm(plan, m, n, mb, -1.0f, A, 4, mb, B, 4, mb, 1.0f, C, mb, stream);
                cudaError_t e = cudaStreamSynchronize(stream);
                freopen("/dev/tty", "w", stderr);
                printf(" %d:%s", v, (0 == rc && cudaSuccess == e) ? "ok" : "FAIL");
            }
            printf("\n");
        }
        hicma_mx_gemm_destroy(plan);
    }
    return 0;
}
