/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file hicma_parsec_mx_gemm.cu
 * @brief Native block-scaled GEMMs for the OCP MX formats on Blackwell
 *        (compute capability 10.0): C = alpha * fl(A) * fl(B)^T + beta * C.
 *
 * Two kernels run the operands hicma_mx_encode_native_GPU or
 * hicma_mx_encode_cols_GPU write:
 *
 * - cuBLASLt, MXFP8 only: E4M3 operands with CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0
 *   scales, the same cublasLtMatmul the per-tile-scaled FP8 GEMMs call. The
 *   codes of an operand whose rows are a multiple of 4 are in the layout of
 *   its tile (hicma_mx_encode_cols_GPU: m x ldk for A, n x ldk for B), and
 *   C = alpha * A * B^T + beta * C is the "NT" GEMM: no transposition in the
 *   encode. Other operands are packed (the ldk x m matrix A^T) and enter
 *   transposed. The four combinations give the same bits.
 * - cuBLASLt, NVFP4: E2M1 operands with CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
 *   scales (hicma_nvfp4_encode_GPU). cuBLASLt takes them packed and
 *   transposed only ("TN"). The scales of the two tiles, powers of two, go
 *   into alpha, which is read on the device.
 * - CUTLASS SM100 block-scaled GEMM, every OCP format (HICMA_PARSEC_MX_CUTLASS
 *   builds). Its output is row major: the column-major m x n tile C is the
 *   row-major n x m matrix C^T = alpha * B * A^T + beta * C^T, so the kernel
 *   is called with the operands swapped.
 *
 * MXFP16, our extension, has no block-scaled kernel: its operands are cast by
 * hicma_mx_cast16_GPU to their values in FP32, which have 11 significant bits,
 * and multiplied by the FP32 GEMM of cuBLAS on the tensor cores in TF32, which
 * keeps 11. The products are those of the format; they accumulate in FP32.
 *
 * See hicma_parsec_mx.h.
 */
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "hicma_parsec_mx.h"

#if defined(HICMA_PARSEC_MX_CUTLASS)
extern "C" int hicma_mx_cutlass_gemm( int format, int M, int N, int Kd, float alpha,
        const void *A, const void *SFA, const void *B, const void *SFB,
        float beta, float *D, int ldd, void **ws, size_t *wsz, cudaStream_t stream );
#endif

/* Shapes of C a stream sees: full tiles and the tiles of the last row */
#define MX_LT_PLANS 8
/* cuBLASLt takes block-scaled FP8 operands in the layout of the tile when
 * their rows are a multiple of 4, with a leading dimension that is a multiple
 * of 16 (cuBLAS 13.2); 128 is the padding of the other dimension */
#define MX_LT_OWN(rows) (0 == (rows) % 4)
#define MX_LT_LDR(rows) (((rows) + 127) / 128 * 128)

struct mx_lt_plan {
    int m, n, ldk, ldc;
    int own[2];
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t A, B, C;
    cublasLtMatmulHeuristicResult_t heur;
};

struct hicma_mx_gemm_s {
    int format, backend;
    int max_rows, max_ldk;
    /* Operands of the next GEMM: 0 is A, 1 is B */
    uint8_t *codes[2], *scales[2];
    int rows[2], cols[2];
    /* cuBLASLt: codes in the layout of the tile (hicma_mx_encode_cols_GPU) */
    int own[2];
    /* cuBLASLt */
    cublasLtHandle_t lt;
    void *lt_ws;
    size_t lt_wsz;
    mx_lt_plan plans[MX_LT_PLANS];
    int nb_plans, next_plan;
    /* CUTLASS */
    void *cutlass_ws;
    size_t cutlass_wsz;
    /* NVFP4, on the device: the scales of the tiles of A ([1]) and B ([3]),
     * then alpha times both ([4]) and beta ([5]), which cuBLASLt reads */
    float *tile;
    /* TF32: the values of the operands, max_rows x max_cols in FP32 */
    float *vals[2];
    cublasHandle_t cb;
};

/* alpha and beta of an NVFP4 GEMM, on the device */
__global__ void mx_nvfp4_alpha_kernel( float *tile, float alpha, float beta )
{
    tile[4] = alpha * tile[1] * tile[3];
    tile[5] = beta;
}

static void mx_lt_plan_destroy( mx_lt_plan *p )
{
    if( p->C ) cublasLtMatrixLayoutDestroy(p->C);
    if( p->B ) cublasLtMatrixLayoutDestroy(p->B);
    if( p->A ) cublasLtMatrixLayoutDestroy(p->A);
    if( p->op ) cublasLtMatmulDescDestroy(p->op);
    memset(p, 0, sizeof(*p));
}

/* cuBLASLt descriptors and algorithm of an m x n GEMM on the operands of the state */
static mx_lt_plan *mx_lt_plan_get( hicma_mx_gemm_t *plan, int m, int n, int ldk, int ldc )
{
    for( int i = 0; i < plan->nb_plans; i++ ) {
        mx_lt_plan *p = &plan->plans[i];
        if( p->m == m && p->n == n && p->ldk == ldk && p->ldc == ldc
                && p->own[0] == plan->own[0] && p->own[1] == plan->own[1] ) return p;
    }
    mx_lt_plan *p;
    if( plan->nb_plans < MX_LT_PLANS ) {
        p = &plan->plans[plan->nb_plans++];
    } else {
        p = &plan->plans[plan->next_plan];
        plan->next_plan = (plan->next_plan + 1) % MX_LT_PLANS;
        mx_lt_plan_destroy(p);
    }
    memset(p, 0, sizeof(*p));

    /* C = A * B^T. An operand in the layout of its tile (rows x ldk) is taken
     * as it is; one with packed codes is the ldk x rows matrix of its
     * transpose. All four combinations give the same bits. */
    const cublasOperation_t transa = plan->own[0] ? CUBLAS_OP_N : CUBLAS_OP_T;
    const cublasOperation_t transb = plan->own[1] ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int lda = plan->own[0] ? MX_LT_LDR(m) : ldk, ldb = plan->own[1] ? MX_LT_LDR(n) : ldk;
    const bool nvfp4 = (HICMA_MX_NVFP4 == plan->format);
    const cublasLtMatmulMatrixScale_t mode = nvfp4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                                                   : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const cudaDataType_t elem = nvfp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
    const cublasLtPointerMode_t scalars = nvfp4 ? CUBLASLT_POINTER_MODE_DEVICE : CUBLASLT_POINTER_MODE_HOST;
    const void *sa = plan->scales[0], *sb = plan->scales[1];
    cublasLtMatmulPreference_t pref = NULL;
    int nb_algo = 0;
    bool ok = CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &scalars, sizeof(scalars))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatrixLayoutCreate(&p->A, elem,
                                        plan->own[0] ? m : ldk, plan->own[0] ? ldk : m, lda)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatrixLayoutCreate(&p->B, elem,
                                        plan->own[1] ? n : ldk, plan->own[1] ? ldk : n, ldb)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatrixLayoutCreate(&p->C, CUDA_R_32F, m, n, ldc)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulPreferenceCreate(&pref)
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                        &plan->lt_wsz, sizeof(plan->lt_wsz))
        && CUBLAS_STATUS_SUCCESS == cublasLtMatmulAlgoGetHeuristic(plan->lt, p->op, p->A, p->B, p->C, p->C,
                                        pref, 1, &p->heur, &nb_algo)
        && nb_algo > 0;
    if( pref ) cublasLtMatmulPreferenceDestroy(pref);
    if( !ok ) {
        fprintf(stderr, "MX GEMM: cuBLASLt has no block-scaled %s algorithm for %d x %d x %d on this device\n",
                hicma_mx_formats[plan->format].name, m, n, ldk);
        mx_lt_plan_destroy(p);
        plan->nb_plans--;
        return NULL;
    }
    p->m = m; p->n = n; p->ldk = ldk; p->ldc = ldc;
    p->own[0] = plan->own[0]; p->own[1] = plan->own[1];
    return p;
}

extern "C" {

int hicma_mx_gemm_backend( int format, int backend, int cc_major, int cc_minor )
{
    (void)cc_minor;
    if( format <= HICMA_MX_NONE || format >= HICMA_MX_NB_FORMATS ) return 0;
    /* MXFP16 through TF32: the tensor cores since compute capability 8.0 */
    if( HICMA_MX_FP16 == format ) {
        return (cc_major >= 8 && (HICMA_MX_BACKEND_AUTO == backend || HICMA_MX_BACKEND_TF32 == backend)) ? HICMA_MX_BACKEND_TF32 : 0;
    }
    /* Block-scaled tensor cores: the datacenter Blackwell family (sm_100).
     * Neither kernel has been run on another one. */
    if( 10 != cc_major ) return 0;
#if defined(HICMA_PARSEC_MX_CUTLASS)
    const int have_cutlass = 1;
#else
    const int have_cutlass = 0;
#endif
    /* cuBLASLt takes E4M3 with UE8M0 scales (MXFP8) and E2M1 with UE4M3
     * scales (NVFP4), not the 6 and 4-bit elements of the OCP formats.
     * CUTLASS runs the OCP formats. */
    const int have_cublaslt = (HICMA_MX_FP8_E4M3 == format || HICMA_MX_NVFP4 == format);
    if( HICMA_MX_NVFP4 == format ) {
        return (HICMA_MX_BACKEND_AUTO == backend || HICMA_MX_BACKEND_CUBLASLT == backend) ? HICMA_MX_BACKEND_CUBLASLT : 0;
    }
    switch( backend ) {
    case HICMA_MX_BACKEND_AUTO:
        return have_cublaslt ? HICMA_MX_BACKEND_CUBLASLT : (have_cutlass ? HICMA_MX_BACKEND_CUTLASS : 0);
    case HICMA_MX_BACKEND_CUBLASLT:
        return have_cublaslt ? HICMA_MX_BACKEND_CUBLASLT : 0;
    case HICMA_MX_BACKEND_CUTLASS:
        return have_cutlass ? HICMA_MX_BACKEND_CUTLASS : 0;
    }
    return 0;
}

const char *hicma_mx_gemm_backend_name( int backend )
{
    switch( backend ) {
    case HICMA_MX_BACKEND_AUTO:     return "auto";
    case HICMA_MX_BACKEND_CUBLASLT: return "cublaslt";
    case HICMA_MX_BACKEND_CUTLASS:  return "cutlass";
    case HICMA_MX_BACKEND_TF32:     return "tf32";
    }
    return "none";
}

void hicma_mx_gemm_destroy( hicma_mx_gemm_t *plan )
{
    if( NULL == plan ) return;
    for( int i = 0; i < plan->nb_plans; i++ ) mx_lt_plan_destroy(&plan->plans[i]);
    if( plan->lt ) cublasLtDestroy(plan->lt);
    cudaFree(plan->lt_ws);
    cudaFree(plan->cutlass_ws);
    cudaFree(plan->tile);
    if( plan->cb ) cublasDestroy(plan->cb);
    for( int w = 0; w < 2; w++ ) {
        cudaFree(plan->codes[w]);
        cudaFree(plan->scales[w]);
        cudaFree(plan->vals[w]);
    }
    free(plan);
}

int hicma_mx_gemm_create( hicma_mx_gemm_t **out, int format, int backend, int max_rows, int max_cols )
{
    *out = NULL;
    if( format <= HICMA_MX_NONE || format >= HICMA_MX_NB_FORMATS || max_rows <= 0 || max_cols <= 0 ) {
        fprintf(stderr, "MX GEMM: format %d or sizes %d x %d are not valid\n", format, max_rows, max_cols);
        return -1;
    }
    if( (HICMA_MX_BACKEND_CUBLASLT == backend) != (HICMA_MX_FP8_E4M3 == format || HICMA_MX_NVFP4 == format)
            && (HICMA_MX_BACKEND_CUBLASLT == backend || HICMA_MX_NVFP4 == format) ) {
        fprintf(stderr, "MX GEMM: cuBLASLt runs mxfp8 and nvfp4, and nvfp4 has no other kernel: not %s with kernel %d\n",
                hicma_mx_formats[format].name, backend);
        return -1;
    }
#if !defined(HICMA_PARSEC_MX_CUTLASS)
    if( HICMA_MX_BACKEND_CUTLASS == backend ) {
        fprintf(stderr, "MX GEMM: this build has no CUTLASS kernels (HICMA_PARSEC_MX_CUTLASS)\n");
        return -1;
    }
#endif
    if( (HICMA_MX_BACKEND_TF32 == backend) != (HICMA_MX_FP16 == format)
            || (HICMA_MX_BACKEND_CUBLASLT != backend && HICMA_MX_BACKEND_CUTLASS != backend && HICMA_MX_BACKEND_TF32 != backend) ) {
        fprintf(stderr, "MX GEMM: kernel %d does not run %s\n", backend, hicma_mx_formats[format].name);
        return -1;
    }

    hicma_mx_gemm_t *plan = (hicma_mx_gemm_t *)calloc(1, sizeof(*plan));
    if( NULL == plan ) return -1;
    plan->format = format;
    plan->backend = backend;
    plan->max_rows = max_rows;
    plan->max_ldk = hicma_mx_native_ld(max_cols);
    if( HICMA_MX_BACKEND_TF32 == backend ) {
        bool ok16 = CUBLAS_STATUS_SUCCESS == cublasCreate(&plan->cb);
        for( int w = 0; w < 2 && ok16; w++ ) {
            ok16 = cudaSuccess == cudaMalloc((void **)&plan->vals[w], (size_t)max_rows * max_cols * sizeof(float));
        }
        if( !ok16 ) {
            fprintf(stderr, "MX GEMM: cannot allocate the buffers of mxfp16 for tiles of %d x %d\n", max_rows, max_cols);
            hicma_mx_gemm_destroy(plan);
            return -1;
        }
        *out = plan;
        return 0;
    }

    /* The scales start at zero: the rows past those of an operand are read by
     * the kernels, as scales of codes that are zero or out of the tile */
    const size_t code_bytes = hicma_mx_native_code_bytes(format, MX_LT_LDR(max_rows), plan->max_ldk);
    const size_t scale_bytes = (HICMA_MX_NVFP4 == format) ? hicma_nvfp4_scale_bytes(max_rows, plan->max_ldk)
                                                          : hicma_mx_native_scale_bytes(max_rows, plan->max_ldk);
    bool ok = true;
    if( HICMA_MX_NVFP4 == format ) {
        ok = cudaSuccess == cudaMalloc((void **)&plan->tile, 8 * sizeof(float))
            && cudaSuccess == cudaMemset(plan->tile, 0, 8 * sizeof(float));
    }
    for( int w = 0; w < 2 && ok; w++ ) {
        ok = cudaSuccess == cudaMalloc((void **)&plan->codes[w], code_bytes)
            && cudaSuccess == cudaMalloc((void **)&plan->scales[w], scale_bytes)
            && cudaSuccess == cudaMemset(plan->codes[w], 0, code_bytes)
            && cudaSuccess == cudaMemset(plan->scales[w], 0, scale_bytes);
    }
    if( ok && HICMA_MX_BACKEND_CUBLASLT == backend ) {
        plan->lt_wsz = 32 * 1024 * 1024;
        ok = CUBLAS_STATUS_SUCCESS == cublasLtCreate(&plan->lt)
            && cudaSuccess == cudaMalloc(&plan->lt_ws, plan->lt_wsz);
    }
    if( !ok ) {
        fprintf(stderr, "MX GEMM: cannot allocate the buffers of %s for tiles of %d x %d\n",
                hicma_mx_formats[format].name, max_rows, max_cols);
        hicma_mx_gemm_destroy(plan);
        return -1;
    }
    *out = plan;
    return 0;
}

int hicma_mx_gemm_set_operand( hicma_mx_gemm_t *plan, int which, int src_elem_size,
        int nrows, int ncols, const void *S, int lds, cudaStream_t stream )
{
    if( which < 0 || which > 1 || nrows <= 0 || ncols <= 0
            || nrows > plan->max_rows || hicma_mx_native_ld(ncols) > plan->max_ldk ) {
        fprintf(stderr, "MX GEMM: operand %d of %d x %d does not fit the state (%d rows, %d columns)\n",
                which, nrows, ncols, plan->max_rows, plan->max_ldk);
        return -1;
    }
    if( HICMA_MX_BACKEND_TF32 == plan->backend ) {
        hicma_mx_cast16_GPU( src_elem_size, nrows, ncols, S, lds, plan->vals[which], plan->max_rows, NULL, 0, NULL, stream );
    } else if( HICMA_MX_NVFP4 == plan->format ) {
        plan->own[which] = 0;
        hicma_nvfp4_encode_GPU( src_elem_size, nrows, ncols, S, lds,
                plan->codes[which], hicma_mx_native_ld(ncols), plan->scales[which], plan->tile + 2 * which, stream );
    } else if( HICMA_MX_BACKEND_CUBLASLT == plan->backend && MX_LT_OWN(nrows) ) {
        hicma_mx_encode_cols_GPU( plan->format, src_elem_size, nrows, ncols, S, lds,
                plan->codes[which], MX_LT_LDR(nrows), hicma_mx_native_ld(ncols), plan->scales[which], stream );
        plan->own[which] = 1;
    } else {
        plan->own[which] = 0;
        hicma_mx_encode_native_GPU( plan->format, src_elem_size, nrows, ncols, S, lds,
                plan->codes[which], hicma_mx_native_ld(ncols), plan->scales[which], stream );
    }
    plan->rows[which] = nrows;
    plan->cols[which] = ncols;
    return 0;
}

int hicma_mx_gemm_run( hicma_mx_gemm_t *plan, float alpha, float beta, float *C, int ldc,
        cudaStream_t stream )
{
    const int m = plan->rows[0], n = plan->rows[1];
    if( plan->cols[0] != plan->cols[1] || m <= 0 || n <= 0 || ldc < m ) {
        fprintf(stderr, "MX GEMM: operands of %d x %d and %d x %d, leading dimension %d of C\n",
                m, plan->cols[0], n, plan->cols[1], ldc);
        return -1;
    }
    const int ldk = hicma_mx_native_ld(plan->cols[0]);

    if( HICMA_MX_BACKEND_TF32 == plan->backend ) {
        cublasStatus_t status = cublasSetStream(plan->cb, stream);
        if( CUBLAS_STATUS_SUCCESS == status ) {
            status = cublasGemmEx( plan->cb, CUBLAS_OP_N, CUBLAS_OP_T, m, n, plan->cols[0],
                    &alpha, plan->vals[0], CUDA_R_32F, plan->max_rows, plan->vals[1], CUDA_R_32F, plan->max_rows,
                    &beta, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT );
        }
        if( CUBLAS_STATUS_SUCCESS != status ) {
            fprintf(stderr, "MX GEMM: the TF32 GEMM failed on %d x %d x %d: cublas status %d\n", m, n, plan->cols[0], (int)status);
            return -1;
        }
        return 0;
    }
    if( HICMA_MX_BACKEND_CUBLASLT == plan->backend ) {
        mx_lt_plan *p = mx_lt_plan_get(plan, m, n, ldk, ldc);
        if( NULL == p ) return -1;
        const void *palpha = &alpha, *pbeta = &beta;
        if( HICMA_MX_NVFP4 == plan->format ) {
            mx_nvfp4_alpha_kernel<<<1, 1, 0, stream>>>(plan->tile, alpha, beta);
            palpha = plan->tile + 4;
            pbeta = plan->tile + 5;
        }
        cublasStatus_t status = cublasLtMatmul( plan->lt, p->op,
                palpha, plan->codes[0], p->A, plan->codes[1], p->B,
                pbeta, C, p->C, C, p->C,
                &p->heur.algo, plan->lt_ws, plan->lt_wsz, stream );
        if( CUBLAS_STATUS_SUCCESS != status ) {
            fprintf(stderr, "MX GEMM: cublasLtMatmul failed on %d x %d x %d: cublas status %d\n", m, n, ldk, (int)status);
            return -1;
        }
        return 0;
    }
#if defined(HICMA_PARSEC_MX_CUTLASS)
    /* C^T (n x m, row major) = alpha * B * A^T + beta * C^T */
    return hicma_mx_cutlass_gemm( plan->format, n, m, ldk, alpha,
            plan->codes[1], plan->scales[1], plan->codes[0], plan->scales[0],
            beta, C, ldc, &plan->cutlass_ws, &plan->cutlass_wsz, stream );
#else
    return -1;
#endif
}

int hicma_mx_gemm( hicma_mx_gemm_t *plan, int m, int n, int k, float alpha,
        const void *A, int a_elem_size, int lda,
        const void *B, int b_elem_size, int ldb,
        float beta, float *C, int ldc, cudaStream_t stream )
{
    if( 0 != hicma_mx_gemm_set_operand(plan, 0, a_elem_size, m, k, A, lda, stream) ) return -1;
    if( 0 != hicma_mx_gemm_set_operand(plan, 1, b_elem_size, n, k, B, ldb, stream) ) return -1;
    return hicma_mx_gemm_run(plan, alpha, beta, C, ldc, stream);
}

} /* extern "C" */
