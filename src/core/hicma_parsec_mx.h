/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file hicma_parsec_mx.h
 * @brief OCP Microscaling (MX) formats: parameters, quantization and the
 *        error-controlled admissibility test.
 *
 * An MX tile is a set of blocks of HICMA_MX_BLOCK elements that share one
 * power-of-two scale X = 2^se (E8M0: byte se + 127). An element x of the block
 * is stored as the element-format rounding of x / X. With
 *
 *     se = floor(log2(max |x| of the block)) - emax,
 *
 * the largest entry of the block lands in the top binade of the element format
 * (Equation (7) of "Error-Controlled Mixed-Precision Cholesky Factorization
 * with MX Microscaling Formats"). Entries above fmax saturate to fmax; entries
 * below fmin are rounded to the subnormals (gradual underflow).
 *
 * Blocks run along the rows of a tile: block b of row i holds the columns
 * [b * HICMA_MX_BLOCK, (b+1) * HICMA_MX_BLOCK). In the trailing update
 * C -= A * B^T, the columns of A and B are the dimension that is summed (K),
 * which is the dimension the block-scaled tensor-core GEMMs need the blocks on.
 */
#ifndef HICMA_PARSEC_MX_H
#define HICMA_PARSEC_MX_H

#include <stdint.h>
#include <string.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Elements that share one scale */
#define HICMA_MX_BLOCK 32

/** MX formats; the values index hicma_mx_formats[] and the scan's statistics */
typedef enum hicma_mx_format_e {
    HICMA_MX_NONE = 0,       /**< No MX format */
    HICMA_MX_FP8_E4M3 = 1,   /**< MXFP8, 4 exponent and 3 mantissa bits */
    HICMA_MX_FP6_E2M3 = 2,   /**< MXFP6, 2 exponent and 3 mantissa bits */
    HICMA_MX_FP6_E3M2 = 3,   /**< MXFP6, 3 exponent and 2 mantissa bits */
    HICMA_MX_FP4_E2M1 = 4,   /**< MXFP4, 2 exponent and 1 mantissa bits */
    HICMA_MX_FP16 = 5,       /**< MXFP16, our extension: IEEE binary16 elements (5 exponent and 10 mantissa bits) */
    HICMA_MX_NVFP4 = 6,      /**< NVFP4 (NVIDIA, not OCP): E2M1 elements in blocks of 16 with an FP8 E4M3 scale, and one scale per tile */
    HICMA_MX_NB_FORMATS = 7
} hicma_mx_format_t;

/** Parameters of an element format */
typedef struct hicma_mx_format_params_s {
    const char *name;
    int ebits;      /**< Exponent bits */
    int mbits;      /**< Mantissa bits, without the implicit one */
    int emax;       /**< Exponent of the largest normal: floor(log2(fmax)) */
    int emin;       /**< Exponent of the smallest normal: fmin = 2^emin */
    double fmax;    /**< Largest normal */
    double fmin;    /**< Smallest normal */
    double u;       /**< Unit roundoff, 2^-(mbits+1) */
    double bits;    /**< Storage bits per element, scale included */
} hicma_mx_format_params_t;

/* E4M3 keeps its largest mantissa in the top binade for NaN: fmax is 448, not
 * 480. The FP6 and FP4 formats have neither NaN nor infinity. MXFP16 is not an
 * OCP format: blocks of 32 IEEE binary16 elements with one E8M0 scale, the
 * accuracy of FP16 wherever the block lies in the range of FP32. Its values
 * have 11 significant bits, which the tensor cores hold exactly in TF32.
 * NVFP4 has the elements of MXFP4 and its own scales: see hicma_nvfp4_encode_GPU. */
static const hicma_mx_format_params_t hicma_mx_formats[HICMA_MX_NB_FORMATS] = {
    { "none",       0, 0, 0,  0,   0.0, 0.0,      0.0,    0.0  },
    { "mxfp8",      4, 3, 8, -6, 448.0, 0.015625, 0.0625, 8.25 },
    { "mxfp6_e2m3", 2, 3, 2,  0,   7.5, 1.0,      0.0625, 6.25 },
    { "mxfp6_e3m2", 3, 2, 4, -2,  28.0, 0.25,     0.125,  6.25 },
    { "mxfp4",      2, 1, 2,  0,   6.0, 1.0,      0.25,   4.25 },
    { "mxfp16",     5, 10, 15, -14, 65504.0, 6.103515625e-05, 4.8828125e-04, 16.25 },
    { "nvfp4",      2, 1, 2,  0,   6.0, 1.0,      0.25,   4.5  },
};

/**
 * @brief Format of a name: "mxfp8", "mxfp6_e2m3", "mxfp6_e3m2", "mxfp4", "mxfp16", "nvfp4" or "none"
 * @return The format, or -1 if the name is not one of them
 */
static inline int hicma_mx_format_from_name(const char *name)
{
    for( int f = 0; f < HICMA_MX_NB_FORMATS; f++ ) {
        if( 0 == strcmp(name, hicma_mx_formats[f].name) ) return f;
    }
    return -1;
}

/**
 * Statistics hicma_mx_scan_GPU writes, as doubles:
 *   [HICMA_MX_STAT_SUMSQ]  sum of the squares of the entries, ||B||_F^2
 *   [f], f an MX format    ||F_f||_F^2, the bound on what the entries of B lose
 *                          in format f beyond rounding: for an entry that
 *                          underflows, min(|x|, u * fmin * X); for one that
 *                          saturates, |x| - fmax * X
 */
#define HICMA_MX_STAT_SUMSQ 0
#define HICMA_MX_NB_STATS   HICMA_MX_NB_FORMATS

/**
 * @brief Bound on the error of representing a tile B in an MX format
 *
 * ||fl(B) - B||_F <= u * ||B||_F + ||F||_F (rounding, plus underflow and
 * saturation), from the statistics of hicma_mx_scan_GPU.
 */
static inline double hicma_mx_error_bound(int format, const double *stats)
{
    return hicma_mx_formats[format].u * sqrt(stats[HICMA_MX_STAT_SUMSQ]) + sqrt(stats[format]);
}

/**
 * @brief Admissibility of a tile in an MX format (Algorithm 1 of the paper
 *        above, lines 16-17): its error bound is at most eps * ||A||
 */
static inline int hicma_mx_admissible(int format, const double *stats, double eps, double norm_global)
{
    return hicma_mx_error_bound(format, stats) <= eps * norm_global;
}

/** Rules for the scale X = 2^se of a block whose largest magnitude is amax */
#define HICMA_MX_SCALE_OCP   0  /**< se = floor(log2(amax)) - emax, as the OCP MX specification suggests: entries above fmax * X saturate */
#define HICMA_MX_SCALE_NOSAT 1  /**< The smallest se for which amax <= fmax * X: no saturation, one bit less for the blocks it raises */

/** Kernels of the native block-scaled GEMMs (Blackwell, compute capability 10.0) */
#define HICMA_MX_BACKEND_AUTO     0  /**< cuBLASLt for mxfp8 and nvfp4, CUTLASS for the other formats */
#define HICMA_MX_BACKEND_CUBLASLT 1  /**< cuBLASLt: MXFP8 (E4M3 with VEC32_UE8M0 scales) and NVFP4 (E2M1 with VEC16_UE4M3 scales) */
#define HICMA_MX_BACKEND_CUTLASS  2  /**< CUTLASS SM100 block-scaled GEMM: every OCP format (HICMA_PARSEC_MX_CUTLASS builds) */
#define HICMA_MX_BACKEND_TF32     3  /**< FP32 GEMM on the tensor cores in TF32 on operands cast to the format: MXFP16 only, compute capability 8.0 and later */

#if defined(__CUDACC__) || defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include <cuda_runtime_api.h>

/**
 * @brief Rule of the scales for every MX function below, HICMA_MX_SCALE_OCP
 *        (default) or HICMA_MX_SCALE_NOSAT. Process wide; set it before use.
 */
void hicma_mx_set_scale_rule( int rule );

/** Columns of a tile's codes, padded to whole blocks */
static inline int hicma_mx_ld(int ncols)
{
    return (ncols + HICMA_MX_BLOCK - 1) / HICMA_MX_BLOCK * HICMA_MX_BLOCK;
}

/**
 * @brief Round a tile to an MX format, by value (emulation)
 *
 * T = fl_format(S), in FP32 and in the layout of S (column major). T holds
 * exactly the values the format represents: a GEMM on T in FP32 is the
 * emulation of the block-scaled GEMM, up to the order of the accumulation.
 *
 * @param[in] format         MX format (not HICMA_MX_NONE)
 * @param[in] src_elem_size  8 (double), 4 (float) or 2 (half) entries in S
 * @param[in] nrows, ncols   Size of the tile; the blocks run along its rows
 * @param[in] S, lds         Source, column major
 * @param[out] T, ldt        Rounded values, column major
 */
void hicma_mx_quantize_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, float *T, int ldt, cudaStream_t stream );

/**
 * @brief Encode a tile in an MX format
 *
 * codes[i * ldk + j] is the code of entry (i, j), one per byte in its low
 * ebits + mbits + 1 bits, zero for ncols <= j < ldk; scales[i * (ldk / 32) + b]
 * is the E8M0 scale of block b of row i. This is the format itself; the
 * block-scaled GEMMs take it packed (4 and 6-bit elements) and with their own
 * order of the scales. Formats of at most 8 bits: see hicma_mx_cast16_GPU for
 * MXFP16.
 *
 * @param[in] ldk  Columns of codes: hicma_mx_ld(ncols) or more, a multiple of 32
 */
void hicma_mx_encode_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales,
        cudaStream_t stream );

/**
 * @brief Decode what hicma_mx_encode_GPU wrote, to FP32, column major
 */
void hicma_mx_decode_GPU( int format, int nrows, int ncols,
        const uint8_t *codes, int ldk, const uint8_t *scales,
        float *T, int ldt, cudaStream_t stream );

/**
 * @brief Statistics of a tile for the admissibility test of every MX format
 *
 * @param[out] stats  HICMA_MX_NB_STATS doubles on the device (see above). The
 *                    entry of nvfp4 is computed with the scales of mxfp4
 *                    (powers of two, blocks of 32): an estimate, not a bound
 */
void hicma_mx_scan_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, double *stats, cudaStream_t stream );

/**
 * @brief Cast a tile to MXFP16
 *
 * Each block of 32 entries along a row gets the scale X = 2^se of the rule in
 * use, and each entry x becomes the binary16 nearest to x / X (ties to even,
 * saturated at 65504). Any of the three outputs may be NULL:
 *
 * @param[out] V, ldv       The values, element times X, in FP32 and in the
 *                          layout of S: what a TF32 GEMM multiplies
 * @param[out] codes, ldc   The elements, binary16, in the layout of S
 * @param[out] scales       The E8M0 scale of block b of row i at scales[b * nrows + i]
 */
void hicma_mx_cast16_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, float *V, int ldv, uint16_t *codes, int ldc, uint8_t *scales,
        cudaStream_t stream );

/* ---- Native block-scaled GEMMs (Blackwell, compute capability 10.0) ---- */

/** Bits of an element of a format, sign included */
static inline int hicma_mx_elem_bits(int format)
{
    return hicma_mx_formats[format].ebits + hicma_mx_formats[format].mbits + 1;
}

/**
 * Columns of a tile's native codes: whole MMA tiles of 128 along K. That is
 * the alignment the block-scaled kernels ask of the 6 and 4-bit formats, and
 * it makes the number of blocks of 32 a multiple of 4, as the layout of the
 * scales needs.
 */
static inline int hicma_mx_native_ld(int ncols)
{
    return (ncols + 127) / 128 * 128;
}

/** Bytes of the native codes of a tile of nrows rows (rows of ldk elements, packed) */
static inline size_t hicma_mx_native_code_bytes(int format, int nrows, int ldk)
{
    return (size_t)nrows * ldk / 8 * hicma_mx_elem_bits(format);
}

/** Bytes of the native scales of a tile of nrows rows */
static inline size_t hicma_mx_native_scale_bytes(int nrows, int ldk)
{
    return (size_t)((nrows + 127) / 128 * 128) * (ldk / HICMA_MX_BLOCK);
}

/**
 * @brief Encode a tile in an MX format, as the block-scaled GEMMs take it
 *
 * Same values as hicma_mx_encode_GPU and hicma_mx_quantize_GPU, in the layout
 * of the SM100 block-scaled tensor cores (cuBLASLt VEC32_UE8M0 and CUTLASS):
 *
 * - codes: row i of the tile is the ldk elements at byte i * ldk * bits / 8,
 *   packed from the least significant bit (FP8: one per byte, FP6: 4 in 3
 *   bytes, FP4: 2 per byte), zero for ncols <= j < ldk. Rows are contiguous
 *   along K, the summed dimension of C -= A * B^T for both A and B.
 * - scales: the E8M0 scale of block b of row i is at
 *       ((b / 4) + (i / 128) * (ldk / 128)) * 512
 *           + (i % 32) * 16 + ((i % 128) / 32) * 4 + b % 4,
 *   i.e. tiles of 128 rows by 4 blocks, K-tiles first.
 *
 * @param[in] ldk  Columns of codes: hicma_mx_native_ld(ncols)
 * @param[out] codes   hicma_mx_native_code_bytes(format, nrows, ldk) bytes, at
 *                     an address that is a multiple of 8 (16 for the GEMMs)
 * @param[out] scales  hicma_mx_native_scale_bytes(nrows, ldk) bytes; the rows
 *                     past nrows are not written
 */
void hicma_mx_encode_native_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales,
        cudaStream_t stream );

/**
 * @brief The same codes and scales, with the codes in the layout of the tile
 *
 * For the formats of 8 bits (MXFP8): codes[i + j * ldr] is the code of entry
 * (i, j), for j < ldk (zero from ncols on). The scales are those of
 * hicma_mx_encode_native_GPU, in the same layout. cuBLASLt takes these
 * operands as they are (no transposition), and the encode costs less than
 * half of the packed one when several streams run.
 */
void hicma_mx_encode_cols_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldr, int ldk, uint8_t *scales,
        cudaStream_t stream );

/* ---- NVFP4: E2M1 elements, one FP8 scale per 16, one scale per tile ---- */

/** Elements of an NVFP4 block */
#define HICMA_NVFP4_BLOCK 16

/** Bytes of the scales of an NVFP4 tile of nrows rows */
static inline size_t hicma_nvfp4_scale_bytes(int nrows, int ldk)
{
    return (size_t)((nrows + 127) / 128 * 128) * (ldk / HICMA_NVFP4_BLOCK);
}

/**
 * @brief Encode a tile in NVFP4, as cuBLASLt takes it (CUDA_R_4F_E2M1 with
 *        CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3)
 *
 * An entry x of block b of row i (16 columns) is stored as
 *
 *     x ~ value(code) * value(scale of the block) * X,   X = 2^t the scale of the tile.
 *
 * - X: t = floor(log2(amax)) - 10 for amax the largest magnitude of the tile
 *   (as a float), so that the scales of the blocks stay below the largest E4M3
 *   number, 448. A power of two: the GEMM multiplies its alpha by the X of
 *   both operands, exactly.
 * - Scale of a block: (largest magnitude of the block) / (6 X), rounded to the
 *   nearest E4M3 number (ties to even), at least the smallest one, 2^-9. The
 *   largest entry of the block is then within 1/16 of 6, the largest E2M1
 *   number. The rule of hicma_mx_set_scale_rule does not apply.
 * - Code: x over both scales, rounded to the nearest E2M1 number (ties to
 *   even, saturating at 6), with its sign: 4 bits.
 *
 * The arithmetic is that of the source, FP64 for FP64 tiles and FP32 for
 * FP32 and FP16 tiles: r = 2^-t / value(scale) and y = |x| * r, each rounded
 * once. tests/testing_mx_native repeats it on the host, bit for bit.
 *
 * Layout: the codes of row i are the ldk elements at byte i * ldk / 2, two
 * per byte from the low half (as the native codes of MXFP4); the scale of
 * block b of row i is at the index of hicma_mx_encode_native_GPU for blocks
 * of 16, with ldk / 64 in the place of ldk / 128.
 *
 * @param[in] ldk      Columns of codes: hicma_mx_native_ld(ncols)
 * @param[out] codes   nrows * ldk / 2 bytes, at a multiple of 16
 * @param[out] scales  hicma_nvfp4_scale_bytes(nrows, ldk) bytes
 * @param[in,out] tile 2 floats on the device, zero before the first call: [1]
 *                     is X on return ([0] collects the largest magnitude and
 *                     is zero again on return)
 */
void hicma_nvfp4_encode_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales, float *tile,
        cudaStream_t stream );

/**
 * @brief Round a tile to NVFP4, by value (emulation): the values the codes
 *        and scales of hicma_nvfp4_encode_GPU stand for, in FP32 and in the
 *        layout of S
 *
 * @param[in,out] tile  2 floats on the device, as for hicma_nvfp4_encode_GPU
 */
void hicma_nvfp4_quantize_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, float *T, int ldt, float *tile, cudaStream_t stream );

/**
 * @brief Kernel that runs a format natively on a device, or 0 if none does
 *
 * @param[in] backend  HICMA_MX_BACKEND_AUTO, or the kernel asked for
 * @param[in] cc_major, cc_minor  Compute capability of the device
 * @return HICMA_MX_BACKEND_CUBLASLT, HICMA_MX_BACKEND_CUTLASS, HICMA_MX_BACKEND_TF32 or 0
 */
int hicma_mx_gemm_backend( int format, int backend, int cc_major, int cc_minor );

const char *hicma_mx_gemm_backend_name( int backend );

/** State of the native GEMMs of one stream: operand buffers and kernel handles */
typedef struct hicma_mx_gemm_s hicma_mx_gemm_t;

/**
 * @brief Create the state of the native GEMMs of a stream, on the current device
 *
 * @param[in] backend   HICMA_MX_BACKEND_CUBLASLT, HICMA_MX_BACKEND_CUTLASS or
 *                      HICMA_MX_BACKEND_TF32 (see hicma_mx_gemm_backend)
 * @param[in] max_rows  Largest number of rows of an operand (m and n of the GEMM)
 * @param[in] max_cols  Largest number of columns of an operand (k of the GEMM)
 * @return 0, or -1 with a message on stderr
 */
int hicma_mx_gemm_create( hicma_mx_gemm_t **plan, int format, int backend, int max_rows, int max_cols );

void hicma_mx_gemm_destroy( hicma_mx_gemm_t *plan );

/**
 * @brief Encode operand `which` (0: A, 1: B) of the next GEMM into the state
 *
 * @param[in] S  nrows x ncols, column major, entries of src_elem_size bytes
 */
int hicma_mx_gemm_set_operand( hicma_mx_gemm_t *plan, int which, int src_elem_size,
        int nrows, int ncols, const void *S, int lds, cudaStream_t stream );

/**
 * @brief C = alpha * A * B^T + beta * C on the operands of hicma_mx_gemm_set_operand
 *
 * @param[in,out] C  m x n, FP32, column major; ldc a multiple of 4 with CUTLASS
 * @return 0, or -1 with a message on stderr
 */
int hicma_mx_gemm_run( hicma_mx_gemm_t *plan, float alpha, float beta, float *C, int ldc,
        cudaStream_t stream );

/**
 * @brief Native block-scaled GEMM: C = alpha * fl(A) * fl(B)^T + beta * C
 *
 * fl() rounds to the format of the state, in blocks of 32 along the columns
 * of A and B. Up to the order of the FP32 accumulation this is cublasSgemm on
 * the output of hicma_mx_quantize_GPU.
 *
 * @param[in] A  m x k, column major, entries of a_elem_size bytes (8, 4 or 2)
 * @param[in] B  n x k, column major, entries of b_elem_size bytes
 * @param[in,out] C  m x n, FP32, column major
 */
int hicma_mx_gemm( hicma_mx_gemm_t *plan, int m, int n, int k, float alpha,
        const void *A, int a_elem_size, int lda,
        const void *B, int b_elem_size, int ldb,
        float beta, float *C, int ldc, cudaStream_t stream );

#endif /* CUDA */

#ifdef __cplusplus
}
#endif

#endif /* HICMA_PARSEC_MX_H */
