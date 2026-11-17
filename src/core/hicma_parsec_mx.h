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
    HICMA_MX_NB_FORMATS = 5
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
 * 480. The FP6 and FP4 formats have neither NaN nor infinity. */
static const hicma_mx_format_params_t hicma_mx_formats[HICMA_MX_NB_FORMATS] = {
    { "none",       0, 0, 0,  0,   0.0, 0.0,      0.0,    0.0  },
    { "mxfp8",      4, 3, 8, -6, 448.0, 0.015625, 0.0625, 8.25 },
    { "mxfp6_e2m3", 2, 3, 2,  0,   7.5, 1.0,      0.0625, 6.25 },
    { "mxfp6_e3m2", 3, 2, 4, -2,  28.0, 0.25,     0.125,  6.25 },
    { "mxfp4",      2, 1, 2,  0,   6.0, 1.0,      0.25,   4.25 },
};

/**
 * @brief Format of a name: "mxfp8", "mxfp6_e2m3", "mxfp6_e3m2", "mxfp4" or "none"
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

#if defined(__CUDACC__) || defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include <cuda_runtime_api.h>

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
 * order of the scales.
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
 * @param[out] stats  HICMA_MX_NB_STATS doubles on the device (see above)
 */
void hicma_mx_scan_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, double *stats, cudaStream_t stream );

#endif /* CUDA */

#ifdef __cplusplus
}
#endif

#endif /* HICMA_PARSEC_MX_H */
