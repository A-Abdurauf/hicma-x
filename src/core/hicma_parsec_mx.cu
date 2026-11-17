/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file hicma_parsec_mx.cu
 * @brief OCP Microscaling (MX) formats on GPU: rounding by value, encoding,
 *        decoding and the statistics of the admissibility test.
 *        See hicma_parsec_mx.h.
 */
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include "hicma_parsec_mx.h"

#define HICMA_MX_THREADS 256

/** What the kernels need of hicma_mx_format_params_t */
struct mx_fmt {
    int ebits, mbits, emax, emin;
    double fmax, u;
    int scale_rule;   /* HICMA_MX_SCALE_* */
};

/* Rule of the scales, for every kernel of this file (hicma_mx_set_scale_rule) */
static int mx_scale_rule = HICMA_MX_SCALE_OCP;

static mx_fmt mx_fmt_of(int format)
{
    if( format <= HICMA_MX_NONE || format >= HICMA_MX_NB_FORMATS ) {
        fprintf(stderr, "MX format %d is not valid\n", format);
        exit(1);
    }
    const hicma_mx_format_params_t *p = &hicma_mx_formats[format];
    mx_fmt f = { p->ebits, p->mbits, p->emax, p->emin, p->fmax, p->u, mx_scale_rule };
    return f;
}

static void mx_check_elem_size(int src_elem_size)
{
    if( 8 != src_elem_size && 4 != src_elem_size && 2 != src_elem_size ) {
        fprintf(stderr, "MX: source entries of %d bytes are not supported\n", src_elem_size);
        exit(1);
    }
}

__device__ __forceinline__ double mx_load(const void *S, int elem_size, size_t idx)
{
    if( 8 == elem_size ) return ((const double *)S)[idx];
    if( 4 == elem_size ) return (double)((const float *)S)[idx];
    return (double)__half2float(((const __half *)S)[idx]);
}

/** floor(log2(x)) of a positive, finite x */
__device__ __forceinline__ int mx_ilog2(double x)
{
    int e;
    frexp(x, &e);
    return e - 1;
}

/**
 * Exponent se of the scale X = 2^se of a block whose largest magnitude is
 * amax, within what E8M0 stores (byte se + 127, 255 is NaN). A block of zeros
 * takes X = 1.
 *
 * HICMA_MX_SCALE_OCP: se = floor(log2(amax)) - emax. amax / X is in the top
 * binade of the format and saturates when it is above fmax.
 * HICMA_MX_SCALE_NOSAT: one more when amax / X would be above fmax, so that
 * no entry saturates: amax / X is then in the binade below the top one.
 */
__device__ __forceinline__ int mx_scale_exp(double amax, const mx_fmt &f)
{
    if( !(amax > 0.0) ) return 0;
    int se = mx_ilog2(amax) - f.emax;
    if( HICMA_MX_SCALE_NOSAT == f.scale_rule && ldexp(amax, -se) > f.fmax ) se++;
    return se < -127 ? -127 : (se > 127 ? 127 : se);
}

/** Largest magnitude of block (row, blk) */
__device__ __forceinline__ double mx_block_amax(const void *S, int elem_size, int lds,
        int row, int col0, int col1)
{
    double amax = 0.0;
    for( int j = col0; j < col1; j++ ) {
        double a = fabs(mx_load(S, elem_size, (size_t)j * lds + row));
        if( a > amax ) amax = a;
    }
    return amax;
}

/**
 * Element-format rounding of y >= 0 (an entry over its scale): to nearest,
 * ties to even, to the subnormals below fmin, saturating at fmax.
 */
__device__ __forceinline__ double mx_round(double y, const mx_fmt &f)
{
    if( y >= f.fmax ) return f.fmax;
    if( !(y > 0.0) ) return 0.0;
    int e = mx_ilog2(y);
    if( e < f.emin ) e = f.emin;
    double q = ldexp(rint(ldexp(y, f.mbits - e)), e - f.mbits);
    return q > f.fmax ? f.fmax : q;
}

/** Code of a value q >= 0 of the element format, without its sign */
__device__ __forceinline__ unsigned mx_code(double q, const mx_fmt &f)
{
    if( !(q > 0.0) ) return 0u;
    int e = mx_ilog2(q);
    if( e < f.emin ) {
        return (unsigned)ldexp(q, f.mbits - f.emin);
    }
    unsigned mant = (unsigned)ldexp(q, f.mbits - e) - (1u << f.mbits);
    return ((unsigned)(e - f.emin + 1) << f.mbits) | mant;
}

/** Value of a code, with its sign */
__device__ __forceinline__ double mx_value(unsigned code, const mx_fmt &f)
{
    unsigned mant = code & ((1u << f.mbits) - 1u);
    unsigned expo = (code >> f.mbits) & ((1u << f.ebits) - 1u);
    double q = (0u == expo) ? ldexp((double)mant, f.emin - f.mbits)
                            : ldexp((double)((1u << f.mbits) + mant), (int)expo - 1 + f.emin - f.mbits);
    return ((code >> (f.ebits + f.mbits)) & 1u) ? -q : q;
}

/* One thread per block: blocks are numbered row + blk * nrows */
#define MX_BLOCK_OF_THREAD                                              \
    const int nblk = (ncols + HICMA_MX_BLOCK - 1) / HICMA_MX_BLOCK;     \
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;   \
    if( tid >= (size_t)nrows * nblk ) return;                           \
    const int row = (int)(tid % nrows);                                 \
    const int blk = (int)(tid / nrows);                                 \
    const int col0 = blk * HICMA_MX_BLOCK;                              \
    const int col1 = (col0 + HICMA_MX_BLOCK < ncols) ? col0 + HICMA_MX_BLOCK : ncols

static unsigned mx_grid(int nrows, int ncols)
{
    size_t nblk = (size_t)((ncols + HICMA_MX_BLOCK - 1) / HICMA_MX_BLOCK);
    return (unsigned)(((size_t)nrows * nblk + HICMA_MX_THREADS - 1) / HICMA_MX_THREADS);
}

__global__ void mx_quantize_kernel( mx_fmt f, int elem_size, int nrows, int ncols,
        const void *S, int lds, float *T, int ldt )
{
    MX_BLOCK_OF_THREAD;
    const int se = mx_scale_exp(mx_block_amax(S, elem_size, lds, row, col0, col1), f);
    for( int j = col0; j < col1; j++ ) {
        double x = mx_load(S, elem_size, (size_t)j * lds + row);
        double q = ldexp(mx_round(ldexp(fabs(x), -se), f), se);
        T[(size_t)j * ldt + row] = (float)(x < 0.0 ? -q : q);
    }
}

__global__ void mx_encode_kernel( mx_fmt f, int elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales )
{
    MX_BLOCK_OF_THREAD;
    const int se = mx_scale_exp(mx_block_amax(S, elem_size, lds, row, col0, col1), f);
    scales[(size_t)row * (ldk / HICMA_MX_BLOCK) + blk] = (uint8_t)(se + 127);
    for( int j = col0; j < col0 + HICMA_MX_BLOCK; j++ ) {
        unsigned code = 0u;
        if( j < ncols ) {
            double x = mx_load(S, elem_size, (size_t)j * lds + row);
            code = mx_code(mx_round(ldexp(fabs(x), -se), f), f);
            if( x < 0.0 ) code |= 1u << (f.ebits + f.mbits);
        }
        codes[(size_t)row * ldk + j] = (uint8_t)code;
    }
}

/* One thread per block of 32, padding included: blocks are numbered
 * row + blk * nrows, blk < ldk / 32. The 32 codes of a block are a whole
 * number of bytes in every format, so no two threads write the same byte. */
__global__ void mx_encode_native_kernel( mx_fmt f, int elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales )
{
    const int nblk = ldk / HICMA_MX_BLOCK;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if( tid >= (size_t)nrows * nblk ) return;
    const int row = (int)(tid % nrows);
    const int blk = (int)(tid / nrows);
    const int col0 = blk * HICMA_MX_BLOCK;
    const int col1 = (col0 + HICMA_MX_BLOCK < ncols) ? col0 + HICMA_MX_BLOCK : ncols;
    const int bits = f.ebits + f.mbits + 1;

    const int se = (col0 < ncols) ? mx_scale_exp(mx_block_amax(S, elem_size, lds, row, col0, col1), f) : 0;
    scales[ ((size_t)(blk / 4) + (size_t)(row / 128) * (nblk / 4)) * 512
            + (row % 32) * 16 + ((row % 128) / 32) * 4 + blk % 4 ] = (uint8_t)(se + 127);

    uint8_t *p = codes + (size_t)row * (ldk / 8 * bits) + (size_t)blk * (HICMA_MX_BLOCK / 8 * bits);
    unsigned acc = 0u;
    int nacc = 0;
    for( int j = col0; j < col0 + HICMA_MX_BLOCK; j++ ) {
        unsigned code = 0u;
        if( j < ncols ) {
            double x = mx_load(S, elem_size, (size_t)j * lds + row);
            code = mx_code(mx_round(ldexp(fabs(x), -se), f), f);
            if( x < 0.0 ) code |= 1u << (f.ebits + f.mbits);
        }
        acc |= code << nacc;
        nacc += bits;
        while( nacc >= 8 ) {
            *p++ = (uint8_t)(acc & 0xffu);
            acc >>= 8;
            nacc -= 8;
        }
    }
}

__global__ void mx_decode_kernel( mx_fmt f, int nrows, int ncols,
        const uint8_t *codes, int ldk, const uint8_t *scales, float *T, int ldt )
{
    MX_BLOCK_OF_THREAD;
    const int se = (int)scales[(size_t)row * (ldk / HICMA_MX_BLOCK) + blk] - 127;
    for( int j = col0; j < col1; j++ ) {
        T[(size_t)j * ldt + row] = (float)ldexp(mx_value(codes[(size_t)row * ldk + j], f), se);
    }
}

struct mx_fmt_all {
    mx_fmt f[HICMA_MX_NB_FORMATS];
};

__global__ void mx_scan_kernel( mx_fmt_all all, int elem_size, int nrows, int ncols,
        const void *S, int lds, double *stats )
{
    MX_BLOCK_OF_THREAD;
    const double amax = mx_block_amax(S, elem_size, lds, row, col0, col1);
    if( !(amax > 0.0) ) return;

    double sumsq = 0.0;
    double lost[HICMA_MX_NB_FORMATS];
    int se[HICMA_MX_NB_FORMATS];
    for( int k = 1; k < HICMA_MX_NB_FORMATS; k++ ) {
        lost[k] = 0.0;
        se[k] = mx_scale_exp(amax, all.f[k]);
    }
    for( int j = col0; j < col1; j++ ) {
        const double a = fabs(mx_load(S, elem_size, (size_t)j * lds + row));
        sumsq += a * a;
        for( int k = 1; k < HICMA_MX_NB_FORMATS; k++ ) {
            const mx_fmt &f = all.f[k];
            const double y = ldexp(a, -se[k]);
            double e = 0.0;
            if( y > f.fmax ) {
                /* Saturation */
                e = ldexp(y - f.fmax, se[k]);
            } else if( y < ldexp(1.0, f.emin) ) {
                /* Gradual underflow: at most half the spacing of the subnormals */
                const double g = ldexp(f.u, f.emin + se[k]);
                e = a < g ? a : g;
            }
            lost[k] += e * e;
        }
    }
    atomicAdd(&stats[HICMA_MX_STAT_SUMSQ], sumsq);
    for( int k = 1; k < HICMA_MX_NB_FORMATS; k++ ) {
        if( lost[k] > 0.0 ) atomicAdd(&stats[k], lost[k]);
    }
}

extern "C" {

void hicma_mx_set_scale_rule( int rule )
{
    if( HICMA_MX_SCALE_OCP != rule && HICMA_MX_SCALE_NOSAT != rule ) {
        fprintf(stderr, "MX: scale rule %d is not valid\n", rule);
        exit(1);
    }
    mx_scale_rule = rule;
}

void hicma_mx_quantize_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, float *T, int ldt, cudaStream_t stream )
{
    mx_check_elem_size(src_elem_size);
    if( nrows <= 0 || ncols <= 0 ) return;
    mx_quantize_kernel<<<mx_grid(nrows, ncols), HICMA_MX_THREADS, 0, stream>>>(
            mx_fmt_of(format), src_elem_size, nrows, ncols, S, lds, T, ldt);
}

void hicma_mx_encode_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales,
        cudaStream_t stream )
{
    mx_check_elem_size(src_elem_size);
    if( ldk < hicma_mx_ld(ncols) || 0 != ldk % HICMA_MX_BLOCK ) {
        fprintf(stderr, "MX: ldk %d is not a multiple of %d of at least %d\n",
                ldk, HICMA_MX_BLOCK, hicma_mx_ld(ncols));
        exit(1);
    }
    if( nrows <= 0 || ncols <= 0 ) return;
    mx_encode_kernel<<<mx_grid(nrows, ncols), HICMA_MX_THREADS, 0, stream>>>(
            mx_fmt_of(format), src_elem_size, nrows, ncols, S, lds, codes, ldk, scales);
}

void hicma_mx_encode_native_GPU( int format, int src_elem_size, int nrows, int ncols,
        const void *S, int lds, uint8_t *codes, int ldk, uint8_t *scales,
        cudaStream_t stream )
{
    mx_check_elem_size(src_elem_size);
    if( ldk < ncols || 0 != ldk % 128 ) {
        fprintf(stderr, "MX: native ldk %d is not a multiple of 128 of at least %d\n", ldk, ncols);
        exit(1);
    }
    if( nrows <= 0 || ncols <= 0 ) return;
    const size_t nthreads = (size_t)nrows * (ldk / HICMA_MX_BLOCK);
    mx_encode_native_kernel<<<(unsigned)((nthreads + HICMA_MX_THREADS - 1) / HICMA_MX_THREADS), HICMA_MX_THREADS, 0, stream>>>(
            mx_fmt_of(format), src_elem_size, nrows, ncols, S, lds, codes, ldk, scales);
}

void hicma_mx_decode_GPU( int format, int nrows, int ncols,
        const uint8_t *codes, int ldk, const uint8_t *scales,
        float *T, int ldt, cudaStream_t stream )
{
    if( nrows <= 0 || ncols <= 0 ) return;
    mx_decode_kernel<<<mx_grid(nrows, ncols), HICMA_MX_THREADS, 0, stream>>>(
            mx_fmt_of(format), nrows, ncols, codes, ldk, scales, T, ldt);
}

void hicma_mx_scan_GPU( int src_elem_size, int nrows, int ncols,
        const void *S, int lds, double *stats, cudaStream_t stream )
{
    mx_check_elem_size(src_elem_size);
    cudaMemsetAsync(stats, 0, HICMA_MX_NB_STATS * sizeof(double), stream);
    if( nrows <= 0 || ncols <= 0 ) return;
    mx_fmt_all all;
    all.f[0] = mx_fmt{ 0, 0, 0, 0, 0.0, 0.0, 0 };
    for( int k = 1; k < HICMA_MX_NB_FORMATS; k++ ) all.f[k] = mx_fmt_of(k);
    mx_scan_kernel<<<mx_grid(nrows, ncols), HICMA_MX_THREADS, 0, stream>>>(
            all, src_elem_size, nrows, ncols, S, lds, stats);
}

} /* extern "C" */
