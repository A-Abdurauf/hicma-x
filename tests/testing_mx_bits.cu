/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 */

/**
 * @file testing_mx_bits.cu
 * @brief The cast to the MX formats, shown bit by bit and checked three ways.
 *
 * Casts one row of 64 entries (two blocks of 32) and prints, per entry, the
 * bits of the input and the bits of its MX code, and per block the scale byte
 * and the bytes as they are stored for the GEMM. Every code is checked
 * against:
 *  - the reference encoder hicma_mx_encode_GPU (one code per byte), which the
 *    native encoder hicma_mx_encode_native_GPU must match bit for bit;
 *  - the conversion functions of the CUDA toolkit (cuda_fp8.h, cuda_fp6.h,
 *    cuda_fp4.h) applied on the host to the entry divided by its scale: an
 *    implementation of the element formats that is not ours;
 *  - hicma_mx_quantize_GPU, the values the emulation multiplies: the code
 *    times the scale must be that value exactly.
 * Any CUDA GPU; no block-scaled tensor cores needed.
 *
 * Usage: testing_mx_bits [--format F] [--src B] [--scale_rule R] [--seed S]
 *   --format      mxfp8, mxfp6_e2m3, mxfp6_e3m2, mxfp4, mxfp16 or all (default)
 *   --src         bytes of the source entries: 8, 4 (default) or 2
 *   --scale_rule  0 (default, OCP rule) or 1 (no saturation)
 *   --seed        seed of the random entries
 */
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(__has_include) && __has_include(<cuda_fp4.h>) && __has_include(<cuda_fp6.h>)
#include <cuda_fp6.h>
#include <cuda_fp4.h>
#define HAVE_CUDA_FP4_FP6 1
#else
#define HAVE_CUDA_FP4_FP6 0
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include "hicma_parsec_mx.h"

#define CUDA_OK(call) do {                                                  \
        cudaError_t err_ = (call);                                          \
        if( cudaSuccess != err_ ) {                                         \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            exit(2);                                                        \
        }                                                                   \
    } while(0)

static int nb_failed = 0;

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static double urand(void)
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}

/** The n low bits of v, most significant first */
static std::string bits_of(uint64_t v, int n)
{
    std::string s;
    for( int i = n - 1; i >= 0; i-- ) s += ((v >> i) & 1u) ? '1' : '0';
    return s;
}

/** Sign | exponent | mantissa of an entry of the source type */
static std::string source_bits(double x, int elem_size)
{
    if( 8 == elem_size ) {
        uint64_t u; memcpy(&u, &x, 8);
        return bits_of(u >> 63, 1) + "|" + bits_of(u >> 52, 11) + "|" + bits_of(u, 52);
    }
    if( 4 == elem_size ) {
        const float f = (float)x; uint32_t u; memcpy(&u, &f, 4);
        return bits_of(u >> 31, 1) + "|" + bits_of(u >> 23, 8) + "|" + bits_of(u, 23);
    }
    const __half h = __float2half((float)x); uint16_t u; memcpy(&u, &h, 2);
    return bits_of(u >> 15, 1) + "|" + bits_of(u >> 10, 5) + "|" + bits_of(u, 10);
}

/** x as the source type holds it */
static double as_source(double x, int elem_size)
{
    if( 8 == elem_size ) return x;
    if( 4 == elem_size ) return (double)(float)x;
    return (double)__half2float(__float2half((float)x));
}

/** Value of a code of the element format, without the scale */
static double code_value(unsigned code, const hicma_mx_format_params_t &p)
{
    const unsigned mant = code & ((1u << p.mbits) - 1u);
    const unsigned expo = (code >> p.mbits) & ((1u << p.ebits) - 1u);
    const double q = (0u == expo) ? ldexp((double)mant, p.emin - p.mbits)
                                  : ldexp((double)((1u << p.mbits) + mant), (int)expo - 1 + p.emin - p.mbits);
    return ((code >> (p.ebits + p.mbits)) & 1u) ? -q : q;
}

/** The code the CUDA toolkit gives for y in the element format, or -1 without the header */
static int toolkit_code(int format, double y)
{
    switch( format ) {
    case HICMA_MX_FP8_E4M3:      return (int)__nv_cvt_double_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
#if HAVE_CUDA_FP4_FP6
    case HICMA_MX_FP6_E2M3: return (int)__nv_cvt_double_to_fp6(y, __NV_E2M3, cudaRoundNearest) & 0x3f;
    case HICMA_MX_FP6_E3M2: return (int)__nv_cvt_double_to_fp6(y, __NV_E3M2, cudaRoundNearest) & 0x3f;
    case HICMA_MX_FP4_E2M1: return (int)__nv_cvt_double_to_fp4(y, __NV_E2M1, cudaRoundNearest) & 0x0f;
#endif
    case HICMA_MX_FP16: {
        /* binary16 rounds above 65520 to infinity: the format saturates at 65504 */
        const __half h = __double2half(y > 65504.0 ? 65504.0 : (y < -65504.0 ? -65504.0 : y));
        uint16_t u; memcpy(&u, &h, 2);
        return (int)u;
    }
    default:                return -1;
    }
}

/**
 * One row of two blocks. Block 0 holds the cases of the cast: the largest
 * entry above fmax times the OCP scale (it saturates under that rule), fmax
 * itself, zeros, ties of the 3-bit mantissas, entries in the subnormals of the
 * formats and below them. Block 1 is random, eleven binades lower.
 */
static std::vector<double> row_of_cases(int ncols)
{
    static const double cases[] = {
        15.5, -15.5, 14.0, 0.0, -0.0, 1.0, -1.0, 1.0625, 1.1875, 1.03,
        3.14159265358979, -2.71828182845905, 0.1, 1.0e-3, 1.0e-4, 1.0e-6, -1.0e-6, 8.0, 12.0, -6.5 };
    std::vector<double> X(ncols);
    const int ncases = (int)(sizeof(cases) / sizeof(cases[0]));
    for( int j = 0; j < ncols; j++ ) {
        if( j < ncases ) X[j] = cases[j];
        else if( j < HICMA_MX_BLOCK ) X[j] = (urand() - 0.5) * 2.0 * ldexp(1.0, 3 - (int)(urand() * 6.0));
        else X[j] = (urand() - 0.5) * 2.0 * ldexp(1.0, -8 - (int)(urand() * 4.0));
    }
    return X;
}

static void show(cudaStream_t stream, int format, int elem_size, int rule)
{
    const hicma_mx_format_params_t &p = hicma_mx_formats[format];
    const int nrows = 1, ncols = 2 * HICMA_MX_BLOCK;
    const int bits = hicma_mx_elem_bits(format);
    const int ld32 = hicma_mx_ld(ncols), ldk = hicma_mx_native_ld(ncols);
    const int nb32 = ld32 / HICMA_MX_BLOCK, nblk = ldk / HICMA_MX_BLOCK;
    const size_t nc_bytes = hicma_mx_native_code_bytes(format, nrows, ldk), ns_bytes = hicma_mx_native_scale_bytes(nrows, ldk);

    /* The row, in the source type on the device */
    std::vector<double> X = row_of_cases(ncols);
    for( double &x : X ) x = as_source(x, elem_size);
    void *dX; CUDA_OK(cudaMalloc(&dX, (size_t)ncols * elem_size));
    if( 8 == elem_size ) {
        CUDA_OK(cudaMemcpy(dX, X.data(), (size_t)ncols * 8, cudaMemcpyHostToDevice));
    } else if( 4 == elem_size ) {
        std::vector<float> f(X.begin(), X.end());
        CUDA_OK(cudaMemcpy(dX, f.data(), (size_t)ncols * 4, cudaMemcpyHostToDevice));
    } else {
        std::vector<__half> h(ncols);
        for( int j = 0; j < ncols; j++ ) h[j] = __float2half((float)X[j]);
        CUDA_OK(cudaMemcpy(dX, h.data(), (size_t)ncols * 2, cudaMemcpyHostToDevice));
    }

    /* The three casts of the library */
    hicma_mx_set_scale_rule(rule);
    uint8_t *c0, *s0, *c1, *s1; float *dQ;
    CUDA_OK(cudaMalloc((void **)&c0, (size_t)nrows * ld32)); CUDA_OK(cudaMalloc((void **)&s0, (size_t)nrows * nb32));
    CUDA_OK(cudaMalloc((void **)&c1, nc_bytes)); CUDA_OK(cudaMalloc((void **)&s1, ns_bytes));
    CUDA_OK(cudaMalloc((void **)&dQ, (size_t)ncols * sizeof(float)));
    CUDA_OK(cudaMemset(c1, 0xAA, nc_bytes)); CUDA_OK(cudaMemset(s1, 0, ns_bytes));
    /* MXFP16 has one cast, hicma_mx_cast16_GPU: its elements go where the
     * packed codes of the other formats are, its values are the reference */
    const bool wide = bits > 8;
    float *dV = NULL;
    if( wide ) {
        CUDA_OK(cudaMalloc((void **)&dV, (size_t)ncols * sizeof(float)));
        hicma_mx_cast16_GPU(elem_size, nrows, ncols, dX, nrows, dV, nrows, (uint16_t *)c1, nrows, s1, stream);
        CUDA_OK(cudaMemcpyAsync(s0, s1, nb32, cudaMemcpyDeviceToDevice, stream));
    } else {
        hicma_mx_encode_GPU(format, elem_size, nrows, ncols, dX, nrows, c0, ld32, s0, stream);
        hicma_mx_encode_native_GPU(format, elem_size, nrows, ncols, dX, nrows, c1, ldk, s1, stream);
    }
    hicma_mx_quantize_GPU(format, elem_size, nrows, ncols, dX, nrows, dQ, nrows, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> ref(ld32), ref_scale(nb32), packed(nc_bytes), scales(ns_bytes);
    std::vector<float> quant(ncols), image(ncols);
    if( wide ) CUDA_OK(cudaMemcpy(image.data(), dV, (size_t)ncols * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(ref.data(), c0, ref.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(ref_scale.data(), s0, ref_scale.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(packed.data(), c1, packed.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(scales.data(), s1, scales.size(), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(quant.data(), dQ, (size_t)ncols * sizeof(float), cudaMemcpyDeviceToHost));

    const char *src_name = (8 == elem_size) ? "FP64  s|e(11)|m(52)" : (4 == elem_size) ? "FP32  s|e(8)|m(23)" : "FP16  s|e(5)|m(10)";
    printf("\n================================================================================\n");
    printf("Format %s, source %s, scale rule %d (%s)\n", p.name, src_name, rule,
            HICMA_MX_SCALE_OCP == rule ? "OCP: 2^(floor(log2(amax)) - emax)" : "no saturation: the next power of two when amax / scale > fmax");
    printf("  Element: %d bits = sign | %d exponent bits | %d mantissa bits\n", bits, p.ebits, p.mbits);
    printf("    exponent field E > 0: (-1)^s * 2^(E - 1 + (%d)) * 1.m     (normal, up to fmax = %g)\n", p.emin, p.fmax);
    printf("    exponent field E = 0: (-1)^s * 2^(%d) * 0.m                (subnormal)\n", p.emin);
    printf("  Scale: one byte per block of 32 entries, E8M0: X = 2^(byte - 127)\n");
    printf("  An entry x of a block is stored as the element nearest to x / X (ties to even), saturated at fmax.\n");

    int bad_ref = 0, bad_tool = 0, bad_quant = 0, bad_scale = 0, nb_tool = 0, nb_negzero = 0;
    const size_t rowbytes = wide ? (size_t)ncols * 2 : (size_t)ldk / 8 * bits;
    for( int b = 0; b < nb32; b++ ) {
        /* Scale of the block: what the encoders wrote, and the rule recomputed here */
        const size_t soff = ((size_t)(b / 4) + (size_t)(0 / 128) * (nblk / 4)) * 512 + (0 % 32) * 16 + ((0 % 128) / 32) * 4 + b % 4;
        const int se = (int)scales[soff] - 127;
        double amax = 0.0;
        for( int j = b * HICMA_MX_BLOCK; j < (b + 1) * HICMA_MX_BLOCK; j++ ) amax = fmax(amax, fabs(X[j]));
        int e; frexp(amax, &e);
        int se_host = (amax > 0.0) ? e - 1 - p.emax : 0;
        if( HICMA_MX_SCALE_NOSAT == rule && ldexp(amax, -se_host) > p.fmax ) se_host++;
        if( se != se_host || scales[soff] != ref_scale[b] ) bad_scale++;
        printf("\n  Block %d (columns %d to %d): largest magnitude %.9g = %.6g * 2^%d\n", b, b * HICMA_MX_BLOCK, (b + 1) * HICMA_MX_BLOCK - 1,
                amax, ldexp(amax, 1 - e), e - 1);
        printf("    scale exponent %d, scale byte %3d = %s (X = 2^%d = %.9g), at byte %zu of the scale buffer; reference encoder %s, rule recomputed on the host %s\n",
                se, (int)scales[soff], bits_of(scales[soff], 8).c_str(), se, ldexp(1.0, se), soff,
                scales[soff] == ref_scale[b] ? "same" : "DIFFERS", se == se_host ? "same" : "DIFFERS");
        printf("    largest magnitude / X = %.9g against fmax = %g: %s\n", ldexp(amax, -se), p.fmax,
                ldexp(amax, -se) > p.fmax ? "above, the entries above fmax * X saturate" : "no entry saturates");
        printf("    %3s %16s  %-*s %14s  %-*s %-*s %16s %10s  %-9s %-9s %-9s\n", "col", "input", (8 == elem_size) ? 66 : (4 == elem_size) ? 34 : 18, "input bits",
                "input / X", bits + 2, "code", wide ? 6 : 4, "hex", "code * X", "rel. error", "reference", "toolkit", "emulation");
        for( int j = b * HICMA_MX_BLOCK; j < (b + 1) * HICMA_MX_BLOCK; j++ ) {
            /* The code as the GEMM reads it: bits [j * bits, (j + 1) * bits) of the row, least significant first */
            const size_t bit = (size_t)j * bits;
            const uint8_t *q = &packed[bit / 8];
            unsigned code = q[0] >> (bit % 8);
            if( bit % 8 + bits > 8 ) code |= (unsigned)q[1] << (8 - bit % 8);
            code &= (1u << bits) - 1u;
            const double y = ldexp(X[j], -se), value = ldexp(code_value(code, p), se);
            const std::string cb = bits_of(code >> (p.ebits + p.mbits), 1) + "|" + bits_of(code >> p.mbits, p.ebits) + "|" + bits_of(code, p.mbits);

            const bool same_ref = wide ? (float)value == image[j] : code == ref[j];
            const int tool = toolkit_code(format, y);
            /* The toolkit keeps the sign of an exact -0; the encoders write +0 for it */
            const unsigned signbit = 1u << (p.ebits + p.mbits);
            const bool negzero = tool >= 0 && (unsigned)tool == signbit && 0u == code && 0.0 == X[j];
            const bool same_tool = tool < 0 || (unsigned)tool == code || negzero;
            const bool same_quant = (float)value == quant[j];
            if( !same_ref ) bad_ref++;
            if( tool >= 0 ) { nb_tool++; if( !same_tool ) bad_tool++; if( negzero ) nb_negzero++; }
            if( !same_quant ) bad_quant++;

            char err[32] = "";
            if( 0.0 != X[j] ) snprintf(err, sizeof(err), "%.3e", fabs(value - X[j]) / fabs(X[j]));
            printf("    %3d %16.9g  %s %14.9g  %s 0x%0*x %16.9g %10s  %-9s %-9s %-9s\n", j, X[j], source_bits(X[j], elem_size).c_str(), y, cb.c_str(), wide ? 4 : 2, code, value, err,
                    same_ref ? "same" : "DIFFERS", tool < 0 ? "-" : negzero ? "same (-0)" : same_tool ? "same" : "DIFFERS", same_quant ? "same" : "DIFFERS");
        }
        const size_t first = (size_t)b * HICMA_MX_BLOCK * bits / 8, nbytes = (size_t)HICMA_MX_BLOCK * bits / 8;
        printf("    The %zu bytes of the block as stored (bytes %zu to %zu of the row of %zu bytes; column j is bits %d*j to %d*j+%d, least significant first):\n     ",
                nbytes, first, first + nbytes - 1, rowbytes, bits, bits, bits - 1);
        for( size_t k = 0; k < nbytes; k++ ) printf(" %02x", packed[first + k]);
        printf("\n      first bytes in binary:");
        for( size_t k = 0; k < 6 && k < nbytes; k++ ) printf(" %s", bits_of(packed[first + k], 8).c_str());
        printf("\n");
    }
    /* Padding up to a multiple of 128 columns: zero codes */
    size_t bad_pad = 0;
    for( size_t k = (size_t)ncols * bits / 8; k < rowbytes; k++ ) if( 0 != packed[k] ) bad_pad++;

    const bool ok = 0 == bad_ref && 0 == bad_tool && 0 == bad_quant && 0 == bad_scale && 0 == bad_pad;
    printf("\n  %s %s, %d-byte source, rule %d: of %d codes, %d differ from the reference encoder, %d of %d from the CUDA toolkit conversion (%d exact -0 stored as +0), "
            "%d from the emulated value; %d of %d scales differ; %zu padding bytes are not zero\n", ok ? "PASS" : "FAIL", p.name, elem_size, rule,
            ncols, bad_ref, bad_tool, nb_tool, nb_negzero, bad_quant, bad_scale, nb32, bad_pad);
    if( !ok ) nb_failed++;
    cudaFree(dX); cudaFree(c0); cudaFree(s0); cudaFree(c1); cudaFree(s1); cudaFree(dQ); cudaFree(dV);
}

int main(int argc, char **argv)
{
    int format = 0, elem_size = 4, rule = HICMA_MX_SCALE_OCP;
    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--format") && i + 1 < argc ) {
            i++;
            if( 0 != strcmp(argv[i], "all") ) format = hicma_mx_format_from_name(argv[i]);
        } else if( 0 == strcmp(argv[i], "--src") && i + 1 < argc ) {
            elem_size = atoi(argv[++i]);
        } else if( 0 == strcmp(argv[i], "--scale_rule") && i + 1 < argc ) {
            rule = atoi(argv[++i]);
        } else if( 0 == strcmp(argv[i], "--seed") && i + 1 < argc ) {
            rng_state ^= strtoull(argv[++i], NULL, 0) * 0xD1342543DE82EF95ull;
        } else {
            fprintf(stderr, "Usage: %s [--format mxfp8|mxfp6_e2m3|mxfp6_e3m2|mxfp4|all] [--src 8|4|2] [--scale_rule 0|1] [--seed S]\n", argv[0]);
            return 2;
        }
    }
    if( format < 0 || format >= HICMA_MX_NB_FORMATS || (8 != elem_size && 4 != elem_size && 2 != elem_size)
            || (HICMA_MX_SCALE_OCP != rule && HICMA_MX_SCALE_NOSAT != rule) ) {
        fprintf(stderr, "Unknown format, source size or scale rule\n");
        return 2;
    }
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));
    printf("The cast to the MX formats, bit by bit. Columns of each table:\n"
           "  input, input bits   the entry as the source type holds it, sign | exponent | mantissa\n"
           "  input / X           the entry over the scale of its block, the number the element format rounds\n"
           "  code, hex           the element written, sign | exponent | mantissa\n"
           "  code * X            the value the GEMM uses, and its relative error against the input\n"
           "  reference           hicma_mx_encode_native_GPU (packed, what the GEMM reads) against hicma_mx_encode_GPU;\n"
           "                      for mxfp16, the values hicma_mx_cast16_GPU gives the TF32 GEMM against code * X\n"
           "  toolkit             the code against __nv_cvt_double_to_fp8/fp6/fp4 (__double2half for mxfp16) of the CUDA toolkit applied to input / X on the host%s\n"
           "  emulation           code * X against hicma_mx_quantize_GPU, the value the emulated GEMM multiplies\n",
           HAVE_CUDA_FP4_FP6 ? "" : " (FP8 only: this toolkit has no cuda_fp4.h and cuda_fp6.h)");
    const uint64_t seed = rng_state;
    for( int f = 1; f < HICMA_MX_NVFP4; f++ ) {   /* The formats with blocks of 32; nvfp4: testing_mx_native */
        if( 0 != format && f != format ) continue;
        rng_state = seed;   /* The same row for every format */
        show(stream, f, elem_size, rule);
    }
    CUDA_OK(cudaStreamDestroy(stream));
    printf("\n%s: %d failed\n", nb_failed ? "FAILED" : "ALL PASSED", nb_failed);
    return nb_failed ? 1 : 0;
}
