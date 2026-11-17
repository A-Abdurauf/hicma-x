/**
 * @copyright (c) 2026     King Abdullah University of Science and Technology (KAUST).
 *                         All rights reserved.
 *
 * @file hicma_parsec_mx_cutlass.cu
 * @brief CUTLASS SM100 block-scaled GEMMs for the OCP MX formats (Blackwell).
 *
 * Built only with HICMA_PARSEC_MX_CUTLASS, for sm_100a and C++17, against the
 * CUTLASS headers of CUTLASS_ROOT. See hicma_parsec_mx.h for the layout of the
 * operands and hicma_parsec_mx_gemm.cu for the caller.
 */
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/float_subbyte.h"
#include "cutlass/float8.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"

#include <cuda_runtime_api.h>
#include <cstdio>
#include "hicma_parsec_mx.h"

#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#error "hicma_parsec_mx_cutlass.cu needs a CUDA toolkit and a CUTLASS with SM100 support"
#endif

using namespace cute;

namespace {

/**
 * A block-scaled GEMM of one element type:
 *   D(M x N, row major) = alpha * A(M x K, row major) * B(K x N, column major) + beta * D,
 * A and B contiguous along K, FP32 accumulation and output. MMA tiles and
 * alignments are those of the CUTLASS SM100 block-scaled kernels: alignment
 * 16 elements for 8 bits, 128 for 6 and 4 bits, K tile 256 for 4 bits.
 */
template <class Elem, int Align, int TileK>
struct MxKernel {
    using Arch = cutlass::arch::Sm100;
    using Op = cutlass::arch::OpClassBlockScaledTensorOp;
    using Tile = Shape<_128, _128, Int<TileK>>;
    using Cluster = Shape<_1, _1, _1>;
    using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
        float, float,
        float, cutlass::layout::RowMajor, 4,
        float, cutlass::layout::RowMajor, 4,
        cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        Arch, Op,
        Elem, cutlass::layout::RowMajor, Align,
        Elem, cutlass::layout::ColumnMajor, Align,
        float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
        cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int,int,int,int>, Mainloop, Epilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

using Kernel_fp8_e4m3 = MxKernel<cutlass::mx_float8_t<cutlass::float_e4m3_t>, 16, 128>;
using Kernel_fp6_e2m3 = MxKernel<cutlass::mx_float6_t<cutlass::float_e2m3_t>, 128, 128>;
using Kernel_fp6_e3m2 = MxKernel<cutlass::mx_float6_t<cutlass::float_e3m2_t>, 128, 128>;
using Kernel_fp4_e2m1 = MxKernel<cutlass::mx_float4_t<cutlass::float_e2m1_t>, 128, 256>;

template <class K>
int mx_run( int M, int N, int Kd, float alpha,
        const void *A, const void *SFA, const void *B, const void *SFB,
        float beta, float *D, int ldd, void **ws, size_t *wsz, cudaStream_t stream )
{
    using Gemm = typename K::Gemm;
    using Mainloop = typename Gemm::GemmKernel::CollectiveMainloop;
    using BlkCfg = typename Mainloop::Sm1xxBlkScaledConfig;

    /* Rows of A and columns of B are Kd elements, packed */
    typename Gemm::GemmKernel::StrideA sA{};
    get<0>(sA) = Kd; get<2>(sA) = (int64_t)Kd * M;
    typename Gemm::GemmKernel::StrideB sB{};
    get<0>(sB) = Kd; get<2>(sB) = (int64_t)Kd * N;
    typename Gemm::GemmKernel::StrideC sD{};
    get<0>(sD) = ldd; get<2>(sD) = (int64_t)ldd * M;

    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm, {M, N, Kd, 1},
        { static_cast<const typename Mainloop::ElementA *>(A), sA,
          static_cast<const typename Mainloop::ElementB *>(B), sB,
          static_cast<const typename Mainloop::ElementSF *>(SFA), BlkCfg::tile_atom_to_shape_SFA(make_shape(M, N, Kd, 1)),
          static_cast<const typename Mainloop::ElementSF *>(SFB), BlkCfg::tile_atom_to_shape_SFB(make_shape(M, N, Kd, 1)) },
        { {alpha, beta}, D, sD, D, sD } };

    Gemm gemm;
    if( cutlass::Status::kSuccess != gemm.can_implement(args) ) {
        fprintf(stderr, "MX CUTLASS GEMM: %d x %d x %d with leading dimension %d of C cannot be implemented\n", M, N, Kd, ldd);
        return -1;
    }
    const size_t needed = Gemm::get_workspace_size(args);
    if( needed > *wsz ) {
        /* The stream may still use the old workspace */
        cudaStreamSynchronize(stream);
        cudaFree(*ws);
        *ws = NULL; *wsz = 0;
        if( cudaSuccess != cudaMalloc(ws, needed) ) {
            fprintf(stderr, "MX CUTLASS GEMM: cannot allocate a workspace of %zu bytes\n", needed);
            return -1;
        }
        *wsz = needed;
    }
    if( cutlass::Status::kSuccess != gemm.initialize(args, *ws, stream)
            || cutlass::Status::kSuccess != gemm.run(stream) ) {
        fprintf(stderr, "MX CUTLASS GEMM: %d x %d x %d failed\n", M, N, Kd);
        return -1;
    }
    return 0;
}

} /* namespace */

extern "C"
int hicma_mx_cutlass_gemm( int format, int M, int N, int Kd, float alpha,
        const void *A, const void *SFA, const void *B, const void *SFB,
        float beta, float *D, int ldd, void **ws, size_t *wsz, cudaStream_t stream )
{
    switch( format ) {
    case HICMA_MX_FP8_E4M3: return mx_run<Kernel_fp8_e4m3>(M, N, Kd, alpha, A, SFA, B, SFB, beta, D, ldd, ws, wsz, stream);
    case HICMA_MX_FP6_E2M3: return mx_run<Kernel_fp6_e2m3>(M, N, Kd, alpha, A, SFA, B, SFB, beta, D, ldd, ws, wsz, stream);
    case HICMA_MX_FP6_E3M2: return mx_run<Kernel_fp6_e3m2>(M, N, Kd, alpha, A, SFA, B, SFB, beta, D, ldd, ws, wsz, stream);
    case HICMA_MX_FP4_E2M1: return mx_run<Kernel_fp4_e2m1>(M, N, Kd, alpha, A, SFA, B, SFB, beta, D, ldd, ws, wsz, stream);
    }
    fprintf(stderr, "MX CUTLASS GEMM: format %d is not valid\n", format);
    return -1;
}
