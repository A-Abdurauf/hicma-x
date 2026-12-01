# Writes outline.json (for accl_deck.py build) and gains_online.txt / gains_offline.txt (the tables drawn by draw.py). Every number comes from data.py.
# Only runs at the full GPU clock (1,965 MHz, 29 November to the early morning of 30 November) are on the slides.
import json, os, re
from data import ONE, ONE_ERR, FOUR3D, FOUR2D, CACHE, PERGEMM, TILE, TILE_ERR, G8, g8, WS, WS_DP, PEAK, G8v, DROP, UNS, K32
HERE = os.path.dirname(os.path.abspath(__file__))
def rng(t, a, b):
    r = [v[a] / v[b] for v in t.values() if v.get(a) and v.get(b)]
    return f"{min(r):.2f} to {max(r):.2f}"
def e(s):                                             # 8.08e-06 -> 8.1e-6
    m, x = f"{float(s):.1e}".split("e"); return f"{m}e{int(x)}"
# MXFP8 errors the results page leaves blank, from other tables of the same builds at N = 40,960:
MXE = {("1e-2", "OFFLINE"): "6.340920e-05",           # CAST_experiments.txt, section 10 (k8_40960_2048_1.0e-2_offline_d1_mx_c00)
       ("1e-4", "ONLINE"): "3.225229e-06"}            # PR15 tables and G8 (k8_40960_2048_1.0e-4_online)
for mode in ("ONLINE", "OFFLINE"):
    rows = []
    for a in ("1e-2", "1e-4", "1e-6"):
        v, er = ONE[(a, mode)], ONE_ERR[(a, mode)]
        rows.append(f"{a}|none|{v['up_no']:.1f}|{v['pr_no']:.1f}|+{100 * (v['pr_no'] / v['up_no'] - 1):.0f}%|{e(er['no'])}")
        rows.append(f"{a}|FP8 per tile|{v['up_fp8']:.1f}|{v['pr_fp8']:.1f}|+{100 * (v['pr_fp8'] / v['up_fp8'] - 1):.0f}%|{e(er['fp8'])}")
        rows.append(f"{a}|MXFP8|–|{v['pr_mx']:.1f}|+{100 * (v['pr_mx'] / v['up_fp8'] - 1):.0f}% *|{e(er['mx'] or MXE[(a, mode)])}")
    open(f"{HERE}/gains_{mode.lower()}.txt", "w").write("\n".join(rows) + "\n")

o12 = ONE[("1e-2", "ONLINE")]
c = ("1e-2", "OFFLINE")
c00, c11 = CACHE["no_c00"][c], CACHE["mx_c11"][c]
m4 = FOUR2D[("1e-4", "ONLINE")]
pr8, pr4, up8 = g8("online", "g8_n2_no"), g8("online", "g4_n1_no"), g8("online", "g8_n2_mainno")
runs8 = G8["k8_286720_2048_1.0e-4_online_g8_n2_no"]
off = g8("offline", "g8_n2_no") / g8("offline", "g4_n1_no")
Q4 = "k8_405504_2048_1.0e-4_online_"
mx405, no405, copy405, up405, upf405 = G8v(Q4 + "g8f_pr_mx"), G8v(Q4 + "g8f_pr_no"), G8v(Q4 + "g8f_no_c01"), G8v(Q4 + "g8f_main_no_b"), G8v(Q4 + "g8f_main_fp8")
def ws(g, n, c): return WS[(g, n, c)]
W1, W4, W8 = 147456, 262144, 405504
def e8(acc, mode, tag): return G8v(f"k8_286720_2048_{acc}_{mode}_{tag}")
ks, kb = K32["cublasSgemm as it is"], K32["FP32 emulated by 3 x BF16"]; k4 = K32["cublasSgemm, 4 chunks along k"]
d2 = {v: DROP[(143360, "1e-2", "ONLINE", v)][0] for v in ("no", "mxfp8", "mxfp4", "nvfp4")}
er = lambda a, m, v: DROP[(40960, a, m, v)][1]
uval = [(UNS[(a, m, "pr")][0] / UNS[(a, m, "up")][0]) for (a, m, w) in UNS if w == "pr" and UNS[(a, m, "pr")][1] == "0" and (a, m, "up") in UNS]
TAB = "Tflop/s at N = 143,360 on the 2D Matern matrix, one GPU, same batch as Figure 1. The relative error is that of the same options at N = 40,960; it has the same digits for upstream and for the pull request on unchanged options. Upstream has no MXFP8: the gain of the MXFP8 rows is against upstream's FP8 per tile. The gain is the casts: the kernels of FP16 and FP8 per tile are the same in both builds."
T = "HiCMA-X on GB200: throughput"
S = [
 dict(layout="Title", title="Throughput on GB200", subtitle="HiCMA-X mixed-precision Cholesky on one, four and eight GPUs", presenter="Abdurauf Abdurakhmanov", event="30 November 2026"),
 dict(layout="Section", title="Setup"),
 dict(layout="Title and content", title="What the throughput runs cover", topic="Scope",
      bullets=["Tile Cholesky in HiCMA-X on GB200 nodes", ["4 Blackwell GPUs and 144 cores per node"], "3D squared exponential and 2D Matérn (1, 0.1, 0.5)",
               "N = 143,360 on one GPU; 286,720 on four and eight", "Requested accuracy 1e-2 to 1e-9, OFFLINE and ONLINE", "Upstream main, pull request 15, experiment patches"],
      notes="Tile 2,048 everywhere unless said. Precision per GEMM: FP64, FP32, FP16 and a low tier below FP16 (FP8 scaled per tile, MXFP8, NVFP4). OFFLINE: precisions decided before the factorization (kind 8). ONLINE: decided per GEMM at run time (kind 10). Upstream main is 6e987e3; pull request 15 is mx-native-clean (4f37fa8 and two follow-up commits that do not change the numerics). Experiment patches (copies kept per tile, the PaRSEC patch for two nodes) are in neither. Throughput is the Tflop/s the factorization prints; the relative error is measured at N = 40,960 or 57,344, because the check costs O(N^3) on the CPU. All runs on the slides were made on 29 and 30 November with the GPUs at their full clock."),
 dict(layout="Section", title="One GPU"),
 dict(layout="Figure", title="Pull request against upstream on one GPU", topic="Pull request", image="fig1_onegpu.png",
      caption=f"**Figure 1**  Pull request over upstream: {rng(ONE, 'pr_no', 'up_no')} without a low tier, {rng(ONE, 'pr_fp8', 'up_fp8')} with FP8 per tile.",
      notes="One batch on gb200-016, four runs at once, one per GPU with 36 cores each. Twelve runs repeated after the batch agree within 1.6 percent. The gain is largest at loose accuracy, where FP16 and low-tier GEMMs dominate and every one of them casts both operands; at 1e-6 and tighter the FP32 and FP64 GEMMs set the time and the builds are within 3 percent OFFLINE. Upstream has no MXFP8 or NVFP4: in those panels its line is its FP8 per tile."),
 dict(layout="Title only", title="ONLINE: Tflop/s against upstream, with the relative error", topic="Upstream", notes=TAB),
 dict(layout="Title only", title="OFFLINE: Tflop/s against upstream, with the relative error", topic="Upstream", notes=TAB),
 dict(layout="Key result", topic="FP8 per tile", figure=f"{o12['pr_fp8'] / o12['up_fp8']:.1f}×", statement=f"over upstream with FP8 per tile at 1e-2 ONLINE: {o12['up_fp8']:.0f} to {o12['pr_fp8']:.0f} Tflop/s",
      caption=f"N = 143,360, 2D Matérn, one GPU. Relative error {ONE_ERR[('1e-2', 'ONLINE')]['fp8']} for both builds (N = 40,960). With MXFP8: {o12['pr_mx']:.0f} Tflop/s. Without a low tier: {o12['up_no']:.0f} to {o12['pr_no']:.0f}.",
      notes="Upstream's FP8 cast runs one thread per entry; with several PaRSEC streams on the GPU it is the slowest cast. The pull request casts 4 rows per thread with 16-byte loads. Same bits, checked by tests/testing_fp8_cast."),
 dict(layout="Figure", title="Unscaled FP8: pull request against upstream", topic="Unscaled FP8", image="fig11_unscaled.png",
      caption=f"**Figure 0**  The faster cast serves unscaled FP8 too: {min(uval):.2f} to {max(uval):.2f} times upstream where the factorization stays positive definite.",
      notes="Unscaled FP8 is --fp8_scaling 0, the FP8 of the paper; it uses the same cast kernel as FP8 scaled per tile without the scale. At 1e-2 and 1e-3 (both modes) and at 1e-4 ONLINE both builds lose positive definiteness with it, so those cases are left out; there the pull request is up to 1.75 times faster. One upstream run (1e-6 OFFLINE) failed at start-up."),
 dict(layout="Title and content", title="The low tiers are level with FP16, not ahead", topic="Low tiers",
      bullets=[f"MXFP8 over FP16 alone: {rng(ONE, 'pr_mx', 'pr_no')}", f"MXFP8 over FP8 per tile: {rng(ONE, 'pr_mx', 'pr_fp8')}", f"NVFP4 over FP16 alone: {rng(ONE, 'pr_nv', 'pr_no')}",
               "Each low-tier GEMM first encodes both operands", "On four and eight GPUs MXFP8 is level with FP16 too"],
      notes="Ratios over the 16 cases of Figure 1 (pull request 15). The low-tier kernel is faster than the FP16 one, but the two encodes in front of it cost more than it saves; NVFP4 is the slower of the two because its encode reads the tile twice (FP8 block scales). MXFP8 over FP8 per tile gains ONLINE at 1e-2 to 1e-4. On eight GPUs at 1e-4 ONLINE: MXFP8 1,168 against 1,176 Tflop/s without a low tier."),
 dict(layout="Figure", title="MXFP4 as a drop-in for MXFP8", topic="MXFP4", image="fig10_mxfp4.png",
      caption=f"**Figure 0**  1e-2 ONLINE: FP16 alone {d2['no']:.0f}, MXFP8 {d2['mxfp8']:.0f}, MXFP4 {d2['mxfp4']:.0f}, NVFP4 {d2['nvfp4']:.0f} Tflop/s. Relative error (N = 40,960): {er('1e-2', 'ONLINE', 'mxfp8'):.1e} and {er('1e-2', 'ONLINE', 'mxfp4'):.1e}.",
      notes=f"Settings: branch mx-formats, one GPU, cast or encode in every GEMM (no copies), no-saturation scale rule, PaRSEC at 95 percent of the GPU memory, one run each; three repeats of the ONLINE cases at 1e-2 and 1e-4 give 324, 327, 324, 282 and 276, 269, 273, 258 Tflop/s for FP16 alone, MXFP8, MXFP4, NVFP4. MXFP4 equals MXFP8: at tile 2,048 its kernel (CUTLASS) takes 13 microseconds against 11 for MXFP8 (cuBLASLt), and the two encodes about 28 for both; fewer GEMMs qualify for 4 bits (26,856 against 34,126 at 1e-4 ONLINE). Positive definiteness kept in every case on this matrix. Relative errors at N = 40,960, 1e-2 OFFLINE: {er('1e-2', 'OFFLINE', 'mxfp8'):.1e} MXFP8, {er('1e-2', 'OFFLINE', 'mxfp4'):.1e} MXFP4, {er('1e-2', 'OFFLINE', 'nvfp4'):.1e} NVFP4; 1e-4 ONLINE: {er('1e-4', 'ONLINE', 'mxfp8'):.1e}, {er('1e-4', 'ONLINE', 'mxfp4'):.1e}, {er('1e-4', 'ONLINE', 'nvfp4'):.1e}; equal at 1e-6."),
 dict(layout="Figure", title="Casting a tile once, not in every GEMM", topic="Copies", image="fig2_copies.png",
      caption=f"**Figure 2**  Experiment, not in the pull request. Orange: cast in every GEMM. Green: copies kept per tile, with the gain.",
      notes="By default the tiles a GEMM reads are stored in FP32 or FP64, so every FP16 or low-tier GEMM casts both operands. The patch keeps, per tile and per GPU, the FP16 copy and the MXFP8 or NVFP4 codes, and reuses them in every GEMM: 20 to 45 times fewer encodes, identical residuals. Left panel: no low tier, FP16 copy kept. Middle and right: MXFP8 or NVFP4 codes and the FP16 copy kept. At 1e-6 and tighter the gain is 0 to 3 percent. Memory is reserved before the factorization; PaRSEC gets 80 percent of the GPU memory instead of 95."),
 dict(layout="Key result", topic="Copies", figure=f"+{100 * (c11 / c00 - 1):.0f}%", statement=f"with MXFP8 codes and FP16 copies kept per tile, 1e-2 OFFLINE: {c00:.0f} to {c11:.0f} Tflop/s",
      caption=f"Against FP16 alone as in the pull request. Against MXFP8 cast in every GEMM ({PERGEMM['mx'][c]:.0f}): +{100 * (c11 / PERGEMM['mx'][c] - 1):.0f}%. Costs GPU memory: 25 GiB of copies for a 39 GiB matrix on one GPU, 252 GiB for 158 GiB on four.",
      notes="Per 2,048 x 2,048 tile: 8 MiB for the FP16 copy, 4.125 MiB for MXFP8 codes and scales, 2.25 MiB for NVFP4, against 16 MiB for the stored FP32 tile. On four GPUs a tile is kept on every GPU that reads it, 2.9 on average. The experiment keeps every copy to the end; a tile of column k is read only by the updates of step k, so freeing after the panel should leave one or two panels alive (about 1.7 GiB per panel at N = 286,720). That is an estimate: eviction is not implemented."),
 dict(layout="Figure", title="Tile size 2,048 is the fastest", topic="Tile size", image="fig7_tile.png",
      caption=f"**Figure 3**  Relative error at N = 40,960, 1e-8, no low tier: {TILE_ERR[('no', '1e-8', 1024)]:.1e}, {TILE_ERR[('no', '1e-8', 2048)]:.1e} and {TILE_ERR[('no', '1e-8', 4096)]:.1e} for tiles 1,024, 2,048 and 4,096.",
      notes=f"Tile 1,024 gives four times as many tiles and eight times as many GEMMs of an eighth of the work: the casts and the task overhead weigh more, and it is 21 to 78 percent slower. Tile 4,096 is 4 to 16 percent slower and less accurate at tight accuracy, the sums of an FP32 GEMM being twice as long: at 1e-6 the relative error at N = 40,960 is {TILE_ERR[('no', '1e-6', 1024)]:.1e}, {TILE_ERR[('no', '1e-6', 2048)]:.1e} and {TILE_ERR[('no', '1e-6', 4096)]:.1e}; at 1e-4 {TILE_ERR[('no', '1e-4', 1024)]:.1e}, {TILE_ERR[('no', '1e-4', 2048)]:.1e} and {TILE_ERR[('no', '1e-4', 4096)]:.1e}. Tile 8,192 was not run because 4,096 did not gain. The same holds with the FP16 copy and with MXFP8 codes kept per tile."),
 dict(layout="Two content", title="What did not raise throughput", topic="Negative results",
      left=dict(subhead="Casts", bullets=["Both operands in one launch: no gain", "Integer-only encoder: 2 times slower", "CUDA's FP8 conversion: 1.3 to 1.7 times slower"]),
      right=dict(subhead="Formats", bullets=["NVFP4 below MXFP8 on one, four and eight GPUs", "MXFP4 level with MXFP8 on one GPU", "A 4-bit kernel does not help: the encodes dominate"]),
      notes="Both operands in one launch or on two streams give nothing once 4 to 8 PaRSEC streams submit. The MXFP8 encoder already has no division; an integer-only one and the cuda_fp8.h conversion give the same bits, slower. MXFP4 (branch mx-formats, CUTLASS kernel, 30 November): 270 to 349 Tflop/s where MXFP8 gives 277 to 348, at 1e-2 and 1e-4 on one GPU; at tile 2,048 its kernel takes 13 microseconds against 11 for MXFP8 through cuBLASLt, and the two encodes about 28."),
 dict(layout="Section", title="Four GPUs"),
 dict(layout="Figure", title="Four GPUs on the 3D squared exponential", topic="3D problem", image="fig4_four3d.png",
      caption=f"**Figure 4**  N = 286,720. Pull request over upstream: {rng(FOUR3D, 'pr_no', 'up_no')} without a low tier, {rng(FOUR3D, 'pr_fp8', 'up_fp8')} with FP8 per tile.",
      notes="140 by 140 tiles, 447,580 GEMMs. One run at a time on a node with all 144 cores; every node first ran the same reference (605 to 612 Tflop/s over six nodes). Relative errors of the same options at N = 40,960: 1.3e-06 to 3.0e-06 at 1e-4, 2.8e-07 to 7.2e-07 at 1e-6, 1.3e-08 to 1.8e-08 at 1e-8."),
 dict(layout="Figure", title="Four GPUs on 2D Matérn, with tile copies", topic="2D Matérn", image="fig5_four2d.png",
      caption=f"**Figure 5**  N = 286,720, 1e-4 ONLINE: upstream {m4['up_no']:.0f}, pull request {m4['pr_no']:.0f}, with the FP16 copy {m4['pr_hp']:.0f}, MXFP8 with both copies {m4['mx_both']:.0f} Tflop/s.",
      notes="Six bars per accuracy: upstream without a low tier and with FP8 per tile, the pull request without a low tier and with MXFP8, and the two experiment variants with copies. The copies help ONLINE at 1e-4 and 1e-6 (plus 3 to 10 percent) and do nothing OFFLINE at 1e-6 and 1e-8, where almost no GEMM runs below FP32."),
 dict(layout="Section", title="Eight GPUs"),
 dict(layout="Key result", mode="dark", topic="Peak", figure=f"{mx405:,.0f}", statement="Tflop/s on eight GB200: pull request 15 with MXFP8, ONLINE at 1e-4, N = 405,504",
      caption=f"2D Matérn, means of two runs. No low tier: {no405:,.0f}. Upstream: {up405:,.0f} without a low tier, {upf405:,.0f} with FP8 per tile. With the FP16 copy kept per tile (experiment): {copy405:,.0f}. Relative error not measured at this size.",
      notes="Two nodes, gb200-001 and gb200-002, one MPI rank with four GPUs and 144 cores each; N = 405,504 is 198 by 198 tiles, the size of the paper's 1 Pflop/s run on eight GH200 nodes (another matrix there). Runs: MXFP8 1,358 and 1,324; no low tier 1,303 and 1,267; FP16 copy 1,361 and 1,378; MXFP8 codes and FP16 copy 1,338 and 1,311 (the 80 GiB of copies per GPU are full at this size). OFFLINE: 861 for the pull request, 810 for upstream. One node cannot hold this size; two nodes used 1,098 GiB of host memory each of 1,704."),
 dict(layout="Figure", title="Four against eight GPUs at N = 286,720", topic="Scaling", image="fig8_eight_acc.png",
      caption=f"**Figure 0**  Eight over four GPUs, pull request without a low tier: {e8('1.0e-4', 'online', 'g8_n2_no') / e8('1.0e-4', 'online', 'g4_n1_no'):.2f}, {e8('1.0e-6', 'online', 'g8g_pr_no') / e8('1.0e-6', 'online', 'g4g_pr_no'):.2f} and {e8('1.0e-8', 'online', 'g8g_pr_no') / e8('1.0e-8', 'online', 'g4g_pr_no'):.2f} ONLINE at 1e-4, 1e-6 and 1e-8; 1.94 to 1.96 OFFLINE.",
      notes="Cast in every GEMM, no copies. Four GPUs split two and two over the nodes gave 799 Tflop/s ONLINE at 1e-4, more than four GPUs in one node (718 and 740): the network is not the limit, one process driving four GPUs is. The pull request is 1.02 to 1.04 times upstream ONLINE and 1.00 to 1.06 OFFLINE on eight GPUs; MXFP8 equals no low tier at 1e-6 and 1e-8. Relative errors of two ranks and one rank have the same digits in 12 of 12 pairs at N = 32,768 to 57,344."),
 dict(layout="Title and content", title="What it took to run on two nodes", topic="Two nodes",
      bullets=["Two ranks with GPUs crashed, for upstream too", ["The MPI here cannot read GPU memory", "PaRSEC still sent a GPU pointer for forwarded tiles"],
               "A 16-line PaRSEC patch sends the host copy", "RoCE through UCX: 9 times faster than TCP", "The patch is not in the pull request"],
      notes="Open MPI 4.1.6 and UCX on the cluster have no CUDA support. With mpi_gpu_aware set to 0 PaRSEC must send from host memory, but the send tasks forward a tile on a flow they only read; its output stays the GPU copy and the communication engine pinned that copy without asking whether it may read it. The patch picks the host mirror of the same version. TRSM and POTRF already write their output back to the host, so no transfer is added. Both builds ran with the patch. TCP against UCX at N = 143,360: 74 against 688 Tflop/s."),
 dict(layout="Section", title="Weak scaling"),
 dict(layout="Figure", title="Weak scaling, as Fig. 9 of the paper", topic="Weak scaling", image="fig9_weak.png",
      caption=f"**Figure 0**  ONLINE at 1e-4 on the largest matrices: {ws(1, W1, '1e-4:online'):.0f}, {ws(4, W4, '1e-4:online'):.0f} and {ws(8, W8, '1e-4:online'):,.0f} Tflop/s on 1, 4 and 8 GPUs; {ws(1, W1, '1e-4:online') / ws(1, W1, 'fp64'):.1f}, {ws(4, W4, '1e-4:online') / ws(4, W4, 'fp64'):.1f} and {ws(8, W8, '1e-4:online') / ws(8, W8, 'fp64'):.1f} times FP64.",
      notes=f"The sizes are those of the paper's figure (Vista, GH200): 32,768 to 147,456 on one GPU, to 262,144 on four, 45,056 to 405,504 on eight. Matrix: 3D squared exponential, tile 2,048, low tier MXFP8, cast in every GEMM, one run each. Peak FP64 is the measured cuBLAS DGEMM rate of one GPU at n = 16,384, {PEAK:.1f} Tflop/s, times the number of GPUs. The FP64 line is a run at requested accuracy 1e-16: every GEMM is in FP64 at N = 40,960 (residual 9.0e-16), but at the large sizes {100 * (1 - min(WS_DP.values())):.0f} percent of them still fall below FP64, which is why the line reaches the peak; a strict FP64-only run is still to do. ONLINE over OFFLINE at the largest sizes: 2.1, 1.8, 1.4 on one GPU; 1.2, 1.8, 1.6 on four; 1.0, 1.6, 1.6 on eight (1e-4, 1e-6, 1e-8)."),
 dict(layout="Section", title="FP32 and FP64 tiers"),
 dict(layout="Figure", title="FP32 on tensor cores: faster, more accurate", topic="FP32 tier", image="fig12_fp32.png",
      caption=f"**Figure 0**  FP32 emulated by 3 x BF16: {ks[0] / kb[0]:.1f} times faster than SGEMM at tile size, error {kb[1]:.1e} against {ks[1]:.1e}.",
      notes=f"cublasSgemm does not use tensor cores and adds the 2,048 products of an entry in one pass; that is why FP32 errors on GB200 are above those of earlier GPUs. Summing in chunks fixes the error and costs time ({k4[0]:.0f} against {ks[0]:.0f} microseconds for 4 chunks). cuBLAS 13 can emulate FP32 with three BF16 pieces per operand on tensor cores (CUBLAS_FP32_EMULATED_BF16X9_MATH): {kb[0]:.0f} microseconds and the error of the 4-chunk sum. First factorization with it (experiment switch, N = 40,960, 1e-8 OFFLINE, 2D Matern): relative error 4.86e-09 against 2.29e-08, 37.7 against 34.5 Tflop/s. The runs at N = 143,360 are queued. cuBLASLt offers one FP32 algorithm here and no split of the sum."),
 dict(layout="Title and content", title="Emulated FP64 (Ozaki scheme): little at tile 2,048", topic="FP64 tier",
      bullets=["cuBLAS 13 has it built in: fixed-point emulation", "No PaRSEC support needed: a switch on the cuBLAS handle", "Tile 2,048: 495 against 495 to 511 µs on one stream", ["362 µs with 8 streams (1.3 times faster)"], "Tile 4,096: 1.5 to 1.8 times faster", "FP64-accurate: error 1e-14 against DGEMM"],
      notes="cublasSetMathMode(handle, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH); with the default strategy cuBLAS does not emulate at 2,048 because it expects no gain, with the eager strategy it does. Measured on one GB200 at the full clock, 30 November. On FP32 operands promoted to FP64 with the mantissa capped at 24 or 32 bits it is slower than SGEMM at this size (605 against 295 microseconds). The factorization runs at 1e-8 with the emulation are queued; a third-party library (GEMMul8, Ozaki scheme II) is ready to try as well."),
 dict(layout="Section", title="Summary"),
 dict(layout="Title and content", title="What the throughput runs show", topic="Findings",
      bullets=["The casts are the gain over upstream", ["Up to 1.42 times without a low tier, 2.14 with FP8 per tile"], "No low tier beats FP16 alone; MXFP4 equals MXFP8", "Copies kept per tile add up to 19% at loose accuracy",
               "FP32 emulated on tensor cores: faster and more accurate", f"Eight GPUs: {mx405 / 1000:.2f} Pflop/s at N = 405,504"],
      notes="On four GPUs the pull request is 1.02 to 1.12 times upstream without a low tier and 1.06 to 1.32 with FP8 per tile; on eight 1.02 ONLINE and 1.06 OFFLINE, and MXFP8 is 1.13 and 1.07 times upstream's FP8 per tile. Relative errors are those of upstream on unchanged options."),
 dict(layout="Title and content", title="Next steps", topic="Next",
      bullets=["Factorizations with the FP32 emulation at N = 143,360", "Propose the PaRSEC fix to its maintainers", "Free the tile copies after their panel", ["From 50 to 80 GiB per GPU to a few GiB (estimate)"],
               "A strict FP64-only line for the weak-scaling figure", "Pull request text: it has run on Blackwell"],
      notes="The pull request is still a draft and its description still says it was not run on Blackwell. Upstream CI on it waits for a maintainer's approval. The copies on eight GPUs were tried after the clock change: about 2 to 3 percent at N = 405,504, with the 80 GiB of copies per GPU full; residuals identical."),
 dict(layout="Closing", title="Questions?", contact=["Abdurauf Abdurakhmanov", ["ACCL, KAUST"]]),
]
# ---- 1 December: accuracy first, then throughput; pull request 15, then the next pull request.
# Base, Tuned and Tuned-MX as redefined on 1 December: Tuned keeps the unscaled FP8 tier of the base, Tuned-MX has MXFP8 in its place.
from data import cfg_t, cfg_e, G4T
def get(layout, topic): return next(sl for sl in S if sl["layout"] == layout and sl.get("topic") == topic)
def sec(t): return dict(layout="Section", title=t)
A4 = ["1e-2", "1e-4", "1e-6", "1e-8"]; MO = ("OFFLINE", "ONLINE")
E = lambda n: (lambda a, m: cfg_e(a, m, n)); TT = lambda n: (lambda a, m: cfg_t(a, m, n))
eb, et, ex = E("base"), E("tuned"), E("tmx"); tb, tp, tt, tx, tx1, tn = TT("base"), TT("pr15"), TT("tuned"), TT("tmx"), TT("tmx_cp1"), TT("nofp8")
fe = lambda v: "fails" if v is None else f"{v:.1e}"
ft = lambda v: "fails" if v is None else f"{v:.0f}"
def ratios(f, g, lo=False):   # range of f/g over the cases where both are valid
    r = [f(a, m) / g(a, m) for a in A4 for m in MO if f(a, m) and g(a, m)]
    return (min(r), max(r))
r_tb, r_xt, r_ebt, r_etx = ratios(tt, tb), ratios(tx, tt), ratios(eb, et), ratios(et, ex)
six = dict(layout="Title and content", title="Six configurations, named for the integration", topic="Configurations",
    bullets=["Offline-base, Online-base: upstream, unscaled FP8", "Offline-Tuned, Online-Tuned: the same tiers, tuned", ["Faster casts, FP32 emulated on tensor cores, FP16 copy kept"],
             "Offline-Tuned-MX, Online-Tuned-MX: MXFP8 replaces FP8", "Accuracy at N = 40,960, throughput at N = 143,360", "2D Matérn, medium correlation, tile 2,048"],
    notes="Base: the OFFLINE or ONLINE flags plus --fp8_scaling 0 on upstream main, the FP8 of the paper. Tuned: --fp8_scaling 0 --gemm_emulation 2 --tile_copies 1 on the branch of the next pull request. Tuned-MX: --mx_format mxfp8 --gemm_emulation 2 --tile_copies 3. Tuned and Tuned-MX run on the branch mx-native-copies, which is pull request 15 plus the two options of the next pull request, with PaRSEC at 80 percent of the GPU memory to leave room for the copies. FP8 scaled per tile and NVFP4 are left out of this story. Tuned without a tier below FP16 was measured too and is kept aside (TUNED_WITHOUT_FP8.md). The full list of flags is in CONFIGURATIONS_FOR_EXAGEOSTAT.md.")
errs = dict(layout="Figure", title="Accuracy first: error of the configurations", topic="Accuracy", image="fig14_configs_err.png",
    caption=f"**Figure 0**  1e-6 ONLINE: base {fe(eb('1e-6', 'ONLINE'))}, Tuned {fe(et('1e-6', 'ONLINE'))}, Tuned-MX {fe(ex('1e-6', 'ONLINE'))}. At 1e-2 only Tuned-MX factorizes.",
    notes="Relative error of the factorization at N = 40,960, OFFLINE and ONLINE. " + " ".join(f"At {a}: base {fe(eb(a, 'OFFLINE'))} and {fe(eb(a, 'ONLINE'))}, Tuned {fe(et(a, 'OFFLINE'))} and {fe(et(a, 'ONLINE'))}, Tuned-MX {fe(ex(a, 'OFFLINE'))} and {fe(ex(a, 'ONLINE'))}." for a in A4)
          + f" Base and Tuned share the unscaled FP8 of the paper: both lose positive definiteness at 1e-2, and where FP8 GEMMs carry the error Tuned has the error of the base. Where they do not, the emulated FP32 GEMM lowers it: Tuned is {r_ebt[0]:.1f} to {r_ebt[1]:.1f} times more accurate than the base. Tuned-MX factorizes at every accuracy and is {r_etx[0]:.1f} to {r_etx[1]:.0f} times more accurate than Tuned. The copies kept per tile do not change the error: same digits in 16 of 16 pairs.")
why = dict(layout="Title and content", title="Why the emulated FP32 GEMM is more accurate", topic="FP32 tier",
    bullets=["cublasSgemm adds the 2,048 products of an entry in one pass", ["One rounding to 24 bits per addition: the error grows with k"], "The emulation splits each operand in three BF16 pieces",
             ["Products of 8-bit pieces are exact; nine GEMMs on tensor cores"], "The partial sums are combined at the end", "Measured: 3.8 times lower error, that of a sum in four chunks"],
    notes="A single-precision number has 24 significant bits. cublasSgemm on this GPU takes the sum of the k = 2,048 products of an entry in one pass, k ascending: its result equals that sum computed on the host bit for bit in every entry. Each addition rounds the running sum to 24 bits, so the error grows with the length of the sum. cuBLAS's emulation (CUBLAS_FP32_EMULATED_BF16X9_MATH) converts each operand into three BF16 values with 8 significant bits each and runs the nine combinations as BF16 GEMMs on tensor cores. A product of two 8-bit pieces has 16 bits and is exact in FP32, and the nine partial sums are combined at the end, so the long sum is no longer one 24-bit running sum. Measured against the exact product, positive entries: at 2,048 x 2,048, 5.99e-07 for cublasSgemm, 1.58e-07 for cublasSgemm in four chunks along k, 1.57e-07 for the emulation; at 1,024 x 1,024, 4.28e-07, 1.17e-07 and 1.17e-07. The floor, FP64 rounded to FP32, is 2.7e-08: the emulation is more accurate than cublasSgemm, not exact. In the factorization at 1e-8 OFFLINE (N = 40,960) the relative error goes from 2.29e-08 to 4.86e-09; the CPU-only run has 7.69e-09. The splitting in three pieces is what the cuBLAS header states; how cuBLAS orders the sums inside was not inspected, the errors are measured.")
oz = get("Title and content", "FP64 tier")
oz.update(title="Emulated FP64 (Ozaki scheme): for speed, not accuracy",
    bullets=["In the option: bits 1 and 4 of --gemm_emulation", "cuBLAS chooses the number of mantissa bits per GEMM", ["Enough for the accuracy of FP64: nothing to gain in error"],
             f"Tile 2,048, 1e-8: {ft(cfg_t('1e-8', 'OFFLINE', 'oz7'))} against {ft(tn('1e-8', 'OFFLINE'))} Tflop/s OFFLINE", [f"ONLINE: {ft(cfg_t('1e-8', 'ONLINE', 'oz7'))} against {ft(tn('1e-8', 'ONLINE'))}"], "Not in the six configurations: they use mask 2"],
    notes=f"The Ozaki scheme converts the FP64 operands to fixed point and cuts them in slices of a few bits; products of slices are exact on integer tensor cores and are added up in FP64. The number of slices follows from the number of mantissa bits kept. The option does not choose it: it leaves cuBLAS's default, dynamic mantissa control, which computes the number of bits of each GEMM at run time so that the result is at least as accurate as the FP64 GEMM (header: library_types.h). So the scheme is for throughput only. With the default strategy cuBLAS does not emulate at 2,048 x 2,048 because it expects no gain (mask 3: {ft(cfg_t('1e-8', 'OFFLINE', 'oz3'))} OFFLINE and {ft(cfg_t('1e-8', 'ONLINE', 'oz3'))} ONLINE, as mask 2); with the eager strategy (mask 7) it does: {ft(cfg_t('1e-8', 'OFFLINE', 'oz7'))} and {ft(cfg_t('1e-8', 'ONLINE', 'oz7'))} Tflop/s against {ft(tn('1e-8', 'OFFLINE'))} and {ft(tn('1e-8', 'ONLINE'))} with mask 2 (N = 143,360, no tier below FP16, same batch). Kernel alone at 2,048: 495 microseconds native, 495 to 606 emulated on one stream, 362 with 8 streams; a mantissa capped at 24 or 32 bits is no faster. At 4,096 the kernel gained 1.5 to 1.8 times with one set of operands and nothing with another. Relative error at N = 40,960, 1e-8 OFFLINE: 4.86e-09 with mask 2 or 3, 4.69e-09 with mask 7.")
thr = dict(layout="Figure", title="Then throughput: base, Tuned, Tuned-MX", topic="Throughput", image="fig13_configs_thr.png",
    caption=f"**Figure 0**  1e-6 ONLINE: base {ft(tb('1e-6', 'ONLINE'))}, pull request 15 {ft(tp('1e-6', 'ONLINE'))}, Tuned {ft(tt('1e-6', 'ONLINE'))}, Tuned-MX {ft(tx('1e-6', 'ONLINE'))} Tflop/s.",
    notes="One GPU, N = 143,360, one run each, GPU clock set to 1,965 MHz; base, Tuned and Tuned-MX in one batch of 1 December, pull request 15 with unscaled FP8 in a batch of 30 November. OFFLINE and ONLINE: " + " ".join(f"at {a}, base {ft(tb(a, 'OFFLINE'))} and {ft(tb(a, 'ONLINE'))}, Tuned {ft(tt(a, 'OFFLINE'))} and {ft(tt(a, 'ONLINE'))}, Tuned-MX {ft(tx(a, 'OFFLINE'))} and {ft(tx(a, 'ONLINE'))};" for a in A4)
          + f" fails = positive definiteness lost. Tuned over the base: {r_tb[0]:.1f} to {r_tb[1]:.1f} times; Tuned-MX over Tuned where both factorize: {r_xt[0]:.2f} to {r_xt[1]:.2f}. Tuned-MX with the FP16 copy only, as Tuned has: " + ", ".join(f"{ft(tx1(a, 'OFFLINE'))} and {ft(tx1(a, 'ONLINE'))}" for a in A4)
          + ". With the emulated FP32 GEMMs a GPU draws up to 1.19 kW of its 1.2 kW limit and lowers its clock by itself for seconds at a time; the numbers include that.")
ka, km = "1e-6", "ONLINE"
keyt = dict(layout="Key result", mode="dark", topic="Tuned-MX", figure=f"{tx(ka, km) / tb(ka, km):.1f}×", statement=f"Online-Tuned-MX over Online-base at 1e-6: {tb(ka, km):.0f} to {tx(ka, km):.0f} Tflop/s",
    caption=f"And {eb(ka, km) / ex(ka, km):.0f} times more accurate: relative error {ex(ka, km):.1e} against {eb(ka, km):.1e} (N = 40,960). Online-Tuned, with the unscaled FP8: {ft(tt(ka, km))} Tflop/s, error {fe(et(ka, km))}.",
    notes="Online-base is upstream with the unscaled FP8 of the paper. Online-Tuned keeps that tier and adds the faster casts, the FP32 GEMMs emulated on tensor cores and the FP16 copy of a tile kept on its GPU. Online-Tuned-MX has MXFP8 in place of the unscaled FP8, with its codes kept too. One GPU, N = 143,360, 2D Matérn, medium correlation.")
cp = get("Figure", "Copies"); cp["caption"] = "**Figure 0**  Orange: cast in every GEMM. Green: copies kept per tile (--tile_copies), with the gain."
cp["notes"] = cp["notes"].replace("The patch keeps,", "The option --tile_copies of the next pull request keeps,")
f4 = get("Figure", "2D Matérn"); f4["notes"] = "Five bars per accuracy: upstream and pull request 15 without a low tier, the same with the FP16 copy kept, pull request 15 with MXFP8, and MXFP8 with its codes and the FP16 copy kept. The copies help ONLINE at 1e-4 and 1e-6 (plus 3 to 10 percent) and do nothing OFFLINE at 1e-6 and 1e-8, where almost no GEMM runs below FP32. These runs are without the emulated FP32 GEMM."
pk = get("Key result", "Peak"); pk["caption"] = f"2D Matérn, means of two runs. No low tier: {no405:,.0f}. Upstream without a low tier: {up405:,.0f}. With the FP16 copy kept per tile: {copy405:,.0f}. Relative error not measured at this size."
sc = get("Title and content", "Scope"); sc["bullets"][-1] = "Upstream main, pull request 15, the next pull request"
sc["notes"] = sc["notes"].replace("(FP8 scaled per tile, MXFP8, NVFP4)", "(the unscaled FP8 of the paper, or MXFP8)")
e2 = lambda v: "fails" if v is None else e(v)
for mode in MO:
    open(f"{HERE}/gains_{mode.lower()}.txt", "w").write("\n".join(f"{a}|{e2(eb(a, mode))}|{e2(et(a, mode))}|{e2(ex(a, mode))}|{ft(tb(a, mode))}|{ft(tt(a, mode))}|{ft(tx(a, mode))}" for a in A4) + "\n")
TAB2 = "Relative error of the factorization at N = 40,960 and Tflop/s at N = 143,360 on one GPU, 2D Matérn with medium correlation, tile 2,048. Base: upstream main with the unscaled FP8 of the paper. Tuned: the same tiers with the faster casts, the FP32 GEMMs emulated on tensor cores and the FP16 copy kept. Tuned-MX: MXFP8 in place of the unscaled FP8, its codes kept too. Throughput: one run each, one batch, GPU clock set to 1,965 MHz; single runs differ by up to 7 percent."
tabs = [dict(layout="Title only", title=f"{m}: error first, then Tflop/s", topic="Configurations", notes=TAB2) for m in MO]
order = [S[0], sec("Setup"), sc, six,
         sec("Pull request 15: faster casts"), get("Figure", "Unscaled FP8"), get("Figure", "Tile size"),
         sec("Next pull request: accuracy"), get("Figure", "FP32 tier"), why, errs, oz,
         sec("Next pull request: throughput"), thr, *tabs, keyt, cp, get("Key result", "Copies"), get("Two content", "Negative results"),
         sec("Several GPUs"), f4]
g4m = lambda a, mo, k: (sum(G4T[(a, mo, k)]) / len(G4T[(a, mo, k)])) if G4T.get((a, mo, k)) else None
if any(k[2] == "T_fp8u" for k in G4T):
    order.append(dict(layout="Figure", title="Four GPUs: Tuned against Tuned-MX", topic="Tuned and MX", image="fig15_g4_tuned_mx.png",
        caption=f"**Figure 0**  1e-6 ONLINE: Tuned {ft(g4m('1e-6', 'ONLINE', 'T_fp8u'))}, Tuned-MX {ft(g4m('1e-6', 'ONLINE', 'MX_cp'))} Tflop/s; 1e-4 OFFLINE: {ft(g4m('1e-4', 'OFFLINE', 'T_fp8u'))} and {ft(g4m('1e-4', 'OFFLINE', 'MX_cp'))}.",
        notes="Branch mx-native-copies on the 4 GPUs of one node, N = 286,720, one run at a time, clock set to 1,965 MHz, no residual check at this size. OFFLINE and ONLINE: " + " ".join(f"at {a}, Tuned {ft(g4m(a, 'OFFLINE', 'T_fp8u'))} and {ft(g4m(a, 'ONLINE', 'T_fp8u'))}, Tuned-MX {ft(g4m(a, 'OFFLINE', 'MX_cp'))} and {ft(g4m(a, 'ONLINE', 'MX_cp'))};" for a in ("1e-2", "1e-4", "1e-6"))
              + " fails = positive definiteness lost with the unscaled FP8. Pull request 15 alone at 1e-4: 418 OFFLINE and 774 ONLINE. With the copies PaRSEC has 50 percent of the GPU memory and the copies up to 80 GiB per GPU. In the OFFLINE runs at 1e-4 and 1e-6, where the emulated FP32 GEMMs dominate, the GPUs reach 1.13 to 1.17 kW of their 1.2 kW limit and lower their clock by themselves for 10 to 20 seconds per run; the numbers include that."))
order += [sec("Eight GPUs and weak scaling"), pk, get("Figure", "Scaling"), get("Title and content", "Two nodes"), get("Figure", "Weak scaling"),
          sec("Summary"), get("Title and content", "Findings"), get("Title and content", "Next"), S[-1]]
S = order
S[0]["subtitle"] = "Accuracy first, then throughput: pull request 15 and the next one"
fn_ = get("Title and content", "Findings")
fn_["bullets"] = [f"Pull request 15: the casts, up to {max(uval):.2f} times upstream", f"Tuned over base: {r_tb[0]:.1f} to {r_tb[1]:.1f} times the throughput", [f"and up to {r_ebt[1]:.1f} times lower error (FP32 emulated)"],
    "Unscaled FP8 fails at 1e-2; MXFP8 does not", f"Tuned-MX: up to {r_etx[1]:.0f} times lower error than Tuned", [f"at {r_xt[0]:.2f} to {r_xt[1]:.2f} times its throughput"]]
fn_["notes"] = "Base and Tuned use the unscaled FP8 of the paper; Tuned adds the faster casts of pull request 15 and the emulated FP32 GEMM and the FP16 copy of the next pull request; Tuned-MX has MXFP8 in place of the unscaled FP8. One GPU, N = 143,360 for throughput and N = 40,960 for the error, 2D Matérn with medium correlation. On four GPUs see the figure of that section; eight GPUs were run with pull request 15 only."
get("Title and content", "Next")["bullets"] = ["Open the second pull request: emulation and copies", "Integration in ExaGeoStat with the six configurations", "Tuned and Tuned-MX on eight GPUs", "Free the tile copies after their panel",
    "Propose the PaRSEC fix to its maintainers"]
get("Two content", "Negative results")["right"] = dict(subhead="Formats and tiers", bullets=["4-bit formats (MXFP4, NVFP4): no gain, less accurate", "Emulated FP64 at tile 2,048: no gain", "Tile 1,024 or 4,096: slower"])

k = 0
for sl in S:
    if sl.get("caption", "").startswith("**Figure"):
        k += 1; sl["caption"] = re.sub(r"^\*\*Figure \d+\*\*", f"**Figure {k}**", sl["caption"])
json.dump(dict(title=T, footer=T, mode="light", numbered_sections=True, slides=S), open(HERE + "/outline.json", "w"), indent=1, ensure_ascii=False)
print(len(S), "slides"); print(open(HERE + "/gains_online.txt").read()); print(open(HERE + "/gains_offline.txt").read())
