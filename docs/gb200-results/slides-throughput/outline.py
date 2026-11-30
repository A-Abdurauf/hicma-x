# Writes outline.json (for accl_deck.py build) and gains.txt (the table drawn by draw.py). Every number comes from data.py.
import json, os
from data import ONE, ONE_ERR, FOUR3D, FOUR2D, CACHE, SCAL, G8, g8
HERE = os.path.dirname(os.path.abspath(__file__))
def rng(t, a, b):
    r = [v[a] / v[b] for v in t.values() if v.get(a) and v.get(b)]
    return f"{min(r):.2f} to {max(r):.2f}"
def e(s):                                             # 8.08e-06 -> 8.1e-6
    m, x = f"{float(s):.1e}".split("e"); return f"{m}e{int(x)}"
rows = []
for c in (("1e-2", "OFFLINE"), ("1e-2", "ONLINE"), ("1e-4", "ONLINE"), ("1e-6", "ONLINE"), ("1e-8", "ONLINE")):
    v, er = ONE[c], ONE_ERR[c]
    rows.append(f"{c[0]} {c[1]}|none|{v['up_no']:.1f}|{v['pr_no']:.1f}|+{100 * (v['pr_no'] / v['up_no'] - 1):.0f}%|{e(er['no'])}")
    rows.append(f"{c[0]} {c[1]}|FP8 per tile|{v['up_fp8']:.1f}|{v['pr_fp8']:.1f}|+{100 * (v['pr_fp8'] / v['up_fp8'] - 1):.0f}%|{e(er['fp8'])}")
open(HERE + "/gains.txt", "w").write("\n".join(rows) + "\n")

o12 = ONE[("1e-2", "ONLINE")]
c00, c11 = CACHE["no_c00"][("1e-2", "OFFLINE")], CACHE["mx_c11"][("1e-2", "OFFLINE")]
m4 = FOUR2D[("1e-4", "ONLINE")]
pr8, pr4, up8 = g8("online", "g8_n2_no"), g8("online", "g4_n1_no"), g8("online", "g8_n2_mainno")
runs8 = G8["k8_286720_2048_1.0e-4_online_g8_n2_no"]
off = g8("offline", "g8_n2_no") / g8("offline", "g4_n1_no")
mx405, no405, up405, upf405, off405 = (g8("online", "g8_n2_mxfp8", 405504), g8("online", "g8_n2_no", 405504), g8("online", "g8_n2_mainno", 405504), g8("online", "g8_n2_mainfp8", 405504), g8("offline", "g8_n2_no", 405504))
sc = [SCAL[("branch", a, m, 4)] / SCAL[("branch", a, m, 1)] for a, m in (("1e-2", "OFFLINE"), ("1e-4", "ONLINE"), ("1e-6", "OFFLINE"))]
T = "HiCMA-X on GB200: throughput"
S = [
 dict(layout="Title", title="Throughput on GB200", subtitle="HiCMA-X mixed-precision Cholesky: every run of 16 to 30 November", presenter="Abdurauf Abdurakhmanov", event="30 November 2026"),
 dict(layout="Section", title="Setup"),
 dict(layout="Title and content", title="What the throughput runs cover", topic="Scope",
      bullets=["Tile Cholesky in HiCMA-X on GB200 nodes", ["4 Blackwell GPUs and 144 cores per node"], "3D squared exponential and 2D Matérn (1, 0.1, 0.5)",
               "N = 143,360 on one GPU; 286,720 on four and eight", "Requested accuracy 1e-2 to 1e-9, OFFLINE and ONLINE", "Upstream main, pull request 15, experiment patches"],
      notes="Tile 2,048 everywhere unless said. Precision per GEMM: FP64, FP32, FP16 and a low tier below FP16 (FP8 scaled per tile, MXFP8, NVFP4). OFFLINE: precisions decided before the factorization (kind 8). ONLINE: decided per GEMM at run time (kind 10). Upstream main is 6e987e3; pull request 15 is mx-native-clean (4f37fa8 and two follow-up commits that do not change the numerics). Experiment patches (copies kept per tile, the PaRSEC patch for two nodes) are in neither. Throughput is the Tflop/s the factorization prints; the relative error is measured at N = 40,960 or 57,344, because the check costs O(N^3) on the CPU."),
 dict(layout="Key result", mode="dark", topic="GPU clock", figure="1.4×", statement="faster than in mid-November: the GPU clock went from 1,200 to 1,965 MHz",
      caption="Runs of 16-19 November (1,200 MHz) and of 29-30 November (1,965 MHz) are never put in one comparison. Relative errors do not depend on the clock.",
      notes="Same build, same options: FP16 only at 1e-2 on the 2D Matern matrix, N = 143,360, gave about 174 Tflop/s on 19 November and 245 on 29 November. nvidia-smi showed 1,200 of 1,965 MHz under load then and 1,965 MHz now. In this deck only the figure of one to four GPUs is from the first period; it says so."),
 dict(layout="Section", title="One GPU"),
 dict(layout="Figure", title="Pull request against upstream on one GPU", topic="Pull request", image="fig1_onegpu.png",
      caption=f"**Figure 1**  Pull request over upstream: {rng(ONE, 'pr_no', 'up_no')} without a low tier, {rng(ONE, 'pr_fp8', 'up_fp8')} with FP8 per tile.",
      notes="One batch on gb200-016, four runs at once, one per GPU with 36 cores each. Twelve runs repeated after the batch agree within 1.6 percent. The gain is largest at loose accuracy, where FP16 and low-tier GEMMs dominate and every one of them casts both operands; at 1e-6 and tighter the FP32 and FP64 GEMMs set the time and the builds are within 3 percent OFFLINE. Upstream has no MXFP8 or NVFP4: in those panels its line is its FP8 per tile."),
 dict(layout="Title only", title="Tflop/s against upstream, with the relative error", topic="Upstream",
      notes="Tflop/s at N = 143,360 on the 2D Matern matrix, one GPU, same batch as Figure 1. The relative error is that of the same options at N = 40,960; it has the same digits for upstream and for the pull request on unchanged options. The gain is the casts: the kernels are the same."),
 dict(layout="Key result", topic="FP8 per tile", figure=f"{o12['pr_fp8'] / o12['up_fp8']:.1f}×", statement=f"over upstream with FP8 per tile at 1e-2 ONLINE: {o12['up_fp8']:.0f} to {o12['pr_fp8']:.0f} Tflop/s",
      caption=f"N = 143,360, 2D Matérn, one GPU. Relative error {ONE_ERR[('1e-2', 'ONLINE')]['fp8']} for both builds (N = 40,960). Without a low tier: {o12['up_no']:.0f} to {o12['pr_no']:.0f} Tflop/s.",
      notes="Upstream's FP8 cast transposes on the host side of the launch and runs one thread per entry; with several PaRSEC streams on the GPU it is the slowest cast. The pull request casts 4 rows per thread with 16-byte loads. Same bits, checked by tests/testing_fp8_cast."),
 dict(layout="Title and content", title="The low tiers are level with FP16, not ahead", topic="Low tiers",
      bullets=[f"MXFP8 over FP16 alone: {rng(ONE, 'pr_mx', 'pr_no')}", f"MXFP8 over FP8 per tile: {rng(ONE, 'pr_mx', 'pr_fp8')}", f"NVFP4 over FP16 alone: {rng(ONE, 'pr_nv', 'pr_no')}",
               "MXFP4: level with FP16, not positive definite at 1e-2", "The kernel is faster, its two encodes cost more", ["14 against 21 µs per GEMM; 11 to 12 µs per encoded operand"]],
      notes="Ratios over the 16 cases of Figure 1 (pull request 15). MXFP4 needs the CUTLASS kernel and is on the branch mx-formats only; on 18 November at 1,200 MHz it gave 173.2 against 172.6 Tflop/s for FP16 alone at 1e-4 ONLINE and NVFP4 161.1, on the 3D squared exponential at N = 143,360. NVFP4 is slower than MXFP4 because its encode reads the tile twice (FP8 block scales). The low-tier GEMMs are off the critical path: FP32 and FP64 GEMMs and the TRSMs bind."),
 dict(layout="Figure", title="Casting a tile once, not in every GEMM", topic="Copies", image="fig2_copies.png",
      caption=f"**Figure 2**  Experiment, not in the pull request. Largest gain at 1e-2 OFFLINE: {c00:.0f} to {c11:.0f} Tflop/s with both copies.",
      notes="By default the tiles a GEMM reads are stored in FP32 or FP64, so every FP16 or low-tier GEMM casts both operands. The patch keeps, per tile and per GPU, the FP16 copy and the MXFP8 or NVFP4 codes, and reuses them in every GEMM: 20 to 45 times fewer encodes, identical residuals. Memory is reserved before the factorization; PaRSEC gets 80 percent of the GPU memory instead of 95."),
 dict(layout="Key result", topic="Copies", figure=f"+{100 * (c11 / c00 - 1):.0f}%", statement=f"with MXFP8 codes and FP16 copies kept per tile, 1e-2 OFFLINE: {c00:.0f} to {c11:.0f} Tflop/s",
      caption="Costs GPU memory: 25 GiB of copies for a 39 GiB matrix on one GPU, 252 GiB for 158 GiB on four. At 1e-6 and tighter the gain is 0 to 3%.",
      notes="Per 2,048 x 2,048 tile: 8 MiB for the FP16 copy, 4.125 MiB for MXFP8 codes and scales, 2.25 MiB for NVFP4, against 16 MiB for the stored FP32 tile. On four GPUs a tile is kept on every GPU that reads it, 2.9 on average. The experiment keeps every copy to the end; a tile of column k is read only by the updates of step k, so freeing after the panel should leave one or two panels alive (about 1.7 GiB per panel at N = 286,720). That is an estimate: eviction is not implemented."),
 dict(layout="Two content", title="What did not raise throughput", topic="Negative results",
      left=dict(subhead="Casts", bullets=["Both operands in one launch: no gain", "Integer-only encoder: 2 times slower", "Cast once in the send task: 11% slower"]),
      right=dict(subhead="Tiers and tiles", bullets=["Tile 4,096: 4 to 16% slower", "Tile 1,024: 21 to 78% slower", "MX format ladder: within 1.5% of FP16", "TF32 for FP32: 4.7 times, FP16 accuracy only"]),
      notes="Both operands in one launch or on two streams give nothing once 4 to 8 PaRSEC streams submit; the send-task cast is --datatype_convert 2 at 1e-2. Tile sizes: 2D Matern, N = 143,360, ONLINE, one GPU at 1e-4, 1e-6 and 1e-8; tile 4,096 is also less accurate at tight accuracy. TF32: 47.7 to 221.9 Tflop/s at 1e-6 OFFLINE on 17 November, but the relative error becomes 1.6e-05, so it is within the request at 1e-4 only. Summing an FP32 GEMM in 4 chunks, which brings the FP32 error back to the paper's, costs 3 to 8 percent."),
 dict(layout="Section", title="Four GPUs"),
 dict(layout="Figure", title="One to four GPUs at N = 143,360", topic="GPU count", image="fig3_gpus.png",
      caption=f"**Figure 3**  GPU clock 1,200 MHz (17-18 November). Four GPUs over one on the branch: {sc[0]:.1f}, {sc[1]:.1f} and {sc[2]:.1f} times.",
      notes="3D squared exponential, no low tier, one node. The one-GPU upstream points are the initial-code runs of 17 November; upstream on two and four GPUs is the batch of 18 November. The branch mx-formats has the casts that later went into pull request 15."),
 dict(layout="Figure", title="Four GPUs on the 3D squared exponential", topic="3D problem", image="fig4_four3d.png",
      caption=f"**Figure 4**  N = 286,720. Pull request over upstream: {rng(FOUR3D, 'pr_no', 'up_no')} without a low tier, {rng(FOUR3D, 'pr_fp8', 'up_fp8')} with FP8 per tile.",
      notes="140 by 140 tiles, 447,580 GEMMs. One run at a time on a node with all 144 cores; every node first ran the same reference (605 to 612 Tflop/s over six nodes). Relative errors of the same options at N = 40,960: 1.3e-06 to 3.0e-06 at 1e-4, 2.8e-07 to 7.2e-07 at 1e-6, 1.3e-08 to 1.8e-08 at 1e-8."),
 dict(layout="Figure", title="Four GPUs on 2D Matérn, with tile copies", topic="2D Matérn", image="fig5_four2d.png",
      caption=f"**Figure 5**  N = 286,720, 1e-4 ONLINE: upstream {m4['up_no']:.0f}, pull request {m4['pr_no']:.0f}, with the FP16 copy {m4['pr_hp']:.0f}, with MXFP8 codes too {m4['mx_both']:.0f} Tflop/s.",
      notes="The copies help ONLINE at 1e-4 and 1e-6 (plus 3 to 10 percent) and do nothing OFFLINE at 1e-6 and 1e-8, where almost no GEMM runs below FP32. NVFP4 with both copies is below MXFP8 with both: fewer GEMMs qualify for it."),
 dict(layout="Section", title="Eight GPUs"),
 dict(layout="Key result", mode="dark", topic="Peak", figure=f"{mx405:,.0f}", statement="Tflop/s on eight GB200: pull request 15 with MXFP8, ONLINE at 1e-4, N = 405,504",
      caption=f"2D Matérn. No low tier: {no405:,.0f}. Upstream: {up405:,.0f} without a low tier, {upf405:.0f} with FP8 per tile. At N = 286,720: {pr8:,.0f}, against {pr4:.0f} on four GPUs. Relative error not measured at these sizes.",
      notes=f"Two nodes, gb200-001 and gb200-002, one MPI rank with four GPUs and 144 cores each. N = 405,504 is 198 by 198 tiles and 1,274,196 GEMMs, the size of the paper's 1 Pflop/s run on eight GH200 nodes (a different matrix there). Means of two runs: MXFP8 1,316 and 1,341, no low tier 1,284 and 1,269; upstream one run each. One node cannot hold this size (about N = 290,000 in host memory); two nodes used 1,098 GiB each of 1,704. OFFLINE at this size: {off405:.0f} Tflop/s with and without MXFP8, lower than at N = 286,720 (811); not looked into. At N = 344,064, no low tier: {g8('online', 'g8_n2_no', 344064):,.0f}."),
 dict(layout="Figure", title="Four against eight GPUs at 1e-4", topic="Scaling", image="fig6_eight.png",
      caption=f"**Figure 6**  Eight over four GPUs, pull request without a low tier: {off:.2f} OFFLINE, {pr8 / pr4:.2f} ONLINE. Same relative error as one rank.",
      notes="Four GPUs split two and two over the nodes gave 799 Tflop/s ONLINE, more than four GPUs in one node (718 and 740): the network is not the limit, one process driving four GPUs is. Relative errors of two ranks and one rank have the same digits in 12 of 12 pairs at N = 32,768 to 57,344, for example 3.70e-06 with MXFP8 ONLINE and 2.05e-06 without a low tier at N = 57,344."),
 dict(layout="Title and content", title="What it took to run on two nodes", topic="Two nodes",
      bullets=["Two ranks with GPUs crashed, for upstream too", ["The MPI here cannot read GPU memory", "PaRSEC still sent a GPU pointer for forwarded tiles"],
               "A 16-line PaRSEC patch sends the host copy", "RoCE through UCX: 9 times faster than TCP", "The patch is not in the pull request"],
      notes="Open MPI 4.1.6 and UCX on the cluster have no CUDA support. With mpi_gpu_aware set to 0 PaRSEC must send from host memory, but the send tasks forward a tile on a flow they only read; its output stays the GPU copy and the communication engine pinned that copy without asking whether it may read it. The patch picks the host mirror of the same version. TRSM and POTRF already write their output back to the host, so no transfer is added. Both builds ran with the patch. TCP against UCX at N = 143,360: 74 against 688 Tflop/s."),
 dict(layout="Section", title="Summary"),
 dict(layout="Title and content", title="What the throughput runs show", topic="Findings",
      bullets=["The casts are the gain over upstream", ["Up to 1.42 times without a low tier, 2.14 with FP8 per tile"], "No low tier beats FP16 alone", "Copies kept per tile add up to 19% at loose accuracy",
               "At 1e-6 and tighter, FP32 and FP64 GEMMs set the time", f"Eight GPUs: {mx405 / 1000:.2f} Pflop/s at N = 405,504"],
      notes="Eight GPUs over four at N = 286,720: 1.6 times ONLINE and 1.9 times OFFLINE. On four GPUs the pull request is 1.02 to 1.12 times upstream without a low tier and 1.06 to 1.32 with FP8 per tile; on eight 1.02 ONLINE and 1.06 OFFLINE, and MXFP8 is 1.13 and 1.07 times upstream's FP8 per tile. Relative errors are those of upstream on unchanged options."),
 dict(layout="Title and content", title="Next steps", topic="Next",
      bullets=["Propose the PaRSEC fix to its maintainers", "Free the tile copies after their panel", ["From 50 to 80 GiB per GPU to a few GiB (estimate)"],
               "Eight GPUs at 1e-6 and 1e-8", "TRSM: about half of the GPU stream time", "Pull request text: it has run on Blackwell"],
      notes="The pull request is still a draft and its description still says it was not run on Blackwell. Upstream CI on it waits for a maintainer's approval."),
 dict(layout="Closing", title="Questions?", contact=["Abdurauf Abdurakhmanov", ["ACCL, KAUST"]]),
]
json.dump(dict(title=T, footer=T, mode="light", numbered_sections=True, slides=S), open(HERE + "/outline.json", "w"), indent=1, ensure_ascii=False)
print(len(S), "slides;", open(HERE + "/gains.txt").read())
