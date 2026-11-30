#!/usr/bin/env python3
"""Builds docs/gb200-results/RESULTS_2026-11-29.md of the mx-formats branch from the summary files of the runs of 29-30 Nov 2026."""
import re, os, csv, json, collections, statistics
H = os.path.expanduser('~'); P = H + '/mx-runs/pr15/'; F = H + '/mx-runs/fp32test/'
LINE = re.compile(r'(\S+?)_(1\.0e-\d)_(offline|online)_(\S+)\s+residual=(\S+)\s+info=(\S+)\s+DP/SP/HP/low=(\S+)\s+potrf_s=(\S+)\s+Tflops=(\S+)')
def load(*files):
    d = {}
    for f in files:
        if not os.path.exists(f): continue
        for l in open(f):
            m = LINE.match(l)
            if m and m.group(9) != '-': d[(m.group(1), m.group(2), m.group(3), m.group(4))] = dict(res=m.group(5), info=m.group(6), gemm=m.group(7), t=float(m.group(8)), tf=float(m.group(9)))
    return d
camp = {}
for r in csv.DictReader(open(H + '/hicma-x-mx/docs/matern-accuracy/data/results_all.csv')):
    camp[(r['kind'], r['N'], r['NB'], r['requested_accuracy'], r['mode'].lower(), r['variant'])] = (float(r['residual']), r['potrf_info'])
ACC = {'1.0e-2': '1e-2', '1.0e-3': '1e-3', '1.0e-4': '1e-4', '1.0e-5': '1e-5', '1.0e-6': '1e-6', '1.0e-7': '1e-7', '1.0e-8': '1e-8', '1.0e-9': '1e-9'}
def tf(d, k):
    r = d.get(k); return '' if not r else f"{r['tf']:.1f}" + ('\\*' if r['info'] not in ('0', '') else '')
def e(x): return f"{x:.2e}"
def res(d, k):
    r = d.get(k)
    if not r or r['res'] == '-': return ''
    return e(float(r['res'])) + ('\\*' if r['info'] not in ('0', '') else '')
def ratio(d, a, b): return f"{d[a]['tf'] / d[b]['tf']:.2f}" if a in d and b in d else ''
out = []; w = out.append
w("# GB200 results of 29-30 November 2026: pull request 15, throughput and accuracy\n")
w("Runs on the GB200 nodes (Grace + 4 Blackwell GPUs per node, CUDA 13.1.115, cuBLAS 13.2.2). Builds: `upstream` is `ecrc/hicma-x` main (`6e987e3`), "
  "`PR` is pull request 15 (`mx-native-clean`, `4f37fa8` and its two follow-up commits, which do not change the numerics), `mx-formats` is this branch. "
  "Throughput is in Tflop/s of the factorization; relative error is `||A - L L^T|| / ||A||`. A `*` marks a run that lost positive definiteness. "
  "Modes: OFFLINE decides the precision of every tile before the factorization (kind 8), ONLINE during it (kind 10).\n")
w("**GPU clock.** The GPUs ran at 1965 MHz under load on these days. During the campaigns of 16-19 November they ran at 1200 MHz, so the throughputs below "
  "are about 1.4 times the earlier tables and must not be mixed with them. Relative errors do not depend on the clock.\n")
w("**Scale rule.** `MXFP8` of the PR uses the no-saturation scale rule (the smallest power-of-two scale for which no entry of a block saturates). "
  "It corresponds to `mxfp8_nosat` of the 19 November campaign, not to its OCP-rule `mxfp8` rows.\n")
# ---------------------------------------------------------------- 4 GPUs
g4 = load(*[P + f'g4/g4_{a}_{m}.txt' for a in ('1.0e-4', '1.0e-6', '1.0e-8') for m in ('offline', 'online')])
r40 = load(P + 'g4/r40.txt')
rr = load(P + 'g4/rerun.txt'); G4NOTE = ''
if g4 and ('3d286k', '1.0e-8', 'offline', 'g4r1_pr15_mxfp8') in rr:
    first = g4[('3d286k', '1.0e-8', 'offline', 'g4_pr15_mxfp8')]['tf']; reps = [rr[('3d286k', '1.0e-8', 'offline', t)]['tf'] for t in ('g4r1_pr15_mxfp8', 'g4r2_pr15_mxfp8')]
    g4[('3d286k', '1.0e-8', 'offline', 'g4_pr15_mxfp8')]['tf'] = sum(reps) / 2
    G4NOTE = (f"MXFP8 at 1e-8 OFFLINE is the mean of two repeats ({reps[0]:.1f} and {reps[1]:.1f}); the first run of that cell gave {first:.1f} and is taken for a slow run "
              f"(the no-low-tier and per-tile FP8 runs repeated next to it gave {rr[('3d286k', '1.0e-8', 'offline', 'g4r1_pr15_nofp8')]['tf']:.1f} and {rr[('3d286k', '1.0e-8', 'offline', 'g4r1_pr15_fp8')]['tf']:.1f}). "
              "Two upstream runs crashed at start-up and ran on the second attempt.\n")
w("## 1. Throughput\n")
w("### 1.1 Four GPUs, N = 286,720 (3D squared exponential, tile 2048, 140 x 140 tiles)\n")
if g4:
    w("One run at a time on the 4 GPUs of a node with all 144 cores; the six variants of one accuracy and mode ran one after another on the same node. "
      "The relative error is that of the same options at N = 40,960 on one GPU (the check costs O(N^3) on the CPU and is not run at this size).\n")
    w("| Accuracy | Mode | upstream, no low tier | PR, no low tier | PR / upstream | upstream, FP8 per tile | PR, FP8 per tile | PR / upstream | PR, MXFP8 | PR, NVFP4 |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for a in ('1.0e-4', '1.0e-6', '1.0e-8'):
        for m in ('offline', 'online'):
            k = lambda v: ('3d286k', a, m, v)
            w(f"| {ACC[a]} | {m.upper()} | {tf(g4, k('g4_main_nofp8'))} | {tf(g4, k('g4_pr15_nofp8'))} | {ratio(g4, k('g4_pr15_nofp8'), k('g4_main_nofp8'))} | "
              f"{tf(g4, k('g4_main_fp8'))} | {tf(g4, k('g4_pr15_fp8'))} | {ratio(g4, k('g4_pr15_fp8'), k('g4_main_fp8'))} | {tf(g4, k('g4_pr15_mxfp8'))} | {tf(g4, k('g4_pr15_nvfp4'))} |")
    w("")
    w("GEMMs by precision (FP64 / FP32 / FP16 / low tier) of the PR runs, and the relative error of the same options at N = 40,960:\n")
    w("| Accuracy | Mode | no low tier: GEMMs | error | FP8 per tile: GEMMs | error | MXFP8: GEMMs | error | NVFP4: GEMMs | error |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for a in ('1.0e-4', '1.0e-6', '1.0e-8'):
        for m in ('offline', 'online'):
            cells = []
            for v in ('nofp8', 'fp8', 'mxfp8', 'nvfp4'):
                g = g4.get(('3d286k', a, m, 'g4_pr15_' + v)); cells += [g['gemm'].replace('/', ' / ') if g else '', res(r40, ('3d40k', a, m, 'r40_' + v))]
            w(f"| {ACC[a]} | {m.upper()} | " + ' | '.join(cells) + " |")
    w("")
    if G4NOTE: w(G4NOTE)
    ref = load(P + 'g4/noderef.txt')
    if ref:
        v = sorted(r['tf'] for r in ref.values())
        w(f"Every node first ran the same reference (PR, no low tier, 1e-4, OFFLINE): {v[0]:.1f} to {v[-1]:.1f} Tflop/s over the {len(v)} nodes, so rows of different nodes compare within {100 * (v[-1] / v[0] - 1):.1f} %.\n")
else:
    w("_Runs in progress._\n")
# ---------------------------------------------------------------- 1 GPU B13
b13 = load(P + 'B13_final.txt')
w("### 1.2 One GPU, N = 143,360 (2D Matern, sigma 1, beta 0.1, nu 0.5, tile 2048)\n")
w("One batch on gb200-016, 4 runs at once (one per GPU, 36 cores each). `mx-formats` is a control of this branch with per-tile FP8. Twelve runs repeated after the batch agree within 1.6 %.\n")
w("| Accuracy | Mode | upstream, no low tier | PR, no low tier | PR / upstream | upstream, FP8 per tile | PR, FP8 per tile | PR / upstream | PR, MXFP8 | PR, NVFP4 | upstream, unscaled FP8 | mx-formats control |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|")
for a in ACC:
    for m in ('offline', 'online'):
        k = lambda v: ('k8_143360_2048', a, m, v)
        w(f"| {ACC[a]} | {m.upper()} | {tf(b13, k('main_nofp8'))} | {tf(b13, k('pr15_nofp8'))} | {ratio(b13, k('pr15_nofp8'), k('main_nofp8'))} | {tf(b13, k('main_fp8'))} | {tf(b13, k('pr15_fp8'))} | "
          f"{ratio(b13, k('pr15_fp8'), k('main_fp8'))} | {tf(b13, k('pr15_mxfp8'))} | {tf(b13, k('pr15_nvfp4'))} | {tf(b13, k('main_fp8_unscaled'))} | {tf(b13, k('ctl_fp8'))} |")
w("")
w("Relative error of the same options at N = 40,960 (19 November runs of this branch; the PR build gives the same digits where it was rerun):\n")
w("| Accuracy | Mode | no low tier | FP8 per tile | MXFP8 (no saturation) | unscaled FP8 |")
w("|---|---|---|---|---|---|")
for a in ACC:
    for m in ('offline', 'online'):
        c = lambda v: (e(camp[('8', '40960', '2048', a, m, v)][0]) + ('\\*' if camp[('8', '40960', '2048', a, m, v)][1] != '0' else '')) if ('8', '40960', '2048', a, m, v) in camp else ''
        w(f"| {ACC[a]} | {m.upper()} | {c('nofp8')} | {c('fp8')} | {c('mxfp8_nosat')} | {c('fp8_unscaled')} |")
w("")
# ---------------------------------------------------------------- B14
w("### 1.3 Time a GEMM holds its GPU stream, by precision tier (N = 143,360, OFFLINE)\n")
w("Both builds with `PRINT_KERNEL_TIME`, one run at a time on one GPU, mean of 2 runs. The time covers the casts or encodes of the two operands and the GEMM, next to the kernels of the other streams. "
  "Mean / median in microseconds. Throughputs of these instrumented runs are lower bounds.\n")
txt = open(P + 'kt/B14_summary.txt').read().splitlines()
w("| Problem | Accuracy | Build | Low tier | Tflop/s | FP32 GEMMs | FP16 GEMMs | low-tier GEMMs |")
w("|---|---|---|---|---|---|---|---|")
for l in txt:
    m = re.match(r'(3D sq-exp|2D Matern)\s+(1\.0e-\d)\s+(upstream|PR 15)\s+(.*?)\s+([\d.]+) \|(.*)\|(.*)\|(.*)$', l)
    if m:
        c = lambda s: re.sub(r'\s*(\d+):\s*([\d.]+) /\s*([\d.]+)\s*', r'\2 / \3 (\1)', s).strip().replace('-', '') if ':' in s else ''
        w(f"| {m.group(1)} | {ACC[m.group(2)]} | {m.group(3).replace(' 15','')} | {m.group(4)} | {m.group(5)} | {c(m.group(6))} | {c(m.group(7))} | {c(m.group(8))} |")
w("")
w("The number in parentheses is the count of GEMMs of the tier.\n")
# ---------------------------------------------------------------- accuracy
w("## 2. Accuracy\n")
w("### 2.1 The PR against this branch and against upstream\n")
w("Factorizations of the PR build give the residual digits and the GEMM counts of this branch in 13 of 13 pairs (per-tile FP8, MXFP8, NVFP4 and no low tier; OFFLINE and ONLINE; 3D exponential and 3D squared exponential, N = 32,768 and 40,960), "
  "also with kind 9 and on 4 GPUs, and those of upstream main on options that existed before. Lines: `tables/PR15_A_factorizations.txt`, `tables/PR15_A_extra_checks.txt`.\n")
w("### 2.2 Native block-scaled formats at the largest checked sizes (tile 1024)\n")
acc5 = ['1.0e-2', '1.0e-3', '1.0e-4', '1.0e-5', '1.0e-6']
b9 = load(P + 'B9.txt', P + 'B9b.txt'); b10 = load(P + 'B10.txt'); b11a = load(P + 'B11a.txt'); b11b = load(P + 'B11b.txt')
w("**3D exponential (sigma 1, beta 0.1, nu 0.5), N = 65,536.** PR build for the first five columns, `mx-formats` (no-saturation rule) for MXFP6 and MXFP4.\n")
w("| Accuracy | Mode | no low tier | FP8 per tile | unscaled FP8 | MXFP8 | NVFP4 | MXFP6 E2M3 | MXFP6 E3M2 | MXFP4 |")
w("|---|---|---|---|---|---|---|---|---|---|")
for a in acc5:
    for m in ('offline', 'online'):
        k = lambda d, v: res(d, ('k4_65536_1024', a, m, v))
        w(f"| {ACC[a]} | {m.upper()} | {k(b9,'pr15_nofp8')} | {k(b9,'pr15_fp8')} | {k(b9,'pr15_fp8_unscaled')} | {k(b9,'pr15_mxfp8')} | {k(b9,'pr15_nvfp4')} | {k(b11a,'mxf_mxfp6_e2m3_nosat')} | {k(b11a,'mxf_mxfp6_e3m2_nosat')} | {k(b11a,'mxf_mxfp4_nosat')} |")
w("")
w("**2D Matern (sigma 1, beta 0.1, nu 0.5), N = 57,344.** No low tier, per-tile FP8 and OCP-rule MXFP8 are the 19 November runs of this branch.\n")
w("| Accuracy | Mode | no low tier | FP8 per tile | MXFP8 (PR) | MXFP8, OCP rule | MXFP6 E2M3 | MXFP6 E3M2 | MXFP4 |")
w("|---|---|---|---|---|---|---|---|---|")
for a in acc5:
    for m in ('offline', 'online'):
        c = lambda v: (e(camp[('8', '57344', '1024', a, m, v)][0]) + ('\\*' if camp[('8', '57344', '1024', a, m, v)][1] != '0' else '')) if ('8', '57344', '1024', a, m, v) in camp else ''
        k = lambda d, v: res(d, ('k8_57344_1024', a, m, v))
        w(f"| {ACC[a]} | {m.upper()} | {c('nofp8')} | {c('fp8')} | {k(b10,'pr15_mxfp8')} | {c('mxfp8')} | {k(b11b,'mxf_mxfp6_e2m3_nosat')} | {k(b11b,'mxf_mxfp6_e3m2_nosat')} | {k(b11b,'mxf_mxfp4_nosat')} |")
w("")
w("- MXFP8 of the PR equals per-tile FP8 within 0.1 % at every point where both were run (36 points over the two problems).")
w("- Of the 232 runs with a check, only unscaled FP8 at 1e-2 lost positive definiteness (2 runs).")
w("- With the OCP scale rule the lower formats are up to 1.3 (MXFP6 E2M3), 1.6 (MXFP6 E3M2) and 2.2 (MXFP4) times less accurate than with no saturation, at loose accuracy; within 15 % at 1e-4 OFFLINE and equal at tighter OFFLINE accuracy.")
w("- Emulated and native GEMMs agree within 0.05 % in the 12 pairs run (MXFP6 and MXFP4, 1e-4, both problems).")
w("- MXFP8 with tiles of 2048 and 512, and the OCP-rule runs of the lower formats: `tables/PR15_B9_*`, `PR15_B10_*`, `PR15_B11_*`.\n")
# ---------------------------------------------------------------- FP32
w("### 2.3 Why relative errors at 1e-6 and tighter are higher on GB200 than on earlier GPUs\n")
w("At 1e-6 and tighter the FP32 tier decides the error. `cublasSgemm` of cuBLAS 13.2 on Blackwell sums the k products of an entry in one pass (k ascending, with FMA): "
  "its result equals that sum computed on the host bit for bit in 100 % of the entries (`tables/FP32_sgemm_order_gb200.txt`). This is the least accurate order of the sum. "
  "No A100 or GH200 was measured here; `scripts/fp32/fp32_order.cu` identifies the order on any GPU.\n")
t2 = load(F + 'T2.txt'); sp = load(F + 'split_k8_40960_2048.txt'); mm = load(F + 'M.txt'); f3 = load(F + 'F3a.txt', F + 'F3b.txt'); st = collections.defaultdict(list)
w("**Same node, same precision of every tile (no FP8, OFFLINE): GPU against CPU only.**\n")
w("| Problem | N | Tile | Accuracy | GPU | CPU only | GPU / CPU |")
w("|---|---|---|---|---|---|---|")
names = {'k8': '2D Matern', 'q3': '3D sq. exponential', 'k4': '3D exponential'}
for (p_, a, m, v), r in sorted(t2.items()):
    if v == 't2_gpu' and (p_, a, m, 't2_cpu') in t2:
        kk, N, nb = p_.split('_'); c = float(t2[(p_, a, m, 't2_cpu')]['res']); g = float(r['res'])
        w(f"| {names[kk]} | {int(N):,} | {nb} | {ACC[a]} | {e(g)} | {e(c)} | {g / c:.2f} |")
w("")
w("**Same GPU runs with each FP32 GEMM summed in chunks along k** (experiment `scripts/fp32/sgemm_split_experiment.patch`, not part of the PR; 2D Matern, N = 40,960, tile 2048, no FP8, OFFLINE).\n")
w("| Chunks | 1e-6 | 1e-8 |")
w("|---|---|---|")
for s in (1, 2, 4, 8, 16, 64): w(f"| {s}{' (cuBLAS as is)' if s == 1 else ''} | {res(sp, ('k8_40960_2048', '1.0e-6', 'offline', f'split{s}'))} | {res(sp, ('k8_40960_2048', '1.0e-8', 'offline', f'split{s}'))} |")
w("")
w("**The configuration of Fig. 3 of the paper** (3D squared exponential, tile 1024, 1e-6, OFFLINE, no FP8): relative error, and in parentheses its ratio to the value read from the figure (reading error about 7 %).\n")
pv = json.load(open(H + '/hicma-x-mx/docs/matern-accuracy/data/paper_fig3_values.json'))
w("| N | paper | GB200, cuBLAS as is | 2 chunks | 4 chunks | 8 chunks | CPU only |")
w("|---|---|---|---|---|---|---|")
for N in (8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536):
    p0 = pv[f'FP16|1e-6|OFFLINE|{N}']; g = camp[('3', str(N), '1024', '1.0e-6', 'offline', 'nofp8')][0]
    c = lambda v: (lambda r: f"{e(float(r['res']))} ({float(r['res']) / p0:.2f})" if r else '')(f3.get((f'q3_{N}_1024', '1.0e-6', 'offline', v)))
    w(f"| {N:,} | {e(p0)} | {e(g)} ({g / p0:.2f}) | {c('split2')} | {c('split4')} | {c('split8')} | {c('cpu')} |")
w("")
w("**The two comparison points with the A100** (tile 1024, 1e-6, OFFLINE, no FP8).\n")
w("| Problem | N | GB200, cuBLAS as is | 4 chunks | CPU only |")
w("|---|---|---|---|---|")
asis = {'k8_57344_1024': camp[('8', '57344', '1024', '1.0e-6', 'offline', 'nofp8')][0], 'k4_65536_1024': float(b9[('k4_65536_1024', '1.0e-6', 'offline', 'pr15_nofp8')]['res'])}
for p_ in ('k8_57344_1024', 'k4_65536_1024'):
    kk, N, nb = p_.split('_'); w(f"| {names[kk]} | {int(N):,} | {e(asis[p_])} | {res(mm, (p_, '1.0e-6', 'offline', 'split4'))} | {res(mm, (p_, '1.0e-6', 'offline', 'cpu'))} |")
w("")
w("**Cost of the chunked sum** (N = 143,360, tile 2048, no FP8, OFFLINE, 4 runs at once, Tflop/s, mean of 2 runs).\n")
for (p_, a, m, v), r in load(F + 'split_time.txt').items():
    s = int(re.match(r'tsplit(\d+)', v).group(1)); st[(p_, a, s)].append(r)
w("| Problem | Accuracy | GEMMs FP64 / FP32 / FP16 | 1 chunk | 2 chunks | 4 chunks | 8 chunks |")
w("|---|---|---|---|---|---|---|")
for p_, nm in (('3d143k', '3D sq. exponential'), ('k8_143360_2048', '2D Matern')):
    for a in ('1.0e-4', '1.0e-6', '1.0e-8'):
        if (p_, a, 1) not in st: continue
        b = statistics.fmean(x['tf'] for x in st[(p_, a, 1)]); g = ' / '.join(st[(p_, a, 1)][0]['gemm'].split('/')[:3])
        cells = [f"{statistics.fmean(x['tf'] for x in st[(p_, a, s)]):.1f} ({100 * (statistics.fmean(x['tf'] for x in st[(p_, a, s)]) / b - 1):+.1f} %)" for s in (2, 4, 8)]
        w(f"| {nm} | {ACC[a]} | {g} | {b:.1f} | " + ' | '.join(cells) + " |")
w("")
w("Reading: the GPU runs have 1.6 (tile 1024) to 3.5 (tile 2048) times the error of CPU-only runs with the same precisions; 4 chunks bring them to about the CPU level and, on the configuration of the paper's figure, "
  "from 1.36-1.61 times the paper's values to 0.96-1.06 times. At 1e-4 and looser the low tiers decide the error and the machines agree.\n")
w("## 3. Where the data is\n")
w("- Summary lines of every run and the tables above as text: `docs/gb200-results/tables/PR15_*`, `FP32_*`, `G4_*`.")
w("- Scripts and run lists: `docs/gb200-results/scripts/pr15/`, `scripts/fp32/`. Logs: `docs/gb200-results/logs/pr15-validation-logs-20261129.tar.xz`.")
w("- Start-up crashes over all runs of the day (failed attempts / attempts): upstream main 15 / 94, PR 1 / 234 and 0 / 480 in a start-up stress loop, this branch 0 / 152.")
open(H + '/hicma-x-mx/docs/gb200-results/RESULTS_2026-11-29.md', 'w').write('\n'.join(out) + '\n')
print(len(out), 'lines')
