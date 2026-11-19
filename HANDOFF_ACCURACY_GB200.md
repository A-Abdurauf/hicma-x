# Handoff: accuracy study of the FP8 and MX low tiers on GB200

Written on 19 November 2026 for the agent who will check these runs and draw
figures from them. It says what was run, where every file is, what the results
show so far, and what is unfinished. The earlier handoff
(`HANDOFF_MX_GB200.md`) and the plan (`PLAN_MX_NATIVE_PR.md`, section 9) cover
the code and the throughput work; this file covers the accuracy campaign of
19 November only.

**State at hand-over (19 November, 13:30):** every queued run has ended, no job
is in the queue, and everything listed in section 4 is pushed. 2,772 runs have
a result. Not run: Matérn at N = 65,536 (deferred), the last 31 runs at
N = 57,344 (skipped on request), and the variants switched off (section 4).

## 1. The question

HiCMA-X runs a mixed-precision tile Cholesky. Each GEMM runs in FP64, FP32,
FP16 or a low tier below FP16. The study asks, for that low tier:

1. Does MXFP8 keep positive definiteness and accuracy where plain FP8 does not?
2. Is it better than FP8 scaled per tile?
3. How close do the low tiers get to the run that has no low tier (FP16)?

The owner's instructions for this study, which still hold:

- **Baseline for low precision is unscaled FP8.** Scaled FP8 and MXFP8 are
  compared against it and against FP16.
- **Only the OCP scale rule for now.** The variant rule that never clamps
  (`--mx_scale_rule 1`, tags ending in `_nosat`) is switched off; do not start
  new runs with it unless asked.
- **Matrices:** Matérn covariance with medium correlation (σ 1, β 0.1, ν 0.5),
  problems 8 and 4, and the squared-exponential setup of the paper in
  `docs/Right Precision, Right Place_ ...pdf` (untracked, do not commit it).
- **Figures** follow Fig. 3 of that paper: relative error against matrix size,
  one colour per requested accuracy, ONLINE solid, OFFLINE dashed, accuracies
  1e-2 to 1e-6 for the Matérn plots.
- Names: OFFLINE = precision decided per tile before the run
  (`--kind_of_cholesky 8`); ONLINE = decided per GEMM at run time (kind 10).
- Every throughput number is reported with its relative error. Changes to the
  code stay minimal and behind their own options. Push only to the owner's
  private fork (`origin`), never to upstream. The owner's email is private.

## 2. What "relative error" and "lost" mean

- **Relative error** is the residual the test prints with `--check`:
  ‖LLᵀ − A‖ / ‖A‖ against the FP64 matrix (`result_accuracy=` in a log,
  `residual` in the tables). It costs O(N³) on the CPU and dominates the run
  time, so it is run up to N = 65,536 (and four runs at 102,400).
- **Positive definiteness lost** means POTRF returned `info` > 0 (the failing
  minor). Such a run has no meaningful residual. In the tables it is
  `positive_definite = no`.
- N = 143,360 runs have no check: they give `info` and GEMM counts only.

## 3. What was run

One line per group. "4 sets" = FP16 only (`nofp8`), FP8 unscaled
(`fp8_unscaled`), FP8 scaled per tile (`fp8`), MXFP8 with the OCP rule
(`mxfp8`). All groups run OFFLINE and ONLINE.

| Group | Matrix | N | Tile | Accuracies | Variants | State |
|---|---|---|---|---|---|---|
| Paper Fig. 3 | 3D sq-exp (problem 3) | 8,192 to 65,536, step 8,192 | 1,024 | 1e-4, 1e-6, 1e-8 | 4 sets + MXFP6 E2M3, MXFP6 E3M2, MXFP4, NVFP4 | complete, 384 runs |
| Paper Table I | 3D sq-exp | 102,400 | 1,024 | 1e-4, 1e-6, 1e-8 | 2 sets | removed on request; 4 runs exist |
| Matérn grid | problems 8 and 4 | 16,384, 32,768 | 512, 1,024, 2,048 | 1e-2 to 1e-9 | 4 sets + `mxfp8_nosat` | complete |
| Matérn grid | problems 8 and 4 | 24,576, 40,960, 49,152, 57,344 | 512, 1,024, 2,048 | 1e-2 to 1e-6 | 4 sets | complete, except the last 31 runs at 57,344 (tiles 1,024 and 2,048), skipped on request: `split/h57_skipped.list` |
| Matérn SPD test | problems 8 and 4 | 143,360 (no residual) | 2,048 | 1e-2 to 1e-9 | 4 sets + `mxfp8_nosat` | complete, 160 runs |
| Matérn, other formats | problems 8 and 4 | 40,960 | 2,048 | 1e-2 to 1e-9 | MXFP6 E2M3, MXFP6 E3M2, MXFP4, NVFP4, ladder with OCP rule; 4 sets at 1e-7 to 1e-9 | complete, 32 runs per variant. TF32 was switched off part-way (22 of 32 exist). |
| Matérn N = 65,536 | problems 8 and 4 | 65,536 | 512, 1,024, 2,048 | 1e-2 to 1e-9 | 4 sets | **deferred, not run** (384 runs) |

How the matrices are set:

- **Problem 8** is the STARS-H 2D Matérn kernel, run with
  `--sigma 1 --beta 0.1 --nu 0.5`. It needs GSL, hence the build `build-gsl`.
  Without those flags problem 8 defaults to β 0.03 and ν 1 (weak correlation);
  every log of this campaign prints `beta=0.100000 nu=0.500000`.
- **Problem 4** is the 3D exponential kernel. HiCMA-X has no 3D Matérn problem;
  at ν = 0.5 the Matérn kernel is exactly the exponential one (checked against
  the formula in `stars-h/src/applications/spatial/kernel_matern.c`).
- **Problem 3** is the paper's 3D squared exponential with the code's default
  parameters (β 0.1).
- All runs keep the code's default nugget, `noise = 0.1` on the diagonal. The
  owner was told and did not ask to change it. A Matérn study without nugget
  would need `--noise 0` and is not run.

## 4. Where everything is

The cluster home directory is the working copy; the repository holds a copy of
everything except the build trees.

### In the repository (branch `mx-formats`, pushed to `origin`)

| Path | Content |
|---|---|
| `docs/matern-accuracy/data/results_all.csv` | **Start here.** One row per run of this campaign. |
| `docs/matern-accuracy/data/MANIFEST.txt` | Counts per matrix, size and tile; runs lost; runs missing. |
| `docs/matern-accuracy/data/remaining.list` | Runs listed but without a result, one run line each, ready to requeue. |
| `docs/matern-accuracy/data/summary_lines_all.txt` | The raw summary lines the CSV is built from. |
| `docs/matern-accuracy/data/paper_fig3_values.json` | The paper's Fig. 3 values, read from the vector graphics of its PDF. |
| `docs/matern-accuracy/data/run_lists.tar.gz` | Every run list, including the per-node split. |
| `docs/matern-accuracy/*.png, *.pdf` | The current figures (section 6). |
| `docs/matern-accuracy/more-plots/` | Earlier figure styles, N = 16,384 and 32,768 only. |
| `docs/matern-accuracy/scripts/` | Copies of the run, collect and plot scripts. |
| `docs/gb200-results/tables/` | Summary tables of the earlier campaigns (throughput, ladder, NVFP4, scaling, upstream comparison). |
| `docs/gb200-results/scripts/` | The scripts that ran those campaigns. |
| `docs/gb200-results/logs/mx-runs-logs-20261119.tar.xz` | All run logs up to 19 November 12:40 (3,991 files, 30 MB); `...-part2.tar.xz` holds the logs written after that. |
| `docs/gb200-results/page/`, `slides/`, `web-deck/` | Sources of the results page and of the two decks. |
| `docs/mx-gb200-status.pptx` | The 31-slide status deck of 18 November (throughput study). |

### On the cluster, in the home directory

| Path | Content |
|---|---|
| `~/mx-runs/` | Every run log `<name>.log`, its GPU samples `<name>.log.gpu`, and the earlier tables `*.txt`. |
| `~/mx-runs/matern/` | This campaign: run lists, per-node tables `M_<part>_n<i>.txt`, scripts, `STATUS.txt`. |
| `~/mx-runs/matern/plots/` | Figures, same as in the repository. |
| `~/mx-runs/pyenv/` | Python with matplotlib, pymupdf, python-pptx. Use `~/mx-runs/pyenv/bin/python`. |
| `~/mx-runs/scratch-backup/` | Copy of the previous agent's scratch area (kernel probes, deck and page sources). |
| `~/mx-results-20261119.tar.gz` | Archive of all of `~/mx-runs` (not in the repository; 90 MB). |
| `~/hicma-x-mx/build-gsl` | The build used for every run of this campaign (branch code, CUTLASS on, GSL on). |
| `~/hicma-deps/` | OpenBLAS, CUTLASS, GSL; `source ~/hicma-deps/env.sh`. |

### Run names and columns

A run is named `<problem>_<N>_<tile>_<accuracy>_<mode>_<variant>`, for example
`k8_32768_1024_1.0e-4_online_mxfp8`. The problem prefix is `k8` (2D Matérn),
`k4` (3D Matérn) or `q3` (3D squared exponential). Its log is
`~/mx-runs/<name>.log`.

Columns of `results_all.csv`: `problem, kind, N, NB, requested_accuracy, mode,
variant, residual, potrf_info, positive_definite, gemm_fp64, gemm_fp32,
gemm_fp16, gemm_low, ladder, potrf_s, tflops, wall_s, log, table`.
`gemm_*` are the counts of GEMMs run in each tier; `gemm_low` is the low tier,
whatever its format. `tflops` is not a clean timing here: four runs shared a
node. Use the earlier tables for throughput.

Variant tags and their options:

| Tag | Options | Meaning |
|---|---|---|
| `nofp8` | `--fp8 0` | No low tier: those GEMMs run in FP16. The FP16 reference. |
| `fp8_unscaled` | `--fp8_scaling 0` | Plain FP8, no scale. The low-precision baseline; this is the paper's FP8. |
| `fp8` | (default) | FP8 with one power-of-two scale per tile. |
| `mxfp8` | `--mx_format mxfp8` | MXFP8, OCP scale rule. |
| `mxfp6_e2m3`, `mxfp6_e3m2`, `mxfp4`, `nvfp4` | `--mx_format <name>` | The other formats as a drop-in, OCP rule (NVFP4 has its own scaling). |
| `lad_8_6_4_ocp` | `--mx_format mxfp8 --mx_ladder mxfp6_e3m2,mxfp4` | Several formats in the low tier, OCP rule. |
| `tf32` | `--fp8 0 --tensor_gemm 15` | FP32 tier on tensor cores, no low tier. |
| `*_nosat`, `lad_8_6_4`, `lad_8_nvfp4` | `--mx_scale_rule 1` | Non-clamping rule. **Switched off**; partial data only. |

## 5. What the results show so far

Numbers below were read from the tables on 19 November; recompute them from
`results_all.csv` before putting them in a figure or a slide.

**The paper's Fig. 3 reproduces, and its FP8 is unscaled FP8.**
Our residual over the paper's, sizes from 32,768 up: unscaled FP8 OFFLINE 1.02
at all three accuracies; unscaled FP8 ONLINE 1.03 to 1.22; without FP8 1.0 to
1.1 at 1e-4, about 1.4 to 1.6 at 1e-6, 1.0 to 1.3 at 1e-8. At 8,192 and 16,384
most curves here are 1.3 to 3.4 times above the paper's. The paper's values
carry about 7 % reading error. **Open:** the cause of the 1e-6 gap without FP8
is not known.

**Scaling is the improvement; MXFP8 does not beat scaled FP8.**
In the paper's setup at N = 65,536, relative error:

| Accuracy | FP16 only | FP8 unscaled | FP8 scaled | MXFP8 | MXFP6 E2M3 | MXFP6 E3M2 | MXFP4 | NVFP4 |
|---|---|---|---|---|---|---|---|---|
| 1e-4 OFFLINE | 1.1e-06 | 1.1e-04 | 4.1e-06 | 4.7e-06 | 7.1e-06 | 5.5e-06 | 1.6e-05 | 1.1e-05 |
| 1e-4 ONLINE | 2.0e-06 | 1.6e-04 | 3.5e-06 | 5.2e-06 | 3.7e-06 | 4.2e-06 | 5.1e-06 | 2.8e-06 |
| 1e-6 OFFLINE | 2.6e-07 | 1.7e-05 | 6.2e-07 | 6.5e-07 | 1.4e-06 | 1.1e-06 | 3.3e-06 | 2.3e-06 |
| 1e-6 ONLINE | 2.6e-07 | 3.0e-06 | 2.6e-07 | 2.6e-07 | 2.6e-07 | 2.6e-07 | 2.6e-07 | 2.6e-07 |
| 1e-8 OFFLINE | 6.6e-08 | 2.7e-06 | 1.9e-07 | 1.8e-07 | 3.4e-07 | 3.2e-07 | 1.1e-06 | 7.6e-07 |
| 1e-8 ONLINE | 3.9e-08 | 4.8e-08 | 3.8e-08 | 3.8e-08 | 3.8e-08 | 3.8e-08 | 3.9e-08 | 3.8e-08 |

No run of the paper's setup lost positive definiteness, in any format.

**On Matérn, only unscaled FP8 loses positive definiteness.**
All 76 lost runs of the campaign are unscaled FP8 (54 on problem 8, 22 on
problem 4), at 1e-2 and 1e-3 plus one at 1e-4. They grow with N: 1 of 96 at
16,384, 12 of 96 at 32,768, 9 of 32 at 143,360. FP16 only, scaled FP8 and
MXFP8 (OCP) lost none, including all 96 of their runs at 143,360.

**On Matérn, how close to FP16.** Scaled FP8 is 16 to 20 times above the FP16
error at 1e-2 and within 1.5 times from 1e-4 on (N = 16,384). MXFP8 with the
OCP rule is about 2 to 2.5 times worse than scaled FP8 at loose accuracies.
With OFFLINE decisions almost no GEMM reaches the low tier on Matérn beyond
1e-4 (0 to 1 % at N = 57,344), so the variants coincide there; look at
`gemm_low` before reading a "ratio of 1" as a result.

**The other formats on Matérn (N = 40,960, tile 2,048).** MXFP6 in both
variants, MXFP4, NVFP4 and the ladder keep positive definiteness in all 32 runs
each. With ONLINE decisions at 1e-2 they are 20 to 90 times above the FP16
error and still 10 to 50 times inside the request; from 1e-5 on they equal
FP16. NVFP4 is the most accurate 4-bit format, the ladder the least accurate
scaled row. See `matern_formats_N40960`.

**FP16 alone misses tight requests.** At 1e-7 to 1e-9 the run without a low
tier is already above the requested accuracy in many cases. That comes from the
FP32/FP64 decisions, not from the low tier.

## 6. Figures that exist and the scripts that draw them

Run them with `~/mx-runs/pyenv/bin/python`, from `~/mx-runs/matern`. Each takes
one or more output directories and reads the `M_*.txt` tables.

| Script | Figure | What it shows |
|---|---|---|
| `plots_paper.py` | `paper_fig3_reproduction` | Top row: the paper's two panels. Middle: FP16, FP8 unscaled, FP8 scaled, MXFP8. Bottom: MXFP6 E2M3, MXFP6 E3M2, MXFP4, NVFP4. It also prints our residual over the paper's per line. |
| `plots4.py` | `matern_error_vs_size_k8`, `_k4` | Paper style for Matérn: relative error against N, colour = accuracy 1e-2 to 1e-6, ONLINE solid, OFFLINE dashed, panels = 4 sets × 3 tile sizes; lost runs in a grey band on top. |
| `plots4.py` with `TILES=1024` | `matern_error_vs_size_k8_tile1024`, `_k4_tile1024` | The same for one tile size, wide: the version used on slides. |
| `plots_paper.py` (second output) | `paper_fig3_slide` | One row for slides: the paper's FP8 panel next to ours with FP8 unscaled, FP8 scaled, MXFP8. |
| `plots5.py` | `matern_formats_N40960` | Every format as the low tier at N = 40,960, tile 2,048: relative error and share of low-tier GEMMs per cell, coloured by the ratio to FP16. Reads `results_all.csv`. |
| `plots3.py` | `fig5_error_vs_N_*` | Earlier style: one line per accuracy 1e-2 to 1e-9, one hue. |
| `plots2.py` | `fig1_*`, `fig2_close_to_fp16_*`, `fig3_summary` | Error against requested accuracy per size; each low tier's error over the FP16 error as a table of cells; counts of lost runs. |
| `consolidate.py` | `results_all.csv`, `remaining.list`, `MANIFEST.txt` | Rebuilds the table from the per-node tables. |
| `save_all.sh [push]` | | Consolidates, redraws, copies into `docs/matern-accuracy`, writes the home archive, and with `push` commits and pushes. |
| `replot.sh` | | Redraws the two main figure sets into both folders. |

Colours and marks follow one palette (blue, orange, green, yellow, pink in
that fixed order); keep it if you add figures so they read as one set.

Figures the owner asked about that do **not** exist yet:

- The four names (OFFLINE, ONLINE, OFFLINE-mx, ONLINE-mx) with the format
  breakdown on top of each bar, for the new matrices. A first version exists
  only as tables on slides 26 and 27 of the deck, for the squared exponential.
  `~/mx-runs/matern/plots.py` has a `names()` function that draws it, written
  for an older run naming; it needs its loader adapted.
- The paper's Fig. 4 (GEMM precision distribution per size) for our runs. The
  counts are in `gemm_fp64 ... gemm_low`.

## 7. How the runs are launched

- `~/mx-runs/run.sh <problem> <accuracy> <online|offline> <tag> [flags]` runs
  one factorization and prints one summary line. Problems: `k8_<N>_<NB>`,
  `k4_<N>_<NB>`, `q3_<N>_<NB>`. The check is on up to N = 65,536 (102,400 for
  `q3`). `BUILD=` selects the build directory.
- `~/mx-runs/verify/par.sh <list> <out>` runs a list on all GPUs of a node at
  once, one run per GPU with an equal share of the 144 cores. A node with a
  bad GPU lists its usable ones in `~/mx-runs/matern/gpus.<hostname>`.
- `~/mx-runs/matern/node.sh <i>` runs node i's share of every part in order;
  lists are in `~/mx-runs/matern/split/`.
- Submit with `sbatch --export=NONE -w <node> -t <limit> --wrap "bash ..."`.
  GPUs are not a Slurm resource here; a job sees all four.
- To requeue what is missing: split `remaining.list` into per-node lists and
  submit one `par.sh` job per node. The deferred N = 65,536 lists are in
  `split/deferred/`; drop their `mxfp8_nosat` lines.
- `~/mx-runs/matern/skip_tags` holds a pattern of variant tags that `run.sh`
  skips without running. It currently holds the non-clamping variants and
  `tf32`. Empty the file to allow them again. `skip_names.<hostname>` does the
  same for exact run names on one node (used to hand runs to another node and
  to skip the last N = 57,344 runs); delete those files before a new campaign.

Run times per run with the check, four at once on a node: 11 s at 8,192, 19 s
at 16,384, 37 s at 24,576, 68 s at 32,768, 152 s at 40,960, 237 s at 49,152,
319 s at 57,344, 439 s at 65,536; about 50 s at 143,360 without the check.
Residual runs are CPU-bound: more nodes shorten a campaign, more GPUs per node
do not.

## 8. What went wrong, so you do not repeat it

- **A GPU on `gb200-003` is unusable** (device 1: "CUDA-capable device(s)
  is/are busy or unavailable", no process on it). It broke when two jobs were
  cancelled in the middle of N = 102,400 runs. It likely needs a reset by an
  administrator; nobody has been asked yet. `gb200-004` has the same symptom on
  device 0. Both nodes are handled through their `gpus.<hostname>` files.
  Prefer letting runs finish over `scancel`.
- **Never edit `run.sh`, `par.sh` or a list in place while jobs run.** Bash
  reads scripts by offset; an in-place edit of `run.sh` made four runs fail.
  Write a new file and `mv` it over the old one.
- **24 runs died in seconds** on the broken GPU and four on the script edit.
  All were redone; their dead attempts are the `*.log.failed.*` files and the
  summary lines with `DP/SP/HP/low=-`, which `consolidate.py` ignores.
- **The session lives inside an interactive Slurm job** on `gb200-016` with a
  time limit. When it ends, the agent and its background tasks stop; batch
  jobs do not. The session scratch directory is on node-local `/tmp` and is
  lost with the node: keep anything worth keeping under the home directory.
- **Nodes:** `gb200-001`, `-002`, `-003`, `-005`, `-016` ran this campaign;
  `-007` to `-009` and `-013` are reserved, `-006` and `-010` to `-012` drained.
  The owner said the nodes are about to go down; check `sinfo` first.
- The GPUs run at 1,200 MHz under load although they report 1,965 MHz maximum.
  This matters for throughput numbers only.

## 9. Open items

1. The campaign ended at 13:10 on 19 November. `MANIFEST.txt` lists as
   missing only the deferred N = 65,536 lists and the 31 skipped runs at
   57,344. Rerun `save_all.sh push` after any new run.
2. Matérn at N = 65,536 (384 runs, about 3 hours on five nodes) if the owner
   wants the size axis to match the paper's.
3. MXFP4 and NVFP4 across the whole Matérn grid: only N = 40,960 with tile
   2,048 was run; the owner asked about it and has not decided.
4. The 1e-6 gap to the paper without FP8 (ours about 1.5 times higher).
5. The paper's Table I at N = 102,400 was started and removed on request; four
   runs exist (`M_ptab1_n*.txt`).
6. The figures listed as missing in section 6.
7. The decks and the results page were updated with this campaign on
   19 November: `docs/mx-gb200-status.pptx` (39 slides, section "Accuracy
   study", slides 23 to 30; built from `docs/gb200-results/slides/outline.json`
   with the ACCL slide skill, not rendered here), the results page
   (https://claude.ai/artifact/4yAXD4YdgnLgdTy9YATKMw, its new first section,
   source `docs/gb200-results/page/mx-gb200-results.html`) and the web deck
   (https://claude.ai/artifact/6MdHzr1UesnyZLhNFnSvYZ, two new slides, sources
   in `docs/gb200-results/web-deck/`). Both artifacts are private to the owner.
8. `docs/gb200-results`, `docs/matern-accuracy`, the two handoff files and the
   plan are for the private fork only and come out before any pull request to
   upstream.
