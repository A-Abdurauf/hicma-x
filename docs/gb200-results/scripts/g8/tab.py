#!/usr/bin/env python3
# usage: tab.py <G8_lines.txt>   table of the 8-GPU runs (two nodes) against the one-node 4-GPU controls of the same jobs
import re, sys, collections
runs = collections.defaultdict(list); res = {}
for l in open(sys.argv[1]):
    if not l.startswith('k8_'): continue
    name = l.split()[0]
    tf = float(re.search(r'Tflops=([0-9.]+)', l).group(1))
    r = re.search(r'residual=([0-9.e+-]+)', l).group(1)
    g = re.search(r'low=(\S+)', l).group(1)
    key = re.sub(r'_r[0-9]$', '', name)
    runs[key].append(tf); res[key] = (r, g, 'CORRECT' in l)
def v(k): return '/'.join(f'{x:.1f}' for x in runs[k]) if k in runs else '-'
def m(k): return sum(runs[k]) / len(runs[k]) if k in runs else None
def rat(a, b): return f'{m(a) / m(b):.2f}' if m(a) and m(b) else '-'
P = 'k8_286720_2048_1.0e-4_'
print('8 GPUs (two nodes, one MPI rank and 4 GPUs each) against 4 GPUs (one node), N = 286,720, 2D Matern (sigma 1, beta 0.1, nu 0.5), tile 2048, accuracy 1e-4, Tflop/s')
print(f"{'mode':8s} {'variant':24s} | {'4 GPUs, one node':>17s} | {'8 GPUs, two nodes':>22s} | {'8 / 4':>5s} | GEMMs DP/SP/HP/low")
rows = [('PR, no low tier', 'g4_n1_no', 'g8_n2_no'), ('PR, MXFP8', 'g4_n1_mxfp8', 'g8_n2_mxfp8'), ('PR, NVFP4', None, 'g8_n2_nvfp4'),
        ('PR, FP8 per tile', None, 'g8_n2_fp8tile'), ('upstream, no low tier', 'g4_n1_mainno', 'g8_n2_mainno'), ('upstream, FP8 per tile', None, 'g8_n2_mainfp8')]
for mode in ('online', 'offline'):
    for lab, a, b in rows:
        ka = P + mode + '_' + a if a else None; kb = P + mode + '_' + b
        if kb not in runs: continue
        print(f"{mode:8s} {lab:24s} | {v(ka) if ka else '-':>17s} | {v(kb):>22s} | {rat(kb, ka) if ka else '-':>5s} | {res[kb][1]}")
print()
print('PR against upstream on 8 GPUs (means)')
for mode in ('online', 'offline'):
    q = P + mode + '_'
    print(f"{mode:8s} no low tier: {m(q+'g8_n2_no'):.1f} / {m(q+'g8_n2_mainno'):.1f} = {rat(q+'g8_n2_no', q+'g8_n2_mainno')}   PR MXFP8 / upstream FP8 per tile: {m(q+'g8_n2_mxfp8'):.1f} / {m(q+'g8_n2_mainfp8'):.1f} = {rat(q+'g8_n2_mxfp8', q+'g8_n2_mainfp8')}")
print()
print(f"4 GPUs as 2 + 2 on two nodes, ONLINE, PR no low tier: {v(P+'online_g4_n2x2_no')} (one node: {v(P+'online_g4_n1_no')})")
print()
print('Network between the two nodes, N = 143,360, ONLINE, no low tier')
q = 'k8_143360_2048_1.0e-4_online_'
print(f"  TCP (ob1, eth1): {v(q+'n2tcp_no')}   UCX (RoCE on mlx5_2): {v(q+'n2ucx_no')}   one node, 4 GPUs: {v(q+'n1_no')}")
print()
print('Relative error ||A - LL^T|| / ||A|| with --check: two ranks against one rank, same options (all runs CORRECT)')
print(f"{'case':46s} | {'two ranks':>12s} | {'one rank':>12s} | where the one-rank value is from")
def e(k): return res[k][0] if k in res else '-'
cmp = [('N = 40,960 tile 2048, ONLINE, no low tier', 'k8_40960_2048_1.0e-4_online_n2ucx_no', '1.820327e-06', 'PR15/CAST tables (one GPU)'),
       ('N = 40,960 tile 2048, ONLINE, MXFP8', 'k8_40960_2048_1.0e-4_online_n2ucx_mxfp8', '3.225229e-06', 'PR15 tables (one GPU)'),
       ('N = 40,960 tile 2048, OFFLINE, MXFP8', 'k8_40960_2048_1.0e-4_offline_n2ucx_mxfp8', '6.953769e-07', 'PR15 tables (one GPU)'),
       ('N = 57,344 tile 2048, ONLINE, MXFP8', 'k8_57344_2048_1.0e-4_online_g8_n2_mxfp8', '3.701560e-06', 'PR15_B10 (one GPU)'),
       ('N = 57,344 tile 2048, OFFLINE, MXFP8', 'k8_57344_2048_1.0e-4_offline_g8_n2_mxfp8', '8.469447e-07', 'PR15_B10 (one GPU)'),
       ('N = 57,344 tile 2048, ONLINE, no low tier', 'k8_57344_2048_1.0e-4_online_g8_n2_no', e('k8_57344_2048_1.0e-4_online_n1local_no'), 'this batch, gb200-016, 2 GPUs'),
       ('N = 57,344 tile 2048, OFFLINE, no low tier', 'k8_57344_2048_1.0e-4_offline_g8_n2_no', e('k8_57344_2048_1.0e-4_offline_n1local_no'), 'this batch, gb200-016, 2 GPUs'),
       ('N = 57,344 tile 2048, ONLINE, NVFP4', 'k8_57344_2048_1.0e-4_online_g8_n2_nvfp4', e('k8_57344_2048_1.0e-4_online_n1local_nvfp4'), 'this batch, gb200-016, 2 GPUs'),
       ('N = 32,768 tile 1024, ONLINE, no low tier', 'k8_32768_1024_1.0e-4_online_np2local_no', e('k8_32768_1024_1.0e-4_online_np1local_no'), 'this batch, one node, 2 x 2 GPUs'),
       ('N = 32,768 tile 1024, OFFLINE, no low tier', 'k8_32768_1024_1.0e-4_offline_np2local_no', e('k8_32768_1024_1.0e-4_offline_np1local_no'), 'this batch, one node, 2 x 2 GPUs'),
       ('N = 32,768 tile 1024, ONLINE, MXFP8', 'k8_32768_1024_1.0e-4_online_np2local_mxfp8', e('k8_32768_1024_1.0e-4_online_np1local_mxfp8'), 'this batch, one node, 2 x 2 GPUs'),
       ('N = 32,768 tile 1024, OFFLINE, upstream FP8', 'k8_32768_1024_1.0e-4_offline_np2local_main_fp8', e('k8_32768_1024_1.0e-4_offline_np1local_main_fp8'), 'this batch, one node, 2 x 2 GPUs')]
same = 0
for lab, k, ref, src in cmp:
    same += e(k) == ref
    print(f"{lab:46s} | {e(k):>12s} | {ref:>12s} | {src}")
print(f"identical digits in {same} of {len(cmp)} pairs")
print()
print('Larger matrices on 8 GPUs, accuracy 1e-4, Tflop/s (factorization time in s). No 4-GPU control: one node holds N = 290k at most in host memory;')
print('two nodes used 996 GiB each at N = 344,064 and 1,098 GiB each at N = 405,504, of 1,704 GiB.')
import re as _re
tm = collections.defaultdict(list)
for l in open(sys.argv[1]):
    if l.startswith('k8_'): tm[_re.sub(r'_r[0-9]$', '', l.split()[0])].append(float(_re.search(r'potrf_s=([0-9.]+)', l).group(1)))
for n in ('344064', '405504'):
    for mode in ('online', 'offline'):
        q = f'k8_{n}_2048_1.0e-4_{mode}_'
        for lab, k in (('PR, no low tier', 'g8_n2_no'), ('PR, MXFP8', 'g8_n2_mxfp8'), ('upstream, no low tier', 'g8_n2_mainno'), ('upstream, FP8 per tile', 'g8_n2_mainfp8')):
            if q + k in runs: print(f"N = {int(n):,}  {mode:8s} {lab:24s} | {v(q + k):>14s} | {'/'.join('%.1f' % x for x in tm[q + k]):>10s} s | {res[q + k][1]}")
q = 'k8_405504_2048_1.0e-4_online_'
print(f"N = 405,504 ONLINE: PR MXFP8 / PR no low tier = {rat(q+'g8_n2_mxfp8', q+'g8_n2_no')}, PR / upstream without a low tier = {rat(q+'g8_n2_no', q+'g8_n2_mainno')}, PR MXFP8 / upstream FP8 per tile = {rat(q+'g8_n2_mxfp8', q+'g8_n2_mainfp8')}")
