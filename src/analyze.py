import json, sys, numpy as np
rng = np.random.default_rng(0)
base = json.load(open(sys.argv[1])); lora = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
def vids(R): return sorted({r['video'] for r in R})
def boot_median(R, key, B=5000):
    V = vids(R); per = {v: np.array([r[key] for r in R if r['video'] == v]) for v in V}
    est = np.median(np.concatenate(list(per.values())))
    bs = [np.median(np.concatenate([per[V[i]] for i in rng.integers(0, len(V), len(V))])) for _ in range(B)]
    return est, np.percentile(bs, [2.5, 97.5])
for name, R in [('ALL', base), ('timelapse(000-009)', [r for r in base if int(r['video'][:3]) < 10]),
                ('celebv(010-015)', [r for r in base if int(r['video'][:3]) >= 10])]:
    for key in ['ratio_corr', 'ratio']:
        e, ci = boot_median(R, key); print(f'{name:20s} {key:10s} median {e:.3f}  95%CI [{ci[0]:.3f},{ci[1]:.3f}]  n_vid={len(vids(R))}')
print('per denoising step (ALL, ratio_corr median):', [round(float(np.median([r['ratio_corr'] for r in base if r['step'] == k])), 3) for k in range(4)])
print('sanity own_vs_student/s median:', round(float(np.median([r['own_vs_student'] / r['s_rms'] for r in base])), 3),
      ' max student drift:', max(r['student_drift'] for r in base))
print('s_rms/v_rms median:', round(float(np.median([r['s_rms'] / r['v_rms'] for r in base])), 3),
      ' (real - mean alt)/s median:', round(float(np.median([r['real_minus_altmean_rms'] / r['s_rms'] for r in base])), 3))
e, ci = boot_median(base, 'ratio_corr'); print('P1 PASS' if (e >= 0.3 and ci[0] > 0.1) else 'P1 FAIL')
if lora:
    V = sorted(set(vids(base)) & set(vids(lora)))
    hb = np.array([np.mean([r['H'] for r in base if r['video'] == v]) for v in V])
    hl = np.array([np.mean([r['H'] for r in lora if r['video'] == v]) for v in V])
    red = 1 - hl / hb
    bs = [np.median(red[rng.integers(0, len(V), len(V))]) for _ in range(5000)]
    print(f'P2 history sensitivity H: base {hb.mean():.4g} lora {hl.mean():.4g}; per-video reduction median {np.median(red):.3f} 95%CI {np.percentile(bs,[2.5,97.5]).round(3)}')
    print('P2 PASS' if np.median(red) >= 0.2 else 'P2 FAIL')
    for key in ['ratio_corr']:
        e, ci = boot_median(lora, key); print(f'lora {key} median {e:.3f} CI {ci.round(3)}')
