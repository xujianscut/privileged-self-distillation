"""privsd step 2 analysis (criteria in plan.md). usage: analyze2.py EVAL_DIR [arms...]"""
import os, sys, json, glob, numpy as np
from scipy import linalg
E = sys.argv[1]; ARMS = sys.argv[2:] or ['base', 'prior', 'post', 'unif', 'paired']
rng = np.random.default_rng(0); NB = 2000

def chunk_of_pixel(i): return 0 if i == 0 else ((i + 3) // 4) // 3

def load_feats(name):
    fs = sorted(glob.glob(f'{E}/{name}/feats/*.npz')); assert fs, name
    return {os.path.basename(f): dict(np.load(f)) for f in fs}

def fd(a, b):
    mu1, mu2 = a.mean(0), b.mean(0); s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1 @ s2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))

def boot_ci(x):
    x = np.asarray(x); bs = [np.median(rng.choice(x, len(x))) for _ in range(NB)]
    return float(np.median(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

out = {}
# ---------- H and bias (measure.py rows) ----------
H = {}
for a in ARMS:
    p = f'{E}/{a}/measure/rows.json'
    if not os.path.exists(p): continue
    rows = json.load(open(p))
    vids = sorted({r['video'] for r in rows})
    H[a] = {v: np.mean([r['H'] for r in rows if r['video'] == v]) for v in vids}
    rc = [r['ratio_corr'] for r in rows]
    out[f'{a}/ratio_corr_median'] = float(np.median(rc))
    out[f'{a}/H_mean'] = float(np.mean(list(H[a].values())))
if 'base' in H:
    vids = sorted(H['base'])
    red = {a: np.array([1 - H[a][v] / H['base'][v] for v in vids]) for a in H if a != 'base'}
    for a, r in red.items():
        out[f'{a}/H_reduction(median,CI)'] = boot_ci(r)
    if 'prior' in red and 'post' in red:
        d = red['prior'] - red['post']
        out['C1_prior_reduction>=0.10_and_CI>0'] = bool(boot_ci(red['prior'])[0] >= 0.10 and boot_ci(red['prior'])[1] > 0)
        out['C2a_post_red<=0.7*prior_red'] = bool(np.median(red['post']) <= 0.7 * np.median(red['prior']))
        out['C2b_(prior-post)_reduction(median,CI)'] = boot_ci(d)
        out['C2b_CI_excludes_0'] = bool(boot_ci(d)[1] > 0)
        if 'unif' in red:
            out['C2c_unif_closer_to_prior_than_post'] = bool(abs(np.median(red['unif']) - np.median(red['prior'])) < abs(np.median(red['post']) - np.median(red['prior'])))

# ---------- generation metrics ----------
real = load_feats('real') if os.path.isdir(f'{E}/real/feats') else None
G = {a: load_feats(a) for a in ARMS if os.path.isdir(f'{E}/{a}/feats')}
def late_mask(idx): return np.array([chunk_of_pixel(i) >= 10 for i in idx])
per = {}
for a, F in G.items():
    vids = sorted(F); per[a] = {}
    for v in vids:
        x = F[v]; m = late_mask(x['idx'])
        dn = x['dino'] / np.linalg.norm(x['dino'], axis=-1, keepdims=True)
        cn = x['clip'] / np.linalg.norm(x['clip'], axis=-1, keepdims=True)
        tn = x['text'][0] / np.linalg.norm(x['text'][0])
        per[a][v] = dict(
            clip=float((cn[:, m] @ tn).mean()),
            subj=float((dn[:, m] * dn[:, :1]).sum(-1).mean()),
            motion=float(x['motion'][:, 29:].mean()),
            div=float(x['div'][:, 30:].mean()) if 'div' in x else np.nan,
            dino_late=x['dino'][:, m].reshape(-1, x['dino'].shape[-1]))
if real is not None:
    rl = {v: real[v]['dino'][:, late_mask(real[v]['idx'])].reshape(-1, real[v]['dino'].shape[-1]) for v in real}
    for a in per:
        vids = sorted(set(per[a]) & set(rl))
        out[f'{a}/FD_dino_late'] = fd(np.concatenate([per[a][v]['dino_late'] for v in vids]), np.concatenate([rl[v] for v in vids]))
    if 'prior' in per and 'post' in per:
        vids = sorted(set(per['prior']) & set(per['post']) & set(rl)); ratios = []
        for _ in range(300):
            s = rng.choice(vids, len(vids)); R = np.concatenate([rl[v] for v in s])
            ratios.append(fd(np.concatenate([per['post'][v]['dino_late'] for v in s]), R) /
                          fd(np.concatenate([per['prior'][v]['dino_late'] for v in s]), R))
        out['C3a_FD_post/prior(point,CI)'] = (out['post/FD_dino_late'] / out['prior/FD_dino_late'],
                                              float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5)))
        out['C3a_pass(<=1.05)'] = bool(out['C3a_FD_post/prior(point,CI)'][0] <= 1.05)
for a in per:
    for k in ['clip', 'subj', 'motion', 'div']:
        out[f'{a}/{k}'] = float(np.nanmean([per[a][v][k] for v in per[a]]))
if 'prior' in per and 'post' in per:
    vids = sorted(set(per['prior']) & set(per['post']))
    dc = [per['post'][v]['clip'] - per['prior'][v]['clip'] for v in vids]
    out['C3b_clip_post-prior(median,CI)'] = boot_ci(dc); out['C3b_pass(>=-0.005)'] = bool(np.mean(dc) >= -0.005)
    dd = [per['post'][v]['div'] - per['prior'][v]['div'] for v in vids]
    out['C4_div_post-prior(median,CI)'] = boot_ci(dd); out['C4_pass'] = bool(np.median(dd) >= 0)
for k, v in out.items(): print(f'{k:45s} {v}')
json.dump(out, open(f'{E}/summary.json', 'w'), indent=1, default=float)
