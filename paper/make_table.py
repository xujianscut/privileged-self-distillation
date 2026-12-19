"""All numbers for the PRL paper, one protocol. usage: python make_table.py  (run from privsd/)"""
import os, json, glob, numpy as np
from scipy import linalg
E = 'results/step2/eval'; Hd = 'results/harm'; rng = np.random.default_rng(0); NB = 2000
ARMS = ['prior', 'post', 'unif', 'paired', 'P8', 'P8n']
def ci(x, f=np.median):
    x = np.asarray(x); b = [f(rng.choice(x, len(x))) for _ in range(NB)]
    return float(f(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
def chunk_of_pixel(i): return 0 if i == 0 else ((i + 3) // 4) // 3
def Hper(a):
    rows = json.load(open(f'{E}/{a}/measure/rows.json')); V = sorted({r['video'] for r in rows}); assert len(V) == 16
    return {v: np.mean([r['H'] for r in rows if r['video'] == v]) for v in V}, rows
def feats(a):
    fs = sorted(glob.glob(f'{E}/{a}/feats/*.npz')); assert len(fs) == 24, (a, len(fs))
    return {os.path.basename(f): dict(np.load(f)) for f in fs}
def fd(a, b):
    m1, m2 = a.mean(0), b.mean(0); s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    w, U = np.linalg.eigh(s1); r1 = (U * np.sqrt(np.clip(w, 0, None))) @ U.T
    ev = np.linalg.eigvalsh(r1 @ s2 @ r1)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(ev, 0, None)).sum())
late = lambda idx: np.array([chunk_of_pixel(i) >= 10 for i in idx])
def late_dino(F): return {v: F[v]['dino'][:, late(F[v]['idx'])].reshape(-1, 768) for v in F}
out = {}
Hb, rows_b = Hper('base'); V = sorted(Hb)
Fb = feats('base'); Fr = feats('real'); Vg = sorted(Fb); Rl = late_dino(Fr); Bl = late_dino(Fb)
div = lambda F: np.array([F[v]['div'][:, 30:].mean() for v in Vg])
db = div(Fb)
out['base'] = dict(ratio_corr=float(np.median([r['ratio_corr'] for r in rows_b])), div=float(db.mean()))
idx = [rng.choice(len(Vg), len(Vg)) for _ in range(300)]
def fdratio(Fa):
    Al = late_dino(Fa); cat = lambda D, s: np.concatenate([D[Vg[i]] for i in s])
    allv = range(len(Vg)); pt = fd(cat(Al, allv), cat(Rl, allv)) / fd(cat(Bl, allv), cat(Rl, allv))
    bs = [fd(cat(Al, s), cat(Rl, s)) / fd(cat(Bl, s), cat(Rl, s)) for s in idx]
    return pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
for a in ARMS:
    Ha, rows = Hper(a); Fa = feats(a)
    out[a] = dict(H_red=ci([1 - Ha[v] / Hb[v] for v in V]),
                  div_rel=ci(div(Fa) / db - 1),
                  FD_rel=fdratio(Fa),
                  clip=float(np.mean([(Fa[v]['clip'][:, late(Fa[v]['idx'])] / np.linalg.norm(Fa[v]['clip'][:, late(Fa[v]['idx'])], axis=-1, keepdims=True) @ (Fa[v]['text'][0] / np.linalg.norm(Fa[v]['text'][0]))).mean() for v in Vg])),
                  ratio_corr=float(np.median([r['ratio_corr'] for r in rows])))
    print(a, out[a], flush=True)
# harm
def hper(n):
    R = json.load(open(f'{Hd}/{n}/harm_rows.json')); W = sorted({r['video'] for r in R}); assert len(W) == 40
    g = lambda k: np.array([np.mean([r[k] for r in R if r['video'] == w]) for w in W]); return g('esG'), g('esX')
bG, bX = hper('base'); out['base']['ES'] = ci(bG); out['base']['U'] = ci(bX - bG)
for n in ['prior', 'release', 'P8']:
    G, X = hper(n); out.setdefault(n, {})
    out[n]['ES_rel'] = ci(G / bG - 1); out[n]['U_minus_base'] = ci((X - G) - (bX - bG))
# ESS per denoising step, post arm (mean over iterations, rank 0+1)
ess = {k: [] for k in '0123'}
for f in glob.glob('results/step2/runs/post/log_rank*.jsonl'):
    for l in open(f):
        r = json.loads(l); [ess[k].append(r['ess_step'][k]) for k in ess if k in r.get('ess_step', {})]
out['post']['ess_step'] = [float(np.mean(ess[k])) for k in '0123']
# step-1 measurement (released LoRA)
r1 = json.load(open('results/rows_base.json'))
vid = sorted({r['video'] for r in r1})
out['step1'] = dict(ratio_corr=ci([np.median([r['ratio_corr'] for r in r1 if r['video'] == v]) for v in vid]),
                    per_step=[float(np.median([r['ratio_corr'] for r in r1 if r['step'] == s])) for s in range(4)],
                    s_over_v=float(np.median([r['s_rms'] / r['v_rms'] for r in r1])))
out['dW'] = dict(prior=3.05, post=2.96, unif=3.04, paired=0.38, P8=6.95, P8n=18.97)
json.dump(out, open('results/numbers.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ['base', 'release', 'step1']}, indent=1)); print('post ess', out['post']['ess_step'])
