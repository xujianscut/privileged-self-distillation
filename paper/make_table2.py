"""All numbers of the paper. Run from the directory that contains results/.
inputs: results/rev/{fixed,eval,harm,runs}, results/rev/dw.json, results/step2/eval/{base,real} (unchanged base model)
output: results/rev/numbers.json"""
import os, json, glob, numpy as np
from scipy import linalg  # noqa: F401  (FD uses eigh below)
RV = 'results/rev'; S2 = 'results/step2/eval'; SEED = 20261219; NB = 20000
ARMS = ['prior', 'post', 'unif', 'prior8', 'P8']
A150 = ['prior8_150', 'P8_150'] if os.path.exists(f'{RV}/fixed/P8_150/set2/fixed_rows.json') else []
def ci(x, f=np.median):
    # every interval has its own random stream, so it does not depend on which other intervals are computed
    x = np.asarray(x, float); b = f(np.random.default_rng(SEED).choice(x, (NB, len(x))), axis=1)
    return [float(f(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
def load(p):
    assert os.path.exists(p), p; return json.load(open(p))
out = {}

# ---------- fixed-input measurements ----------
def per_video(rows, key, agg=np.mean):
    V = sorted({r['video'] for r in rows})
    return V, np.array([agg([r[key] for r in rows if r['video'] == v]) for v in V])
def fixed(model, st): return load(f'{RV}/fixed/{model}/{st}/fixed_rows.json')
for st, nvid in [('set1', 16), ('set2', 16)]:
    b = fixed('base', st); V, _ = per_video(b, 'H_full'); assert len(V) == nvid, (st, len(V))
    # bias of the untrained model, per video median over (chunk, step)
    def ratio(r, b2, s2, sub=None):
        x = r[b2] - (r[sub] if sub else 0.0); return np.sqrt(max(x, 0.0) / r[s2])
    for r in b:
        r['gap_full'] = ratio(r, 'b2', 's2'); r['exc_full'] = ratio(r, 'b2', 's2', 'sig2')
        r['gap_old'] = ratio(r, 'b2_old', 'sr2'); r['exc_old'] = ratio(r, 'b2_old', 'sr2', 'sig2_old')
        r['s_over_v'] = np.sqrt(r['sr2'] / r['v2'])
        # reference value 1 for both if real, own and alternative histories were exchangeable (projection: 0.5)
        r['size_old'] = r['sr2'] / r['H_old']; r['size_full'] = r['s2'] / r['H_full']
        r['coup_old'] = r['b2_old'] / r['sig2_old']; r['coup_full'] = r['b2'] / r['sig2']
        r['proj_pred_old'] = r['b2_old'] / (r['b2_old'] + r['sig2_old'])   # projection if the real history were one more alternative
    bias = {}
    for k in ['gap_full', 'exc_full', 'cos', 'proj', 'gap_old', 'exc_old', 'cos_old', 'proj_old', 's_over_v', 'size_old', 'size_full', 'coup_old', 'coup_full', 'proj_pred_old']:
        bias[k] = ci(per_video(b, k, np.median)[1])
    bias['gap_old_by_step'] = [float(np.median(per_video([r for r in b if r['step'] == s], 'gap_old', np.median)[1])) for s in range(4)]
    bias['proj_old_by_step'] = [float(np.median(per_video([r for r in b if r['step'] == s], 'proj_old', np.median)[1])) for s in range(4)]
    out[f'bias_{st}'] = bias
    # sensitivities: drop relative to base, per video, on identical inputs
    models = ['release'] + (ARMS + A150 if st == 'set2' else [])
    base = {k: per_video(b, k)[1] for k in ['H_full', 'H_old', 'H_rec']}
    out[f'H_base_{st}'] = {k: float(np.mean(v)) for k, v in base.items()}
    for mname in models:
        mr = fixed(mname, st); Vm, _ = per_video(mr, 'H_full'); assert Vm == V, mname
        out.setdefault(mname, {})[f'fixed_{st}'] = {k: ci(1 - per_video(mr, k)[1] / base[k]) for k in base}
        gap = per_video(mr, 'H_rec')[1] / base['H_rec'] - per_video(mr, 'H_old')[1] / base['H_old']   # older drop - recent drop
        out[mname][f'fixed_{st}']['old_minus_rec'] = ci(gap); out[mname][f'fixed_{st}']['n_old_larger'] = [int((gap > 0).sum()), len(gap)]
# paired comparisons on identical inputs (set2)
def drop(mname, k='H_old'):
    b = fixed('base', 'set2'); m = fixed(mname, 'set2'); return 1 - per_video(m, k)[1] / per_video(b, k)[1]
out['diff_prior_minus_post_Hold'] = ci(drop('prior') - drop('post'))
out['diff_post_minus_unif_Hold'] = ci(drop('post') - drop('unif')); out['diff_unif_minus_prior_Hold'] = ci(drop('unif') - drop('prior'))
out['diff_prior8_minus_P8_Hold'] = ci(drop('prior8') - drop('P8'))
out['diff_prior_minus_post_Hfull'] = ci(drop('prior', 'H_full') - drop('post', 'H_full'))
out['diff_prior8_minus_P8_Hfull'] = ci(drop('prior8', 'H_full') - drop('P8', 'H_full'))
if A150:
    for k in ['H_old', 'H_rec', 'H_full']: out[f'diff150_{k}'] = ci(drop('prior8_150', k) - drop('P8_150', k))

# ---------- own-rollout H (each model generates its own histories) ----------
def own_H(path):
    rows = load(path); V = sorted({r['video'] for r in rows}); assert len(V) == 16, path
    return {v: np.mean([r['H'] for r in rows if r['video'] == v]) for v in V}
Hb = own_H(f'{S2}/base/measure/rows.json')
# released checkpoint on its own rollouts (clip set 1, step-1 measurement)
r0, r1 = load('results/rows_base.json'), load('results/rows_lora.json'); V1 = sorted({r['video'] for r in r0}); assert len(V1) == 16
h0 = {v: np.mean([r['H'] for r in r0 if r['video'] == v]) for v in V1}; h1 = {v: np.mean([r['H'] for r in r1 if r['video'] == v]) for v in V1}
out.setdefault('release', {})['own_rollout_H_drop_set1'] = ci([1 - h1[v] / h0[v] for v in V1])
for a in ARMS + A150:
    Ha = own_H(f'{RV}/eval/{a}/measure/rows.json'); out[a]['own_rollout_H_drop'] = ci([1 - Ha[v] / Hb[v] for v in Hb])

# ---------- generation ----------
def feats(d):
    fs = sorted(glob.glob(f'{d}/feats/*.npz')); assert len(fs) == 24, (d, len(fs))
    return {os.path.basename(f): dict(np.load(f)) for f in fs}
def chunk_of_pixel(i): return 0 if i == 0 else ((i + 3) // 4) // 3
late = lambda idx: np.array([chunk_of_pixel(i) >= 10 for i in idx])
def fd(x, y):
    m1, m2 = x.mean(0), y.mean(0); s1, s2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    w, U = np.linalg.eigh(s1); r1 = (U * np.sqrt(np.clip(w, 0, None))) @ U.T
    ev = np.linalg.eigvalsh(r1 @ s2 @ r1)
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(ev, 0, None)).sum())
Fb, Fr = feats(f'{S2}/base'), feats(f'{S2}/real'); Vg = sorted(Fb)
ld = lambda F: {v: F[v]['dino'][:, late(F[v]['idx'])].reshape(-1, 768) for v in F}
Bl, Rl = ld(Fb), ld(Fr)
div = lambda F: np.array([F[v]['div'][:, 30:].mean() for v in Vg])
fr = np.random.default_rng(SEED); idx = [fr.choice(len(Vg), len(Vg)) for _ in range(300)]
cat = lambda D, s: np.concatenate([D[Vg[i]] for i in s])
for a in ARMS + A150:
    Fa = feats(f'{RV}/eval/{a}'); assert sorted(Fa) == Vg; Al = ld(Fa); allv = range(len(Vg))
    pt = fd(cat(Al, allv), cat(Rl, allv)) / fd(cat(Bl, allv), cat(Rl, allv))
    bs = [fd(cat(Al, s), cat(Rl, s)) / fd(cat(Bl, s), cat(Rl, s)) for s in idx]
    out[a]['FD_rel'] = [pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    out[a]['div_rel'] = ci(div(Fa) / div(Fb) - 1)

dv = {a: div(feats(f'{RV}/eval/{a}')) / div(Fb) - 1 for a in ['prior', 'post', 'unif']}
out['div_post_minus_prior'] = ci(dv['post'] - dv['prior']); out['div_unif_minus_prior'] = ci(dv['unif'] - dv['prior']); out['div_post_minus_unif'] = ci(dv['post'] - dv['unif'])

# ---------- prediction (energy score) ----------
def harm(n):
    R = load(f'{RV}/harm/{n}/harm_rows.json'); W = sorted({r['video'] for r in R}); assert len(W) == 40, n
    g = lambda k: np.array([np.mean([r[k] for r in R if r['video'] == w]) for w in W]); return {k: g(k) for k in ['esG', 'esX', 'esR']}
hb = harm('base')
out['harm_base'] = dict(ES=ci(hb['esG'], np.mean), U_old=ci(hb['esX'] - hb['esG'], np.mean), U_rec=ci(hb['esR'] - hb['esG'], np.mean),
                        U_old_rel=ci((hb['esX'] - hb['esG']) / hb['esG'], np.mean), U_rec_rel=ci((hb['esR'] - hb['esG']) / hb['esG'], np.mean))
for n in ['release', 'prior', 'prior8', 'P8'] + A150:
    h = harm(n); out.setdefault(n, {})
    out[n]['ES_rel'] = ci(h['esG'] / hb['esG'] - 1, np.mean)
    out[n]['U_old_minus_base'] = ci((h['esX'] - h['esG']) - (hb['esX'] - hb['esG']), np.mean)
    out[n]['U_rec_minus_base'] = ci((h['esR'] - h['esG']) - (hb['esR'] - hb['esG']), np.mean)

# ---------- training diagnostics ----------
for a in ARMS:
    L = [json.loads(l) for f in glob.glob(f'{RV}/runs/{a}/log_rank*.jsonl') for l in open(f)]
    assert L, a
    sd = [r['sync_diff'] for r in L if r.get('sync_diff') is not None]
    out[a]['sync_diff_max'] = float(max(sd)); out[a]['iters'] = max(r['it'] for r in L)
    if a == 'post':
        out[a]['ess_step'] = [float(np.mean([r['ess_step'][str(k)] if str(k) in r['ess_step'] else r['ess_step'][k] for r in L])) for k in range(4)]
dw = load(f'{RV}/dw.json')
for n, v in dw.items(): out.setdefault(n, {})['dW'] = v['dW']
if A150:
    for n, v in load(f'{RV}/dw150.json').items(): out[n]['dW'] = v['dW']
# ---------- LaTeX rows of the variants table ----------
def cell(v, k=100, d=0, sign=False):
    z = [round(x * k, d) + 0.0 for x in v]; f = lambda x: f'{x:.{d}f}'
    return f"${'+' if sign and z[0] > 0 else ''}{f(z[0])}\\,[{f(z[1])},{f(z[2])}]$"
tab = [('Released OPSD-V', 'release', '--', 200), ('Unpaired (recipe)', 'prior', r'$1\times$', 200), (r'\quad + SNIS weights', 'post', r'$1\times$', 200),
       (r'\quad + uniform weights', 'unif', r'$1\times$', 200), ('Unpaired', 'prior8_150', r'$8\times$', 150), ('Paired', 'P8_150', r'$8\times$', 150)]
out['tex_rows'] = [' & '.join([n, lr, str(it), f"{out[k]['dW']:.2f}", cell(out[k]['fixed_set2']['H_old']), cell(out[k]['fixed_set2']['H_rec']),
    cell(out[k]['div_rel'], d=1, sign=True) if 'div_rel' in out[k] else '--', cell(out[k]['FD_rel'], 1, 2) if 'FD_rel' in out[k] else '--',
    cell(out[k]['ES_rel'], d=1, sign=True) if 'ES_rel' in out[k] else '--']) + r'\\' for n, k, lr, it in tab if k in out]
assert len(out['tex_rows']) == 6
json.dump(out, open(f'{RV}/numbers.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
