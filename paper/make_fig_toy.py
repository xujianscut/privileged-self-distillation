import os, sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'toy')); import toy_fixedpoint as T
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42})
mu, sd, pi = T.make_gmm(2, 8)
rows = [('obs', dict(k_obs=1, tau=0.5), 'partial context\n($r$ = noisy $x_0^{(1)}$)'), ('full', {}, 'full context\n($r = x_0$)')]
cols = [('true', {}, 'data'), ('prior', dict(R=128), 'prior-averaged target'),
        ('post_tweedie', dict(K=2), 'SNIS, $K=2$'), ('post_tweedie', dict(K=8), 'SNIS, $K=8$')]
fig, ax = plt.subplots(2, 4, figsize=(7.0, 3.5), sharex=True, sharey=True)
for i, (rt, kw, rl) in enumerate(rows):
    task = T.Task(mu, sd, pi, rt, **kw)
    for j, (sc, sk, cl) in enumerate(cols):
        x = T.sample(T.Task(mu, sd, pi, 'label'), 'true', N=1500) if sc == 'true' else T.sample(task, sc, N=1500, **sk)
        m = T.metrics(task, x)
        a = ax[i, j]; a.scatter(x[:, 0], x[:, 1], s=1, alpha=.35, c='C0', rasterized=True)
        a.scatter(mu[:, 0], mu[:, 1], marker='x', s=14, c='k', lw=.8)
        a.set_xlim(-6, 6); a.set_ylim(-6, 6); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
        a.text(.03, .03, f"{m['modes_hit']}/8 modes", transform=a.transAxes, fontsize=7)
        if i == 0: a.set_title(cl, fontsize=8)
        if j == 0: a.set_ylabel(rl, fontsize=8)
        print(rt, sc, sk, m, flush=True)
os.makedirs('figs', exist_ok=True); plt.tight_layout(pad=.3); plt.savefig('figs/fig_toy.pdf', dpi=300)
