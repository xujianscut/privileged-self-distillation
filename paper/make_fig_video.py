"""Fig. 2 of the paper. Run make_table2.py first. usage: python paper/make_fig_video.py (from the directory that contains results/)"""
import json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42})
RV = 'results/rev'; o = json.load(open(f'{RV}/numbers.json')); os.makedirs('paper/figs', exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw=dict(width_ratios=[1, 1.35]))
def drops(model, st):
    R = {n: json.load(open(f'{RV}/fixed/{n}/{st}/fixed_rows.json')) for n in ('base', model)}
    V = sorted({r['video'] for r in R['base']}); assert len(V) == 16 and V == sorted({r['video'] for r in R[model]})
    m = lambda n, k: np.array([np.mean([r[k] for r in R[n] if r['video'] == v]) for v in V])
    return [100 * (1 - m(model, k) / m('base', k)) for k in ('H_rec', 'H_old')]
a = ax[0]; lo, hi = -5, 70
a.plot([lo, hi], [lo, hi], c='gray', lw=.7, ls='--')
for model, st, c, m, l in [('release', 'set1', 'C0', 'o', 'released, set 1'), ('release', 'set2', 'C1', '^', 'released, set 2'), ('prior', 'set2', 'C2', 's', 'our run, set 2')]:
    x, y = drops(model, st); assert abs(np.median(y) / 100 - o[model][f'fixed_{st}']['H_old'][0]) < 1e-9
    assert min(x.min(), y.min()) > lo and max(x.max(), y.max()) < hi, (x, y)
    a.scatter(x, y, s=11, c=c, marker=m, label=l, lw=0)
a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_xlabel(r'drop in $H_{\mathrm{rec}}$ (%)'); a.set_ylabel(r'drop in $H_{\mathrm{old}}$ (%)')
a.legend(frameon=False, loc='lower right', fontsize=6.5, handletextpad=.2); a.set_title('(a) per clip', fontsize=8)
a = ax[1]
M = [('release', 'released OPSD-V'), ('prior', 'unpaired (recipe)'), ('post', '+ SNIS weights'), ('unif', '+ uniform weights'),
     ('prior8_150', r'unpaired, 8$\times$lr'), ('P8_150', r'paired, 8$\times$lr')]
y = np.arange(len(M))[::-1]
for (k, l), yy in zip(M, y):
    for key, dy, c, lab in [('H_old', .14, 'C3', 'older chunks'), ('H_rec', -.14, 'C7', 'most recent chunk')]:
        h = np.array(o[k]['fixed_set2'][key]) * 100
        a.errorbar(h[0], yy + dy, xerr=[[h[0] - h[1]], [h[2] - h[0]]], fmt='o' if key == 'H_old' else 's', c=c, ms=3.5, capsize=2, lw=.8,
                   label=lab if k == M[0][0] else None)
a.set_yticks(y); a.set_yticklabels([l for _, l in M]); a.set_xlim(0, 100); a.set_ylim(-1.5, len(M) - .5)
a.set_xlabel('drop in history sensitivity (%)'); a.legend(frameon=False, fontsize=6.5, loc='lower right', title='swapped:', title_fontsize=6.5)
a.set_title('(b) median over clips, set 2', fontsize=8)
plt.tight_layout(pad=.3); plt.savefig('paper/figs/fig_video.pdf', dpi=300); print('ok')
