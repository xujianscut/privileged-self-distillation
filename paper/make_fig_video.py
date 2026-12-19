"""Fig. 2 of the revised paper. Run make_table2.py first. usage: python paper/make_fig_video.py (from privsd/)"""
import json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42})
RV = 'results/rev'; o = json.load(open(f'{RV}/numbers.json'))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1, 1.2]))
a = ax[0]
for st, c, m, dx in [('set1', 'C0', 'o', -.12), ('set2', 'C1', '^', .12)]:
    R = json.load(open(f'{RV}/fixed/base/{st}/fixed_rows.json')); V = sorted({r['video'] for r in R}); assert len(V) == 16
    for s in range(4):
        pv = np.array([np.median([r['proj_old'] for r in R if r['video'] == v and r['step'] == s]) for v in V])
        assert abs(np.median(pv) - o[f'bias_{st}']['proj_old_by_step'][s]) < 1e-9
        xs = s + dx + np.linspace(-.07, .07, len(pv))
        a.scatter(xs, pv, s=7, c=c, marker=m, label=('clip set 1' if st == 'set1' else 'clip set 2') if s == 0 else None)
        a.plot([s + dx - .09, s + dx + .09], [np.median(pv)] * 2, c='k', lw=1.2)
a.axhline(0, c='gray', lw=.5); a.set_xticks(range(4))
a.set_xticklabels([r'1 ($\sigma$=1)', '2 (.94)', '3 (.83)', '4 (.63)'])
a.set_xlabel('denoising step'); a.set_ylabel(r'$\langle \bar d, s\rangle / \|s\|^2$'); a.set_ylim(0, 1.05)
a.legend(frameon=False, loc='lower right', fontsize=7)
a.set_title('(a) share of the correction along the prior average', fontsize=8)
a = ax[1]
M = [('release', 'released OPSD-V'), ('prior', 'unpaired (recipe)'), ('post', '+ SNIS weights'), ('unif', '+ uniform weights'),
     ('prior8_150', r'unpaired, 8$\times$lr'), ('P8_150', r'paired, 8$\times$lr')]
M = [(k, l) for k, l in M if k in o and 'fixed_set2' in o[k]]
assert len(M) >= 4, M
y = np.arange(len(M))[::-1]
for (k, l), yy in zip(M, y):
    for key, dy, c, lab in [('H_old', .14, 'C3', 'older chunks'), ('H_rec', -.14, 'C0', 'most recent chunk')]:
        h = np.array(o[k]['fixed_set2'][key]) * 100
        a.errorbar(h[0], yy + dy, xerr=[[h[0] - h[1]], [h[2] - h[0]]], fmt='o', c=c, ms=3.5, capsize=2, lw=.8,
                   label=lab if k == M[0][0] else None)
a.set_yticks(y); a.set_yticklabels([l for _, l in M]); a.axvline(0, c='gray', lw=.5)
a.set_xlabel('drop in history sensitivity on fixed inputs (%)'); a.set_xlim(-5, 100); a.set_ylim(-1.5, len(M) - .5); a.legend(frameon=False, fontsize=6.5, loc='lower right', title='swapped:', title_fontsize=6.5)
a.set_title('(b) sensitivity after training', fontsize=8)
plt.tight_layout(pad=.3); plt.savefig('paper/figs/fig_video.pdf', dpi=300)
print('ok', [k for k, _ in M])
