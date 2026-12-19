import os, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42})
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..') + '/'; o = json.load(open(P + 'results/numbers.json'))
r1 = json.load(open(P + 'results/rows_base.json')); V = sorted({r['video'] for r in r1}); assert len(V) == 16
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(width_ratios=[1, 1.25]))
a = ax[0]
for s in range(4):
    pv = np.array([np.median([r['ratio_corr'] for r in r1 if r['video'] == v and r['step'] == s]) for v in V])
    tl = np.array([int(v[:3]) < 10 for v in V])
    xs = s + np.linspace(-.18, .18, len(pv))
    a.scatter(xs[tl], pv[tl], s=9, c='C0', label='time-lapse' if s == 0 else None)
    a.scatter(xs[~tl], pv[~tl], s=9, c='C1', marker='^', label='talking face' if s == 0 else None)
    a.plot([s - .25, s + .25], [np.median(pv)] * 2, c='k', lw=1.2)
a.axhline(0, c='gray', lw=.5); a.set_xticks(range(4)); a.set_xticklabels(['1 (t=1000)', '2 (750)', '3 (500)', '4 (250)'])
a.set_xlabel('denoising step'); a.set_ylabel(r'$\|\hat b\| / \|s\|$'); a.set_ylim(0, 1); a.legend(frameon=False, loc='lower right', fontsize=7)
a.set_title('(a) prior-averaging bias before training', fontsize=8)
a = ax[1]
lab = dict(prior='unpaired (OPSD-V)', post='unpaired + SNIS', unif='unpaired + uniform', paired='paired, $t$=60', P8='paired, $t$=60, 8$\\times$lr', P8n='paired, $t$=250, 8$\\times$lr')
mk = dict(prior=('C3', 'o'), post=('C3', 's'), unif=('C3', 'D'), paired=('C0', 'o'), P8=('C0', 's'), P8n=('C0', 'D'))
for k in lab:
    h = np.array(o[k]['H_red']) * 100; x = o['dW'][k]; c, m = mk[k]
    a.errorbar(x, h[0], yerr=[[h[0] - h[1]], [h[2] - h[0]]], fmt=m, c=c, ms=4, capsize=2, lw=.8, label=lab[k])
a.set_xscale('log'); a.axhline(0, c='gray', lw=.5); a.set_xlabel(r'weight change $\|\Delta W\|_F$'); a.set_ylabel('drop in history sensitivity (%)')
a.set_xlim(.25, 30); a.set_ylim(-10, 60); a.legend(frameon=False, fontsize=6.3, loc='center left', bbox_to_anchor=(1.0, .5))
a.set_title('(b) forgetting after 200 iterations', fontsize=8)
os.makedirs('figs', exist_ok=True); plt.tight_layout(pad=.3); plt.savefig('figs/fig_video.pdf', dpi=300)
