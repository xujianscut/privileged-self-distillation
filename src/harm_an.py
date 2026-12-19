import json, sys, numpy as np
E = sys.argv[1]; rng = np.random.default_rng(4)
def per(n):
    R = json.load(open(f'{E}/{n}/harm_rows.json')); V = sorted({r['video'] for r in R})
    g = lambda k: np.array([np.mean([r[k] for r in R if r['video'] == v]) for v in V])
    return V, dict(esG=g('esG'), esX=g('esX'), errG=g('errG'), sprG=g('sprG'))
def ci(x):
    b = [np.median(rng.choice(x, len(x))) for _ in range(3000)]; return '%.4f [%.4f, %.4f]' % (np.median(x), *np.percentile(b, [2.5, 97.5]))
V, b = per('base'); Ub = b['esX'] - b['esG']
print('base  esG', ci(b['esG']), ' U', ci(Ub), ' spread', ci(b['sprG']))
for n in ['prior', 'release', 'P8']:
    V2, m = per(n); assert V2 == V
    rel = m['esG'] / b['esG'] - 1; U = m['esX'] - m['esG']
    print(f'{n:7s} esG {ci(m["esG"])}  D1 relΔesG {ci(rel)}  U {ci(U)}  U-Ubase {ci(U - Ub)}  spread {ci(m["sprG"])}')
