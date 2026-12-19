"""Toy 0: fixed points of privileged on-policy self-distillation for rectified flow.
x_t=(1-t)x0+t*eps, sample t:1->0. Teacher v(x,t|r)=(x-E[x0|x_t=x,r])/t (exact, GMM).
A flexible student trained by L2 on on-policy states converges to v_s(x,t)=E[target|x,t];
we compute that field for each target scheme and integrate the ODE.
"""
import numpy as np, json, sys
rng = np.random.default_rng(0)

def make_gmm(d, M, rad=4.0, s=0.3):
    if d == 2:
        ang = 2*np.pi*np.arange(M)/M
        mu = np.stack([rad*np.cos(ang), rad*np.sin(ang)], 1)
    else:
        mu = rng.normal(size=(M, d)); mu = rad*mu/np.linalg.norm(mu, axis=1, keepdims=True)
    pi = np.ones(M)/M
    return mu, s, pi

def post_mean_x0(x, t, w, m, S):
    """x:(N,d); components per point: w:(N,K), m:(N,K,d), S:(N,K,d) diagonal cov of x0|r.
    returns E[x0|x_t=x] and log p(x_t=x) (both under the conditional GMM)."""
    a = 1-t
    C = a*a*S + t*t                                   # (N,K,d)
    diff = x[:, None, :] - a*m
    logN = -0.5*np.sum(diff**2/C + np.log(2*np.pi*C), -1)
    lw = np.log(w+1e-300) + logN
    lse = np.logaddexp.reduce(lw, 1)
    resp = np.exp(lw - lse[:, None])
    Ex0k = m + a*S/C*diff
    return np.sum(resp[..., None]*Ex0k, 1), lse

class Task:
    """r types: 'label' (mode id), 'obs' (x0[:k_obs]+noise), 'full' (x0 itself)."""
    def __init__(s, mu, sd, pi, rtype, k_obs=1, tau=0.5):
        s.mu, s.sd, s.pi, s.rtype, s.k, s.tau = mu, sd, pi, rtype, k_obs, tau
        s.d = mu.shape[1]; s.M = len(pi)
    def sample_x0(s, n):
        z = rng.choice(s.M, n, p=s.pi); return s.mu[z] + s.sd*rng.normal(size=(n, s.d)), z
    def sample_r(s, n):
        x0, z = s.sample_x0(n)
        if s.rtype == 'label': return z
        if s.rtype == 'full': return x0
        return x0[:, :s.k] + s.tau*rng.normal(size=(n, s.k))
    def cond(s, r):
        """components of x0|r for array r (n,...) -> w(n,K), m(n,K,d), S(n,K,d)"""
        n = len(r); d = s.d
        if s.rtype == 'label':
            return np.ones((n, 1)), s.mu[r][:, None, :], np.full((n, 1, d), s.sd**2)
        if s.rtype == 'full':
            return np.ones((n, 1)), r[:, None, :], np.zeros((n, 1, d))
        k = s.k; v0 = s.sd**2
        lik = -0.5*np.sum((r[:, None, :] - s.mu[None, :, :k])**2, -1)/(v0+s.tau**2)
        lw = np.log(s.pi)[None] + lik; w = np.exp(lw - np.logaddexp.reduce(lw, 1)[:, None])
        m = np.repeat(s.mu[None], n, 0).copy(); S = np.full((n, s.M, d), v0)
        g = v0/(v0+s.tau**2)
        m[:, :, :k] = s.mu[None, :, :k] + g*(r[:, None, :] - s.mu[None, :, :k])
        S[:, :, :k] = v0*(1-g)
        return w, m, S
    def marginal(s, n):
        return np.tile(s.pi, (n, 1)), np.repeat(s.mu[None], n, 0), np.full((n, s.M, s.d), s.sd**2)

def field(task, x, t, scheme, K=8, B=4, R=256):
    N = len(x)
    if scheme == 'true':
        Ex0, _ = post_mean_x0(x, t, *task.marginal(N)); return (x-Ex0)/t
    if scheme == 'prior':      # E_{r~p(r)} v(x|r): average over R draws (shared across particles)
        r = task.sample_r(R); acc = np.zeros_like(x)
        for j in range(R):
            rj = r[j:j+1].repeat(N, 0) if r.ndim > 1 else np.full(N, r[j])
            Ex0, _ = post_mean_x0(x, t, *task.cond(rj)); acc += (x-Ex0)/t
        return acc/R
    # posterior SNIS with K candidates, averaged over B independent candidate sets
    acc = np.zeros_like(x)
    for b in range(B):
        vs, lws = [], []
        for k in range(K):
            r = task.sample_r(N)
            w, m, S = task.cond(r)
            Ex0, lp = post_mean_x0(x, t, w, m, S)
            v = (x-Ex0)/t
            if scheme == 'post_exact':
                lws.append(lp)
            else:                  # 'post_tweedie': N(x; (1-t)x0hat, t^2 I) using teacher's own x0hat
                lws.append(-0.5*np.sum((x-(1-t)*Ex0)**2, 1)/(t*t))
            vs.append(v)
        lw = np.stack(lws, 1); w = np.exp(lw - np.logaddexp.reduce(lw, 1)[:, None])
        acc += np.einsum('nk,knd->nd', w, np.stack(vs))
    return acc/B

def sample(task, scheme, N=2000, steps=100, **kw):
    x = rng.normal(size=(N, task.d)); ts = np.linspace(1, 1e-3, steps+1)
    for i in range(steps):
        t, tn = ts[i], ts[i+1]
        x = x + (tn-t)*field(task, x, t, scheme, **kw)
    return x

def metrics(task, x):
    D = np.linalg.norm(x[:, None, :]-task.mu[None], axis=-1); z = D.argmin(1); dmin = D.min(1)
    on = dmin < 3*task.sd*np.sqrt(task.d)
    cnt = np.bincount(z[on], minlength=task.M)/len(x)
    tv = 0.5*np.abs(cnt/ max(cnt.sum(), 1e-9) - task.pi).sum()
    xr, _ = task.sample_x0(len(x))
    def mmd(a, b):
        Z = np.concatenate([a, b]); sub = Z[rng.choice(len(Z), 1000, replace=False)]
        h = np.median(np.sum((sub[:, None]-sub[None])**2, -1))
        k = lambda p, q: np.exp(-np.sum((p[:, None]-q[None])**2, -1)/h).mean()
        return k(a, a)+k(b, b)-2*k(a, b)
    return dict(on_manifold=float(on.mean()), modes_hit=int((cnt > 0.25/task.M).sum()),
                mode_TV=float(tv), var_ratio=float(x.var(0).sum()/xr.var(0).sum()),
                mmd2=float(mmd(x[:1000], xr[:1000])))

if __name__ == '__main__':
    out = {}
    for d, M in [(2, 8), (16, 8)]:
        mu, sd, pi = make_gmm(d, M)
        for rtype, kw in [('label', {}), ('obs', dict(k_obs=1, tau=0.5)), ('full', {})]:
            task = Task(mu, sd, pi, rtype, **kw)
            for scheme, sk in [('true', {}), ('prior', dict(R=128)), ('post_exact', dict(K=8)),
                               ('post_tweedie', dict(K=8)), ('post_tweedie', dict(K=2))]:
                if scheme == 'true' and rtype != 'label': continue
                x = sample(task, scheme, **sk)
                key = f'd{d}/{rtype}/{scheme}' + (f'/K{sk["K"]}' if 'K' in sk else '')
                out[key] = metrics(task, x); print(key, out[key], flush=True)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else 'toy_results.json', 'w'), indent=1)
