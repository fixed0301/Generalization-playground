"""Real-data experiments for the post: handwritten digits (UCI / scikit-learn `load_digits`, 1,797 images of 8x8 pixels).

Model: a two-layer network 64 -> p ReLU units -> 10 outputs. The first layer is random and frozen;
the output layer is trained on one-hot labels with squared loss, from zero, by gradient descent.
"Trained to convergence" = the limit of that gradient descent: least squares when p <= n, and the
minimum-norm interpolating solution when p > n. Training-time curves use the exact gradient-descent
trajectory, which this script checks against explicit gradient-descent steps.

Writes assets/data-real.js. Needs numpy and scikit-learn. Runs in about 3 minutes on 2 CPU cores."""
import numpy as np, json, base64, os, time
from sklearn.datasets import load_digits

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'data-real.js')
d = load_digits(); X = d.data / 16.0; y = d.target; IMG = d.data.astype(np.uint8)
perm = np.random.default_rng(0).permutation(len(X))
X, y, IMG = X[perm], y[perm], IMG[perm]
Xtr, ytr, Xte, yte, IMGte = X[:1000], y[:1000], X[1000:], y[1000:], IMG[1000:]
mu = Xtr.mean(0); Xtr = Xtr - mu; Xte = Xte - mu
YTE = np.eye(10)[yte]
EPS = 1e-8

def setup(n, P, noise, seed):
    r = np.random.default_rng(seed)
    idx = r.choice(1000, n, replace=False); Xn = Xtr[idx]; yn = ytr[idx].copy()
    flip = r.random(n) < noise; yn[flip] = r.integers(0, 10, flip.sum())        # label noise: random labels
    W = r.standard_normal((64, P)) * 2 / np.sqrt(64); b = r.standard_normal(P) * 0.5   # frozen first layer
    return np.maximum(Xn @ W + b, 0), np.eye(10)[yn], np.maximum(Xte @ W + b, 0)

def fit_predict(F, Y, Ft, p):
    n = F.shape[0]; A = F[:, :p]
    if p <= n:
        G = A.T @ A; coef = np.linalg.solve(G + EPS * np.trace(G) / p * np.eye(p), A.T @ Y)
        pr_tr = A @ coef; pr = Ft[:, :p] @ coef
    else:
        K = A @ A.T; c = np.linalg.solve(K + EPS * np.trace(K) / n * np.eye(n), Y)
        pr_tr = K @ c; pr = Ft[:, :p] @ (A.T @ c)
    return pr, pr_tr

def err(pr, labels): return float((pr.argmax(1) != labels).mean() * 100)

t0 = time.time()
# 1) model-size sweep at n = 400, four label-noise levels: medians over 5 random first layers / subsets
N1 = 400
ps1 = sorted(set(int(v) for v in np.round(np.logspace(1, np.log10(4000), 110))))
noises = [0.0, 0.1, 0.2, 0.3]
curves, train_curves, preds = {}, {}, {}
for nz in noises:
    te_all, tr_all = [], []
    for s in range(5):
        F, Y, Ft = setup(N1, max(ps1), nz, 100 + s); te, tr, pl = [], [], []
        for p in ps1:
            pr, prt = fit_predict(F, Y, Ft, p); te.append(err(pr, yte)); tr.append(err(prt, Y.argmax(1)))
            if s == 0: pl.append(pr.argmax(1).astype(np.uint8))
        te_all.append(te); tr_all.append(tr)
        if s == 0: preds[str(nz)] = base64.b64encode(np.stack(pl).tobytes()).decode()
    curves[str(nz)] = [round(v, 2) for v in np.median(te_all, 0)]
    train_curves[str(nz)] = [round(v, 2) for v in np.median(tr_all, 0)]
    print('sweep noise', nz, f'{time.time()-t0:.0f}s', flush=True)

# 2) (p, n) surface, label noise 0 and 0.2, medians over 3 seeds
ns2 = list(range(50, 1001, 50))
ps2 = sorted(set(int(v) for v in np.round(np.logspace(1, np.log10(4000), 36))))
grids = {}
for nz in [0.0, 0.2]:
    G = []
    for n in ns2:
        rows = []
        for s in range(3):
            F, Y, Ft = setup(n, max(ps2), nz, 500 + s)
            rows.append([err(fit_predict(F, Y, Ft, p)[0], yte) for p in ps2])
        G.append([round(v, 1) for v in np.median(rows, 0)])
    grids[str(nz)] = G
    print('grid noise', nz, f'{time.time()-t0:.0f}s', flush=True)

# 3) training time: gradient descent from zero on the output layer, n = 400, label noise 0.2
ts = [10 ** (e / 10) for e in range(0, 81)]
def gd_curve(p, seed):
    F, Y, Ft = setup(N1, p, 0.2, seed)
    # exact trajectory: w_t = V diag((1-(1-eta*s^2)^t)/s^2) V^T A^T Y  (eta = 1/s_max^2)
    U, S, Vt = np.linalg.svd(F, full_matrices=False); eta = 1 / S[0] ** 2; UY = U.T @ Y
    out, tr = [], []
    for t in ts:
        g = (1 - (1 - eta * S ** 2) ** t) / S
        w_t = Vt.T @ (g[:, None] * UY)
        out.append(err(Ft @ w_t, yte)); tr.append(err(F @ w_t, Y.argmax(1)))   # train error is measured on the (noisy) training labels
    # check against explicit gradient-descent steps
    w = np.zeros((p, 10))
    for step in range(1, 301):
        w -= eta * F.T @ (F @ w - Y)
    g = (1 - (1 - eta * S ** 2) ** 300) / S
    assert np.allclose(w, Vt.T @ (g[:, None] * UY), atol=1e-6), 'closed form does not match explicit GD'
    return out, tr
gd_runs = {p: [gd_curve(p, 900 + s) for s in range(5)] for p in [100, 400, 4000]}
gd = {str(p): [round(v, 2) for v in np.median([r[0] for r in rs], 0)] for p, rs in gd_runs.items()}
gd_train = {str(p): [round(v, 2) for v in np.median([r[1] for r in rs], 0)] for p, rs in gd_runs.items()}
print('gd done', f'{time.time()-t0:.0f}s', flush=True)

# 4) width x training time: test error of the gradient-descent trajectory, n = 400, label noise 0 and 0.2
ps4 = sorted(set([400] + [int(v) for v in np.round(np.logspace(1, np.log10(4000), 50))]))
def width_time(noise, seed):
    F, Y, Ft = setup(N1, max(ps4), noise, seed); rows = []
    for p in ps4:
        U, S, Vt = np.linalg.svd(F[:, :p], full_matrices=False); eta = 1 / S[0] ** 2; UY = U.T @ Y
        rows.append([err(Ft[:, :p] @ (Vt.T @ (((1 - (1 - eta * S ** 2) ** t) / S)[:, None] * UY)), yte) for t in ts])
    return rows
wt = {str(nz): [[round(v, 1) for v in r] for r in np.median([width_time(nz, 700 + s) for s in range(5)], 0)] for nz in [0.0, 0.2]}
print('width x time done', f'{time.time()-t0:.0f}s', flush=True)

data = {'n1': N1, 'ps1': ps1, 'noises': noises, 'curves': curves, 'train': train_curves, 'preds': preds,
        'labels': base64.b64encode(yte.astype(np.uint8).tobytes()).decode(),
        'imgs': base64.b64encode(IMGte.tobytes()).decode(), 'ntest': int(len(yte)),
        'ns2': ns2, 'ps2': ps2, 'grids': grids, 'ts': ts, 'gd': gd, 'gd_train': gd_train, 'ps4': ps4, 'wt': wt}
open(OUT, 'w').write('window.REAL=' + json.dumps(data, separators=(',', ':')) + ';\n')
print('wrote', OUT, os.path.getsize(OUT) // 1024, 'KB')
