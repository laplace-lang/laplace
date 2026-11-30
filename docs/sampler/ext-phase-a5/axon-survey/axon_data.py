import json, numpy as np, sys
out = sys.argv[1]
rng = np.random.default_rng(20261129)
N, P, H, M = 200, 2, 8, 1000
def draw(n):
    X = rng.normal(size=(n, P))
    f = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2 - 0.5
    return X, f
X, f = draw(N); Xt, ft = draw(M)
y = f + 0.3 * rng.normal(size=N); yt = ft + 0.3 * rng.normal(size=M)
mu, sd = y.mean(), y.std()
reg = dict(N=N, P=P, H=H, X=X.tolist(), y=((y - mu) / sd).tolist())
cls_eta = lambda f: 2 * f
yb = (rng.uniform(size=N) < 1 / (1 + np.exp(-cls_eta(f)))).astype(int)
ybt = (rng.uniform(size=M) < 1 / (1 + np.exp(-cls_eta(ft)))).astype(int)
cls = dict(N=N, P=P, H=H, X=X.tolist(), y=yb.tolist())
files = {
    "ex1": reg, "ex5": reg, "ex7": dict(reg, M=50, X_new=Xt[:50].tolist()),
    "ex2": cls, "ex4": dict(cls, L=1),
}
for k, d in files.items():
    json.dump(d, open(f"{out}/{k}.json", "w"))
# Held-out sets, standardised with the training mean and sd.
json.dump(dict(X=Xt.tolist(), y=((yt - mu) / sd).tolist()), open(f"{out}/test_reg.json", "w"))
json.dump(dict(X=Xt.tolist(), y=ybt.tolist()), open(f"{out}/test_cls.json", "w"))
print("class balance", yb.mean())
