"""
03b_check_solver.py -- checks the effective-resistance solver of 03_resistance_distance.py
against two exact dense answers on a small random grid: the Moore-Penrose pseudoinverse
(hermitian=True; the general SVD pinv is numerically unstable here and was a false alarm on the
first try) and inv(L + 11'/n) - 11'/n, (with a "river" column of high resistance). Prints the max relative error.
"""
import importlib.util, sys
from pathlib import Path
import numpy as np
from rasterio.transform import from_origin
spec = importlib.util.spec_from_file_location("rd", Path(__file__).with_name("03_resistance_distance.py"))
rd = importlib.util.module_from_spec(spec); spec.loader.exec_module(rd)
rng = np.random.default_rng(1)
R = 1 + rng.random((15, 18)); R[:, 9] = 500                 # a river down column 9
tr = from_origin(-60, 0, 0.05, 0.05)
L = rd.laplacian(R, tr)
nodes = rng.choice(R.size, 12, replace=False)
fast = rd.effective_resistance(L, nodes, ground=int(np.setdiff1d(np.arange(R.size), nodes)[0]))
Ld = L.toarray(); n = len(Ld)
Lp = np.linalg.pinv(Ld, hermitian=True)
J = np.ones((n, n)) / n
Lq = np.linalg.inv(Ld + J) - J
dq = np.diag(Lq)[nodes]
exact2 = dq[:, None] + dq[None, :] - 2 * Lq[np.ix_(nodes, nodes)]
d = np.diag(Lp)[nodes]
exact = d[:, None] + d[None, :] - 2 * Lp[np.ix_(nodes, nodes)]
iu = np.triu_indices(len(nodes), 1)
err = np.abs(fast[iu] - exact[iu]) / exact[iu]
cols = nodes % R.shape[1]
cross = (cols[iu[0]] < 9) != (cols[iu[1]] < 9)
print(f"max relative error vs dense pseudoinverse: {err.max():.2e}")
print(f"max relative error vs inv(L+J)-J: {(np.abs(fast[iu] - exact2[iu]) / exact2[iu]).max():.2e}")
print(f"mean R_eff same side of river: {exact[iu][~cross].mean():.3f}; across: {exact[iu][cross].mean():.3f}")
