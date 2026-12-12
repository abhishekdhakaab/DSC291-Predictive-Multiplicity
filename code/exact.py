"""Exact per-person ambiguity for linear classifiers (FlipMIP, Marx et al. 2020, Eq. 4).

For test person j: min_{w,b} #training errors  s.t.  sign(w.x_j + b) != h0(x_j).
Person j is ambiguous at tolerance eps iff the optimum <= floor(n (R0 + eps)).
Solved with HiGHS (scipy.optimize.milp) under a time limit; we keep the incumbent
(upper bound) and the dual bound (lower bound), so each person is labelled
'ambiguous', 'not', or 'unknown' at every eps.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack, diags


def flip_mip(X, y, xj, s0, time_limit=60, gamma=1e-4):
    """X: n x d (no bias col), y in {0,1}, xj: d-vector, s0 = h0(x_j) in {0,1}.
    Returns (best_errors_found or None, lower_bound)."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    xb = np.append(xj, 1.0)
    ys = 2 * y - 1
    M = gamma + np.abs(Xb).sum(1) + 1.0
    # variables: w (d+1, continuous in [-1,1]), l (n, binary)
    nv = d + 1 + n
    c = np.concatenate([np.zeros(d + 1), np.ones(n)])
    # y_i (w.x_i) + M_i l_i >= gamma
    A1 = hstack([csr_matrix(ys[:, None] * Xb), diags(M)]).tocsr()
    cons = [LinearConstraint(A1, gamma, np.inf)]
    # flip: (2 s0 - 1) (w.x_j) <= -gamma
    a2 = np.concatenate([(2 * s0 - 1) * xb, np.zeros(n)])[None, :]
    cons.append(LinearConstraint(a2, -np.inf, -gamma))
    integrality = np.concatenate([np.zeros(d + 1), np.ones(n)])
    lb = np.concatenate([-np.ones(d + 1), np.zeros(n)])
    ub = np.concatenate([np.ones(d + 1), np.ones(n)])
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit, "disp": False, "mip_rel_gap": 0})
    best = None
    if res.x is not None:
        w = res.x[:d + 1]
        # re-count errors with the found w (robust to Big-M slack)
        pred = (Xb @ w > 0).astype(int)
        flipped = int(xb @ w > 0) != s0
        best = int((pred != y).sum()) if flipped else int(round(res.fun))
    lower = getattr(res, "mip_dual_bound", None)
    if lower is None or not np.isfinite(lower):
        lower = res.fun if res.status == 0 else 0.0
    return best, float(lower), int(res.status)
