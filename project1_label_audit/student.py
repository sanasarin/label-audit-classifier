"""Static audit ranking by expected correction value.

X_train: 8 by n; y_observed: n. X_validation and y_validation are
the separate allowance of 200 clean labels. p_oof contains predictions
made without fitting each observation's own label. Return a permutation
of 0,...,n-1. The runner reveals clean labels only after selections.

Rule
----
The error_score baseline ranks by e_i, the out-of-fold probability of the
other class (e_i = 1 - p_oof_i if y_i = 1, else p_oof_i). That ignores
what a correction would do to the learner. This rule instead ranks by the
expected improvement in validation loss if the expert reviews point i:

    score_i = e_i * g_i

where g_i is the decrease in class-balanced validation log-loss when
label i is flipped and the course learner is refit. If the label was
already correct the expert changes nothing, so the expected gain of a
review is e_i * g_i + (1 - e_i) * 0.

e_i is used exactly as error_score uses it, so the only difference from
that baseline is g_i. It is not a calibrated P(label wrong): the learner
is fit with balanced class weights, so p_oof behaves as if both classes
had prior 1/2. This overstates e_i for observed class 0 relative to
observed class 1.

The learner is StandardScaler + LogisticRegression(C=1, balanced). With
Z = [standardised X; 1] ((d+1) by n), sklearn minimises

    J(b) = 0.5 * b' P b + sum_i s_i * l_i(b),
    P = diag(1, ..., 1, 0)  (intercept not penalised),
    s_i = n / (2 * n_{y_i})  (balanced weights, recomputed from y),
    l_i = cross-entropy of y_i against sigmoid(b' z_i).

We solve it by Newton-Raphson / IRLS:

    grad = P b + Z (s * (p - y))
    H    = P + Z diag(s * p * (1 - p)) Z'
    b   <- b - H^{-1} grad

stopping when max |step| < 1e-11; failing to stop within 100 iterations
raises an error rather than returning an unconverged fit. Each refit is
warm-started at the base fit, so it takes only a few steps. As in
StandardScaler, a zero-variance feature is centred but not scaled.

Pseudocode
----------
    mu, sd <- row mean and std of X_train          (label-free)
    Z, Zv  <- [ (X - mu)/sd ; 1 ]  for train and validation
    b0     <- Newton fit on (Z, y_observed)
    L0     <- balanced validation log-loss of b0
    for i in 1..n:
        y' <- y_observed with y'_i = 1 - y_i
        b_i <- Newton fit on (Z, y'), warm-started at b0
        g_i <- L0 - balanced validation log-loss of b_i
    e_i <- 1 - p_oof_i if y_i = 1 else p_oof_i
    order by score = e * g (desc), then e (desc), then index (asc)

Only X_train, y_observed, X_validation, y_validation and p_oof are used.
No oracle, test or evaluation output is read. The rule is deterministic,
so seed is unused. Because g uses the same 200 validation labels that the
development split scores on, development results are optimistic.
"""
import numpy as np
from scipy.special import expit

_TOL = 1e-11
_MAX_ITER = 100


def _design(X, mu, sd):
    """Standardise a d by n matrix and append an intercept row."""
    return np.vstack([(X - mu) / sd, np.ones((1, X.shape[1]))])


def _penalty(dim):
    """L2 penalty matrix: identity on the weights, zero on the intercept."""
    P = np.eye(dim)
    P[-1, -1] = 0.0
    return P


def _balanced_weights(y):
    n = y.size
    n1 = y.sum()
    return np.where(y == 1, n / (2.0 * n1), n / (2.0 * (n - n1)))


def _gradient(b, Z, y, s, P):
    return P @ b + Z @ (s * (expit(b @ Z) - y))


def _fit(Z, y, b0):
    """Newton-Raphson for the penalised, class-weighted logistic objective.

    Returns the coefficients and the number of Newton steps taken.
    """
    P = _penalty(Z.shape[0])
    s = _balanced_weights(y)
    b = b0.copy()
    for it in range(1, _MAX_ITER + 1):
        p = expit(b @ Z)
        grad = P @ b + Z @ (s * (p - y))
        H = P + (Z * (s * p * (1.0 - p))) @ Z.T
        step = np.linalg.solve(H, grad)
        b = b - step
        if np.abs(step).max() < _TOL:
            return b, it
    raise RuntimeError(f'Newton-Raphson did not converge in {_MAX_ITER} iterations.')


def _balanced_log_loss(b, Zv, yv):
    """0.5 * (mean loss on class 0 + mean loss on class 1)."""
    z = b @ Zv
    loss = np.where(yv == 1, np.logaddexp(0.0, -z), np.logaddexp(0.0, z))
    return 0.5 * (loss[yv == 0].mean() + loss[yv == 1].mean())


def flip_gains(X_train, y_observed, X_validation, y_validation, diagnostics=None):
    """g_i = validation loss before minus after flipping label i and refitting.

    If diagnostics is a dict, it is filled with the largest number of Newton
    steps used by any fit and the largest gradient entry at a stopping point.
    """
    y = np.asarray(y_observed, dtype=float)
    yv = np.asarray(y_validation, dtype=float)
    mu = X_train.mean(axis=1, keepdims=True)
    sd = X_train.std(axis=1, keepdims=True)
    sd[sd == 0.0] = 1.0
    Z = _design(X_train, mu, sd)
    Zv = _design(X_validation, mu, sd)

    P = _penalty(Z.shape[0])

    b0, max_iter = _fit(Z, y, np.zeros(Z.shape[0]))
    max_grad = np.abs(_gradient(b0, Z, y, _balanced_weights(y), P)).max()
    L0 = _balanced_log_loss(b0, Zv, yv)

    gains = np.empty(y.size)
    for i in range(y.size):
        y_flip = y.copy()
        y_flip[i] = 1.0 - y_flip[i]
        b_i, iters = _fit(Z, y_flip, b0)
        gains[i] = L0 - _balanced_log_loss(b_i, Zv, yv)
        if diagnostics is not None:
            max_iter = max(max_iter, iters)
            g = _gradient(b_i, Z, y_flip, _balanced_weights(y_flip), P)
            max_grad = max(max_grad, np.abs(g).max())
    if diagnostics is not None:
        diagnostics.update(max_newton_steps=max_iter, max_abs_gradient=max_grad)
    return gains


def rank(X_train, y_observed, X_validation, y_validation, p_oof, seed):
    y = np.asarray(y_observed)
    p = np.asarray(p_oof, dtype=float)
    error_prob = np.where(y == 1, 1.0 - p, p)
    gains = flip_gains(X_train, y, X_validation, y_validation)
    score = error_prob * gains
    order = np.lexsort((np.arange(y.size), -error_prob, -score))
    return order.astype(np.int64)
