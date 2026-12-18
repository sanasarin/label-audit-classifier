"""Post hoc checks of the flip gains g used by rank() (quoted in report Section 3).

Uses only what rank() receives: X_train, y_observed, X_validation,
y_validation and p_oof (recomputed exactly as p1.py does). It reads no
oracle file and no test array, and it does not change the rule.

For each of the six datasets it reports:
  * solver diagnostics: most Newton steps in any fit, largest |gradient|
    at a stopping point;
  * agreement between the exact gains and two first-order influence
    approximations (one Newton step from the base fit, validation loss
    linearised): one holding the balanced class weights fixed, one with
    the weights recomputed after the flip. Spearman correlation with the
    exact g and overlap of the top-100 sets ordered as rank() orders them;
  * additivity: the validation-loss drop from flipping the rule's top k
    labels together, divided by the sum of their single-flip gains.

Usage: python analysis/flip_gain_checks.py [--output results/flip_gain_checks_dev]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import classifier, load, student_module, write_csv  # noqa: E402

SEEDS = (841, 842, 843)
SCENARIOS = ('asymmetric', 'boundary')
BUDGETS = (25, 50, 100)


def order_by(score, e):
    """rank()'s order: score desc, then e desc, then index asc."""
    return np.lexsort((np.arange(score.size), -e, -score))


def overlap(a, b, k):
    return len(set(a[:k]) & set(b[:k]))


def check(st, scenario, seed):
    d = load(1, f'{scenario}_{seed}.npz')
    X, y, Xv, yv = d['X_train'], d['y_observed'], d['X_validation'], d['y_validation']
    p_oof = cross_val_predict(classifier(), X.T, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                              method='predict_proba')[:, 1]
    e = np.where(y == 1, 1 - p_oof, p_oof)
    diag = {}
    g = st.flip_gains(X, y, Xv, yv, diagnostics=diag)
    order = st.rank(X, y, Xv, yv, p_oof, seed)

    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd == 0.0] = 1.0
    Z, Zv = st._design(X, mu, sd), st._design(Xv, mu, sd)
    yf, yvf = y.astype(float), yv.astype(float)
    P = st._penalty(Z.shape[0])
    b0, _ = st._fit(Z, yf, np.zeros(Z.shape[0]))
    L0 = st._balanced_log_loss(b0, Zv, yvf)
    s = st._balanced_weights(yf)
    p = expit(b0 @ Z)
    H = P + (Z * (s * p * (1 - p))) @ Z.T
    Hinv = np.linalg.inv(H)
    pv = expit(b0 @ Zv)
    w = np.where(yvf == 1, 0.5 / yvf.sum(), 0.5 / (1 - yvf).sum())
    grad_Lv = Zv @ (w * (pv - yvf))

    # First order, weights fixed: g_i ~ s_i (2 y_i - 1) grad_Lv' H^{-1} z_i.
    g_fixed = s * (2 * yf - 1) * (Z.T @ (Hinv @ grad_Lv))
    # First order, weights recomputed: one Newton step on the flipped objective.
    g_reweighted = np.empty(y.size)
    for i in range(y.size):
        y_flip = yf.copy()
        y_flip[i] = 1 - y_flip[i]
        grad_J = P @ b0 + Z @ (st._balanced_weights(y_flip) * (p - y_flip))
        g_reweighted[i] = grad_Lv @ (Hinv @ grad_J)

    row = {'seed': seed, 'scenario': scenario,
           'n0_over_n1': float((y == 0).sum() / (y == 1).sum()),
           'validation_class1': int(yv.sum()),
           'max_newton_steps': diag['max_newton_steps'],
           'max_abs_gradient': float(diag['max_abs_gradient']),
           'score_ties': int(y.size - np.unique(e * g).size),
           'spearman_fixed_weights': float(spearmanr(g, g_fixed)[0]),
           'top100_overlap_fixed_weights': overlap(order, order_by(e * g_fixed, e), 100),
           'spearman_reweighted': float(spearmanr(g, g_reweighted)[0]),
           'top100_overlap_reweighted': overlap(order, order_by(e * g_reweighted, e), 100)}
    for k in BUDGETS:
        idx = order[:k]
        y_flip = yf.copy()
        y_flip[idx] = 1 - y_flip[idx]
        b_k, _ = st._fit(Z, y_flip, b0)
        joint = L0 - st._balanced_log_loss(b_k, Zv, yvf)
        row[f'joint_over_sum_{k}'] = float(joint / g[idx].sum())
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'flip_gain_checks_dev')
    args = parser.parse_args()
    st = student_module(1)
    rows = [check(st, scenario, seed) for scenario in SCENARIOS for seed in SEEDS]
    write_csv(args.output / 'flip_gain_checks.csv', rows)
    for r in rows:
        print(f"{r['scenario']:10s} {r['seed']}  n0/n1 {r['n0_over_n1']:.2f}  "
              f"steps {r['max_newton_steps']}  |grad| {r['max_abs_gradient']:.1e}  ties {r['score_ties']}  "
              f"fixed: rho {r['spearman_fixed_weights']:.4f} top100 {r['top100_overlap_fixed_weights']:3d}  "
              f"reweighted: rho {r['spearman_reweighted']:.4f} top100 {r['top100_overlap_reweighted']:3d}  "
              f"joint/sum k=25,50,100: {r['joint_over_sum_25']:.2f} {r['joint_over_sum_50']:.2f} "
              f"{r['joint_over_sum_100']:.2f}")


if __name__ == '__main__':
    main()
