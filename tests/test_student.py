"""Checks for the audit ranking in project1_label_audit/student.py.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import pathlib
import sys
import unittest

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'project1_label_audit'))

from common import classifier, load, student_module, validate_order  # noqa: E402
import student  # noqa: E402

# Records every file the interpreter opens while _AUDIT['on'] is set. Audit
# hooks see open() from any module (builtins, io, os, pathlib, numpy), so
# this cannot be bypassed the way patching builtins.open can. Hooks cannot
# be removed, so it is installed once and switched with the flag.
_AUDIT = {'on': False, 'paths': []}


def _audit_hook(event, args):
    if _AUDIT['on'] and event == 'open':
        _AUDIT['paths'].append(str(args[0]))


sys.addaudithook(_audit_hook)

DATASET = 'asymmetric_841.npz'


def _inputs(name=DATASET):
    d = load(1, name)
    return d['X_train'], d['y_observed'], d['X_validation'], d['y_validation']


def _sklearn_fit(X, y):
    m = classifier()
    m.set_params(logisticregression__tol=1e-14, logisticregression__max_iter=100000)
    return m.fit(X.T, y)


def _sklearn_balanced_log_loss(model, Xv, yv):
    p = model.predict_proba(Xv.T)[:, 1]
    loss = np.where(yv == 1, -np.log(p), -np.log(1 - p))
    return 0.5 * (loss[yv == 0].mean() + loss[yv == 1].mean())


class TestSolver(unittest.TestCase):
    def test_newton_matches_course_learner(self):
        X, y, _, _ = _inputs()
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        b, iters = student._fit(student._design(X, mu, sd), y.astype(float),
                                np.zeros(X.shape[0] + 1))
        lr = _sklearn_fit(X, y).named_steps['logisticregression']
        ref = np.r_[lr.coef_.ravel(), lr.intercept_]
        self.assertLess(iters, student._MAX_ITER)
        np.testing.assert_allclose(b, ref, atol=1e-6)

    def test_gains_match_sklearn_refits(self):
        X, y, Xv, yv = _inputs()
        diag = {}
        gains = student.flip_gains(X, y, Xv, yv, diagnostics=diag)
        self.assertLess(diag['max_newton_steps'], student._MAX_ITER)
        self.assertLess(diag['max_abs_gradient'], 1e-8)
        L0 = _sklearn_balanced_log_loss(_sklearn_fit(X, y), Xv, yv)
        for i in [0, 1, int(np.argmax(gains)), int(np.argmin(gains))]:
            y_flip = y.copy()
            y_flip[i] = 1 - y_flip[i]
            ref = L0 - _sklearn_balanced_log_loss(_sklearn_fit(X, y_flip), Xv, yv)
            self.assertAlmostEqual(gains[i], ref, delta=1e-8)

    def test_constant_feature_is_handled_like_standard_scaler(self):
        # StandardScaler leaves a zero-variance feature unscaled instead of
        # dividing by zero; the solver must reproduce the same learner.
        X, y, Xv, yv = _inputs()
        X = np.vstack([X, np.full((1, X.shape[1]), 3.0)])
        Xv = np.vstack([Xv, np.full((1, Xv.shape[1]), 3.0)])
        gains = student.flip_gains(X, y, Xv, yv)
        self.assertTrue(np.isfinite(gains).all())
        L0 = _sklearn_balanced_log_loss(_sklearn_fit(X, y), Xv, yv)
        y_flip = y.copy()
        y_flip[0] = 1 - y_flip[0]
        ref = L0 - _sklearn_balanced_log_loss(_sklearn_fit(X, y_flip), Xv, yv)
        self.assertAlmostEqual(gains[0], ref, delta=1e-8)

    def test_nonconvergence_raises(self):
        X, y, _, _ = _inputs()
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        old = student._MAX_ITER
        student._MAX_ITER = 1
        try:
            with self.assertRaises(RuntimeError):
                student._fit(student._design(X, mu, sd), y.astype(float),
                             np.zeros(X.shape[0] + 1))
        finally:
            student._MAX_ITER = old


class TestRank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, y, Xv, yv = _inputs()
        rng = np.random.default_rng(0)
        cls.args = (X, y, Xv, yv, rng.uniform(0.01, 0.99, y.size))
        cls.order = student.rank(*cls.args, seed=841)

    def test_returns_integer_permutation(self):
        n = self.args[1].size
        self.assertTrue(np.issubdtype(self.order.dtype, np.integer))
        np.testing.assert_array_equal(np.sort(self.order), np.arange(n))

    def test_deterministic_and_seed_free(self):
        np.testing.assert_array_equal(self.order, student.rank(*self.args, seed=843))

    def test_order_is_score_then_error_prob_then_index(self):
        X, y, Xv, yv, p = self.args
        e = np.where(y == 1, 1 - p, p)
        score = e * student.flip_gains(X, y, Xv, yv)
        key = list(zip(-score[self.order], -e[self.order], self.order))
        self.assertEqual(key, sorted(key))

    def test_does_not_modify_inputs(self):
        copies = [a.copy() for a in self.args]
        student.rank(*self.args, seed=841)
        for a, c in zip(self.args, copies):
            np.testing.assert_array_equal(a, c)

    def test_opens_no_files(self):
        _AUDIT['paths'].clear()
        _AUDIT['on'] = True
        try:
            student.rank(*self.args, seed=841)
        finally:
            _AUDIT['on'] = False
        self.assertEqual(_AUDIT['paths'], [])

    def test_audit_hook_detects_file_access(self):
        # Guards the test above: the hook must see an ordinary data load.
        _AUDIT['paths'].clear()
        _AUDIT['on'] = True
        try:
            load(1, DATASET)
        finally:
            _AUDIT['on'] = False
        self.assertTrue(any(DATASET in p for p in _AUDIT['paths']))


class TestRunnerContract(unittest.TestCase):
    def test_rank_through_runner_loader(self):
        # Same module loading, inputs and validation as p1.py.
        seed = 842
        d = load(1, f'boundary_{seed}.npz')
        X, y = d['X_train'], d['y_observed']
        prob = cross_val_predict(
            classifier(), X.T, y,
            cv=StratifiedKFold(5, shuffle=True, random_state=seed),
            method='predict_proba')[:, 1]
        module = student_module(1)
        order = validate_order(
            module.rank(X.copy(), y.copy(), d['X_validation'].copy(),
                        d['y_validation'].copy(), prob.copy(), seed), len(y))
        self.assertEqual(order.shape, (y.size,))


if __name__ == '__main__':
    unittest.main()
