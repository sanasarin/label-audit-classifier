"""Checks for the audit ranking in project1_label_audit/student.py.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import builtins
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'project1_label_audit'))

from common import classifier, load  # noqa: E402
import student  # noqa: E402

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

    def test_opens_no_oracle_or_test_file(self):
        opened = []
        real_open, real_load = builtins.open, np.load

        def spy_open(f, *a, **k):
            opened.append(str(f))
            return real_open(f, *a, **k)

        def spy_load(f, *a, **k):
            opened.append(str(f))
            return real_load(f, *a, **k)

        builtins.open, np.load = spy_open, spy_load
        try:
            student.rank(*self.args, seed=841)
        finally:
            builtins.open, np.load = real_open, real_load
        self.assertEqual(opened, [])


if __name__ == '__main__':
    unittest.main()
