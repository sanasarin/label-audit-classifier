"""Ablation: does calibrating the error probability change the audit ranking?

Usage (development split only):
    python analysis/calibration_ablation.py --output results/calibration_ablation_dev
    python analysis/calibration_ablation.py --output results/calibration_ablation_dev \
        --check results/rank_review_dev

The course learner uses balanced class weights, so p_oof behaves as if both
classes had prior 1/2. The prior-shift correction (Bayes' rule with the
observed class prior pi_1 = n_1 / n, as in lecture 1) is

    logit p_c = logit p_oof + log(pi_1 / pi_0).

It uses only the observed labels. Four static orders are compared, in a
2 x 2 design (value term yes/no, calibration yes/no):

    error_score             e    = error probability from p_oof
    error_score_calibrated  e_c  = error probability from p_c
    student                 e   * g   (the submitted rule)
    student_calibrated      e_c * g

g is the flip gain from project1_label_audit/student.py. Each order also
gets the runner's quota-matched control. The evaluation mirrors p1.py:
correct the selected labels with their clean values, refit the course
learner and score it on the 200 validation labels.

EVALUATION-ONLY: the clean training labels (*_oracle.npz) are read only
to apply corrections after an order is fixed and to count wrong labels
found. They never inform an order. Development scores reuse the
validation labels that g is computed from, so they are optimistic.

With --check, rows for error_score, student and their controls must
equal the runner's metrics.csv in that folder (timing ignored); a
mismatch exits with status 1.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import SEEDS, class_matched, classifier, load, metrics, student_module, write_csv  # noqa: E402

BUDGETS = (0, 25, 50, 100)
TIMING = ('selection_seconds', 'fit_seconds')


def error_prob(y, p):
    return np.where(y == 1, 1.0 - p, p)


def prior_corrected(p, y):
    pi1 = y.mean()
    return expit(logit(p) + np.log(pi1 / (1.0 - pi1)))


def ordered(score, e):
    """Score descending, then e descending, then index: the rule's tie-breaks."""
    return np.lexsort((np.arange(score.size), -e, -score))


def orders_for(d, seed, student):
    X, y = d['X_train'], d['y_observed']
    p = cross_val_predict(classifier(), X.T, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method='predict_proba')[:, 1]
    e = error_prob(y, p)
    e_c = error_prob(y, prior_corrected(p, y))
    g = student.flip_gains(X, y, d['X_validation'], d['y_validation'])
    return {
        # Same expression as p1.py, so the rows can be checked against the runner.
        'error_score': np.argsort(-e, kind='stable'),
        'error_score_calibrated': np.argsort(-e_c, kind='stable'),
        'student': ordered(e * g, e),
        'student_calibrated': ordered(e_c * g, e_c),
    }


def evaluate(seed, scenario, student):
    d = load(1, f'{scenario}_{seed}.npz')
    oracle = load(1, f'{scenario}_{seed}_oracle.npz')['y_clean']  # evaluation-only
    X, y = d['X_train'], d['y_observed']
    Xe, ye = d['X_validation'], d['y_validation']
    rows = []
    for method, order in orders_for(d, seed, student).items():
        for budget in BUDGETS:
            chosen = order[:budget]
            for label, ids in ((method, chosen),
                               (method + '_quota_control', class_matched(y, chosen, seed + 5000 + budget))):
                corrected = y.copy()
                corrected[ids] = oracle[ids]
                pred = classifier().fit(X.T, corrected).predict(Xe.T)
                rows.append({'seed': seed, 'scenario': scenario, 'method': label, 'budget': budget,
                             'wrong_labels_found': int(np.sum(y[ids] != oracle[ids])),
                             'observed_class1_audits': int(np.sum(y[ids] == 1)),
                             **metrics(ye, pred, [0, 1])})
    return rows


def check_against_runner(rows, runner_dir):
    key = ('seed', 'scenario', 'method', 'budget')
    with (runner_dir / 'metrics.csv').open() as f:
        ref = {tuple(r[k] for k in key): r for r in csv.DictReader(f)}
    compared, problems = 0, []
    for r in rows:
        k = tuple(str(r[c]) for c in key)
        if k not in ref:
            continue
        compared += 1
        for field, value in r.items():
            if field in key or field in TIMING:
                continue
            if abs(float(value) - float(ref[k][field])) > 1e-12:
                problems.append(f'{k} {field}: ablation={value} runner={ref[k][field]}')
    return compared, problems


def summary(rows):
    R = {(r['seed'], r['scenario'], r['method'], r['budget']): r for r in rows}
    methods = ('error_score', 'error_score_calibrated', 'student', 'student_calibrated')
    print('Balanced accuracy minus quota control at budgets 25 / 50 / 100; '
          'wrong labels found and observed class-1 audits at budget 100.')
    print('Development split: optimistic, the rule sees these validation labels.')
    for scenario in ('asymmetric', 'boundary'):
        for seed in SEEDS:
            print(f'{scenario} {seed}')
            for m in methods:
                diffs = ' / '.join(
                    f"{R[(seed, scenario, m, b)]['balanced_accuracy'] - R[(seed, scenario, m + '_quota_control', b)]['balanced_accuracy']:+.3f}"
                    for b in BUDGETS[1:])
                top = R[(seed, scenario, m, 100)]
                print(f'  {m:24s} {diffs}   found {top["wrong_labels_found"]:3d}   '
                      f'class-1 audits {top["observed_class1_audits"]:3d}   '
                      f'BA {top["balanced_accuracy"]:.3f}   recall_1 {top["recall_1"]:.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True, help='new folder for metrics.csv')
    parser.add_argument('--check', type=Path, help='runner output folder (with --include-student) to match')
    args = parser.parse_args()

    student = student_module(1)
    rows = [r for seed in SEEDS for scenario in ('asymmetric', 'boundary')
            for r in evaluate(seed, scenario, student)]
    write_csv(args.output / 'metrics.csv', rows)
    summary(rows)
    print(f'Wrote {args.output / "metrics.csv"} ({len(rows)} rows)')

    if args.check:
        compared, problems = check_against_runner(rows, args.check)
        for p in problems:
            print('DIFF', p)
        print(f'Runner check: {compared} rows compared, '
              + ('MATCH' if not problems else f'{len(problems)} differences'))
        if problems or compared == 0:
            sys.exit(1)


if __name__ == '__main__':
    main()
