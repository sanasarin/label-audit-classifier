"""Compare a Project 1 run folder with the supplied reference development run.

Usage:
    python analysis/compare_to_reference.py results/project1_development

Checks every metrics.csv row (matched on seed, scenario, method, budget),
the evaluation-only sensitivity CSV, and every *_selected.npy index file
that the reference contains. Rows and files the reference does not have
(the student rule and its control, from --include-student) are listed but
are not differences. Timing columns are reported for the shared rows but
not compared, because they depend on the machine. Exit status is 1 if a
reference row or file is missing or any shared non-timing value differs.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'reference_results' / 'project1_development'
KEY = ('seed', 'scenario', 'method', 'budget')
TIMING = ('selection_seconds', 'fit_seconds')


def read(path, key):
    with Path(path).open() as f:
        return {tuple(r[k] for k in key): r for r in csv.DictReader(f)}


def compare_csv(run, name, key, ignore=(), atol=1e-12):
    ours, ref = read(run / name, key), read(REFERENCE / name, key)
    problems = []
    missing = sorted(set(ref) - set(ours))
    if missing:
        problems.append(f'{name}: reference rows missing from this run: {missing}')
    for k in sorted(set(ours) & set(ref)):
        for field, ref_value in ref[k].items():
            if field in key or field in ignore:
                continue
            a, b = ours[k].get(field), ref_value
            try:
                same = abs(float(a) - float(b)) <= atol
            except (TypeError, ValueError):
                same = a == b
            if not same:
                problems.append(f'{name} {k} {field}: ours={a} reference={b}')
    return len(set(ours) & set(ref)), len(set(ours) - set(ref)), problems


def compare_selected(run):
    ref_files = {p.name for p in REFERENCE.glob('*_selected.npy')}
    our_files = {p.name for p in run.glob('*_selected.npy')}
    problems = [f'reference selection file missing from this run: {n}' for n in sorted(ref_files - our_files)]
    for n in sorted(ref_files & our_files):
        if not np.array_equal(np.load(run / n), np.load(REFERENCE / n)):
            problems.append(f'selected indices differ: {n}')
    return len(ref_files & our_files), len(our_files - ref_files), problems


def timing_summary(run):
    ours, ref = read(run / 'metrics.csv', KEY), read(REFERENCE / 'metrics.csv', KEY)
    shared = set(ours) & set(ref)
    for field in TIMING:
        a = sum(float(ours[k][field]) for k in shared)
        b = sum(float(ref[k][field]) for k in shared)
        print(f'  {field} over shared rows: ours {a:.3f} s, reference {b:.3f} s '
              '(machine-dependent, not compared)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='run folder containing metrics.csv')
    run = parser.parse_args().run

    n_rows, x_rows, p1 = compare_csv(run, 'metrics.csv', KEY, ignore=TIMING)
    n_sens, _, p2 = compare_csv(run, 'evaluation_only_sensitivity.csv', ('seed', 'scenario'))
    n_sel, x_sel, p3 = compare_selected(run)
    problems = p1 + p2 + p3
    print(f'metrics.csv: {n_rows} rows compared, {x_rows} rows not in the reference')
    print(f'evaluation_only_sensitivity.csv: {n_sens} rows compared')
    print(f'*_selected.npy: {n_sel} files compared, {x_sel} files not in the reference')
    timing_summary(run)
    for p in problems:
        print('DIFF', p)
    print('MATCH' if not problems else f'{len(problems)} differences')
    sys.exit(1 if problems else 0)
