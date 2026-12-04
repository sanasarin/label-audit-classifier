"""Compare a Project 1 run folder with the supplied reference development run.

Usage:
    python analysis/compare_to_reference.py results/project1_development

Checks every metrics.csv row (matched on seed, scenario, method, budget),
the evaluation-only sensitivity CSV, and every *_selected.npy index file.
Timing columns are reported but not compared, because they depend on the
machine. Exit status is 1 if any non-timing value differs.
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


def compare_csv(name, key, ignore=(), atol=1e-12):
    ours, ref = read(RUN / name, key), read(REFERENCE / name, key)
    problems = []
    if set(ours) != set(ref):
        problems.append(f'{name}: row keys differ '
                        f'(missing {sorted(set(ref) - set(ours))}, extra {sorted(set(ours) - set(ref))})')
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
    return len(set(ours) & set(ref)), problems


def compare_selected():
    ref_files = sorted(p.name for p in REFERENCE.glob('*_selected.npy'))
    our_files = sorted(p.name for p in RUN.glob('*_selected.npy'))
    problems = [f'selected file missing or extra: {n}' for n in sorted(set(ref_files) ^ set(our_files))]
    for n in sorted(set(ref_files) & set(our_files)):
        if not np.array_equal(np.load(RUN / n), np.load(REFERENCE / n)):
            problems.append(f'selected indices differ: {n}')
    return len(set(ref_files) & set(our_files)), problems


def timing_summary():
    ours, ref = read(RUN / 'metrics.csv', KEY), read(REFERENCE / 'metrics.csv', KEY)
    for field in TIMING:
        a = sum(float(r[field]) for r in ours.values())
        b = sum(float(r[field]) for r in ref.values())
        print(f'  {field}: ours total {a:.3f} s, reference total {b:.3f} s (machine-dependent, not compared)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='run folder containing metrics.csv')
    RUN = parser.parse_args().run

    n_rows, p1 = compare_csv('metrics.csv', KEY, ignore=TIMING)
    n_sens, p2 = compare_csv('evaluation_only_sensitivity.csv', ('seed', 'scenario'))
    n_sel, p3 = compare_selected()
    problems = p1 + p2 + p3
    print(f'metrics.csv: {n_rows} rows compared')
    print(f'evaluation_only_sensitivity.csv: {n_sens} rows compared')
    print(f'*_selected.npy: {n_sel} files compared')
    timing_summary()
    for p in problems:
        print('DIFF', p)
    print('MATCH' if not problems else f'{len(problems)} differences')
    sys.exit(1 if problems else 0)
