# label-audit-classifier

STAT 841 (Fall 2026) final project, Project 1: Label Auditing.
Group: Sana Sarin, Aidan, Zuhayr.

A training set has some wrong labels, and an expert can review 0, 25, 50 or 100
of them. Each review costs one unit, even if the label turns out to be correct.
We write one static ranking rule that chooses which training labels to review.
The question is whether ranking by the likely value of a correction (how much
fixing that label changes the fixed learner) improves classification more than
ranking only by the probability that the label is wrong, and when it does not.

The benchmark (data, learner, baselines, quota-matched control and evaluation)
is the course starter package, release 2.0. Its exact settings are in
[SPECIFICATIONS.txt](SPECIFICATIONS.txt) (P1 section).

## Repository layout

| Path | Contents | Who edits it |
| --- | --- | --- |
| `run.py`, `common.py`, `p1.py` | Course runner, fixed learner, baselines, evaluation | Nobody (course files, unchanged) |
| `make_figures.py`, `prepare_data.py` | Course figure script and data generator | Nobody (course files, unchanged) |
| `project1_label_audit/data/` | Course data for seeds 841, 842, 843 | Nobody (course files, unchanged) |
| `project1_label_audit/student.py` | Our ranking rule, `rank()` | Us (the only course file we edit) |
| `reference_results/project1_development/` | Course reference run of the baselines | Nobody (course files, unchanged) |
| `analysis/` | Our analysis and plotting scripts | Us |
| `tests/` | Unit and runner-contract tests for `rank()` | Us |
| `figures/` | Figures used in the report | Us |
| `results/` | Run outputs (not committed; regenerate with the commands below) | Generated |

`verify.py` and `MANIFEST.json` from the starter package are not included,
because they also check the other four projects' files, which are not in this
repository. `verify.py` printed PASS on the original package before the
Project 1 files were copied here, and the copies are byte-identical.

## Setup

Tested on macOS with Python 3.12, CPU only. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` allows a range of versions. To use the exact versions the
course release was verified with (listed in
[environment_tested.txt](environment_tested.txt)), which reproduce the
reference metrics exactly, install these instead:

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 matplotlib==3.10.8
```

All commands below assume the virtual environment is active and are run from
the repository root.

## Running

### Baselines (development split)

```bash
python run.py --project 1 --split development
python make_figures.py --project 1 --split development
```

This runs the random, uncertainty and error_score rankings and the
quota-matched control for error_score, for all three seeds and both noise
mechanisms (asymmetric, boundary), at budgets 0, 25, 50 and 100. Outputs go to
`results/project1_development/`: `metrics.csv`, `run.json`,
`evaluation_only_sensitivity.csv`, one `*_selected.npy` file per
seed/scenario/method/budget, and `baseline_summary.png`.

### Our ranking rule (development split)

```bash
python run.py --project 1 --split development --include-student --output results/<experiment-name>
python make_figures.py --project 1 --split development --input results/<experiment-name>
```

This adds rows for `student` and `student_quota_control`. Use a separate
`--output` folder for every experiment, because a reused folder is overwritten.
Run all three seeds (omit `--seed`) for any comparison. `--seed 841` is for
debugging only.

Calibration ablation (error_score and our rule, each with and without a
prior-shift correction of `p_oof`; development split only, clean labels
used for evaluation only). The `--check` folder must be a run with
`--include-student`; the script exits 1 unless its uncalibrated rows equal
the runner's:

```bash
python analysis/calibration_ablation.py --output results/calibration_ablation_dev --check results/<experiment-name>
```

### Tests and checks

```bash
python -m unittest discover -s tests -v
python analysis/compare_to_reference.py results/<experiment-name>
```

The tests check that our Newton solver reproduces the course learner, that
the flip gains match scikit-learn refits, that `rank()` returns a valid,
seed-independent permutation in the documented order, that it opens no files
(so it cannot read oracle or test data), and that it works through the
runner's own loader. The comparison script checks that the baseline rows and
selections of any development run match the course reference exactly; rows
for our rule are listed as not in the reference.

### Worked example (notebook)

`analysis/worked_example.ipynb` picks two training points that error_score
and our rule rank in opposite orders (on `asymmetric_841`), shows the
arithmetic, checks it against scikit-learn refits and saves
`figures/worked_example_asymmetric_841.png`. Clean labels are read only in
its last, evaluation-only cell. It is committed with its outputs; to
re-run it headless:

```bash
python -m pip install nbclient==0.11.0 nbformat==5.11.1 ipykernel==7.4.0
jupyter execute --inplace analysis/worked_example.ipynb
```

### Final test run

Run this once only, after the code is frozen and the group has agreed:

```bash
python run.py --project 1 --split test --include-student --output results/project1_test_final
```

## Protocol rules we follow

- Only `project1_label_audit/student.py` is edited. The course files and the
  data are never changed.
- `rank(X_train, y_observed, X_validation, y_validation, p_oof, seed)` returns a
  permutation of all 2,000 training indices, best first, computed before any
  review (static, no adaptive querying).
- `rank()` and anything used to tune it never read `*_oracle.npz`, test data or
  evaluation outputs. Analysis scripts may use oracle labels only for
  diagnostics after the fact, and label them evaluation-only.
- Feature arrays are d by n (columns are observations). They are transposed
  only when calling scikit-learn.
- Development scores are measured on the same 200 clean validation labels that
  `rank()` receives. They are optimistic for any rule tuned on those labels and
  are reported with that caveat.
- Every seed is reported, including small or negative results.

## Data

Synthetic data generated by the course's `prepare_data.py`; see
[DATA_SOURCES.txt](DATA_SOURCES.txt) and [README.txt](README.txt).
