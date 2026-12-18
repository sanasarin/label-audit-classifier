"""Build the Section 4 figure and the results tables from the runner CSVs.

Every number in the printed tables is read from metrics.csv. The script
does not use oracle labels. In the report, method ``student`` is ECV and
``student_quota_control`` is ECV control.

Usage, from the repository root:

    python analysis/make_results.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "results" / "project1_test_final"
DEV = ROOT / "results" / "rank_review_dev"
SEEDS = (841, 842, 843)
BUDGETS = (0, 25, 50, 100)
SCENARIOS = ("asymmetric", "boundary")
FIELDS = (
    ("balanced_accuracy", "Balanced accuracy"),
    ("recall_1", "Minority recall"),
    ("wrong_labels_found", "Wrong labels found"),
)
METHODS = (
    ("student", "ECV", "#0072B2", "-"),
    ("student_quota_control", "ECV control", "#000000", "--"),
    ("error_score", "error score", "#E69F00", "-"),
    ("error_score_quota_control", "error-score control", "#D55E00", "--"),
    ("uncertainty", "uncertainty", "#009E73", "-"),
    ("random", "random", "#999999", ":"),
)


def load(folder):
    with (folder / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    return {
        (int(row["seed"]), row["scenario"], row["method"], int(row["budget"])): row
        for row in rows
    }


def value(table, seed, scenario, method, budget, field):
    return float(table[(seed, scenario, method, budget)][field])


def paired(table):
    """ECV minus error_score, and ECV minus ECV control, at budgets 25, 50, 100."""
    lines = []
    for scenario in SCENARIOS:
        for budget in (25, 50, 100):
            for seed in SEEDS:
                ecv = value(table, seed, scenario, "student", budget, "balanced_accuracy")
                error = value(table, seed, scenario, "error_score", budget, "balanced_accuracy")
                control = value(table, seed, scenario, "student_quota_control", budget, "balanced_accuracy")
                lines.append((scenario, budget, seed, ecv - error, ecv - control))
    return lines


def fmt(number):
    return f"{number:+.4f}"


def paired_table(lines, label, caption):
    by_key = {(scenario, budget, seed): (delta_es, delta_ctl) for scenario, budget, seed, delta_es, delta_ctl in lines}
    body = []
    for budget in (25, 50, 100):
        for seed in SEEDS:
            asymmetric = by_key[("asymmetric", budget, seed)]
            boundary = by_key[("boundary", budget, seed)]
            body.append(
                f"{budget} & {seed} & {fmt(asymmetric[0])} & {fmt(asymmetric[1])} & {fmt(boundary[0])} & {fmt(boundary[1])} \\\\"
            )
    counts = []
    for index, scenario in enumerate(SCENARIOS):
        chosen = [row for row in lines if row[0] == scenario]
        counts.append(sum(row[3] > 0 for row in chosen))
        counts.append(sum(row[4] > 0 for row in chosen))
    count_line = " & ".join(f"{count}/9" for count in counts)
    return f"""\\begin{{table}}[t]
\\centering\\tablesetup
\\caption{{{caption}}}\\label{{{label}}}
\\begin{{tabular}}{{ccrrrr}}
\\toprule
\\headrow & & \\multicolumn{{2}}{{c}}{{asymmetric}} & \\multicolumn{{2}}{{c}}{{boundary}}\\\\
\\cmidrule(lr){{3-4}}\\cmidrule(lr){{5-6}}
\\headrow budget & seed & $\\Delta_{{\\mathrm{{es}}}}$ & $\\Delta_{{\\mathrm{{ctl}}}}$ & $\\Delta_{{\\mathrm{{es}}}}$ & $\\Delta_{{\\mathrm{{ctl}}}}$\\\\
\\midrule
{chr(10).join(body)}
\\midrule
\\multicolumn{{2}}{{c}}{{cells $>0$}} & {count_line}\\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def triple(table, scenario, method, budget, field):
    return "/".join(
        str(int(value(table, seed, scenario, method, budget, field))) for seed in SEEDS
    )


def mix_table(table):
    rows = (
        ("ECV", "student"),
        ("ECV control", "student_quota_control"),
        ("\\texttt{error\\_score}", "error_score"),
        ("\\texttt{error\\_score} control", "error_score_quota_control"),
        ("uncertainty", "uncertainty"),
        ("random", "random"),
    )
    body = []
    for name, method in rows:
        cells = []
        for scenario in SCENARIOS:
            cells.append(triple(table, scenario, method, 100, "wrong_labels_found"))
            cells.append(triple(table, scenario, method, 100, "observed_class1_audits"))
        body.append(f"{name} & {' & '.join(cells)} \\\\")
    ecv_times = [
        value(table, seed, scenario, "student", 0, "selection_seconds")
        for scenario in SCENARIOS
        for seed in SEEDS
    ]
    error_times = [
        value(table, seed, scenario, "error_score", 0, "selection_seconds")
        for scenario in SCENARIOS
        for seed in SEEDS
    ]
    time_line = (
        f"selection time per ranking: ECV {min(ecv_times):.3f}--{max(ecv_times):.3f}~s; "
        f"\\texttt{{error\\_score}} {min(error_times):.3f}--{max(error_times):.3f}~s"
    )
    return f"""\\begin{{table}}[t]
\\centering\\tablesetup
\\caption{{Budget 100, test split. Wrong labels found and observed class-1 audits, seeds 841/842/843, and selection time.}}\\label{{tab:mix}}
\\begin{{tabular}}{{lcccc}}
\\toprule
\\headrow & \\multicolumn{{2}}{{c}}{{asymmetric}} & \\multicolumn{{2}}{{c}}{{boundary}}\\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}
\\headrow method & wrong found & class-1 audits & wrong found & class-1 audits\\\\
\\midrule
{chr(10).join(body)}
\\midrule
\\multicolumn{{5}}{{l}}{{{time_line}}}\\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""", min(ecv_times), max(ecv_times), min(error_times), max(error_times)


def recall_shift(table):
    higher_0 = lower_1 = 0
    exceptions = []
    for budget in (25, 50, 100):
        for seed in SEEDS:
            ecv_0 = value(table, seed, "asymmetric", "student", budget, "recall_0")
            ctl_0 = value(table, seed, "asymmetric", "student_quota_control", budget, "recall_0")
            ecv_1 = value(table, seed, "asymmetric", "student", budget, "recall_1")
            ctl_1 = value(table, seed, "asymmetric", "student_quota_control", budget, "recall_1")
            higher_0 += ecv_0 > ctl_0
            lower_1 += ecv_1 < ctl_1
            if not (ecv_1 < ctl_1):
                exceptions.append((seed, budget, ecv_1 - ctl_1))
    return higher_0, lower_1, exceptions


def plot(table, path):
    plt.rcParams.update({
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "serif",
    })
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.15), sharex=True)
    for row, scenario in enumerate(SCENARIOS):
        for col, (field, title) in enumerate(FIELDS):
            axis = axes[row, col]
            for method, name, color, style in METHODS:
                seed_rows = []
                for seed in SEEDS:
                    series = [value(table, seed, scenario, method, budget, field) for budget in BUDGETS]
                    seed_rows.append(series)
                    axis.plot(BUDGETS, series, color=color, ls=style, lw=0.7, alpha=0.35)
                mean = [sum(series[index] for series in seed_rows) / 3 for index in range(4)]
                axis.plot(BUDGETS, mean, color=color, ls=style, lw=1.7, label=name)
            axis.set_xticks(BUDGETS)
            axis.grid(alpha=0.25)
            if row == 1:
                axis.set_xlabel("Review budget")
            if col == 0:
                axis.set_ylabel(scenario.capitalize())
            if row == 0:
                axis.set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=160)
    plt.close(fig)


def summarise(name, lines):
    print(name)
    for scenario in SCENARIOS:
        chosen = [row for row in lines if row[0] == scenario]
        deltas_es = [row[3] for row in chosen]
        deltas_ctl = [row[4] for row in chosen]
        print(
            f"  {scenario}: Delta_es > 0 in {sum(item > 0 for item in deltas_es)}/9 "
            f"[{min(deltas_es):+.4f}, {max(deltas_es):+.4f}]; "
            f"Delta_ctl > 0 in {sum(item > 0 for item in deltas_ctl)}/9 "
            f"[{min(deltas_ctl):+.4f}, {max(deltas_ctl):+.4f}]; "
            f"Delta_ctl >= 0 in {sum(item >= 0 for item in deltas_ctl)}/9"
        )
    flat = [row[3] for row in lines] + [row[4] for row in lines]
    print(f"  largest |Delta| = {max(abs(item) for item in flat):.4f}")


def main():
    test = load(TEST)
    dev = load(DEV)
    figure = ROOT / "figures" / "test_curves.pdf"
    plot(test, figure)
    test_lines = paired(test)
    dev_lines = paired(dev)
    summarise("TEST", test_lines)
    summarise("DEV", dev_lines)
    higher_0, lower_1, exceptions = recall_shift(test)
    print(f"asymmetric recall_0 higher than control: {higher_0}/9")
    print(f"asymmetric recall_1 lower than control: {lower_1}/9")
    print("recall_1 exceptions (seed, budget, ECV - control):", exceptions)
    for scenario in SCENARIOS:
        means = []
        for method in ("student", "student_quota_control", "error_score"):
            ba = sum(value(test, seed, scenario, method, 100, "balanced_accuracy") for seed in SEEDS) / 3
            found = sum(value(test, seed, scenario, method, 100, "wrong_labels_found") for seed in SEEDS) / 3
            means.append(f"{method} BA {ba:.4f}, found {found:.1f}")
        print(f"{scenario} budget 100 means: " + "; ".join(means))
    mix, ecv_lo, ecv_hi, error_lo, error_hi = mix_table(test)
    print(f"selection seconds ECV {ecv_lo:.3f}-{ecv_hi:.3f}, error_score {error_lo:.3f}-{error_hi:.3f}")
    test_caption = (
        "Paired differences in test balanced accuracy, ECV minus the comparator, "
        "on identical datasets. $\\Delta_{\\mathrm{es}}$ subtracts \\texttt{error\\_score}. "
        "$\\Delta_{\\mathrm{ctl}}$ subtracts ECV control."
    )
    dev_caption = (
        "Development split, same paired differences as Table~\\ref{tab:paired}. "
        "These scores are optimistic: evaluation reuses the 200 validation labels used to compute $g_i$."
    )
    snippet = ROOT / "analysis" / "results_tables.tex"
    snippet.write_text(
        paired_table(test_lines, "tab:paired", test_caption)
        + "\n"
        + mix
        + "\n"
        + paired_table(dev_lines, "tab:paired-dev", dev_caption)
    )
    print(f"wrote {figure}")
    print(f"wrote {snippet}")


if __name__ == "__main__":
    main()
