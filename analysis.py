"""Turn runs/all_cifar10c_results.csv (made by evaluate.py) into tables and figures.

Use from a notebook:
    from analysis import analyze
    analyze()                       # saves everything to results/
    analyze(show=True)              # also displays the figures

Or from a terminal:
    python analysis.py
    python analysis.py --results runs/all_cifar10c_results.csv --out_dir results

Outputs (in out_dir):
  tables  : table_main, table_per_corruption, table_category   (.csv for analysis, .tex for the paper)
  figures : fig_per_corruption, fig_severity_overall, fig_severity_grid, fig_delta_heatmap   (.pdf + .png)

Conventions used throughout:
  * "mean +/- std" is over seeds (sample standard deviation, ddof=1; needs 2+ seeds).
  * Per-corruption accuracy = average over the 5 severity levels, computed separately for each
    seed, then summarized over seeds.
  * "Corrupted accuracy" = average over all 75 corruption settings (15 types x 5 severities).
  * The .tex tables use \\toprule/\\midrule/\\bottomrule, so add \\usepackage{booktabs} to your paper.
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Same 15 corruptions and order as evaluate.py (repeated here so this script stays lightweight).
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
# The four groups used by the CIFAR-10-C authors.
CATEGORIES = {
    "Noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "Blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "Weather": ["snow", "frost", "fog", "brightness"],
    "Digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
SEVERITIES = [1, 2, 3, 4, 5]
METHOD_ORDER = ["standard", "mixup", "cutmix"]
LABELS = {"standard": "Standard", "mixup": "MixUp", "cutmix": "CutMix"}
COLORS = {"standard": "#555555", "mixup": "#1f77b4", "cutmix": "#d95f02"}
MARKERS = {"standard": "o", "mixup": "s", "cutmix": "^"}


# ----------------------------------------------------------------------------- loading + helpers
def load_results(path):
    """Read the CSV into {method: {"seeds": [...], "clean": (S,), "corr": (S, 15, 5)}}."""
    raw = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["method"], {}).setdefault(int(r["seed"]), {})[
                (r["corruption"], int(r["severity"]))] = float(r["accuracy"])
    data = {}
    for method, by_seed in raw.items():
        seeds = sorted(by_seed)
        try:
            clean = np.array([by_seed[s][("clean", 0)] for s in seeds])
            corr = np.array([[[by_seed[s][(c, v)] for v in SEVERITIES] for c in CORRUPTIONS]
                             for s in seeds])
        except KeyError as e:
            raise ValueError(f"{method} seed {s} is missing the result {e} in {path}") from e
        data[method] = dict(seeds=seeds, clean=clean, corr=corr)
    ordered = {m: data[m] for m in METHOD_ORDER if m in data}
    ordered.update({m: data[m] for m in data if m not in ordered})
    return ordered


def mean_std(x, axis=0):
    """Mean and sample std (ddof=1) along an axis; std is NaN when there is only one seed."""
    x = np.asarray(x, dtype=float)
    mean = x.mean(axis=axis)
    std = x.std(axis=axis, ddof=1) if x.shape[axis] > 1 else np.full_like(mean, np.nan)
    return mean, std


def pretty(name):
    if name not in CORRUPTIONS:
        return name
    return name.replace("_", " ").capitalize().replace("Jpeg", "JPEG")


def label(m):
    return LABELS.get(m, m)


def pm_text(mean, std, digits=2):
    mean, std = float(mean), float(std)
    return f"{mean:.{digits}f}" if np.isnan(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


def write_csv(path, rows):
    clean_rows = [{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                   for k, v in r.items()} for r in rows]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(clean_rows[0].keys()))
        writer.writeheader()
        writer.writerows(clean_rows)


def write_latex(path, header, body, rule_before_last=False):
    lines = ["\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    for i, row in enumerate(body):
        if rule_before_last and i == len(body) - 1:
            lines.append("\\midrule")
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


def latex_cell(mean, std, digits, bold=False):
    mean, std = float(mean), float(std)
    text = f"{mean:.{digits}f}" if np.isnan(std) else f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"
    return f"\\textbf{{{text}}}" if bold else text


# ----------------------------------------------------------------------------- tables
def main_table(data):
    rows = []
    for m, d in data.items():
        corrupted = d["corr"].mean(axis=(1, 2))        # one number per seed (over all 75 settings)
        gap = d["clean"] - corrupted
        (cm, cs), (rm, rs), (gm, gs) = mean_std(d["clean"]), mean_std(corrupted), mean_std(gap)
        rows.append(dict(method=m, n_seeds=len(d["seeds"]),
                         clean_mean=cm, clean_std=cs, corrupted_mean=rm, corrupted_std=rs,
                         gap_mean=gm, gap_std=gs,
                         corrupted_per_seed=" ".join(f"{v:.2f}" for v in corrupted)))
    return rows


def group_table(data, groups, first_col):
    """One row per group of corruptions (a single corruption, or a category), plus an overall row.
    For each method: mean/std over seeds of the accuracy averaged over the group's corruptions
    and all 5 severities. Also the difference from the standard method, when it is present."""
    groups = dict(groups)
    groups["All corruptions"] = list(range(len(CORRUPTIONS)))
    stats = {}
    for m, d in data.items():
        per_seed = d["corr"].mean(axis=2)               # (seeds, 15): average over severities
        stats[m] = {g: mean_std(per_seed[:, idx].mean(axis=1)) for g, idx in groups.items()}
    rows = []
    for g in groups:
        row = {first_col: g}
        for m in data:
            row[f"{m}_mean"], row[f"{m}_std"] = stats[m][g]
        if "standard" in data:
            for m in data:
                if m != "standard":
                    row[f"{m}_minus_standard"] = stats[m][g][0] - stats["standard"][g][0]
        rows.append(row)
    return rows


def group_latex(path, rows, data, first_col, first_title):
    methods = list(data)
    deltas = [m for m in methods if m != "standard"] if "standard" in data else []
    header = [first_title] + [label(m) for m in methods] + [f"{label(m)} $-$ Std." for m in deltas]
    body = []
    for r in rows:
        best = int(np.argmax([r[f"{m}_mean"] for m in methods]))
        cells = [pretty(r[first_col])]
        cells += [latex_cell(r[f"{m}_mean"], r[f"{m}_std"], 1, bold=(i == best))
                  for i, m in enumerate(methods)]
        cells += [f"{r[f'{m}_minus_standard']:+.1f}" for m in deltas]
        body.append(cells)
    write_latex(path, header, body, rule_before_last=True)


def main_latex(path, rows):
    best_clean = int(np.argmax([r["clean_mean"] for r in rows]))
    best_corr = int(np.argmax([r["corrupted_mean"] for r in rows]))
    header = ["Method", "Clean acc. (\\%)", "Corrupted acc. (\\%)", "Clean $-$ corrupted"]
    body = []
    for i, r in enumerate(rows):
        body.append([label(r["method"]),
                     latex_cell(r["clean_mean"], r["clean_std"], 2, bold=(i == best_clean)),
                     latex_cell(r["corrupted_mean"], r["corrupted_std"], 2, bold=(i == best_corr)),
                     latex_cell(r["gap_mean"], r["gap_std"], 2)])
    write_latex(path, header, body)


def print_main_table(rows):
    print(f"{'method':10s} {'seeds':>5s}  {'clean acc (%)':>16s}  {'corrupted acc (%)':>18s}  "
          f"{'clean - corrupted':>18s}")
    for r in rows:
        print(f"{label(r['method']):10s} {r['n_seeds']:5d}  "
              f"{pm_text(r['clean_mean'], r['clean_std']):>16s}  "
              f"{pm_text(r['corrupted_mean'], r['corrupted_std']):>18s}  "
              f"{pm_text(r['gap_mean'], r['gap_std']):>18s}")
        print(f"{'':10s}  corrupted accuracy per seed: {r['corrupted_per_seed']}")


def print_group_table(rows, data, first_col, title):
    methods = list(data)
    deltas = [m for m in methods if m != "standard"] if "standard" in data else []
    print(f"\n{title}")
    print(f"{'':20s}" + "".join(f"{label(m):>16s}" for m in methods)
          + "".join(f"{label(m) + ' - Std':>16s}" for m in deltas))
    for r in rows:
        print(f"{pretty(r[first_col]):20s}"
              + "".join(f"{pm_text(r[f'{m}_mean'], r[f'{m}_std'], 1):>16s}" for m in methods)
              + "".join(f"{r[f'{m}_minus_standard']:>+16.1f}" for m in deltas))


def print_highlights(data):
    """Which method is best on each corruption, and the biggest gains/losses vs. standard."""
    means = {m: d["corr"].mean(axis=(0, 2)) for m, d in data.items()}   # (15,) per method
    best = [max(data, key=lambda m: means[m][i]) for i in range(len(CORRUPTIONS))]
    print("\nHighest mean accuracy (over severities and seeds), by corruption:")
    for m in data:
        print(f"  {label(m)}: {best.count(m)} of {len(CORRUPTIONS)} corruptions")
    if "standard" in data:
        for m in data:
            if m == "standard":
                continue
            diff = means[m] - means["standard"]
            order = np.argsort(diff)
            print(f"\n{label(m)} vs. Standard, per-corruption difference in points:")
            print("  largest gains : " + ", ".join(
                f"{pretty(CORRUPTIONS[i])} ({diff[i]:+.1f})" for i in order[::-1][:3]))
            print("  largest losses: " + ", ".join(
                f"{pretty(CORRUPTIONS[i])} ({diff[i]:+.1f})" for i in order[:3]))


# ----------------------------------------------------------------------------- figures
def save_fig(fig, out_dir, name, show, tight=True):
    if tight:
        fig.tight_layout()
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def severity_curve(d, corruption_idx=None):
    """(seeds, 6) accuracy at severity 0 (clean) through 5, for all corruptions or one of them."""
    corr = d["corr"].mean(axis=1) if corruption_idx is None else d["corr"][:, corruption_idx, :]
    return np.concatenate([d["clean"][:, None], corr], axis=1)


def plot_curve(ax, curve, m):
    x = np.arange(curve.shape[1])
    mean, std = mean_std(curve, axis=0)
    ax.plot(x, mean, color=COLORS.get(m), marker=MARKERS.get(m, "o"), markersize=3.5,
            linewidth=1.3, label=label(m))
    if not np.isnan(std).any():
        ax.fill_between(x, mean - std, mean + std, color=COLORS.get(m), alpha=0.2, linewidth=0)


def fig_per_corruption(data, out_dir, show):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    n, width, x = len(data), 0.8 / len(data), np.arange(len(CORRUPTIONS))
    for k, (m, d) in enumerate(data.items()):
        mean, std = mean_std(d["corr"].mean(axis=2), axis=0)
        ax.bar(x + (k - (n - 1) / 2) * width, mean, width, color=COLORS.get(m), label=label(m),
               yerr=None if np.isnan(std).any() else std, capsize=1.5, error_kw=dict(linewidth=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels([pretty(c) for c in CORRUPTIONS], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=n, frameon=False)
    save_fig(fig, out_dir, "fig_per_corruption", show)


def fig_severity_overall(data, out_dir, show):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for m, d in data.items():
        plot_curve(ax, severity_curve(d), m)
    ax.set_xlabel("Severity (0 = clean)")
    ax.set_ylabel("Mean accuracy (%)")
    ax.legend(frameon=False)
    save_fig(fig, out_dir, "fig_severity_overall", show)


def fig_severity_grid(data, out_dir, show):
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.8), sharey=True)
    for i, (ax, c) in enumerate(zip(axes.ravel(), CORRUPTIONS)):
        for m, d in data.items():
            plot_curve(ax, severity_curve(d, i), m)
        ax.set_title(pretty(c), fontsize=7.5)
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=7)
        if i >= 10:
            ax.set_xlabel("Severity", fontsize=7.5)
        if i % 5 == 0:
            ax.set_ylabel("Accuracy (%)", fontsize=7.5)
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=len(data), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_fig(fig, out_dir, "fig_severity_grid", show, tight=False)


def fig_delta_heatmap(data, out_dir, show):
    """Blue = better than the standard method, red = worse, per corruption and severity."""
    if "standard" not in data or len(data) < 2:
        return
    base = data["standard"]["corr"].mean(axis=0)                       # (15, 5)
    others = [m for m in data if m != "standard"]
    deltas = {m: data[m]["corr"].mean(axis=0) - base for m in others}
    vmax = max(np.abs(v).max() for v in deltas.values())
    fig, axes = plt.subplots(1, len(others), figsize=(3.6 * len(others) + 1.0, 4.6),
                             sharey=True, squeeze=False, layout="constrained")
    im = None
    for ax, m in zip(axes[0], others):
        im = ax.imshow(deltas[m], cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(SEVERITIES)))
        ax.set_xticklabels(SEVERITIES)
        ax.set_yticks(range(len(CORRUPTIONS)))
        ax.set_yticklabels([pretty(c) for c in CORRUPTIONS], fontsize=8)
        ax.set_xlabel("Severity")
        ax.set_title(f"{label(m)} $-$ Standard", fontsize=10)
        for i in range(len(CORRUPTIONS)):
            for j in range(len(SEVERITIES)):
                v = deltas[m][i, j]
                ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > 0.6 * vmax else "black")
    fig.colorbar(im, ax=axes[0].tolist(), label="Accuracy difference (points)", shrink=0.8)
    save_fig(fig, out_dir, "fig_delta_heatmap", show, tight=False)


# ----------------------------------------------------------------------------- main entry point
def analyze(results_csv="runs/all_cifar10c_results.csv", out_dir="results", show=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_results(results_csv)
    counts = {m: len(d["seeds"]) for m, d in data.items()}
    print(f"Loaded {results_csv}: seeds per method = {counts}")
    if len(set(counts.values())) > 1:
        print("WARNING: methods have different numbers of seeds; comparisons are less fair.")
    if min(counts.values()) < 2:
        print("NOTE: a method has only one seed, so its standard deviation is undefined (NaN).")

    # Tables
    rows = main_table(data)
    write_csv(out_dir / "table_main.csv", rows)
    main_latex(out_dir / "table_main.tex", rows)
    print_main_table(rows)

    per_corr = group_table(data, {c: [i] for i, c in enumerate(CORRUPTIONS)}, "corruption")
    write_csv(out_dir / "table_per_corruption.csv", per_corr)
    group_latex(out_dir / "table_per_corruption.tex", per_corr, data, "corruption", "Corruption")
    print_group_table(per_corr, data, "corruption", "Accuracy (%) by corruption (mean over severities)")

    cat_groups = {name: [CORRUPTIONS.index(c) for c in members] for name, members in CATEGORIES.items()}
    per_cat = group_table(data, cat_groups, "category")
    write_csv(out_dir / "table_category.csv", per_cat)
    group_latex(out_dir / "table_category.tex", per_cat, data, "category", "Category")
    print_group_table(per_cat, data, "category", "Accuracy (%) by corruption category")

    print_highlights(data)

    # Figures
    fig_per_corruption(data, out_dir, show)
    fig_severity_overall(data, out_dir, show)
    fig_severity_grid(data, out_dir, show)
    fig_delta_heatmap(data, out_dir, show)
    print(f"\nSaved tables and figures to {out_dir}/")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="runs/all_cifar10c_results.csv")
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--show", action="store_true", help="also display the figures")
    args = parser.parse_args()
    analyze(args.results, args.out_dir, args.show)