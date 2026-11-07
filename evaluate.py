"""Evaluate trained models on clean CIFAR-10 and on CIFAR-10-C (15 corruptions x 5 severities).

Expects the run folders made by train.py:  runs/<method>_seed<seed>/final.pt

Use from a notebook:
    from evaluate import evaluate_run, evaluate_all_runs, summarize
    rows = evaluate_run("runs/standard_seed0", c_dir="data/CIFAR-10-C")   # one model
    rows = evaluate_all_runs("runs", c_dir="data/CIFAR-10-C")             # every finished run
    summarize(rows)

Or from a terminal:
    python evaluate.py --run runs/standard_seed0
    python evaluate.py --runs_dir runs

Output:
    runs/<run>/cifar10c_results.csv   one file per model (skipped next time unless --overwrite)
    runs/all_cifar10c_results.csv     every evaluated model combined (written by evaluate_all_runs)
Each row: method, seed, corruption, severity, accuracy (in percent).
The clean test set is stored as corruption="clean", severity=0.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from train import CIFAR_MEAN, CIFAR_STD, build_model, evaluate, get_loaders

# The 15 standard CIFAR-10-C corruptions. The download may contain a few extra files
# (e.g. speckle_noise, gaussian_blur, spatter, saturate); they are ignored on purpose.
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]
IMAGES_PER_SEVERITY = 10000   # each .npy holds 5 blocks of 10,000 images (severity 1 first)
FIELDS = ["method", "seed", "corruption", "severity", "accuracy"]


@torch.no_grad()
def accuracy_on_array(model, images, labels, device, batch_size=1000):
    """Accuracy (%) on uint8 images of shape (N, 32, 32, 3), with the SAME preprocessing the
    model saw in training: scale to [0, 1], then normalize with CIFAR_MEAN / CIFAR_STD."""
    model.eval()
    mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
    correct = 0
    for i in range(0, len(labels), batch_size):
        x = torch.from_numpy(np.array(images[i:i + batch_size])).to(device)  # np.array copies
        x = x.permute(0, 3, 1, 2).float().div(255.0)       # NHWC uint8 -> NCHW float in [0, 1]
        x = (x - mean) / std
        y = torch.from_numpy(labels[i:i + batch_size]).to(device)
        correct += (model(x).argmax(dim=1) == y).sum().item()
    return 100.0 * correct / len(labels)


def parse_run_name(name):
    """'cutmix_seed2' -> ('cutmix', 2)"""
    method, seed = name.rsplit("_seed", 1)
    return method, int(seed)


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with open(path, newline="") as f:
        return [dict(method=r["method"], seed=int(r["seed"]), corruption=r["corruption"],
                     severity=int(r["severity"]), accuracy=float(r["accuracy"]))
                for r in csv.DictReader(f)]


def evaluate_run(run_dir, c_dir="data/CIFAR-10-C", data_root="data", batch_size=1000,
                 overwrite=False):
    """Evaluate one trained model (run_dir/final.pt) on clean CIFAR-10 and all of CIFAR-10-C.
    Returns a list of result rows and saves them to run_dir/cifar10c_results.csv."""
    run_dir, c_dir = Path(run_dir), Path(c_dir)
    out_path = run_dir / "cifar10c_results.csv"
    if out_path.exists() and not overwrite:
        print(f"{run_dir.name}: already evaluated, loading saved results (overwrite=True to redo)")
        return read_rows(out_path)

    weights = run_dir / "final.pt"
    if not weights.exists():
        raise FileNotFoundError(f"{weights} not found. Has this run finished training?")
    missing = [c for c in CORRUPTIONS if not (c_dir / f"{c}.npy").exists()]
    if missing or not (c_dir / "labels.npy").exists():
        raise FileNotFoundError(
            f"Missing files in {c_dir}: {missing + ([] if (c_dir / 'labels.npy').exists() else ['labels.npy'])}. "
            "If the folder contains another CIFAR-10-C folder, point c_dir at the inner one.")

    method, seed = parse_run_name(run_dir.name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()

    # Clean test set, through the same loader code used during training.
    _, test_loader = get_loaders(data_root, batch_size=batch_size, num_workers=0)
    _, clean_acc = evaluate(model, test_loader, device)

    labels = np.load(c_dir / "labels.npy").astype(np.int64)
    assert len(labels) == 5 * IMAGES_PER_SEVERITY, f"labels.npy has {len(labels)} entries"
    assert np.array_equal(labels[:IMAGES_PER_SEVERITY], np.array(test_loader.dataset.targets)), \
        "CIFAR-10-C labels do not match the CIFAR-10 test set"

    print(f"{run_dir.name}: clean test accuracy {clean_acc:.2f}%")
    print(f"  {'corruption':18s}" + "".join(f"  sev{s}" for s in SEVERITIES))
    rows = [dict(method=method, seed=seed, corruption="clean", severity=0, accuracy=clean_acc)]
    for corruption in CORRUPTIONS:
        data = np.load(c_dir / f"{corruption}.npy", mmap_mode="r")
        assert data.shape == (5 * IMAGES_PER_SEVERITY, 32, 32, 3), \
            f"{corruption}.npy has unexpected shape {data.shape}"
        accs = []
        for severity in SEVERITIES:
            lo = (severity - 1) * IMAGES_PER_SEVERITY
            hi = severity * IMAGES_PER_SEVERITY
            acc = accuracy_on_array(model, data[lo:hi], labels[lo:hi], device, batch_size)
            accs.append(acc)
            rows.append(dict(method=method, seed=seed, corruption=corruption,
                             severity=severity, accuracy=acc))
        print(f"  {corruption:18s}" + "".join(f"  {a:5.1f}" for a in accs))

    corrupted = [r["accuracy"] for r in rows if r["corruption"] != "clean"]
    print(f"  mean accuracy over all {len(corrupted)} corruption settings: "
          f"{np.mean(corrupted):.2f}%")
    write_rows(out_path, rows)
    return rows


def evaluate_all_runs(runs_dir="runs", c_dir="data/CIFAR-10-C", data_root="data",
                      batch_size=1000, overwrite=False):
    """Evaluate every finished run folder (one containing final.pt) inside runs_dir, then write
    all results together to runs_dir/all_cifar10c_results.csv."""
    runs_dir = Path(runs_dir)
    run_dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir() and (d / "final.pt").exists())
    if not run_dirs:
        raise FileNotFoundError(f"No finished runs (folders containing final.pt) in {runs_dir}")
    all_rows = []
    for run_dir in run_dirs:
        all_rows += evaluate_run(run_dir, c_dir, data_root, batch_size, overwrite)
    write_rows(runs_dir / "all_cifar10c_results.csv", all_rows)
    print(f"\nWrote {len(all_rows)} rows for {len(run_dirs)} runs to "
          f"{runs_dir / 'all_cifar10c_results.csv'}")
    return all_rows


def summarize(rows):
    """Print, per method: clean accuracy and mean corruption accuracy (over all 75 corruption
    settings), as mean +/- standard deviation across seeds."""
    methods = sorted({r["method"] for r in rows})
    print(f"{'method':10s} {'seeds':>5s}  {'clean acc (%)':>16s}  {'mean corrupted acc (%)':>24s}")
    for m in methods:
        seeds = sorted({r["seed"] for r in rows if r["method"] == m})
        clean = [next(r["accuracy"] for r in rows
                      if r["method"] == m and r["seed"] == s and r["corruption"] == "clean")
                 for s in seeds]
        corrupted = [np.mean([r["accuracy"] for r in rows
                              if r["method"] == m and r["seed"] == s and r["corruption"] != "clean"])
                     for s in seeds]

        def fmt(v):
            sd = np.std(v, ddof=1) if len(v) > 1 else float("nan")
            return f"{np.mean(v):.2f} +/- {sd:.2f}"

        print(f"{m:10s} {len(seeds):5d}  {fmt(clean):>16s}  {fmt(corrupted):>24s}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="evaluate a single run folder, e.g. runs/standard_seed0")
    parser.add_argument("--runs_dir", default="runs", help="evaluate every finished run in here")
    parser.add_argument("--c_dir", default="data/CIFAR-10-C")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.run:
        result = evaluate_run(args.run, args.c_dir, args.data_root, overwrite=args.overwrite)
    else:
        result = evaluate_all_runs(args.runs_dir, args.c_dir, args.data_root,
                                   overwrite=args.overwrite)
    print()
    summarize(result)