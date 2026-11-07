"""Training: ResNet-18 from scratch on CIFAR-10 with three augmentation methods.

All methods use the standard augmentation (random crop with 4-pixel padding + horizontal flip).
  method="standard" : standard augmentation only (baseline)
  method="mixup"    : standard + MixUp   (Zhang et al., 2018)
  method="cutmix"   : standard + CutMix  (Yun et al., 2019)

Use from a notebook:
    from train import run_experiment, quick_test, preview_mixing
    preview_mixing("cutmix")                                  # look at mixed images
    quick_test("cutmix")                                      # 2-epoch run, saved in runs_test/
    history = run_experiment(method="cutmix", seed=0)         # full 200-epoch run

Or from a terminal:
    python train.py --method cutmix --seed 0 --epochs 200
    python train.py --method cutmix --epochs 2 --out_dir runs_test --no_resume   # quick test
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Per-channel mean/std of the CIFAR-10 training set.
# Reuse these EXACT values when evaluating on CIFAR-10-C so inputs are preprocessed identically.
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(num_classes=10):
    """ResNet-18 (untrained) adapted for 32x32 images.

    The standard torchvision version is designed for 224x224 ImageNet images: it opens with a
    7x7 stride-2 convolution and a max-pool, which shrink a 32x32 image too aggressively.
    Here the first layer is a 3x3 stride-1 convolution and the max-pool is removed.
    """
    model = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def get_loaders(data_root="data", batch_size=128, num_workers=2):
    normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),   # standard augmentation
        transforms.RandomHorizontalFlip(),      # standard augmentation
        transforms.ToTensor(),
        normalize,
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), normalize])  # no augmentation at test time

    train_set = datasets.CIFAR10(data_root, train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10(data_root, train=False, download=True, transform=test_tf)

    loader_args = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                       persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)
    return train_loader, test_loader


METHODS = ("standard", "mixup", "cutmix")


def rand_bbox(height, width, lam):
    """Random box covering about (1 - lam) of the image area, clipped to the image edges."""
    cut_ratio = math.sqrt(1.0 - lam)
    cut_h, cut_w = int(height * cut_ratio), int(width * cut_ratio)
    cy, cx = np.random.randint(height), np.random.randint(width)
    y1, y2 = int(np.clip(cy - cut_h // 2, 0, height)), int(np.clip(cy + cut_h // 2, 0, height))
    x1, x2 = int(np.clip(cx - cut_w // 2, 0, width)), int(np.clip(cx + cut_w // 2, 0, width))
    return y1, y2, x1, x2


def mix_batch(images, targets, method, alpha=1.0):
    """Apply MixUp or CutMix to a batch (already on the device, already augmented/normalized).

    Each image is paired with another image from the same batch (a random shuffle). One mixing
    ratio lam ~ Beta(alpha, alpha) is drawn per batch; alpha=1 means lam is uniform on (0, 1).
    Returns (mixed_images, targets_a, targets_b, lam). The loss is then
        lam * CE(outputs, targets_a) + (1 - lam) * CE(outputs, targets_b),
    which equals cross-entropy against the blended label  lam*y_a + (1-lam)*y_b.
    """
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(images.size(0), device=images.device)
    targets_b = targets[perm]

    if method == "mixup":
        # Pixel-by-pixel blend of the two images.
        mixed = lam * images + (1.0 - lam) * images[perm]
    elif method == "cutmix":
        # Paste a box from the partner image; lam is then reset to the exact area kept.
        height, width = images.size(2), images.size(3)
        y1, y2, x1, x2 = rand_bbox(height, width, lam)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm][:, :, y1:y2, x1:x2]
        lam = 1.0 - ((y2 - y1) * (x2 - x1)) / (height * width)
    else:
        raise ValueError(f"mix_batch only handles 'mixup' and 'cutmix', got '{method}'")
    return mixed, targets, targets_b, lam


def train_one_epoch(model, loader, optimizer, device, method="standard", alpha=1.0):
    """One pass over the training set. For mixup/cutmix, the reported train accuracy is
    weighted by lam (credit for each of the two labels in proportion to its share), so it is
    NOT directly comparable to the standard method's train accuracy."""
    model.train()
    total_loss, correct, n = 0.0, 0.0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if method == "standard":
            outputs = model(images)
            loss = F.cross_entropy(outputs, targets)
            correct += (outputs.argmax(dim=1) == targets).sum().item()
        else:
            images, targets_a, targets_b, lam = mix_batch(images, targets, method, alpha)
            outputs = model(images)
            loss = (lam * F.cross_entropy(outputs, targets_a)
                    + (1.0 - lam) * F.cross_entropy(outputs, targets_b))
            pred = outputs.argmax(dim=1)
            correct += (lam * (pred == targets_a).sum().item()
                        + (1.0 - lam) * (pred == targets_b).sum().item())
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        n += images.size(0)
    return total_loss / n, 100.0 * correct / n


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images)
        total_loss += F.cross_entropy(outputs, targets, reduction="sum").item()
        correct += (outputs.argmax(dim=1) == targets).sum().item()
        n += images.size(0)
    return total_loss / n, 100.0 * correct / n


def run_experiment(method="standard", seed=0, epochs=200, alpha=1.0, batch_size=128, lr=0.1,
                   momentum=0.9, weight_decay=1e-4, data_root="data", out_dir="runs",
                   num_workers=2, resume=True):
    """Train one model and save everything under  <out_dir>/<method>_seed<seed>/ .

    method: "standard", "mixup", or "cutmix". alpha is the Beta(alpha, alpha) mixing parameter
    used by mixup and cutmix (both papers use 1.0); it is ignored for "standard".

    Saves: checkpoint.pt (resume point, updated every epoch), final.pt (final weights),
    history.json (per-epoch loss/accuracy). If the run is interrupted, calling this again
    with the same arguments resumes from the last completed epoch.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got '{method}'")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    set_seed(seed)

    run_dir = Path(out_dir) / f"{method}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "checkpoint.pt"

    train_loader, test_loader = get_loaders(data_root, batch_size, num_workers)
    model = build_model().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                                weight_decay=weight_decay)
    # Learning rate divided by 10 at 50% and 75% of training (100 and 150 for 200 epochs).
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(0.5 * epochs), int(0.75 * epochs)], gamma=0.1)

    history, start_epoch = [], 0
    if resume and ckpt_path.exists():
        # weights_only=False: this is our own file, and newer PyTorch versions otherwise refuse
        # to unpickle the scheduler state.
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("total_epochs") == epochs:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            history, start_epoch = ckpt["history"], ckpt["epoch"] + 1
            print(f"Resuming {run_dir.name} from epoch {start_epoch}")
        else:
            print(f"Ignoring old checkpoint in {run_dir.name} (made for "
                  f"{ckpt.get('total_epochs')} epochs, not {epochs}); starting fresh")

    alpha_note = "" if method == "standard" else f", alpha={alpha}"
    print(f"{run_dir.name}: device={device}, epochs={epochs}, method={method}{alpha_note}")
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device,
                                                method=method, alpha=alpha)
        test_loss, test_acc = evaluate(model, test_loader, device)
        scheduler.step()

        history.append(dict(epoch=epoch + 1, train_loss=train_loss, train_acc=train_acc,
                            test_loss=test_loss, test_acc=test_acc))
        print(f"epoch {epoch + 1:3d}/{epochs}  train loss {train_loss:.3f} acc {train_acc:5.2f}  "
              f"test acc {test_acc:5.2f}  ({time.time() - t0:.0f}s)")

        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), history=history, epoch=epoch,
                        total_epochs=epochs),
                   ckpt_path)

    torch.save(model.state_dict(), run_dir / "final.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Done. Final-epoch clean test accuracy: {history[-1]['test_acc']:.2f}%")
    return history


def quick_test(method, epochs=2, seed=0, **kwargs):
    """Short end-to-end run to check that a method trains. Results go in runs_test/ (never in
    runs/), and it always starts fresh, so it cannot interfere with your real runs."""
    return run_experiment(method=method, seed=seed, epochs=epochs, out_dir="runs_test",
                          resume=False, **kwargs)


def preview_mixing(method, alpha=1.0, n=8, data_root="data", seed=0):
    """Show n training images before and after MixUp/CutMix so you can check it by eye."""
    import matplotlib.pyplot as plt

    if method not in ("mixup", "cutmix"):
        raise ValueError("preview_mixing is for 'mixup' or 'cutmix'")
    set_seed(seed)
    train_loader, _ = get_loaders(data_root, batch_size=128, num_workers=0)
    classes = train_loader.dataset.classes
    images, targets = next(iter(train_loader))
    mixed, targets_a, targets_b, lam = mix_batch(images, targets, method, alpha)

    print(f"method={method}  lam={lam:.3f}  (label weights: {lam:.2f} first image, "
          f"{1 - lam:.2f} partner image)")
    if method == "cutmix":
        changed = (mixed != images).any(dim=1).float().mean().item()
        print(f"fraction of pixels replaced: {changed:.3f}  (expected about {1 - lam:.3f})")

    mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(3, 1, 1)

    def show(img):  # undo normalization so the colors look right
        return (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.6))
    for i in range(n):
        axes[0, i].imshow(show(images[i]))
        axes[0, i].set_title(classes[targets_a[i]], fontsize=8)
        axes[1, i].imshow(show(mixed[i]))
        axes[1, i].set_title(f"{lam:.2f} {classes[targets_a[i]]}\n{1 - lam:.2f} {classes[targets_b[i]]}",
                             fontsize=7)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    axes[0, 0].text(-0.1, 0.5, "original", transform=axes[0, 0].transAxes, rotation=90,
                    va="center", ha="right")
    axes[1, 0].text(-0.1, 0.5, "mixed", transform=axes[1, 0].transAxes, rotation=90,
                    va="center", ha="right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="standard", choices=METHODS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--out_dir", default="runs")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()
    run_experiment(method=args.method, seed=args.seed, epochs=args.epochs, alpha=args.alpha,
                   data_root=args.data_root, out_dir=args.out_dir,
                   num_workers=args.num_workers, resume=not args.no_resume)