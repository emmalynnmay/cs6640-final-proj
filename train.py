"""Baseline training: ResNet-18 from scratch on CIFAR-10 with standard augmentation
(random crop with 4-pixel padding + horizontal flip).

Use from a notebook:
    from train import run_experiment
    history = run_experiment(name="standard", seed=0, epochs=2)   # quick smoke test
    history = run_experiment(name="standard", seed=0, epochs=200) # full run

Or from a terminal:
    python train.py --name standard --seed 0 --epochs 200
"""
import argparse
import json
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


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = F.cross_entropy(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(dim=1) == targets).sum().item()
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


def run_experiment(name="standard", seed=0, epochs=200, batch_size=128, lr=0.1,
                   momentum=0.9, weight_decay=1e-4, data_root="data", out_dir="runs",
                   num_workers=2, resume=True):
    """Train one model and save everything under  <out_dir>/<name>_seed<seed>/ .

    Saves: checkpoint.pt (resume point, updated every epoch), final.pt (final weights),
    history.json (per-epoch loss/accuracy). If the run is interrupted, calling this again
    with the same arguments resumes from the last completed epoch.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    set_seed(seed)

    run_dir = Path(out_dir) / f"{name}_seed{seed}"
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

    print(f"{run_dir.name}: device={device}, epochs={epochs}")
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="standard")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()
    run_experiment(name=args.name, seed=args.seed, epochs=args.epochs,
                   data_root=args.data_root, num_workers=args.num_workers)