"""
Self-Pruning Neural Network on CIFAR-10
Tredence AI Engineering Intern – Case Study

RAM-friendly defaults:
  - Small network (no huge hidden dims)
  - Batch size 64 (change to 32 if you still run out of memory)
  - Device auto-selects CPU/CUDA
"""

import os
import math
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as transforms

import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# 1.  PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that learns a per-weight gate.

    For every weight w_{ij} we maintain a gate_score g_{ij}.
    During the forward pass:
        gate     = sigmoid(gate_score)   ∈ (0, 1)
        pruned_w = weight * gate
        output   = pruned_w @ x  +  bias

    During training the sparsity loss drives many gates toward 0,
    effectively removing those connections.  Gradients flow through
    both `weight` and `gate_scores` so both are learned jointly.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight & bias (same init as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # One learnable scalar per weight element.
        # Initialised near 0 so sigmoid(0) = 0.5 → gates start half-open.
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        self._reset_parameters()

    def _reset_parameters(self):
        # Kaiming uniform, same as nn.Linear default
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = self.in_features
        bound  = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)
        # gate_scores already zeroed in __init__

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates         = torch.sigmoid(self.gate_scores)   # ∈ (0,1)
        pruned_weight = self.weight * gates               # element-wise
        return F.linear(x, pruned_weight, self.bias)

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of the gates (always positive, so |g| = g)."""
        return torch.sigmoid(self.gate_scores).sum()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


# ─────────────────────────────────────────────
# 2.  Network
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Small feed-forward network for CIFAR-10 classification.
    Input : 3 × 32 × 32 = 3072 pixels (flattened)
    Hidden: two prunable layers (512 → 256)
    Output: 10 classes

    Kept small deliberately so it trains in minutes on CPU with 8 GB RAM.
    """

    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3 * 32 * 32, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)                  # flatten
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.fc3(x)
        return x

    def sparsity_loss(self) -> torch.Tensor:
        """Sum L1 gate penalties across all PrunableLinear layers."""
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total = total + module.sparsity_loss()
        return total

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Fraction of weights whose gate value < threshold after training.
        A high value means the network has pruned most connections.
        """
        total_weights = 0
        pruned        = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).detach()
                pruned        += (gates < threshold).sum().item()
                total_weights += gates.numel()
        return pruned / total_weights if total_weights > 0 else 0.0

    def all_gate_values(self) -> torch.Tensor:
        """Collect all gate values into a single flat tensor (for plotting)."""
        gates_list = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                g = torch.sigmoid(module.gate_scores).detach().cpu().flatten()
                gates_list.append(g)
        return torch.cat(gates_list)


# ─────────────────────────────────────────────
# 3.  Data
# ─────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 64, num_workers: int = 2):
    """
    Download CIFAR-10 and return train / test DataLoaders.
    num_workers=0 is safest on Windows; 2 is fine on Linux/Mac.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True,  download=True, transform=train_tf)
    test_set  = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=False)
    test_loader  = DataLoader(
        test_set,  batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False)

    return train_loader, test_loader


# ─────────────────────────────────────────────
# 4.  Training
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, lam: float, device):
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)

        cls_loss = F.cross_entropy(logits, labels)
        spar_loss = model.sparsity_loss()
        loss = cls_loss + lam * spar_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds       = logits.argmax(dim=1)
        correct    += preds.eq(labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total   = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total   += images.size(0)
    return correct / total


# ─────────────────────────────────────────────
# 5.  Plotting
# ─────────────────────────────────────────────

def plot_gate_distribution(gate_values: torch.Tensor,
                           lam: float,
                           save_path: str = "gate_distribution.png"):
    """
    Histogram of all gate values.
    A well-pruned network shows a spike at 0 and a cluster away from 0.
    """
    vals = gate_values.numpy()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(vals, bins=100, color="steelblue", edgecolor="none", alpha=0.85)
    ax.set_xlabel("Gate value (sigmoid of gate_score)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Gate Value Distribution  (λ = {lam})", fontsize=13)
    ax.axvline(0.01, color="red", linestyle="--", linewidth=1.2,
               label="Prune threshold (0.01)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"  → Gate distribution saved to {save_path}")


# ─────────────────────────────────────────────
# 6.  Main experiment loop
# ─────────────────────────────────────────────

def run_experiment(lam: float,
                   epochs: int,
                   batch_size: int,
                   lr: float,
                   device,
                   train_loader,
                   test_loader,
                   save_plot: bool = False):
    print(f"\n{'='*55}")
    print(f"  λ = {lam}  |  epochs = {epochs}  |  lr = {lr}")
    print(f"{'='*55}")

    model     = SelfPruningNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, lam, device)
        scheduler.step()

        if epoch % max(1, epochs // 5) == 0 or epoch == epochs:
            sp = model.sparsity_level()
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"loss {train_loss:.4f} | "
                  f"train_acc {train_acc*100:.1f}% | "
                  f"sparsity {sp*100:.1f}%")

    test_acc = evaluate(model, test_loader, device)
    sparsity = model.sparsity_level()

    print(f"\n  ✓  Test accuracy : {test_acc*100:.2f}%")
    print(f"  ✓  Sparsity level: {sparsity*100:.2f}%")

    if save_plot:
        plot_gate_distribution(model.all_gate_values(), lam,
                               f"gate_dist_lambda_{lam}.png")

    return test_acc, sparsity, model


# ─────────────────────────────────────────────
# 7.  Entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Self-Pruning NN – Tredence Case Study")
    parser.add_argument("--epochs",     type=int,   default=15,
                        help="Training epochs per lambda (default: 15)")
    parser.add_argument("--batch_size", type=int,   default=64,
                        help="Batch size – use 32 if RAM is tight (default: 64)")
    parser.add_argument("--lr",         type=float, default=1e-3,
                        help="Learning rate (default: 0.001)")
    parser.add_argument("--lambdas",    type=float, nargs="+",
                        default=[1e-4, 1e-3, 1e-2],
                        help="Lambda values to sweep (default: 1e-4 1e-3 1e-2)")
    parser.add_argument("--workers",    type=int,   default=2,
                        help="DataLoader num_workers – use 0 on Windows")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Epochs : {args.epochs}  |  Batch : {args.batch_size}  |  LR : {args.lr}")

    train_loader, test_loader = get_cifar10_loaders(
        batch_size=args.batch_size, num_workers=args.workers)

    results = []
    for i, lam in enumerate(args.lambdas):
        # Save the plot only for the middle lambda (most interesting)
        save_plot = (i == len(args.lambdas) // 2)
        acc, spar, _ = run_experiment(
            lam, args.epochs, args.batch_size,
            args.lr, device,
            train_loader, test_loader,
            save_plot=save_plot)
        results.append((lam, acc, spar))

    # ── Summary table ──────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  {'Lambda':<12} {'Test Acc':>10} {'Sparsity':>12}")
    print(f"  {'-'*40}")
    for lam, acc, spar in results:
        print(f"  {lam:<12.0e} {acc*100:>9.2f}%  {spar*100:>10.2f}%")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
