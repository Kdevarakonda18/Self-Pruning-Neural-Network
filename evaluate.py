from __future__ import annotations

from typing import List
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from trainer import ExperimentResult


def plot_gate_distribution(
    results:   List[ExperimentResult],
    save_path: str = "gate_distribution.png",
) -> None:

    n   = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, r in zip(axes, results):
        gates    = r.final_gates.numpy()
        pruned   = r.final_sparsity * 100
        acc      = r.final_test_acc * 100
        total    = len(gates)
        n_pruned = int(pruned / 100 * total)

        # Histogram — 60 bins gives granularity near 0 and near 1
        ax.hist(gates, bins=60, color="#4A90D9", edgecolor="#FFFFFF",
                linewidth=0.4, alpha=0.9)

        # Mark the prune threshold
        ax.axvline(x=1e-2, color="#E74C3C", linestyle="--",
                   linewidth=1.5, label="Threshold (1e-2)")

        ax.set_title(
            f"λ = {r.lam}\n"
            f"Acc: {acc:.1f}%  |  Pruned: {pruned:.1f}%\n"
            f"({n_pruned:,} / {total:,} gates removed)",
            fontsize=10, pad=6,
        )
        ax.set_xlabel("Gate Value")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{int(x):,}"
        ))
        ax.grid(axis="y", alpha=0.3)
        ax.set_xlim(-0.02, 1.02)

    fig.suptitle(
        "Gate Value Distribution After Training\n"
        "(Spike at 0 = successful pruning)",
        fontsize=12, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Gate distribution → '{save_path}'")



def plot_training_curves(
    results:   List[ExperimentResult],
    save_path: str = "training_curves.png",
) -> None:
    """Accuracy and sparsity trajectories for all λ values."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    colours = ["#2ECC71", "#3498DB", "#E74C3C", "#9B59B6", "#F39C12"]

    for r, colour in zip(results, colours):
        epochs   = [h.epoch      for h in r.history]
        test_acc = [h.test_acc  * 100 for h in r.history]
        sparsity = [h.sparsity  * 100 for h in r.history]

        label = f"λ={r.lam}"
        ax1.plot(epochs, test_acc, label=label, color=colour, linewidth=2.0)
        ax2.plot(epochs, sparsity, label=label, color=colour, linewidth=2.0)

    for ax, ylabel, title in [
        (ax1, "Test Accuracy (%)", "Test Accuracy over Training"),
        (ax2, "Pruned Weights (%)", "Sparsity Level over Training"),
    ]:
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Training curves    → '{save_path}'")


def print_summary_table(results: List[ExperimentResult]) -> None:
    """Print a clean results table to stdout."""
    print("\n" + "═" * 52)
    print("  RESULTS SUMMARY")
    print("═" * 52)
    print(f"  {'Lambda':>10}  {'Test Accuracy':>14}  {'Sparsity':>10}")
    print("─" * 52)
    for r in results:
        print(
            f"  {r.lam:>10.0e}  "
            f"{r.final_test_acc*100:>13.2f}%  "
            f"{r.final_sparsity*100:>9.2f}%"
        )
    print("═" * 52)

    # Highlight best accuracy vs most sparse
    best_acc = max(results, key=lambda r: r.final_test_acc)
    most_sparse = max(results, key=lambda r: r.final_sparsity)
    print(f"\n  Best accuracy  : λ={best_acc.lam}  "
          f"({best_acc.final_test_acc*100:.2f}%)")
    print(f"  Most compact   : λ={most_sparse.lam}  "
          f"({most_sparse.final_sparsity*100:.2f}% pruned)\n")
