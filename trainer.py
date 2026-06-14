import time
from dataclasses import dataclass, field
from typing import List

import torch
from torch.utils.data import DataLoader

from loss import SparsityLoss
from model import SelfPruningNet


# Typed result container — cleaner than passing raw dicts everywhere
@dataclass
class EpochRecord:
    epoch:       int
    train_acc:   float
    test_acc:    float
    sparsity:    float
    ce_loss:     float
    sparse_loss: float


@dataclass
class ExperimentResult:
    lam:          float
    history:      List[EpochRecord] = field(default_factory=list)
    final_gates:  torch.Tensor      = None   # set after training
    final_test_acc:  float          = 0.0
    final_sparsity:  float          = 0.0


# Core training utilities

def train_one_epoch(
    model:     SelfPruningNet,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: SparsityLoss,
    device:    torch.device,
) -> dict:
    """Run one full pass over the training set. Returns mean metrics."""
    model.train()
    total_loss = ce_sum = sp_sum = correct = n = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)      # slightly faster than zero_grad()
        logits              = model(images)
        loss, ce, sp        = criterion(logits, labels, model)
        loss.backward()
        optimizer.step()

        bs           = images.size(0)
        total_loss  += loss.item() * bs
        ce_sum      += ce          * bs
        sp_sum      += sp          * bs
        correct     += (logits.argmax(1) == labels).sum().item()
        n           += bs

    return dict(loss=total_loss/n, ce=ce_sum/n, sp=sp_sum/n, acc=correct/n)


@torch.no_grad()
def evaluate(
    model:  SelfPruningNet,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Return top-1 accuracy on `loader`."""
    model.eval()
    correct = n = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        n       += images.size(0)
    return correct / n


# Full experiment runner

def run_experiment(
    lam:          float,
    train_loader: DataLoader,
    test_loader:  DataLoader,
    device:       torch.device,
    epochs:       int   = 20,
    lr:           float = 1e-3,
) -> ExperimentResult:
    """
    Train a fresh SelfPruningNet with the given λ and return full results.

    Scheduler: CosineAnnealingLR
      Smoothly decays LR from `lr` to near-zero over training, allowing
      gates to "settle" into their final positions in later epochs rather
      than oscillating due to a high learning rate.
    """
    model     = SelfPruningNet().to(device)
    criterion = SparsityLoss(lam=lam)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    result = ExperimentResult(lam=lam)

    _header(lam, model.param_count())

    for epoch in range(1, epochs + 1):
        t0          = time.perf_counter()
        train_m     = train_one_epoch(model, train_loader, optimizer, criterion, device)
        test_acc    = evaluate(model, test_loader, device)
        sparsity    = model.sparsity()
        scheduler.step()
        elapsed     = time.perf_counter() - t0

        record = EpochRecord(
            epoch       = epoch,
            train_acc   = train_m["acc"],
            test_acc    = test_acc,
            sparsity    = sparsity,
            ce_loss     = train_m["ce"],
            sparse_loss = train_m["sp"],
        )
        result.history.append(record)

        if epoch % 5 == 0 or epoch == 1:
            _log_epoch(record, elapsed)

    result.final_gates     = model.all_gates().cpu()
    result.final_test_acc  = result.history[-1].test_acc
    result.final_sparsity  = result.history[-1].sparsity
    return result


# Logging helpers (keep printing logic out of core logic)

def _header(lam: float, params: int) -> None:
    print(f"\n{'─'*62}")
    print(f"  λ = {lam:<10}  |  Total trainable params: {params:,}")
    print(f"{'─'*62}")
    print(f"  {'Ep':>3}  {'CE':>7}  {'SpLoss':>10}  "
          f"{'TrainAcc':>9}  {'TestAcc':>8}  {'Pruned':>7}  {'Time':>6}")
    print(f"{'─'*62}")


def _log_epoch(r: EpochRecord, elapsed: float) -> None:
    print(f"  {r.epoch:>3}  {r.ce_loss:>7.4f}  {r.sparse_loss:>10.1f}  "
          f"{r.train_acc*100:>8.1f}%  {r.test_acc*100:>7.1f}%  "
          f"{r.sparsity*100:>6.1f}%  {elapsed:>5.1f}s")
