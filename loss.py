import torch
import torch.nn as nn
import torch.nn.functional as F
from model import SelfPruningNet


class SparsityLoss(nn.Module):

    def __init__(self, lam: float):
        super().__init__()
        self.lam = lam

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        model: SelfPruningNet,
    ) -> tuple[torch.Tensor, float, float]:

        ce_loss = F.cross_entropy(logits, targets)

        all_gates    = torch.cat([
            torch.sigmoid(layer.gate_scores).reshape(-1)
            for layer in model.prunable_layers()
        ])
        sparsity_pen = all_gates.abs().sum()

        total_loss = ce_loss + self.lam * sparsity_pen

        return total_loss, ce_loss.item(), sparsity_pen.item()
