import torch
import torch.nn as nn
from layers import PrunableLinear


class SelfPruningNet(nn.Module):

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # Build as a named sequence so layer indices are human-readable.
        self.net = nn.Sequential(
            PrunableLinear(3_072, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),

            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            PrunableLinear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            PrunableLinear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))   # flatten 3×32×32 → 3072

    def prunable_layers(self):
        """Yield every PrunableLinear module in the network."""
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

    @torch.no_grad()
    def all_gates(self) -> torch.Tensor:
        """Concatenate all gate values into a single 1-D tensor."""
        return torch.cat([m.gates().reshape(-1) for m in self.prunable_layers()])

    @torch.no_grad()
    def sparsity(self, threshold: float = 1e-2) -> float:
        """Global sparsity: fraction of all gates below `threshold`."""
        g = self.all_gates()
        return (g < threshold).float().mean().item()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
