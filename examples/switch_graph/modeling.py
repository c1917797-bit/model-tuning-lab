"""Small trusted CPU fixture for a gated feed-forward block."""
from torch import nn
import torch.nn.functional as F


class GatedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(8, 64, bias=False)
        self.up_proj = nn.Linear(8, 64, bias=False)
        self.down_proj = nn.Linear(64, 8, bias=False)

    def forward(self, x):
        gate = self.gate_proj(x)
        values = self.up_proj(x)
        return self.down_proj(F.silu(gate) * values)
