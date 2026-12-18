import torch


# J1 gained little at batch 128. A contiguous two-branch reduction
# may avoid materializing both strided slices before the add.
# Retain J1 if correctness fails, p95 exceeds 1.10x control, or
# geometric mean speedup does not improve over J1.
def prepare(w):
    a, b, c, d, e, f = w
    return torch.cat((a, c), 1), torch.cat((b, d)), e, f


def forward(x, state):
    ac, bd, e, f = state
    hidden = torch.relu(x @ ac + bd).view(-1, 2, 512).sum(1)
    return hidden @ e + f
