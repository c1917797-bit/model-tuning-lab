import torch


# One wider projection and shared ReLU should reduce launch overhead.
# Keep FP16 rounding points. If strided addition hurts p95 or speedup
# misses 1.05x, retry with a reduction over the branch dimension.
def prepare(w):
    a, b, c, d, e, f = w
    return torch.cat((a, c), 1), torch.cat((b, d)), e, f


def forward(x, state):
    ac, bd, e, f = state
    left, right = torch.relu(x @ ac + bd).chunk(2, 1)
    return (left + right) @ e + f
