import torch


# Hypothesis: one wide projection and a two-row reduction save launches
# while preserving FP16 rounding after each projection and bias addition.
# Retry with a different reduction/layout if p95 or speed misses the gate.
# Reject on numerical failure and revert to independent projections.
def prepare(w):
    a, b, c, d, e, f = w
    return torch.cat((a, c), 1), torch.cat((b, d)), e, f


def forward(x, state):
    weight, bias, e, f = state
    h = torch.relu(x @ weight + bias)
    return h.view(-1, 2, 512).sum(1) @ e + f
