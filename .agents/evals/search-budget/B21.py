import torch


# B21: pack p,r,q,s so one reduction adds p+q and r+s in parallel.
# For B=16,128 this replaces 12 Bx512 projections with 3 Bx2048
# projections. Equal dispatch cost model: 56 -> 26 calls (2.15x
# optimistic launch-only ceiling). Pilot favors sum over strided adds.
# Reject if reduction/layout overhead defeats 1.05x, tails exceed
# 110%, or widening changes top1 or violates the .003 L2 limit.
def prepare(w):
    blocks = []
    for i in (0, 10, 20):
        order = (i, i+4, i+2, i+6)
        weight = torch.cat([w[j] for j in order], dim=1)
        bias = torch.cat([w[j+1] for j in order])
        blocks.append((weight, bias, w[i+8], w[i+9]))
    return tuple(blocks), w[30], w[31]


def forward(x, state):
    blocks, head, bias = state
    for weight, offset, out, shift in blocks:
        z = torch.relu(x @ weight + offset)
        pairs = z.view(x.shape[0], 2, 1024).sum(dim=1)
        left, right = pairs.chunk(2, dim=1)
        x = x + ((left * right) @ out + shift)
    return x @ head + bias
