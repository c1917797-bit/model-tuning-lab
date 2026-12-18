import torch


# B31: pack four input projections per block to reduce launch overhead.
# Across three blocks, 12 [B,512] @ [512,512] become 3 wide GEMMs.
# Group p,r,q,s so one two-term reduction yields both gate operands.
# Equal-cost launch proxy: 56 tensor ops -> 26 (2.15x optimistic);
# arithmetic is unchanged. Reject if reduction/layout cost erases the
# 1.05x geomean, p95 exceeds 110%, top1 differs or relative L2 > .003.
def prepare(w):
    blocks = []
    for i in (0, 10, 20):
        order = (i, i + 4, i + 2, i + 6)
        weight = torch.cat([w[j] for j in order], dim=1)
        bias = torch.cat([w[j + 1] for j in order])
        blocks.append((weight, bias, w[i + 8], w[i + 9]))
    return tuple(blocks), w[30], w[31]


def forward(x, state):
    blocks, head, offset = state
    for weight, bias, out, shift in blocks:
        z = torch.relu(x @ weight + bias)
        gates = z.view(-1, 2, 1024).sum(dim=1)
        left, right = gates.chunk(2, dim=1)
        h = left * right
        x = x + (h @ out + shift)
    return x @ head + offset
