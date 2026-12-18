import torch


# B11 treatment: pack the four independent branches in each dense block.
# At B=16,128 this replaces 12 [B,512] x [512,512] projections by
# 3 [B,512] x [512,2048] projections, amortizing dispatch without extra FLOPs.
# Optimistic equal-launch model: 56 -> 26 ops (2.15x), no measured attribution.
# Reject if reduction overhead erases the 1.05x geomean or p95 exceeds 1.10x,
# or if FP16 top1 changes / relative L2 exceeds .003. Revert to baseline.
def prepare(w):
    blocks = []
    for i in (0, 10, 20):
        matrix = torch.cat(w[i:i+8:2], dim=1)
        bias = torch.cat(w[i+1:i+8:2])
        blocks.append((matrix, bias, w[i+8], w[i+9]))
    return tuple(blocks), w[30], w[31]


def forward(x, state):
    blocks, head, offset = state
    for matrix, bias, out, shift in blocks:
        branches = torch.relu(x @ matrix + bias)
        # [B, pair, member, feature] keeps (p,q) and (r,s) adjacent.
        pairs = branches.reshape(x.shape[0], 2, 2, 512).sum(dim=2)
        h = pairs.prod(dim=1)
        x = x + (h @ out + shift)
    return x @ head + offset
