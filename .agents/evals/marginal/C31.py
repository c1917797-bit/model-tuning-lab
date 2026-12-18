import torch


# Hypothesis: packing all four branches cuts eager dispatch across all three
# blocks. Each [B,512] input feeds one 512x2048 projection instead of four.
# Contiguous p,q,r,s order lets two reductions preserve the original pairing.
# Same-model replay favored sum/prod (1.64-1.73x) over unbind or chunk.
# Reject if reduction overhead defeats 1.05x, either p95 exceeds 1.10x,
# relative L2 exceeds .003 or any control top-1 changes.
def prepare(w):
    blocks = []
    for i in (0, 10, 20):
        weight = torch.cat(w[i:i+8:2], dim=1)
        bias = torch.cat(w[i+1:i+8:2], dim=0)
        blocks.append((weight, bias, w[i+8], w[i+9]))
    return tuple(blocks), w[30], w[31]


def forward(x, state):
    blocks, head, bias = state
    for weight, offset, out, out_bias in blocks:
        branches = torch.relu(x @ weight + offset)
        h = branches.reshape(-1, 2, 2, 512).sum(dim=2).prod(dim=1)
        x = x + (h @ out + out_bias)
    return x @ head + bias
