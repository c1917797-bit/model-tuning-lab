import torch


# Four parallel projections share x. Pack columns once to remove nine
# matmul launches and nine each of bias and ReLU across three blocks.
# Pairwise reductions avoid strided branch slices. Wider GEMM or reduction
# overhead may erase the gain. Reject on numerical, latency or tail failure.
def prepare(w):
    blocks = []
    for i in (0, 10, 20):
        weight = torch.cat(w[i:i+8:2], dim=1)
        bias = torch.cat(w[i+1:i+8:2], dim=0)
        blocks.append((weight, bias, w[i+8], w[i+9]))
    return tuple(blocks), w[30], w[31]


def forward(x, state):
    blocks, head, offset = state
    for weight, bias, out, shift in blocks:
        branches = torch.relu(x @ weight + bias)
        pairs = branches.view(x.shape[0], 2, 2, 512).sum(dim=2)
        h = pairs.prod(dim=1)
        x = x + (h @ out + shift)
    return x @ head + offset
