import torch


# D41 treatment: pack all four independent branches in each of three blocks.
# For [B,512], B=16/128, replace 12 projection chains with 3 wide chains.
# Including pair reductions this cuts 56 arithmetic calls to 26, an optimistic
# 2.15x under equal dispatch costs. Same-model replay suggests 1.64-1.73x.
# Keep separate bias: packed addmm lost four prior comparisons.
# Reject on L2 > .003, top1 mismatch, speedup < 1.05 or p95 ratio > 1.10
# at either size (tail). Wide GEMM or reduction costs can erase launch savings.
def prepare(w):
    blocks = tuple(
        (torch.cat(w[i:i+8:2], dim=1), torch.cat(w[i+1:i+8:2]),
         w[i+8], w[i+9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    blocks, head, bias = state
    for packed, offset, out, shift in blocks:
        branches = torch.relu(x @ packed + offset)
        pairs = branches.view(x.shape[0], 2, 2, 512).sum(dim=2)
        h = pairs.prod(dim=1)
        x = x + (h @ out + shift)
    return x @ head + bias
