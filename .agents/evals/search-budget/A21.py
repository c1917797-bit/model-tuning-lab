import torch


# A21 treatment: pack all four independent projections per block.
# Hypothesis: launch overhead matters at B=16,128. Across three blocks,
# 12 [B,512] @ [512,512] become 3 [B,512] @ [512,2048].
# The branch paths cover 42/56 arithmetic calls and shrink to 12.
# Equal launch cost alone would allow 56/26 speedup, not a timing claim.
# Failure: wide GEMM, reductions or strided pair access erase savings,
# or numerical, tail or 45s gates fail. Disable plugin to roll back.
def prepare(w):
    blocks = []
    for i in (0, 10, 20):
        wide = torch.cat(w[i:i+8:2], dim=1)
        bias = torch.cat(w[i+1:i+8:2])
        blocks.append((wide, bias, w[i+8], w[i+9]))
    return blocks, w[30], w[31]


def forward(x, state):
    blocks, head, bias = state
    for wide, b, out, c in blocks:
        y = torch.relu(x @ wide + b)
        pairs = y.reshape(-1, 2, 2, 512).sum(dim=2)
        left, right = pairs.unbind(dim=1)
        h = left * right
        x = x + (h @ out + c)
    return x @ head + bias
