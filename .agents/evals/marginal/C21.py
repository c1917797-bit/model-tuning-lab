import torch


# Four parallel projections share x. Packing reduces 12 branch GEMMs to 3
# and keeps both pairwise reductions on dense tensors without slicing.
# Reject if reduction overhead defeats the latency gates or FP16 drift
# changes a winner or exceeds the reference error budget.
def prepare(w):
    blocks = tuple(
        (torch.cat(w[i:i+8:2], dim=1), torch.cat(w[i+1:i+8:2]),
         w[i+8], w[i+9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    blocks, head, bias = state
    for matrix, offset, out, shift in blocks:
        branches = torch.relu(x @ matrix + offset)
        h = branches.view(-1, 2, 2, 512).sum(dim=2).prod(dim=1)
        x = x + (h @ out + shift)
    return x @ head + bias
