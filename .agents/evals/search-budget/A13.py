import torch


def prepare(w):
    blocks = tuple(
        (torch.cat(w[i:i+8:2], dim=1), torch.cat(w[i+1:i+8:2]),
         w[i+8], w[i+9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    # Reduce each pair directly from contiguous storage to avoid unbinding
    # and possibly copying strided operands. Generic prod overhead may dominate.
    blocks, head, bias = state
    for wide, offset, out, shift in blocks:
        y = torch.relu(x @ wide + offset)
        pairs = y.reshape(x.shape[0], 2, 2, 512).sum(dim=2)
        h = pairs.prod(dim=1)
        x = x + (h @ out + shift)
    return x @ head + bias
