import torch


def prepare(w):
    blocks = tuple(
        (torch.cat(w[i:i+8:2], dim=1), torch.cat(w[i+1:i+8:2]),
         w[i+8], w[i+9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    # Seven addmm calls may eliminate seven separate bias dispatches.
    # Reject if bias broadcasting costs erase the gain or rounding flips top1.
    blocks, head, bias = state
    for wide, offset, out, shift in blocks:
        y = torch.relu(torch.addmm(offset, x, wide))
        pairs = y.reshape(x.shape[0], 2, 2, 512).sum(dim=2)
        left, right = pairs.unbind(dim=1)
        x = x + torch.addmm(shift, left * right, out)
    return torch.addmm(bias, x, head)
