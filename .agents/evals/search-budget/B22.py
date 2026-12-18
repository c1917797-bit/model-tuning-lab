import torch


# B22: change only the affine dispatch of B21. Seven bias adds in
# 26 calls (3 wide, 3 residual, 1 head) give a launch-only optimistic
# saving of 27%. Pilot's weak 1.010x makes backend decomposition a risk.
# Keep B21 if incremental savings <3%, top1 changes, L2 exceeds .003
# or p95 exceeds 110% of control at either size.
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
        z = torch.relu(torch.addmm(offset, x, weight))
        pairs = z.view(x.shape[0], 2, 1024).sum(dim=1)
        left, right = pairs.chunk(2, dim=1)
        x = x + torch.addmm(shift, left * right, out)
    return torch.addmm(bias, x, head)
