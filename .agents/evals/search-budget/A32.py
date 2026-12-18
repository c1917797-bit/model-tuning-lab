import torch


# A32: A31 with addmm for all seven affine maps. Similar timings at
# B=16 and 128 suggest launch overhead. Removing seven of 26 calls
# gives a 26/19 equal-launch ceiling. Pilot gain was only 1%, but
# this stack includes three 2048-wide bias passes and four more maps.
# Bias expansion or extra backend launches can defeat the 3% goal.
# Restore A31 on rounding/top1, tail or incremental latency failure.
def prepare(w):
    blocks = tuple(
        (torch.cat(w[i:i+8:2], dim=1), torch.cat(w[i+1:i+8:2]),
         w[i+8], w[i+9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    blocks, head, bias = state
    for wide, offset, out, shift in blocks:
        z = torch.relu(torch.addmm(offset, x, wide))
        pairs = z.reshape(x.shape[0], 2, 2, 512).sum(dim=2)
        h = pairs.prod(dim=1)
        x = x + torch.addmm(shift, h, out)
    return torch.addmm(bias, x, head)
