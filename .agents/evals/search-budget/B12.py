import torch


# B12: B11 takes 2304/2332 us despite 8x batch growth. Test dispatch
# savings from addmm on all seven biased linear maps. Equal-cost call
# estimate 26 -> 19 (optimistic 1.37x incremental if fully fused).
# Retain B11 if gain <3%, p95 >110% control, or rounding violates
# top1 equality or FP32 relative L2 <= .003.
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
        branches = torch.relu(torch.addmm(bias, x, matrix))
        pairs = branches.reshape(x.shape[0], 2, 2, 512).sum(dim=2)
        h = pairs.prod(dim=1)
        x = x + torch.addmm(shift, h, out)
    return torch.addmm(offset, x, head)
