import torch


# A31: pack [p,q,r,s] as one 512x2048 projection per block.
# At B=16/128, 45 branch arithmetic calls become 15 of 56 total
# original calls (optimistic equal-launch bound 56/26, unchanged GEMM FLOPs).
# Pilot reshape-sum replay beat slicing. Here both pair axes reduce
# without strided reads from separate views. Slow prod or layout copies
# could erase savings. Revert to baseline on accuracy, speed or tail failure.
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
        z = torch.relu(x @ wide + offset)
        pairs = z.reshape(x.shape[0], 2, 2, 512).sum(dim=2)
        h = pairs.prod(dim=1)
        x = x + (h @ out + shift)
    return x @ head + bias
