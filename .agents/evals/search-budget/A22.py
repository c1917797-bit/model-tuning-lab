import torch


# A22 vs A21: replace only unbind and strided multiply with a length-two
# product. Three [B,2,512] tensors per forward at B=16,128. If unbind
# triggers two materializations per block, avoiding six copies could save
# up to 6/32 of equal-cost launches. A 3% gain requires ~75 us overall.
# Reject if prod overhead offsets savings or quality/tail gates fail.
# Revert to A21 on failure.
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
        h = pairs.prod(dim=1)
        x = x + (h @ out + c)
    return x @ head + bias
