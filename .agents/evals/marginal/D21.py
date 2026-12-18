import torch


# Four branches share x. Pack columns once to replace twelve branch GEMMs
# with three wide GEMMs and keep both pair reductions on dense tensors.
# Reject if wider kernels or reduction overhead erase the launch savings,
# or if FP16 rounding violates the reference or top-1 gates.
def prepare(w):
    blocks = tuple(
        (torch.cat(w[i:i+8:2], dim=1), torch.cat(w[i+1:i+8:2]),
         w[i+8], w[i+9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    blocks, head, bias = state
    for wide, offset, projection, shift in blocks:
        branches = torch.relu(x @ wide + offset)
        pairs = branches.view(-1, 2, 2, 512).sum(dim=2)
        h = pairs.prod(dim=1)
        x = x + (h @ projection + shift)
    return x @ head + bias
