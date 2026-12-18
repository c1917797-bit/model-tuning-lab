import torch


# Pack p,q,r,s once to amortize projection, bias and ReLU dispatch.
# The two length-two reductions preserve the original pair grouping.
# This loses if wide GEMM or reduction overhead outweighs saved launches.
def prepare(w):
    blocks = tuple(
        (torch.cat(w[i:i+8:2], dim=1), torch.cat(w[i+1:i+8:2]),
         w[i+8], w[i+9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    blocks, head, bias = state
    for wide, b, out, c in blocks:
        z = torch.relu(x @ wide + b)
        h = z.reshape(-1, 2, 2, 512).sum(2).prod(1)
        x = x + (h @ out + c)
    return x @ head + bias
