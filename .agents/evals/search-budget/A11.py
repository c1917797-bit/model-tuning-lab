import torch


def prepare(w):
    blocks = tuple(
        (torch.cat(w[i:i+8:2], dim=1), torch.cat(w[i+1:i+8:2]),
         w[i+8], w[i+9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    # Four independent projections share x. Packing cuts dispatches while
    # keeping bias addition after FP16 matmul and the same two pair sums.
    # Reduction overhead or strided reads may consume the launch savings.
    blocks, head, bias = state
    for wide, offset, out, shift in blocks:
        y = torch.relu(x @ wide + offset)
        pairs = y.reshape(x.shape[0], 2, 2, 512).sum(dim=2)
        left, right = pairs.unbind(dim=1)
        x = x + ((left * right) @ out + shift)
    return x @ head + bias
