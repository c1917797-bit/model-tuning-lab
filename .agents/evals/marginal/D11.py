import torch


def prepare(w):
    # Keep p,q,r,s adjacent by branch, so each pair reduces independently.
    blocks = tuple(
        (torch.cat(w[i:i + 8:2], dim=1),
         torch.cat(w[i + 1:i + 8:2], dim=0),
         w[i + 8], w[i + 9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    # Hypothesis: fewer dispatches by packing four projections per block.
    # Sum and prod avoid strided slice operands. Reduction overhead or
    # FP16 drift can defeat the latency, tail or accuracy gates.
    blocks, head, bias = state
    for packed, offset, out, out_bias in blocks:
        z = torch.relu(x @ packed + offset)
        h = z.view(x.shape[0], 2, 2, 512).sum(dim=2).prod(dim=1)
        x = x + (h @ out + out_bias)
    return x @ head + bias
