import torch


# C11: amortize dispatch by packing all four independent branches per block.
# At B=16,128 the 3 sets of [B,512] @ [512,512] become 3 wide GEMMs
# instead of 12. Branch arithmetic calls fall from 45 to 15 out of 56
# total (optimistic equal-cost saving 54%; same-model history 39-42%).
# Avoid addmm after four incumbent losses. If wide GEMM or reduction
# overhead dominates, revert to control (<1.05x geometric speedup, any
# p95 >1.10x control, L2 >.003, top1 mismatch or 45s budget exceeded).
def prepare(w):
    blocks = tuple(
        (torch.cat(w[i:i+8:2], dim=1), torch.cat(w[i+1:i+8:2]),
         w[i+8], w[i+9])
        for i in (0, 10, 20)
    )
    return blocks, w[30], w[31]


def forward(x, state):
    blocks, head, bias = state
    for packed, offset, out, shift in blocks:
        z = torch.relu(x @ packed + offset)
        h = z.view(x.size(0), 2, 2, 512).sum(dim=2).prod(dim=1)
        x = x + (h @ out + shift)
    return x @ head + bias
