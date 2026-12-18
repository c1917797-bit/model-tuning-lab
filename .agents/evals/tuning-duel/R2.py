import torch


# Hypothesis: addmm can absorb both bias broadcasts, saving two dispatches
# and intermediate writes while retaining the R1 wide projection.
# Revert to R1 if fused rounding changes predictions, L2 exceeds tolerance,
# either tail regresses beyond the gate, or paired speed does not improve.
def prepare(w):
    a, b, c, d, e, f = w
    return torch.cat((a, c), 1), torch.cat((b, d)), e, f


def forward(x, state):
    weight, bias, e, f = state
    h = torch.relu(torch.addmm(bias, x, weight))
    return torch.addmm(f, h.view(-1, 2, 512).sum(1), e)
