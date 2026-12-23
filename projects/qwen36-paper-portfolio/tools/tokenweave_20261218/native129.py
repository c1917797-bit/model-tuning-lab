"""S129 installed baseline. GateUp uses the original NZ weight, Down uses ND."""


def run(x, weight):
    import torch
    return torch.nn.functional.linear(x, weight)
