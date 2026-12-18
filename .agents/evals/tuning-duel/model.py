import torch


def weights():
    rng = torch.Generator().manual_seed(20261218)
    def rand(*shape):
        return (torch.randn(*shape, generator=rng) * 0.035).half()
    return (rand(512, 512), rand(512), rand(512, 512), rand(512),
            rand(512, 128), rand(128))


def baseline(x, w):
    a, b, c, d, e, f = w
    left = torch.relu(x @ a + b)
    right = torch.relu(x @ c + d)
    return (left + right) @ e + f
