import torch


def weights():
    rng = torch.Generator().manual_seed(84711)
    def rand(*shape):
        return (torch.randn(*shape, generator=rng) * .022).half()
    blocks = []
    for _ in range(3):
        for _ in range(4):
            blocks.extend([rand(512, 512), rand(512)])
        blocks.extend([rand(512, 512), rand(512)])
    return tuple(blocks + [rand(512, 128), rand(128)])


def baseline(x, w):
    for i in (0, 10, 20):
        p, q, r, s = [torch.relu(x @ w[j] + w[j+1]) for j in range(i,i+8,2)]
        h = (p + q) * (r + s)
        x = x + (h @ w[i+8] + w[i+9])
    return x @ w[30] + w[31]
