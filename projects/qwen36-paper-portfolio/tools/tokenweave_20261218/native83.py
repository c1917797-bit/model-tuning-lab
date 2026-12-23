"""S38 mixed projection arm. Weight is already resident NZ before timing."""


def probe(x,w):
    import torch as t
    p=t.nn.functional.linear(x,w)
    return p,t.ops.npu.npu_swiglu(p)


def linear(x,w):
    return probe(x,w)[1]
