"""Untouched installed torch-npu baseline. Never uses the custom GEMM."""
import torch.nn.functional as F


def linear(x, w):
    return F.linear(x, w)
