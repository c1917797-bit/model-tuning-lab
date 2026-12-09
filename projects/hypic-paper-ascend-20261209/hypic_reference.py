"""Equation-derived HYPIC v3 reference using ordinary PyTorch operators."""

from dataclasses import dataclass
import argparse
import json
import math

import torch


@dataclass(frozen=True)
class Transition:
    matrix: torch.Tensor
    update: torch.Tensor

    def apply(self, state):
        return self.matrix @ state + self.update


def gdn_step(state, key, value, decay, beta):
    """Direct recurrence, with state laid out [key, value]."""
    decayed = decay * state
    residual = value - key @ decayed
    return decayed + beta * torch.outer(key, residual)


def summarize(keys, values, decays, betas):
    """Accumulate the ordered transition and its zero-start update."""
    matrix = torch.eye(keys.shape[-1], dtype=keys.dtype, device=keys.device)
    update = keys.new_zeros((keys.shape[-1], values.shape[-1]))
    if not len(keys) == len(values) == len(decays) == len(betas):
        raise ValueError("GDN inputs must describe the same token rows")
    for key, value, decay, beta in zip(keys, values, decays, betas):
        matrix = decay * (matrix - beta * torch.outer(key, key @ matrix))
        update = gdn_step(update, key, value, decay, beta)
    return Transition(matrix, update)


def rope(vector, position):
    """Single-axis pairwise RoPE for the reference model."""
    pairs = vector.reshape(-1, 2)
    exponents = torch.arange(len(pairs), device=vector.device, dtype=vector.dtype)
    angles = position * (10000.0 ** (-exponents / len(pairs)))
    x, y = pairs.unbind(-1)
    return torch.stack((x * angles.cos() - y * angles.sin(),
                        x * angles.sin() + y * angles.cos()), dim=-1).flatten()


@dataclass(frozen=True)
class Segment:
    length: int
    transition: Transition
    conv_tail: torch.Tensor
    keys: tuple
    values: tuple


class HybridModel:
    """A fixed GDN → full-attention → GDN network with a GDN at each boundary."""

    def __init__(self, device, dtype, width=8, vocab=64):
        generator = torch.Generator().manual_seed(1967)

        def weight(*shape):
            return (torch.randn(shape, generator=generator, dtype=torch.float64)
                    / math.sqrt(width)).to(device=device, dtype=dtype)

        self.width = width
        self.embedding = weight(vocab, width)
        self.gdn_weights = [tuple(weight(width, width) for _ in range(3)) for _ in range(2)]
        self.q, self.k, self.v = (weight(width, width) for _ in range(3))
        self.lm_head = weight(width, vocab)

    def new_request(self):
        return Request(self)

    def warm_segment(self, tokens, seam_width):
        if not 2 <= seam_width < len(tokens):
            raise ValueError("the seam must cover Conv3 warm-up and leave a reusable body")
        request = self.new_request()
        history = [[], []]
        for offset, token in enumerate(tokens):
            request.step(token, history if offset >= seam_width else None)
        return tuple(
            Segment(len(tokens), summarize(*(torch.stack(column) for column in zip(*rows))),
                    request.conv[index].clone(), tuple(request.keys[seam_width:]) if index == 0 else (),
                    tuple(request.values[seam_width:]) if index == 0 else ())
            for index, rows in enumerate(history)
        )


class Request:
    def __init__(self, model):
        self.model = model
        self.state = [model.embedding.new_zeros((model.width, model.width)) for _ in range(2)]
        self.conv = [model.embedding.new_zeros((2, model.width)) for _ in range(2)]
        self.keys = []
        self.values = []
        self.position = 0
        self.computed_tokens = 0

    def linear(self, index, hidden, history):
        prev, recent = self.conv[index]
        mixed = hidden + 0.2 * recent + 0.1 * prev
        self.conv[index] = torch.stack((recent, hidden))
        wq, wk, wv = self.model.gdn_weights[index]
        key = torch.nn.functional.normalize(mixed @ wk, dim=0)
        value = mixed @ wv
        decay = 0.9 + 0.09 * mixed[0].sigmoid()
        beta = 0.1 + 0.4 * mixed[1].sigmoid()
        if history is not None:
            history[index].append((key, value, decay, beta))
        self.state[index] = gdn_step(self.state[index], key, value, decay, beta)
        return hidden + (mixed @ wq) @ self.state[index]

    def step(self, token, history=None):
        model = self.model
        hidden = self.linear(0, model.embedding[token], history)
        query = rope(hidden @ model.q, self.position)
        self.keys.append(rope(hidden @ model.k, self.position))
        self.values.append(hidden @ model.v)
        scores = torch.stack(self.keys) @ query / math.sqrt(model.width)
        hidden = hidden + scores.softmax(dim=0) @ torch.stack(self.values)
        hidden = self.linear(1, hidden, history)
        self.position += 1
        self.computed_tokens += 1
        return hidden @ model.lm_head

    def reuse(self, tokens, seam_width, bodies):
        start = self.position
        if len(tokens) != bodies[0].length or not (
            len(bodies[0].keys) == len(bodies[0].values) == len(tokens) - seam_width
        ):
            raise ValueError("cache entry and segment geometry disagree")
        for token in tokens[:seam_width]:
            self.step(token)
        for index, body in enumerate(bodies):
            self.state[index] = body.transition.apply(self.state[index])
            self.conv[index] = body.conv_tail.clone()
        self.keys.extend(rope(key, start) for key in bodies[0].keys)
        self.values.extend(bodies[0].values)
        self.position += len(tokens) - seam_width


def relative_error(actual, expected):
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


def canary(device, dtype):
    model = HybridModel(device, dtype)
    left = tuple(range(7))
    right = tuple(range(31, 42))
    segments = (tuple(range(8, 24)), tuple(range(42, 59)))
    query = (24, 25, 26)
    seam = 8
    public = {segment: model.warm_segment(segment, seam) for segment in segments}
    results = []
    tolerance = 1e-10 if dtype == torch.float64 else 2e-5
    vector = model.embedding[7]
    assert relative_error(rope(rope(vector, 8), 11), rope(vector, 19)) < tolerance
    for prefix, ordered in ((left, segments), (right, segments[::-1])):
        dense, reused = model.new_request(), model.new_request()
        for token in prefix:
            dense.step(token)
            reused.step(token)
        offsets = []
        for segment in ordered:
            offsets.append(reused.position)
            for token in segment:
                dense.step(token)
            reused.reuse(segment, seam, public[segment])
        first_layer_error = relative_error(reused.state[0], dense.state[0])
        assert first_layer_error < tolerance
        assert reused.position == dense.position == len(reused.keys) == len(reused.values)
        errors, greedy_equal = [], []
        for token in query:
            expected, actual = dense.step(token), reused.step(token)
            errors.append(relative_error(actual, expected))
            greedy_equal.append(bool(actual.argmax() == expected.argmax()))
        dense_tokens, candidate_tokens = [], []
        for _ in range(2):
            dense_tokens.append(int(expected.argmax()))
            candidate_tokens.append(int(actual.argmax()))
            expected = dense.step(dense_tokens[-1])
            actual = reused.step(candidate_tokens[-1])
        assert all(math.isfinite(error) for error in errors)
        assert reused.computed_tokens == dense.computed_tokens - sum(len(s) - seam for s in ordered)
        results.append(dict(offsets=offsets, dense_steps=dense.computed_tokens,
                            candidate_steps=reused.computed_tokens, first_gdn_error=first_layer_error,
                            max_query_logit_error=max(errors), query_argmax_equal=greedy_equal,
                            dense_generated=dense_tokens, candidate_generated=candidate_tokens))
    return results


def main():
    from ascend_gdn import tensor_canary

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.device.startswith("npu:"):
        import torch_npu  # noqa: F401
    dtype = torch.float64 if args.device == "cpu" else torch.float32
    print(json.dumps({"device": args.device, "synthetic": True,
                      "cases": canary(args.device, dtype),
                      "ascend_gdn_layout": tensor_canary(args.device)}, indent=2))


if __name__ == "__main__":
    main()

