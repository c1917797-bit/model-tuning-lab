"""CPU multi-horizon proposal heads and exact, row-wise greedy verification."""

import math

import torch


class DraftHeads(torch.nn.Module):
    """Fit independent linear logit heads for offsets 1..K on calibration states."""

    def __init__(self, hidden, teacher, ridge=1e-4):
        super().__init__()
        if (
            hidden.ndim != 2
            or teacher.ndim != 3
            or len(hidden) != len(teacher)
            or not len(hidden)
            or not 1 <= teacher.shape[1] <= 4
            or not math.isfinite(ridge)
            or ridge <= 0
        ):
            raise ValueError("invalid calibration data")
        if any(
            t.device.type != "cpu" or not t.is_floating_point() or not torch.isfinite(t).all()
            for t in (hidden, teacher)
        ):
            raise ValueError("need finite CPU training tensors")
        x = self._features(hidden.detach()).double()
        y = teacher.detach().double().flatten(1)
        regularizer = torch.eye(x.shape[1], device="cpu", dtype=x.dtype) * ridge
        w = torch.linalg.solve(x.T @ x + regularizer, x.T @ y)
        self.register_buffer("weights", w.to(hidden.dtype).reshape(-1, *teacher.shape[1:]))

    @staticmethod
    def _features(hidden):
        return torch.cat((hidden, torch.ones_like(hidden[:, :1])), dim=1)

    def forward(self, hidden, steps):
        if not 1 <= steps <= self.weights.shape[1]:
            raise ValueError("unsupported prediction horizon")
        logits = self._features(hidden) @ self.weights[:, :steps].flatten(1)
        return logits.reshape(len(hidden), steps, -1)


class DraftWindow:
    """Stage speculative transitions. A failed row cannot rejoin until a fresh window.

    advance(state, token) must return new (state, hidden) tensors without
    mutating its inputs. The target's final token has no following transition.
    """

    def __init__(self, state, hidden, drafter, steps, advance, *, final, vocab):
        if type(steps) is not int or not 1 <= steps <= 4:
            raise ValueError("unsupported prediction horizon")
        # A supplied head may use in-place transforms. Protect the target activation.
        logits = drafter(hidden.clone(), steps)
        if (
            not isinstance(logits, torch.Tensor)
            or logits.device.type != "cpu"
            or logits.shape != (len(hidden), steps, vocab)
            or not logits.is_floating_point()
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("bad draft logits")
        self.tokens = logits.argmax(dim=-1)
        self.vocab = vocab
        self.active = torch.ones_like(self.tokens[:, 0], dtype=torch.bool)
        self.advance = advance
        self.checkpoint = (state, hidden)
        self.staged = []
        self.accepted = []
        self.rejected = []
        for token in self.tokens[:, : steps - int(final)].unbind(1):
            state, prediction = advance(state, token)
            self.staged.append((state, prediction))

    def verify(self, actual):
        """Only target tokens are authoritative. Recompute rejected rows from the last commit."""
        i = len(self.accepted)
        if i >= self.tokens.shape[1]:
            raise ValueError("window exhausted")
        if (
            actual.shape != self.active.shape
            or actual.dtype != torch.long
            or actual.device.type != "cpu"
            or actual.min() < 0
            or actual.max() >= self.vocab
        ):
            raise ValueError("invalid target tokens")
        match = actual == self.tokens[:, i]
        self.rejected.append(int((self.active & ~match).sum()))
        self.active = self.active & match
        self.accepted.append(int(self.active.sum()))
        if i < len(self.staged):
            guess = self.staged[i]
            if bool(self.active.all()):
                self.checkpoint = guess
            else:
                # Preserve the target batch shape on rollback, including mixed batches.
                fallback = self.advance(self.checkpoint[0], actual)
                self.checkpoint = tuple(
                    torch.where(self.active.view(-1, *([1] * (a.ndim - 1))), a, b)
                    for a, b in zip(guess, fallback)
                )
        return self.checkpoint
