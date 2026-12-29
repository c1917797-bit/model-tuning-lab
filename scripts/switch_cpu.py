"""A small recurrent language block for real CPU execution of the switch controller.

Not a Qwen checkpoint or an Ascend simulator. Every arm consumes the same tokens,
uses the same weights and runs the same number of output steps. No device discovery.
"""

from __future__ import annotations

import math
import time
import uuid
from pathlib import Path

import torch
import torch.nn.functional as F

from switch_trial import digest, require, script_id
from switch_tuning import plan
from switch_draft import DraftHeads, DraftWindow


def step(state, q, k, v, decay, beta):
    state = state * decay
    delta = (v - torch.bmm(k.unsqueeze(1), state).squeeze(1)) * beta
    state = state + k.unsqueeze(2) * delta.unsqueeze(1)
    return state, torch.bmm(q.unsqueeze(1), state).squeeze(1)


def addcmul_step(state, q, k, v, decay, beta):
    state = state * decay
    delta = (v - torch.bmm(k.unsqueeze(1), state).squeeze(1)) * beta
    state = torch.addcmul(state, k.unsqueeze(2), delta.unsqueeze(1))
    return state, torch.bmm(q.unsqueeze(1), state).squeeze(1)


def baseline_gate(a, b):
    return F.silu(a) * b


class Cell:
    def __init__(self, batch, inputs, seed=19, *, drafter=None):
        # CPU explicitly, including the RNG. No global device or random state.
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def weights(*shape):
            return torch.randn(
                *shape, generator=gen, device="cpu", dtype=torch.float32
            ) / math.sqrt(shape[0])

        self.prompts = torch.randint(0, 32, (batch, inputs), generator=gen, device="cpu")
        self.embed = weights(32, 8)
        self.project = weights(8, 26)
        self.ffn = weights(8, 128)
        self.down = weights(64, 8)
        self.output = weights(8, 32)
        self.batch = batch
        self.empty = torch.zeros((batch, 8, 8), device="cpu", dtype=torch.float32)
        self.traced = {}
        self.seed = seed
        self.drafter = drafter

    def project_batch(self, tokens):
        return self.embed[tokens] @ self.project

    def build(self, cfg):
        key = cfg["gdn"]
        impl = addcmul_step if key else step
        if not cfg["graph"]:
            return impl
        if key not in self.traced:
            args = (self.empty, *self.inputs(self.project_batch(self.prompts[:, 0])))
            self.traced[key] = torch.jit.trace(impl, args, check_trace=True)
        return self.traced[key]

    @staticmethod
    def inputs(features):
        q, k, v, d, b = features.split([8, 8, 8, 1, 1], dim=-1)
        return q, F.normalize(k, dim=-1), v, d.sigmoid().unsqueeze(2), b.sigmoid()

    def _logits(self, hidden, gate):
        a, b = (hidden @ self.ffn).chunk(2, dim=-1)
        return (hidden + gate(a.contiguous(), b.contiguous()) @ self.down) @ self.output

    def fit_drafter(self):
        # Calibration uses an independent stream, never the live prompts or their answers.
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 8191)
        state = self.empty.new_zeros(128, 8, 8)
        for token in torch.randint(0, 32, (12, 128), generator=gen, device="cpu"):
            state, hidden = step(state, *self.inputs(self.project_batch(token)))
        start = hidden
        labels = []
        for _ in range(4):
            scores = self._logits(hidden, baseline_gate)
            labels.append(scores)
            state, hidden = step(state, *self.inputs(self.project_batch(scores.argmax(-1))))
        return DraftHeads(start, torch.stack(labels, dim=1))

    def generate(self, cfg, count, gate=baseline_gate):
        impl = self.build(cfg)  # trace/compile excluded from steady state
        chunk = cfg["prefill_chunk"]
        draft = cfg["mtp"]
        require(type(draft) is int and 0 <= draft <= 4 and count >= 1, "invalid draft window")
        if draft and self.drafter is None:
            self.drafter = self.fit_drafter()  # setup excluded from steady state

        def advance(state, token):
            return impl(state, *self.inputs(self.project_batch(token)))

        state = self.empty
        emitted = []
        steps = []
        proposed = rejected = 0
        by_head = [0] * draft
        windows = 0
        start = time.perf_counter_ns()
        for block in self.prompts.split(chunk, dim=1):
            # One batched projection per chunk; recurrence carries across chunk boundaries.
            for features in self.project_batch(block).unbind(dim=1):
                state, hidden = impl(state, *self.inputs(features))
        while len(emitted) < count:
            # First token comes from prefill. Each later window proposes before target scoring.
            left = min(draft, count - len(emitted)) if emitted else 0
            window = None
            if left:
                window = DraftWindow(
                    state,
                    hidden,
                    self.drafter,
                    left,
                    advance,
                    final=len(emitted) + left == count,
                    vocab=self.output.shape[1],
                )
                proposed += left * self.batch
                windows += 1
            for _ in range(left or 1):
                logits = self._logits(hidden, gate)
                token = logits.argmax(dim=-1)
                emitted.append(token)
                steps.append(time.perf_counter_ns())
                if window:
                    state, hidden = window.verify(token)
                elif len(emitted) < count:
                    state, hidden = advance(state, token)
            if window:
                for i, ok in enumerate(window.accepted):
                    by_head[i] += ok
                rejected += sum(window.rejected)
        tokens = torch.stack(emitted, dim=1).tolist()
        end = time.perf_counter_ns()
        accepted = sum(by_head)
        return (
            tokens,
            state,
            dict(
                first_ms=(steps[0] - start) / 1e6,
                last_ms=(steps[-1] - start) / 1e6,
                end_ms=(end - start) / 1e6,
                proposed=proposed,
                accepted=accepted,
                rejected=rejected,
                discarded=proposed - accepted - rejected,
                accepted_by_head=by_head,
                windows=windows,
            ),
        )


def prepare(cell, spec):
    target = spec["target"]
    gold, gold_state, _ = cell.generate(spec["baseline"], target["output_tokens"])
    reference = [
        dict(id=i, prompt_sha256=digest(p), answer_sha256=digest(gold[i]))
        for i, p in enumerate(cell.prompts.tolist())
    ]
    runtime = digest(
        [
            torch.__version__,
            torch.get_num_threads(),
            script_id("switch_cpu.py"),
            script_id("switch_draft.py"),
            cell.seed,
        ]
    )
    if "graph_sha256" in spec:
        runtime = digest([runtime, spec["graph_sha256"], spec["operator_sha256"]])
    return (
        dict(spec, runtime_sha256=runtime, dataset_sha256=digest(reference)),
        reference,
        gold_state,
    )


def pair(case, name, cell, reference, gold_state, gate):
    rounds = []
    for i in range(case["repeats"] + 1):
        order = ["control", name] if i % 2 == 0 else [name, "control"]
        rows = []
        for arm in order:
            cfg = case["baseline"] if arm == "control" else case["candidates"][arm]
            target = case["target"]
            tokens, state, timing = cell.generate(cfg, target["output_tokens"], gate)
            require(
                torch.isfinite(state).all().item()
                and torch.allclose(state, gold_state, atol=2e-6, rtol=1e-5),
                "recurrent state drift",
            )
            requests = [
                dict(
                    id=j,
                    prompt_sha256=reference[j]["prompt_sha256"],
                    input_tokens=target["input_tokens"],
                    tokens=len(out),
                    finish="fixed",
                    answer_sha256=digest(out),
                    **{k: timing[k] for k in ("first_ms", "last_ms", "end_ms")},
                )
                for j, out in enumerate(tokens)
            ]
            rows.append(
                dict(
                    arm=arm,
                    requests=requests,
                    settings_sha256=digest(cfg),
                    runtime_sha256=case["runtime_sha256"],
                    sample_id=digest(uuid.uuid4().hex),
                    activation=cfg,
                    draft_proposed=timing["proposed"],
                    draft_accepted=timing["accepted"],
                    draft_rejected=timing["rejected"],
                    draft_discarded=timing["discarded"],
                    draft_windows=timing["windows"],
                    draft_accepted_by_head=timing["accepted_by_head"],
                )
            )
        rounds.append(rows)
    return dict(candidate=name, case_sha256=digest(case), reference=reference, rounds=rounds)


def run(spec, package: Path, save):
    """Bounded fixture only. Never apply the local reference runner to a real-service target."""
    import switch_codegen

    target = spec["target"]
    require(
        spec["protocol"] == "cpu-reference-v1"
        and target["soc"] == "CPU"
        and target["model"] == "cpu-gated-cell"
        and target["tp"] == 1
        and target["dtype"] == "FP32"
        and target["batch"] == 16
        and 2 <= target["input_tokens"] <= 128
        and 2 <= target["output_tokens"] <= 64,
        "CPU reference scope",
    )
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad(), switch_codegen.registered(package, enabled=True) as gate:
            cell = Cell(target["batch"], target["input_tokens"])
            case, reference, state = prepare(cell, spec)
            save("case.json", case)
            decisions, records = [], []
            while True:
                decision = plan(case, records)
                decisions.append(decision)
                save(f"decision-{len(records)}.json", decision)
                if decision["next_action"] != "screen":
                    break
                rec = pair(case, decision["selected"], cell, reference, state, gate)
                save(f"pair-{len(records)}.json", rec)
                records.append(rec)
            expected = sum(2 * (case["repeats"] + 1) * target["output_tokens"] for _ in records)
            require(
                gate.stats["cpu"] == expected
                and not gate.stats["npu"]
                and not gate.stats["fallback"],
                "generated operator was not executed in every measured step",
            )
            stats = dict(gate.stats)
    finally:
        torch.set_num_threads(previous)
    return dict(
        protocol=case["protocol"],
        generated_calls=stats,
        selected=[r["candidate"] for r in records],
        terminal=decisions[-1],
        measurements=len(records),
        methods=[d.get("method") for d in decisions[:-1]],
        deployment_permitted=False,
    )
