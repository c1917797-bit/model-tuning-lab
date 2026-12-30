"""Short text generation and configuration measurement on the caller's CPU only."""

from contextlib import contextmanager
import hashlib
import importlib.metadata
from pathlib import Path
import time

import switch_checkpoint as checkpoint
import switch_large_tokens as tokens
import switch_auto_quality as quality
from switch_trial import digest, require
from switch_tuning import bound_sha
import switch_weight_files as files


def _reclaimable(fields):
    # A full checkpoint read promotes clean pages to active_file. Count only
    # half the clean, unmapped file cache. v1 usage includes descendant cgroups.
    prefix = "total_" if "total_active_file" in fields else ""

    def value(key):
        return max(0, int(fields.get(prefix + key, 0)))

    clean = value("active_file") + value("inactive_file")
    for key in (
        "mapped_file",
        "file_mapped",
        "dirty",
        "file_dirty",
        "writeback",
        "file_writeback",
        "unevictable",
    ):
        clean -= value(key)
    return max(0, clean) // 2


def _available():
    """Conservative host and cgroup headroom before materializing FP32 weights."""
    try:
        import psutil

        free = psutil.virtual_memory().available
    except ImportError:
        if not Path("/proc/meminfo").is_file():
            return 0
        free = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    for limit, used in (
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ):
        p = Path("/sys/fs/cgroup") / limit
        if p.exists() and p.read_text().strip().isdecimal():
            raw = int((Path("/sys/fs/cgroup") / used).read_text())
            stats = p.with_name("memory.stat")
            cached = 0
            if stats.is_file():
                fields = dict(
                    row.split() for row in stats.read_text().splitlines() if len(row.split()) == 2
                )
                cached = _reclaimable(fields)
            free = min(free, int(p.read_text()) - max(0, raw - cached))
    return max(0, free)


def choose(pair, requested):
    require(requested in ("native", "stream", "auto"), "unknown CPU backend")
    if requested == "stream":
        return requested
    try:
        installed = importlib.metadata.version("transformers").split(".")[0] == "5"
    except importlib.metadata.PackageNotFoundError:
        installed = False
    needed = max(r["parameter_count"] for r in pair["manifests"].values()) * 4 + (16 << 30)
    suitable = installed and all(m["dtype"] == "BF16" for m in pair["manifests"].values())
    if suitable and _available() >= needed:
        return "native"
    require(
        requested == "auto",
        "need Transformers 5, BF16 and enough host memory for one FP32 text model",
    )
    return "stream"


def _stops(generation, end, encoder):
    ids = generation.get("eos_token_id", end)
    ids = ids if type(ids) is list else [ids]
    require(
        end in ids
        and all(type(t) is int and t >= 0 and encoder.id_to_token(t) is not None for t in ids)
        and len(set(ids)) == len(ids),
        "invalid generation stop IDs",
    )
    return ids


def _before(deadline_ns):
    require(time.perf_counter_ns() < deadline_ns, "expired CPU generation")


@contextmanager
def open_model(root, manifest, audit, backend, identities, *, low_peak=False):
    import torch

    require(
        type(low_peak) is bool and (not low_peak or backend == "native"),
        "low-peak mode requires the native CPU backend",
    )
    require(files._inventory(root) == identities, "model files changed before CPU execution")
    meta, hashes = checkpoint._read(root)
    require(
        hashes.pop("config.json") == manifest["config_sha256"]
        and hashes == manifest["tokenizer_files"],
        "tokenizer metadata drift",
    )
    cfg = meta["config.json"]
    text = cfg.get("text_config", cfg)
    contract = audit.get("stop_contract")
    if contract:
        encoder = tokens.encoder(root)
        stops = contract["stop_ids"]
    else:
        import switch_rewrite_tokenizer

        encoder, _, markers, _, _ = switch_rewrite_tokenizer._encoder(
            meta, text, text["vocab_size"]
        )
        stops = _stops(meta.get("generation_config.json", {}), markers["<|im_end|>"], encoder)
    require(
        digest(audit["tokenizer_bundle_sha256"]) == digest(manifest["tokenizer_bundle_sha256"]),
        "different tokenizer bundle",
    )
    pad = meta.get("generation_config.json", {}).get("pad_token_id", stops[0])
    require(type(pad) is int and 0 <= pad < text["vocab_size"], "ambiguous pad ID")
    if backend == "native":
        from switch_auto_native import Native

        model = Native(root, manifest, low_peak=low_peak)
    else:
        from switch_auto_stream import Model

        model = Model(root, manifest)
        model.metadata = dict(
            backend="stream",
            torch=str(torch.__version__),
            compute="fp32",
            weights_sha256=manifest["weights_sha256"],
        )
    try:
        yield Runner(model, encoder, set(stops), pad, backend)
        require(
            files._inventory(root) == identities
            and checkpoint._read(root)[1]
            == dict(hashes, **{"config.json": manifest["config_sha256"]}),
            "changed files during CPU run",
        )
    finally:
        if backend == "native":
            model.close()


class Runner:
    def __init__(self, model, encoder, stops, pad, backend):
        self.model = model
        self.encoder = encoder
        self.stops = stops
        self.pad = pad
        self.backend = backend
        self.optimized = False
        self.generations = 0
        self.prefills = 0
        self.decodes = 0

    def ids(self, text):
        seq = self.encoder.encode(text, add_special_tokens=False).ids
        require(
            seq and self.encoder.decode(seq, skip_special_tokens=False) == text,
            "CPU prompt did not round-trip",
        )
        return seq

    def _steps(self, prompts, limit, deadline_ns=None):
        """One synchronous greedy forward per step. Stop slots stay in the same batch."""
        start = time.perf_counter_ns()
        batch = len(prompts)
        require(
            0 < batch <= 16 and type(limit) is int and 0 < limit <= 2048,
            "invalid CPU batch or generation cap",
        )
        if deadline_ns is not None:
            _before(deadline_ns)
        seqs = [self.ids(p) for p in prompts]
        width = max(map(len, seqs))
        native = self.backend == "native"
        if native:
            require(width + limit <= self.model.limit, "CPU context exceeded")
            self.model.preflight(batch, width, limit)
        else:
            require(
                len(set(map(len, seqs))) == 1,
                "streaming diagnostics require unpadded equal lengths",
            )
        ids = [[self.pad] * (width - len(s)) + s for s in seqs]
        masks = [[0] * (width - len(s)) + [1] * len(s) for s in seqs]
        outputs = [[] for _ in seqs]
        stopped = [False] * batch
        cache = None
        for step in range(limit):
            if deadline_ns is not None:
                _before(deadline_ns)
            if native:
                logits, cache = self.model.forward(
                    ids, optimized=self.optimized, mask=masks, cached=True, cache=cache
                )
                require(cache is not None, "missing native generation cache")
            else:
                logits = self.model.forward(ids, optimized=self.optimized)
            next_ids = logits.argmax(dim=-1).tolist()
            if step == 0:
                first_ns = time.perf_counter_ns() - start
                self.prefills += 1
            else:
                self.decodes += 1
            require(len(next_ids) == batch, "changed CPU generation batch width")
            active = [i for i in range(batch) if not stopped[i]]
            for i in active:
                token = next_ids[i]
                require(
                    self.encoder.id_to_token(token) is not None,
                    "out-of-vocabulary generated ID",
                )
                if token in self.stops:
                    stopped[i] = True
                else:
                    outputs[i].append(token)
            # Borrowed state: consumers finish observing this step before the next forward.
            yield active, seqs, outputs, stopped, first_ns
            if all(stopped):
                break
            if native:
                ids = [[self.pad if stopped[i] else t] for i, t in enumerate(next_ids)]
                for i in range(batch):
                    masks[i].append(int(not stopped[i]))
            else:
                for s, t in zip(ids, next_ids):
                    s.append(t)
        self.generations += batch

    def generate(self, prompts, limit):
        for _, _, outputs, stopped, first_ns in self._steps(prompts, limit):
            pass
        return [
            dict(
                text=self.encoder.decode(row, skip_special_tokens=False),
                token_count=len(row),
                stop=stop,
                first_ns=first_ns,
            )
            for row, stop in zip(outputs, stopped)
        ]

    def events(self, texts, options, deadline_ns):
        """Live callback for preflight-bound rewrite capture. No engine timestamps."""
        required = {"max_tokens", "temperature", "seed", "ignore_eos"}
        require(
            type(texts) in (tuple, list)
            and 0 < len(texts) <= 16
            and all(type(text) is str and text for text in texts)
            and type(options) is dict
            and required <= options.keys() <= required | {"request_sha256"}
            and type(options["temperature"]) in (int, float)
            and options["temperature"] == 0
            and type(options["seed"]) is int
            and options["seed"] == 0
            and options["ignore_eos"] is False
            and type(options["max_tokens"]) is int
            and 0 < options["max_tokens"] <= 2048
            and type(deadline_ns) is int,
            "invalid CPU generation contract",
        )
        if "request_sha256" in options:
            keys = options["request_sha256"]
            require(
                type(keys) is tuple and len(keys) == len(texts) and all(map(bound_sha, keys)),
                "invalid CPU request identities",
            )
        _before(deadline_ns)
        return self._events(tuple(texts), options["max_tokens"], deadline_ns)

    def _events(self, texts, limit, deadline_ns):
        for active, inputs, outputs, stopped, _ in self._steps(texts, limit, deadline_ns):
            # Expose all simultaneously available tokens before decoding any terminal text.
            for i in active:
                if not stopped[i]:
                    _before(deadline_ns)
                    yield dict(index=i, token_id=outputs[i][-1])
            for i in active:
                row = outputs[i]
                if stopped[i] or len(row) == limit:
                    _before(deadline_ns)
                    empty = (
                        not row or not self.encoder.decode(row, skip_special_tokens=False).strip()
                    )
                    event = dict(
                        index=i,
                        input_ids=tuple(inputs[i]),
                        input_tokens=len(inputs[i]),
                        prompt_sha256=hashlib.sha256(texts[i].encode("utf-8")).hexdigest(),
                        finish="prefill" if not row else "stop" if stopped[i] else "length",
                        empty=empty,
                        cached_tokens=0,
                    )
                    _before(deadline_ns)
                    yield event

    def acquire(self, name, suite):
        # A fresh batch for every repetition. Never reuse responses across arms
        # or pass labels to the generator.
        width = 4 if self.backend == "native" and suite[0]["dataset"] == "functional" else 1
        pending = []
        calls = 0
        stops = []

        def one(prompt, cap):
            nonlocal calls
            i = calls % len(suite)
            if not pending:
                texts = [s["prompt"] for s in suite[i : i + width]]
                pending.extend(self.generate(texts, cap))
            require(suite[i]["prompt"] == prompt, "quality request ordering changed")
            row = pending.pop(0)
            calls += 1
            stops.append(row["stop"])
            return row["text"]

        result = quality.acquire(name, suite, one)
        require(not pending and calls == quality.REPEATS * len(suite), "incomplete CPU collection")
        return result, dict(requests=calls, natural_stops=sum(stops))

    def measure(self, cfg, prompt):
        import torch

        if torch.get_num_threads() != cfg["threads"]:
            torch.set_num_threads(cfg["threads"])
        batch = [self.ids(prompt)]
        start = time.perf_counter_ns()
        if self.backend == "native":
            y, _ = self.model.forward(batch, optimized=cfg["optimized"], profile=True)
        else:
            y = self.model.forward(batch, optimized=cfg["optimized"])
        answer = y.argmax(dim=-1).tolist()
        elapsed = time.perf_counter_ns() - start
        return dict(
            latency_ns=elapsed, profile_ns=self.model.last_profile_ns, answers_sha256=digest(answer)
        )
