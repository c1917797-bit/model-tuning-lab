"""Input widths only. No prices, judge, weights, external services or device access."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import switch_ascend_cohort_source as source
import switch_ascend_context_inputs as inputs
import switch_ascend_public_quality as public
import switch_ascend_screen_source as screens
import switch_rewrite_dataset as fixed
from switch_trial import digest, require


def _longbench(path, pin, count):
    # The original is one large array. Bound the buffer to one question plus a chunk.
    sha = hashlib.sha256()
    decoder = json.JSONDecoder(object_pairs_hook=fixed._unique)
    with path.open(encoding="utf-8", newline="") as stream:

        def read():
            chunk = stream.read(1 << 20)
            sha.update(chunk.encode("utf-8"))
            return chunk

        buf = read().lstrip()
        require(buf.startswith("["), "expected LongBench-v2 array")
        for idx in range(count):
            buf = buf[1:].lstrip()
            while True:
                try:
                    row, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    chunk = read()
                    require(chunk and len(buf) < 32 << 20, "incomplete or oversized long question")
                    buf = (buf + chunk).lstrip()
            require(type(row) is dict, "invalid long question")
            yield row
            buf = buf[end:].lstrip()
            while not buf:
                chunk = read()
                require(chunk, "unterminated array")
                buf = chunk.lstrip()
            require(
                buf.startswith("," if idx + 1 < count else "]"), "unexpected LongBench-v2 count"
            )
        require(not buf[1:].strip(), "trailing LongBench-v2 data")
        for chunk in iter(read, ""):
            require(not chunk.strip(), "trailing LongBench-v2 data")
        require(sha.hexdigest() == pin, "different LongBench-v2 source")


def _prompts(ds, path):
    pin = screens.PINS[ds]
    if ds == "longbenchv2":
        rows = _longbench(source.local._input(path), pin, screens.COUNTS[ds])
    else:
        rows, _ = public._load(ds, public._local(path), pin)
    if ds in public.EXTRA:
        for row in rows:
            yield row["prompt"]
    else:
        build = public.quality._scorer()["build_case"]
        for row in rows:
            yield build(ds, row)[0]


def inspect(roots, paths):
    require(paths and paths.keys() <= set(public.DATASETS), "need local public questions")
    pair = public.templates.inspect_pair(**roots)
    generation = public._generation(False)
    result = dict(
        scope="input_widths",
        template_sha256=pair["template_sha256"],
        generation=generation,
        source_pins={d: screens.PINS[d] for d in paths},
        models={},
        quality_measured=False,
        device_requested=False,
        deployment_permitted=False,
    )
    encoders = {}
    for side, root in roots.items():
        tok, pin, hashes, limit = source._encoder(root, {}, None)
        files, current = inputs.checkpoint._read(root)
        require(current == hashes, "metadata drift")
        config = files["config.json"]
        vocab = config.get("text_config", config)["vocab_size"]
        template = pair[side]["template_sha256"]
        render = None
        if paths.keys() - set(public.EXTRA):
            render = inputs._render(root, files["tokenizer_config.json"], template)

        def encode(value, tok=tok):
            return tok.encode(value, add_special_tokens=False).ids

        encoders[side] = ((encode, render, tok, hashes), vocab)
        result["models"][side] = dict(tokenizer=pin, max_position_embeddings=limit, datasets={})
    # Read each dataset once. Keep only a shared prompt batch and aggregate metadata.
    for ds, path in paths.items():
        raw = ds in public.EXTRA
        cap = generation["output_limits"].get(ds, generation["max_output_tokens"])
        summaries = {k: [] for k in roots}
        failures = {k: {} for k in roots}
        offset = 0
        prompts = iter(_prompts(ds, path))
        while batch := list(islice(prompts, 1 if ds == "longbenchv2" else 128)):
            for side, (tok, vocab) in encoders.items():
                summary = inputs._measure(ds, batch, generation, tok, vocab)
                summaries[side].append(summary)
                if summary["errors"]:
                    for i, prompt in enumerate(batch, offset + 1):
                        detail = (
                            summary
                            if len(batch) == 1
                            else inputs._measure(ds, [prompt], generation, tok, vocab)
                        )
                        for issue in detail["errors"]:
                            failures[side].setdefault(issue, []).append(i)
            offset += len(batch)
        for side, items in summaries.items():
            model = result["models"][side]
            sizes = [n for row in items for n in row["lengths"]]
            require(sizes, "empty survey")
            limits = sorted(
                {
                    2048,
                    4096,
                    8192,
                    16384,
                    32768,
                    65536,
                    131072,
                    262144,
                    model["max_position_embeddings"],
                }
            )
            model["datasets"][ds] = dict(
                count=len(sizes),
                max_input_tokens=max(sizes),
                input_tokens=sum(sizes),
                raw_prompt=raw,
                output_limit=cap,
                required_context=max(sizes) + cap,
                over_limit={str(m): sum(n + cap > m for n in sizes) for m in limits},
                errors=sorted({e for row in items for e in row["errors"]}),
                error_rows=failures[side],
                input_blocks_sha256=digest([r["input_ids_sha256"] for r in items]),
            )
    require(public.templates.inspect_pair(**roots) == pair, "template drift")
    for side, root in roots.items():
        require(inputs.checkpoint._read(root)[1] == encoders[side][0][3], "tokenizer drift")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("target", type=Path)
    for name in public.DATASETS:
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args()
    paths = {k: getattr(args, k) for k in public.DATASETS if getattr(args, k)}
    report = inspect(dict(source=args.source, target=args.target), paths)
    print(json.dumps(report, sort_keys=True))
    if any(
        row["errors"] for model in report["models"].values() for row in model["datasets"].values()
    ):
        raise SystemExit(2)
