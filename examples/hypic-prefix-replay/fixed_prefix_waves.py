"""Time three rounds of the shared-prefix workload with fixed output lengths.

Run alongside prefix_waves.py. Each round generates one token for each of two
warmups and 1024 tokens for each measured request in waves of 16, 16 and 8.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

import prefix_waves as base


def prepare(manifest, model, return_token_ids):
    config, originals = base.prepare(manifest, model, return_token_ids)
    config["sampling"]["ignore_eos"] = True
    config["min_tokens"] = config["max_tokens"].copy()
    config["base_client_sha256"] = base.digest(Path(base.__file__).read_bytes())
    tasks = []
    for original, meta in originals:
        cap = meta["max_tokens"]
        body = base.encode(dict(config["sampling"], prompt=json.loads(original)["prompt"],
                                max_tokens=cap, min_tokens=cap))
        tasks.append((body, dict(meta, min_tokens=cap, request_sha256=base.digest(body))))
    return config, tasks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3, choices=(3,))
    parser.add_argument("--no-return-token-ids", action="store_true")
    args = parser.parse_args(argv)
    match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/?", args.url)
    if not match or not 1 <= int(match[1]) <= 65535:
        parser.error("--url must be http://127.0.0.1:PORT")
    config, tasks = prepare(args.manifest, args.model, not args.no_return_token_ids)
    config.update(url=args.url, client_sha256=base.digest(Path(__file__).read_bytes()),
                  rounds_requested=args.rounds)
    args.output.mkdir()
    base.save(args.output / "config.json", config)
    rounds = []
    failed = False
    with ThreadPoolExecutor(max_workers=16) as pool:
        for n in range(1, args.rounds + 1):
            folder = args.output / f"round-{n:02d}"
            result = base.run_round(pool, int(match[1]), tasks, n, folder)
            rounds.append(result)
            # The original measured short count excludes the two warmups.
            failed |= bool(result["errors"] or result["warmup_errors"] or result["short"])
            failed |= any(json.loads((folder / f"request-{i:02d}.json").read_bytes())["output_tokens"] != 1
                          for i in base.WAVES[0])
    summary = dict(config, rounds=rounds,
                   throughput_distribution=base.distribution(r["output_tokens_per_s"] for r in rounds))
    base.save(args.output / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
