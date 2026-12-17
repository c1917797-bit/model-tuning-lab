"""Check the installed runtime or prime a loopback service with public token IDs."""
import argparse
import json
from pathlib import Path
import urllib.request
from urllib.parse import urlsplit
from uuid import uuid4

from .core.plan import segment_digest


def prime(url, model, ids):
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
            or parsed.username or parsed.password or parsed.path not in ("", "/")):
        raise ValueError("use a local http://127.0.0.1:PORT base URL")
    data = {"model": model, "prompt": ids, "temperature": 0.0, "max_tokens": 1,
            "vllm_xargs": {"hypic_probe_id": uuid4().hex, "hypic_mode": "warm",
                           "hypic_segment_start": 0, "hypic_segment_length": len(ids)}}
    request = urllib.request.Request(url.rstrip("/") + "/v1/completions",
                                     data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=600) as response:
        result = json.load(response)
    if not result.get("choices"):
        raise RuntimeError("no response from local server")
    return data["vllm_xargs"]["hypic_probe_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "doctor", "digest", "warm"))
    parser.add_argument("--tokens", type=Path, help="JSON array of public token IDs")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model")
    args = parser.parse_args()
    if args.action in ("doctor", "check"):
        from .plugin import load_contract
        from .host import inspect_install
        result = inspect_install()
        if args.action == "check":
            adapter, worker = load_contract()
            result.update(adapter=adapter.VERSION, worker=worker.__name__)
        print(json.dumps(result, sort_keys=True))
        return
    if not args.tokens or args.action == "warm" and not args.model:
        parser.error("--tokens required, plus --model for warm")
    ids = json.loads(args.tokens.read_bytes())
    if not isinstance(ids, list) or not 8 < len(ids) <= 16384:
        parser.error("provide 9 to 16384 token IDs")
    digest = segment_digest(ids)
    if args.action == "digest":
        print(digest)
    else:
        print(json.dumps(dict(sent=prime(args.url, args.model, ids), digest=digest,
                              verify="check projection-{rank}.jsonl or legacy warm-{rank}.jsonl on all ranks")))


if __name__ == "__main__":
    main()
