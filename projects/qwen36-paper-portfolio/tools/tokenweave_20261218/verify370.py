"""Offline audit for the 0.2.0 delivery. Only the Python standard library.

Run from the extracted archive with python tools/verify370.py. The inputs
are the frozen source, wheel and signed-off aggregate receipts. No actual
logits, model responses or cache tensors are shipped or reconstructed.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import verify348 as scores

RECEIPT = "exp-20261228-tokenweave-weave020-active-states"
PROOFS = {
    "q32": "94e264b27dfdaa7669d11a9508634caa55a49620553e2eb1dba44d9572cc3061",
    "q64": "a434cd4fe589bcc2644b1edf97746c31d3f0dd7baddc317c763ac5a5c99f2ef7",
    "locations": "f230bc043e7e467006cdf6c320824cdf668544caee49c5fe5b1ca7686cc020e1",
}
PROJECT = "91482db7c99b414b1fd46849a8f4aa089a4dff564cae4c6326f66a7ebf5f8c2c"
WHEEL = "q38_weave-0.2.0-py3-none-any.whl"
require = scores.require


def sources(plugin):
    data = (plugin / "wheels" / WHEEL).read_bytes()
    require(sha256(data).hexdigest() == scores.WHEEL, "unexpected wheel")
    require(sha256((plugin / "pyproject.toml").read_bytes()).hexdigest() == PROJECT, "project metadata")
    with zipfile.ZipFile(BytesIO(data)) as archive:
        src = plugin / "src"
        modules = {n for n in archive.namelist() if n.endswith(".py")}
        require(len(modules) == 7 and modules == {p.relative_to(src).as_posix()
                for p in src.rglob("*.py")}, "module list")
        for name in modules:
            require((src / name).read_bytes() == archive.read(name), "module drift " + name)
    return len(modules)


def observed(evidence, report):
    require(evidence["wheel"] == report["wheel_sha256"] == scores.WHEEL and
            evidence["id"] == RECEIPT and set(evidence["proofs"]) == set(PROOFS), "evidence lineage")
    for name, digest in PROOFS.items():
        raw = json.dumps(evidence["proofs"][name], sort_keys=True, allow_nan=False) + "\n"
        require(sha256(raw.encode()).hexdigest() == digest, "receipt " + name)
    loc = evidence["proofs"]["locations"]
    require(loc["native"] == loc["candidate"] and loc["same_locations"] and
            loc["candidate_only"] == loc["native_only"] == 0 and
            loc["native"]["total"] == 136 and not loc["changes_original_result"], "block shift")
    out = {}
    for k, count in (("32", 434688), ("64", 769024)):
        row = report["profiles"][k]
        require(row["same_schedule_exact"] == row["measured_requests"] == 96, "controlled responses")
        pair = evidence["proofs"]["q"+k]
        a, b = pair["native"], pair["candidate"]
        sample, cache = pair["sample"], pair["cache"]
        require(pair["ranks"] == 4 and pair["profile"] == int(k) and
                pair["same_http_requests"] == pair["same_widths"] == 32 and pair["same_frames"]
                and not pair["free_schedule"] and not pair["formal"], "ordered observation")
        require(sample["committed_exact"] and sample["same_layout"] and not sample["differing_positions"]
                and sample["committed"] == sample["comparable_committed"] == 17408
                and sample["first_difference"] is None, "committed positions")
        require(pair["active_writes_equal"] and not cache["differences"] and
                cache["target_active_writes_only"] and a["cache_hashes"] == b["cache_hashes"] == count
                and a["prior_depth_exact"] == b["prior_depth_exact"] == pair["original_exact"] == (k == "64")
                and pair["observed_exact_with_depth_accounting"], "active cache")
        out[k] = dict(ordered_ids=row["same_schedule_exact"] * 512,
                      free_exact_requests=row["free_exact_requests"], committed_with_warmups=sample["committed"],
                      active_cache_pairs=count, original_depth_pass=pair["original_exact"],
                      paired_block_shifts=loc["native"]["total"] if k == "32" else 0,
                      observed_active_writes_equal=pair["active_writes_equal"])
    return out


def run(root):
    reports = root / "reports"
    result = scores.run(root)
    with (reports / "threshold337.json").open(encoding="utf-8") as f:
        summary = json.load(f)
    with (reports / "Q38_WEAVE_020_NUMERICS.json").open(encoding="utf-8") as f:
        checks = observed(json.load(f), summary)
    require(result["delivery_pass"] and not result["free_token_lossless"], "release boundary")
    return dict(wheel_sha256=scores.WHEEL, matching_source_files=sources(root / "plugin"),
                delivery_pass=result["delivery_pass"], free_token_lossless=result["free_token_lossless"],
                profiles=checks, scope="Aggregate receipts only. No raw device replay.")


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parents[1]), indent=2, sort_keys=True))
