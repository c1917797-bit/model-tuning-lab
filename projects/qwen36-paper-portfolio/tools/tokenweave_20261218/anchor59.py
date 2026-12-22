"""Read existing Q32 observations on yyp only. python3 -B anchor59.py "$D"

A/C on S28 name admission orders only. Both S28 arms are native. Neither
their early projection fingerprints nor S27 sampler states are S58 traces.
Exit 0 means the readback completed. Historical failures retain their status.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

KEY = "request-20"
# Full inventories, not just the service's own SHA256SUMS. See recheck58.sh,
# early53.py and the S28 gateup ledger. Recompute in LC_ALL=C path order.
RUNS = {
    "A": ("ppas-q32-A-probe02.zpMY6PPS/native", "ea2153ed530345393129b8b2fdc2eb3b61a4e25bc3a1981a7cebd8874eb5d8c6"),
    "V26": ("tw26-cv.9PbeK9jV/candidate", "bba969b5aa5324ac2157cbf8bdf9123f00e3bc1c4e4e0c5031cfb1683ce909a2"),
    "M26": ("tw26-cm.0sA8Nq8d/candidate", "1fd6856017c43ef17b72c0c820a2512aa3567892b5dc401153df33be2e2796e2"),
    "A27": ("tw27-na32.twKm5Pps/Aobs", "21da2ebf1f6659002b9687877589a9b83bc94fc53ff5112da591f7d5ba43abf0"),
    "C27": ("tw27-nc32.9PYasCvV/Bobs", "341396bd6621dd45c9f7a74d5c7b176be9f21506021fc6fd0ed3fec748c67d66"),
    "native28_A": ("tw28-la.VdaNQQl5/Aobs", "3bff5f3948d865875ce8231cfe2a830ba969f3e00fa0a31d502d6a940e62aaf4"),
    "native28_C": ("tw28-lc.kw5rfOiI/Aobs", "6aa1221507addab27dcfa169f37e436359da17e7f30cf55acaa74d324ed8567b"),
    "V58": ("tw58-v1.F6NcRVMw/candidate", "4ad04dc83c134b3cc9b48775116e04a23cb3cb333274055c1dd5a99c0e715ef9"),
}
AUDITS = {
    "A": "3beb88e9007916927fe5d500d489b445a5b2b4a3382d676ee44855ca5c81f66c",
    "C": "fc19bf5c975f286ae2785822a0a30a29e2e105aa3c040bc9b45dc377dc9af20a",
}
READER = "aac0d79a2a4dcba595741bbcb295e3806f78865d07a4df8001cfb584c9896325"
EARLY = "b45228b0c76ee61c52f67330c58b372c6b60abf4eb1e1ac42f99c6e2241a8910"
PATH = "1b0aa5080a53f8214cbe36623344dbd5446eb0a4789acff55ae9deea0c265ce9"
PLACE = "0e205c3cde8b05d27dfdb2021f0dc3465a18058b72c1cf3e7a94a25cd7db9ca8"
WIRE = "17da8f1d31009ee4121cf68ac8112595fbf5339d826472c15eb2211becdef2cf"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def pinned(path, pin):
    raw = path.read_bytes()
    check(not path.is_symlink() and sha256(raw).hexdigest() == pin, "receipt")
    return raw


def inventory(owner):
    digest = sha256()
    for path in sorted(owner.rglob("*"), key=lambda p: p.as_posix().encode()):
        check(not path.is_symlink(), "linked evidence")
        if path.is_file():
            h = sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            digest.update((h.hexdigest()+"  ./"+path.relative_to(owner).as_posix()+"\n").encode())
    return digest.hexdigest()


def streams(fc, root, seal):
    owner = root.parent
    check(not owner.is_symlink() and inventory(owner) == seal and fc.read(owner/"exit_code") == 0,
          "owner inventory")
    client = root/"client"
    rec = fc.read(client/"CLIENT_RESULT.json")
    check(len(rec["warmups"]) == 2 and len(rec["measured"]) == 32 and not rec["error"], "client")
    cases = {k: fc.case(client/k, summary, 32768, i >= 2)
             for i, (k, summary) in enumerate(zip(fc.KEYS, rec["warmups"]+rec["measured"]))}
    check(len(cases) == 34 and fc.sha("".join(c["request"] for c in cases.values()).encode())
          == fc.INPUTS[32768][1], "frozen prompts")
    return {k: c["ids"] for k, c in cases.items()}


def first(a, b):
    check(len(a) == len(b) == 512, "stream length")
    return next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), None)


def link(a, v, other):
    j = first(a, v)
    p = first(v, other)
    return dict(first_vs_A=first(a, other), first_vs_V58=p,
                same_alternative=j is not None and (p is None or p > j), exact_V58=p is None)


def compare(ids):
    a, v = ids["A"], ids["V58"]
    measured = [k for k in a if k.startswith("request-")]
    check(len(measured) == 32 and all(set(x) == set(a) for x in ids.values()), "membership")
    check(all(ids[s+"27"] == ids["native28_"+s] for s in AUDITS), "ordered HTTP")
    rows = {k: {name: link(a[k], v[k], x[k]) for name, x in ids.items()} for k in measured}
    changed = [k for k in measured if rows[k]["A"]["first_vs_V58"] is not None]
    repeated = [k for k in changed if all(rows[k][s]["same_alternative"] for s in ("V26", "M26"))]
    native = ("A27", "native28_A", "native28_C")
    return dict(measured_exact=32-len(changed), focus=rows[KEY], repeated=repeated,
                same_alternative={s: [k for k in changed if rows[k][s]["same_alternative"]] for s in native},
                exact_512={s: [k for k in changed if rows[k][s]["exact_V58"]] for s in native},
                repeated_not_seen_in_these_natives=[k for k in repeated
                                                    if not any(rows[k][s]["same_alternative"] for s in native)])


def tail(root, doc, side, local):
    obs = doc["observed"]
    block = obs["block"]
    check(doc["native_only"] and doc["target"] == KEY and doc["source_order"] == side
          and doc["replay_exact"] and all(doc["gates"].values()) and obs["endpoint"][side]
          and doc["service"]["owner"] == root.parent.name and len(obs["ranks"]) == 4, "ordered audit")
    check((block["start"], block["q"], block["slot"], block["begin_row"], block["total"])
          == (*local[:4], local[7]) and local[0:2] == [32256, 512], "terminal layout")
    rows = []
    for i, rank in enumerate(obs["ranks"]):
        raw = json.loads(pinned(root/"q38_tail28"/("rank-%d.json" % i), rank["sha256"]))
        header = raw["header"]
        with (root/"q38_observe"/("sample-%d.jsonl" % i)).open("rb") as f:
            check(header == json.loads(f.readline()), "sampler PID")
        check(header["rank"] == rank["rank"] == i and header["physical"] == i+2
              and raw["layer"] == 0 and raw["start"] == 32256 and raw["count"] == 512
              and raw["slot"] == local[2] and raw["row"] == local[3] and raw["total"] == local[7]
              and raw["heights"] == {"qkvz": local[7], "ba": local[7]}
              and raw["hashes"] == rank["hashes"] and all(rank["matches"][side].values()), "tail")
        rows.append(raw["hashes"])
    return rows


def reconstructed(doc):
    ranks = doc["ranks"][KEY]
    check([r["rank"] for r in ranks] == list(range(4)) and
          doc["summary"][KEY]["controls_stable"] and doc["projection_only"], "reconstruction")
    out = {}
    for field in ("norm_in", "ba", "qkv", "z"):
        cols = [r["summary"][field] for r in ranks]
        coords = [[v["first"][0], i, v["first"][1]] for i, v in enumerate(cols) if v["values"]]
        out[field] = dict(words=sum(v["values"] for v in cols), first_pos_rank_col=min(coords, default=None))
    return out


def run(d):
    wd = d/"tw19wd"
    pinned(wd/"free_compare.py", READER)
    sys.path.insert(0, str(wd))
    import free_compare as fc
    check(Path(fc.__file__).resolve() == wd/"free_compare.py", "reader")
    roots = {s: d.parent/path for s, (path, _) in RUNS.items()}
    ids = {s: streams(fc, path, RUNS[s][1]) for s, path in roots.items()}
    result = compare(ids)
    wire = json.loads(pinned(d/"tw58c32.DAdgzDy0/tw58-v1.json", WIRE))
    check(result["measured_exact"] == wire["measured_exact"] < 32, "S58 original failure")
    early = json.loads(pinned(d/"tw53-early.sitHEOnJ/result.json", EARLY))
    path = json.loads(pinned(d/"tw54-path.POXsmy9o/result.json", PATH))
    check(path["source_result"] == EARLY and early["owners"] == path["owners"]
          == {"Aobs": roots["A27"].parent.name, "Bobs": roots["C27"].parent.name}, "S27 owners")
    e, = [r for r in early["requests"] if r["request"] == KEY]
    r, = [r for r in path["records"] if r["request"] == KEY]
    check(e["output"]["position"] == r["output_first"] == first(ids["A27"][KEY], ids["C27"][KEY]),
          "S27 split")
    local = r["first"]["local"]
    check(local["position"] == 1, "first prefill observation")
    left, right = [tail(roots["native28_"+side], json.loads(pinned(wd/("tw28-l"+side.lower()+"-audit.json"),
                        AUDITS[side])), side, row) for side, row in zip(AUDITS, local["values"])]
    fields = ("qkvz_input", "ba_input", "ba", "qkv", "z")
    return dict(focus=KEY, S58_http=result, S58_http_exit=2, S58_controller_exit=1,
                S58_internal_trace=None, S27_free_first={k: (e[k] or {}).get("position")
                    for k in ("hidden", "logits", "output", "draft", "acceptance")},
                S27_free_prefill_widths=e["prefill"]["widths"], S27_first_sample=local,
                S28_native_tail_changed_ranks={k: [i for i in range(4) if left[i][k] != right[i][k]]
                                              for k in fields},
                S27_reconstruction_only=reconstructed(json.loads(pinned(wd/"tw27-place-audit.json", PLACE))),
                layer0_O_input=None, layer0_O_local=None, layer0_O_reduced=None,
                notes=["S28 native A/C replay S27 first appearances. Both match their own source outputs.",
                       "Only native tail digests for [32256,32768). No isolated O or GDN state attribution.",
                       "Only the independent projection reconstruction gives BF16 counts and zero-based coordinates.",
                       "Output positions one-based. Alternate means equal prefix through A vs V58 first difference."],
                formal=False, numerical_gate_passed=False, causal_attribution=False, performance_credit=False)


if __name__ == "__main__":
    try:
        print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)), allow_nan=False, sort_keys=True))
    except Exception as exc:
        f = exc.__traceback__
        while f.tb_next:
            f = f.tb_next
        print(json.dumps(dict(status="incomplete_evidence", error=type(exc).__name__,
                              source=Path(f.tb_frame.f_code.co_filename).name, line=f.tb_lineno)))
        raise SystemExit(3)
