"""Bind two historical checks and one frozen six-arm campaign before hardware use."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(root):
    checks = []
    for name, pin in [
        ("controlled", "d3499bc0eda11f38ee4bfc40da27f40d640f1d5f8c5fadc11fe7fa5f4aef48e8"),
        ("reconstruction", "9ead354ef2dcf38cf328dd1fa5fe0e8358a82eb41fffd70513d7e27d6eb7c391"),
    ]:
        path = root/(name+".json")
        if sha(path) != pin:
            raise ValueError(f"{name} proof drift")
        proof = json.loads(path.read_bytes())
        pair = proof["probe"]["trace"] if name=="controlled" else proof["pair"]
        if not (proof["comparison"]["stream_matches"]==34 and proof["comparison"]["full_token_match"]
                and all(pair[key] for key in ("same_order", "same_targets", "same_layout"))):
            raise ValueError("unqualified long check")
        checks.append(dict(path=str(path), sha256=pin))
    design = dict(protocol="same-schedule-v1", order=["A1","B1","B2","A2","A3","B3"],
                  qualifications=checks, gate="unchanged exact same-schedule IDs and states",
                  launcher_sha256=sha(root/"run_arm.py"),
                  plugin_sha256=sha(root/"site"/"gdn_layer_replay.py"),
                  profile="Qwen3.8-27B BF16 native MTP1 TP4 32768/512 BS32",
                  primary="median of paired throughput gain percentages",
                  safety_deadline_utc="2026-12-19T11:03:05Z")
    with (root/"design.json").open("x") as f:
        json.dump(design, f, sort_keys=True, indent=2)
    print(json.dumps(design))


if __name__=="__main__":
    create(Path(__file__).resolve().parent)
