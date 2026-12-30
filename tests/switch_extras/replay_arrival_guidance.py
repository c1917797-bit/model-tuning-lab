"""Reproduce the two-step decision change with synthetic clocks and local fixtures only."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import switch_arrival_path as audit
from switch_arrival_guidance_fixtures import build
from switch_trial import digest, require


def compare(mode):
    test = unittest.TestCase()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job, source, _ = build(test, root, mode=mode)
            f = test._arrival_guidance_run.f
            decision = f.plan([*job["history"], job["screen"]])["decision"]
            report = audit.replay(job, root, ledger=f.root, model_source=source, guide_next=True)
            guided = report["guided"]
            change = guided["arrival_guidance"]
            require(
                report["synthetic"]
                and not report["performance_evidence"]
                and not report["service_training"]
                and guided["method"] == decision["method"] == "two"
                and change["original"] == decision["request"]["candidate"]
                and guided["request"]["arrival_guidance_sha256"] == digest(change)
                and change["selected"] == guided["request"]["candidate"],
                "different decision or provenance",
            )
            summary = {
                k: change[k]
                for k in (
                    "family",
                    "axes",
                    "status",
                    "original",
                    "selected",
                    "original_rank",
                    "changes_from_profiled",
                    "original_score",
                    "selected_score",
                    "relative_loss",
                    "considered",
                    "isolated",
                )
            }
            summary.update(
                graph=decision["lookahead_graph"],
                synthetic=True,
                device_requested=False,
                performance_evidence=False,
            )
            return summary
    finally:
        test.doCleanups()


if __name__ == "__main__":
    for kind in ("launch", "communication"):
        record = compare(kind)
        print(json.dumps(record, sort_keys=True))
        print(digest(record))
