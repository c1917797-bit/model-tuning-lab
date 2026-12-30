"""Print deterministic site-review hashes from separate local synthetic activations."""

from pathlib import Path
import sys
import tempfile
import unittest

import switch_arrival_replica_fixtures as replica
import switch_arrival_shift_fixtures as shift
import switch_arrival_site_fixtures as site


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from switch_arrival_path import replay
    from switch_trial import digest, require, script_id

    groups = [
        (
            "gate",
            site.build,
            ("split", "mixed", "fused", "masked", "optimized", "growth", "dominant"),
        ),
        ("replica", replica.build, ("split", "other_shape", "rotate")),
        ("shift", shift.build, ("communication", "launch")),
    ]
    for name, build, modes in groups:
        for mode in modes:
            test = unittest.TestCase()
            try:
                with tempfile.TemporaryDirectory() as work:
                    bundle, source, _ = build(test, Path(work), mode=mode)
                    report = replay(bundle, Path(work), model_source=source)
                    require(
                        report["synthetic"]
                        and report["diagnostic_only"]
                        and not any(
                            report[k]
                            for k in (
                                "service_training",
                                "quality_evidence",
                                "performance_evidence",
                                "deployment_permitted",
                                "device_requested",
                            )
                        ),
                        "unexpected fixture scope",
                    )
                    require(
                        all(
                            script_id("switch_" + key + ".py") == pin
                            for key, pin in report["scripts"].items()
                        ),
                        "script drift",
                    )
                    result = report["site_review"]
                    print(name, mode, result["action"], digest(result))
                    if "next_search" in report:
                        search = report["next_search"]
                        print("  next", search["status"], search["selected_changes"])
            finally:
                test.doCleanups()


if __name__ == "__main__":
    main()
