"""Single-knob serving canaries for an independently admitted cch910 service.

Only the HTTP request changes. No service is launched or reconfigured here.
See docs/SWITCH_SERVICE.md for the required non-secret operator attestation.
"""
import json
import math
import platform
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

if __package__:
    from . import switch_probe as client
else:
    import switch_probe as client


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(obj):
    return client.digest(client.encode(obj))


def check_sha(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "missing digest")


def service_schedule(case):
    cfg = case["service"]
    check_sha(cfg.get("runtime_sha256"))
    active = cfg.get("active_implementations")
    require(isinstance(active, list) and active and
            all(isinstance(item, str) and item.strip() for item in active) and
            len(set(active)) == len(active), "missing or duplicated active implementations")
    knob = cfg.get("knob", "max_tokens")
    require(knob in ("max_tokens", "top_k"), "unsupported service knob")
    client.endpoint(cfg["base_url"])
    values = cfg["candidates"]
    require(isinstance(values, list) and 1 <= len(values) <= 16, "invalid candidates")
    require(all(type(v) is int for v in [cfg["control"], *values])
            and len({cfg["control"], *values}) == len(values)+1, "duplicate or invalid knob")
    repeats = cfg.get("repeats", 3)
    require(type(repeats) is int and repeats >= 3, "need three measured repetitions per arm")
    timeout = cfg.get("timeout", 30)
    limits = {"max_ttft_ratio": cfg.get("max_ttft_ratio", 1.05),
              "max_tpot_ratio": cfg.get("max_tpot_ratio", 1.05),
              "min_gain": cfg.get("min_gain", .02)}
    require(all(type(v) in (float, int) and math.isfinite(v) and v >= 0
                for v in limits.values()), "invalid canary limit")

    def arm(value):
        settings = {"max_tokens": 64, "top_k": -1}
        settings[knob] = value
        client.protocol_for(cfg["model"], repeats=repeats, timeout=timeout, **settings)
        return settings

    def feature(value):
        return [max(0, value) / 128]

    return dict(runtime_sha256=cfg["runtime_sha256"], active_implementations=sorted(active),
                control=arm(cfg["control"]), control_features=feature(cfg["control"]),
                candidates=[arm(v) for v in values], features=[feature(v) for v in values],
                knob=knob, model=cfg["model"], base_url=cfg["base_url"], repeats=repeats,
                timeout=timeout, limits=limits, probe_sha256=client.source_sha256(),
                service_sha256=client.digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")))


def instant(value):
    date = datetime.fromisoformat(value)
    require(date.tzinfo is not None, "timezone missing")
    return date


def admission(case, schedule, selected_index, plan_sha256):
    check_sha(plan_sha256)
    require(client.encode(schedule) == client.encode(service_schedule(case)), "schedule drift")
    require(type(selected_index) is int and 0 <= selected_index < len(schedule["candidates"]),
            "invalid candidate index")
    path = Path(case["service"].get("admission") or "")
    require(path.is_absolute() and path.name.endswith(".switch-admission.json")
            and not path.is_symlink() and path.is_file() and path.stat().st_size <= 8192,
            "supply the reviewed non-secret .switch-admission.json file")
    proof = json.loads(path.read_text(encoding="utf-8-sig"))
    expected = dict(schema="switch-admission/v1", node="cch910/ma", approved=True, dedicated=True,
                    physical_verified=True, plan_sha256=plan_sha256, selected_index=selected_index,
                    model=schedule["model"], base_url=schedule["base_url"],
                    runtime_sha256=schedule["runtime_sha256"],
                    active_implementations=schedule["active_implementations"])
    extra = {"hostname", "devices", "physical_evidence_sha256",
             "model_card_sha256", "valid_from", "valid_until"}
    require(set(proof) == set(expected) | extra and
            client.encode({k: proof[k] for k in expected}) == client.encode(expected),
            "approval does not match the selected experiment")
    for field in ("physical_evidence_sha256", "runtime_sha256", "model_card_sha256"):
        check_sha(proof[field])
    require(isinstance(proof["hostname"], str) and proof["hostname"].strip(), "missing hostname")
    devices = proof["devices"]
    require(isinstance(devices, list) and devices and
            all(type(d) is int and d >= 0 for d in devices) and len(set(devices)) == len(devices),
            "physical devices missing or duplicated")
    start, stop = instant(proof["valid_from"]), instant(proof["valid_until"])
    require(0 < (stop - start).total_seconds() <= 3600, "invalid admission window")
    return proof, start, stop


def identity(schedule, selected_index, plan_sha256, proof):
    return dict(schema="switch-service/v1", plan_sha256=plan_sha256, selected_index=selected_index,
                schedule_sha256=sha(schedule), admission_sha256=sha(proof),
                deployment_permitted=False, scope="serial_request_canary")


def matches(row, proof):
    return all(row["server"].get(k) == proof["model_card_sha256"]
               for k in ("before_sha256", "after_sha256"))


def service_run(case, schedule, selected_index, plan_sha256):
    proof, start, stop = admission(case, schedule, selected_index, plan_sha256)
    require(platform.system() == "Linux" and platform.node() == proof["hostname"],
            "run only on the approved host")
    receipt = identity(schedule, selected_index, plan_sha256, proof)
    receipt.update(control=None, candidate=None)
    arms = [("control", schedule["control"]), ("candidate", schedule["candidates"][selected_index])]
    # Budget one extra local model-list preflight, two identity reads, warmup
    # and all measured requests before the arm can consume the service.
    budget = timedelta(seconds=schedule["timeout"] * (schedule["repeats"] + 4))
    for name, knobs in arms:
        now = datetime.now(timezone.utc)
        if not start <= now or now + budget > stop:
            require(receipt["control"] is not None, "insufficient admission window")
            break
        card = client.request(client.endpoint(schedule["base_url"]), schedule["timeout"],
                              schedule["model"])
        if card != proof["model_card_sha256"]:
            require(receipt["control"] is not None, "service identity does not match admission")
            break
        row = client.probe(schedule["base_url"], schedule["model"], repeats=schedule["repeats"],
                           timeout=schedule["timeout"], **knobs)
        receipt[name] = row
        if row["status"] != "ok" or not matches(row, proof):
            break
    return receipt


def service_result(case, schedule, selected_index, plan_sha256, receipt):
    proof, start, stop = admission(case, schedule, selected_index, plan_sha256)
    expected = identity(schedule, selected_index, plan_sha256, proof)
    require(set(receipt) == set(expected) | {"control", "candidate"} and
            client.encode({k: receipt[k] for k in expected}) == client.encode(expected),
            "receipt does not match the approved plan")

    def outcome(status, reason, margins=None, gain=None):
        return dict(status=status, reason=reason, margins=margins, gain=gain,
                    evidence=sha(receipt), scope="serial_request_canary",
                    deployment_permitted=False)

    control, candidate = receipt["control"], receipt["candidate"]
    require(control is not None, "missing control")
    last = start
    for name, row, knobs in (("control", control, schedule["control"]),
                             ("candidate", candidate, schedule["candidates"][selected_index])):
        if row is None:
            return outcome("inconclusive", "no_candidate")
        client.validate_report(row)
        params = client.protocol_for(schedule["model"], repeats=schedule["repeats"],
                                     timeout=schedule["timeout"], **knobs)
        require(row["server"]["base_url"] == schedule["base_url"] and
                row["model"] == schedule["model"] and
                client.encode(row["protocol"]) == client.encode(params), "wrong arm or endpoint")
        if instant(row["started_at"]) < last or instant(row["finished_at"]) > stop:
            return outcome("inconclusive", "overlap_or_outside_admission")
        last = instant(row["finished_at"])
        if row["status"] == "failed":
            return outcome("failed", name + "_failed")
        if not matches(row, proof):
            return outcome("inconclusive", "model_card_drift")
        if row["status"] != "ok":
            if name == "candidate" and row["status"] == "rejected":
                return outcome("rejected", "candidate_canary_mismatch")
            return outcome("inconclusive", name + "_invalid")
    for k in ("answer_sha256", "completion_tokens", "prompt_tokens"):
        if control["warmup"][k] != candidate["warmup"][k]:
            return outcome("inconclusive", "output_or_tokenization_drift")
    a, b, limits = control["metrics"], candidate["metrics"], schedule["limits"]
    gain = b["throughput_tps"] / a["throughput_tps"] - 1
    margins = [limits["max_ttft_ratio"] - b["ttft_ms"] / a["ttft_ms"],
               limits["max_tpot_ratio"] - b["tpot_ms"] / a["tpot_ms"],
               gain - limits["min_gain"], b["quality"] - 1]
    require(all(math.isfinite(x) for x in margins), "nonfinite service margin")
    if min(margins) < 0:
        return outcome("rejected", "canary_threshold_missed", margins, gain)
    return outcome("accepted", "request_canary_only", margins, gain)
