"""Independent, read-only replay of recorded HYPIC workflows. No archived code runs."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as stats
import subprocess
import sys

import yaml
import check_skill_acceptance as archive

ROOT = archive.ROOT
WORK = archive.PREFIX.split("skill-cases/")[0]
CPU = ".agents/experiments/exp-20261007-hypic-npu03-cpu-binding-fix.yaml"
LOOP = "494771a8157624d659f562837f380f166f499d8d"
STAGES = (
    "d8a5a936bf6ae342caec4708d20da64398730c4a",
    "3a1c554a6e65bbd74045cd2a351d1fea318b2a54",
    "e12651173c6334170910ddac9eb0798cc867244e",
    "85410c78b542f5e8a2ea7fc947502999bfa8e83f",
    "5977e56523decba485d100230943de9512e558b8",
    "090892bc43dbcdc9a0db76815fd83651f6cc698c",
)
FILES = {
    "plan": "HYPIC_CURRENT_SOURCE_PERFORMANCE_PLAN_20261013.md",
    "perf": "HYPIC_CURRENT_SOURCE_PERFORMANCE_FINAL_20261013.md",
    "controller": "current_source_performance_20261013.py",
    "quality": "HYPIC_R19_FINAL_QUALITY_REPORT_20261012.md",
    "questions": "HYPIC_R19_QUESTION_LEVEL_INTERPRETATION_20261013.md",
    "lb": "HYPIC_R19_REPAIRED_C32_2048_PREREGISTRATION_20261010.json",
    "gsm": "HYPIC_R19_GSM8K_PHASE_PREREGISTRATION_20261010.json",
    "fit": "PAPER_ARCHITECTURE_FIT.md",
    "architecture": "ASCEND_ARCHITECTURE_FIT_CASE_20261009.md",
    "manifest": "hypic-native-delivery/MANIFEST.json",
    "native": "native_lifecycle_contract.json",
    "on": "HYPIC_NATIVE_LIFECYCLE_ENABLED_FAILURE_20261012.md",
    "off": "HYPIC_NATIVE_RECOVERY_DISABLED_FAILURE_20261012.md",
    "ops": "OPERATIONAL_LIFECYCLE_RECEIPTS_20261013.json",
    "prof": "HYPIC_PROFILER_HISTORY_REVIEW_20261013.json",
    "gap": "HYPIC_HOST_GAP_ASSOCIATION_20261013.json",
    "lessons": "HYPIC_CAMPAIGN_LESSONS_20261013.json",
    "repairs": "EXPERIENCE_MAIN_REPAIR_REVIEW_20261013.json",
}
PHASES = ("screen", "repeat2", "repeat3")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract(pattern, text):
    hits = re.findall(pattern, text)
    require(len(hits) == 1, f"expected one match for {pattern}, found {len(hits)}")
    return hits[0]


def rows(text):
    return [[s.strip() for s in line.strip("|").split("|")]
            for line in text.splitlines() if line.startswith("|")]


def constants(source):
    # Read only top-level literals. Never import deployment helpers from the archive.
    return {stmt.targets[0].id: stmt.value.value for stmt in ast.parse(source).body
            if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Constant)}


def load():
    prefix = archive.HISTORY + ":" + WORK
    docs = archive.batch(prefix + f for f in FILES.values())
    data = {}
    for key, f in FILES.items():
        raw = docs[prefix + f][1]
        data[key] = json.loads(raw) if f.endswith(".json") else raw.decode()
    require(sha(docs[prefix + FILES["manifest"]][1]) == data["native"]["package_assets"]["MANIFEST.json"],
            "native package identity")
    pins = {}
    for run in ("lb", "gsm"):
        for name, digest in data[run]["file_sha256"].items():
            require(pins.setdefault(name, digest) == digest, "inconsistent quality helper pins")
    for item in data["lessons"]["evidence"]:
        pins[item["path"]] = item["sha256"]
    helpers = archive.batch(prefix + f for f in pins)
    for f, digest in pins.items():
        require(sha(helpers[prefix + f][1]) == digest, f"changed evidence or frozen helper: {f}")
    keys = [rev + ":" + CPU for rev in (STAGES[0], STAGES[-1])]
    keys += [STAGES[1] + ":" + WORK + "binding_off_service.py",
             LOOP + "^:" + WORK + "task.json", LOOP + ":" + WORK + "task.json",
             LOOP + ":" + WORK + "HANDOFF.md"]
    records = archive.batch(keys)
    for k, label in zip(keys, ("initial", "decision", "launcher", "before", "after", "handoff")):
        content = records[k][1].decode()
        if k.endswith(".yaml"):
            content = yaml.safe_load(content)
        elif k.endswith(".json"):
            content = json.loads(content)
        data[label] = content
    return data


def environment(d):
    lb, gsm, native, manifest = (d[k] for k in ("lb", "gsm", "native", "manifest"))
    for field in ("source_commit", "image", "physical_npus", "model_index_sha256", "tp",
                  "gpu_memory_utilization", "evaluator_sha256", "max_output_tokens",
                  "enable_thinking", "seed", "temperature", "arm_order"):
        require(lb[field] == gsm[field], "r19 contract drift: " + field)
    source = lb["source_commit"]
    ctl = constants(d["controller"])
    require(source == native["source_commit"] == manifest["evidence"]["commit"] == ctl["COMMIT"]
            == d["lessons"]["outcomes"]["runtime_source"], "mixed source revisions")
    require(lb["image"] == native["image"] == manifest["source_contract"]["image_digest"],
            "image mismatch")
    for key in ("quality", "perf"):
        require(all(v in d[key] for v in (source, lb["image"], lb["model_index_sha256"])),
                key + " wrong model/image/source")
    require(all(ctl["QUALITY_SHA"] in d[k] for k in ("plan", "quality", "questions")),
            "performance supplement not linked to frozen quality")
    require(lb["physical_npus"] == native["runtime"]["physical_npus"] == list(range(4))
            and lb["tp"] == 4 and lb["service_port"] == gsm["port"] == native["runtime"]["port"] == 8223,
            "lane, parallelism or service mismatch")
    return dict(source=source, image=lb["image"], model_index=lb["model_index_sha256"],
                tp=lb["tp"], scope="identity subset only, different workloads", live_inventory=False)


def architecture(d):
    layers, linear, full = map(int, extract(
        r"(\d+) text layers contain (\d+) .linear_attention. and (\d+) .full_attention.", d["fit"]))
    config = extract(r"config\.json. SHA-256 is .([a-f0-9]{64})", d["fit"])
    target = d["architecture"]
    require(config in target and d["lb"]["model_index_sha256"] in d["fit"]
            and d["lb"]["model_index_sha256"] in target, "architecture identity")
    require(linear + full == layers and min(linear, full) > 0 and
            f"{layers} layers, {linear} linear attention and {full}" in target, "hybrid layer counts")
    require("One TP4 instance" in target and "does-not-fit" in target, "replica evidence")
    return dict(linear=linear, full=full, ranks_per_replica=4, replicas=1,
                applicable=["C1", "C2"], C3="requires multiple replicas", retrospective=True)


def source_map(d):
    m = d["manifest"]
    files = {f["path"]: f["sha256"] for f in m["source_files"]}
    require(len(files) == len(m["source_files"]) and
            all(re.fullmatch("[0-9a-f]{64}", h) for h in files.values()), "source manifest")
    t = m["treatment"]
    require(files[t["patch_file"]] == t["patch_sha256"] and
            t["launcher_sha256"] == d["native"]["package_assets"][t["launcher_file"]]
            and t["switch"] + "=0/1" in d["perf"], "wrong treatment binding")
    seams = {"request": "ingress.py", "state": "patches/gdn.py", "KV": "seam.py",
             "admission": "patches/scheduler.py", "cache": "material.py"}
    return dict(switch=t["switch"], entry=t["entrypoint"],
                modules={k: files["hypic_vllm_ascend/" + p] for k, p in seams.items()},
                live_import_rechecked=False)


def quality(d):
    lb, gsm = d["lb"], d["gsm"]
    require(gsm["parent_preregistration"] == FILES["lb"] and
            lb["gsm8k"]["dataset_sha256"] == gsm["dataset_sha256"] and
            lb["max_output_tokens"] == 2048 and lb["enable_thinking"] is False
            and gsm["ignore_eos"] is False and lb["natural_eos"], "r19 mode or dataset")
    table = rows(d["quality"])
    output = {}
    for name, label in (("longbench", "LongBench"), ("gsm8k", "GSM8K")):
        spec = lb[name]
        count, n = spec["samples"], spec["repetitions"]
        require(n == 3 and spec["concurrency"] == 32, "quality workload")
        if name == "gsm8k":
            require(count == gsm["sample_count"] and n == gsm["repetitions"]
                    and "off-path" in spec["classification"], "GSM8K scope")
        row, = [r for r in table if r[0] == name]
        triples = [list(map(int, col.split("/"))) for col in row[3:5]]
        totals = [sum(x) for x in triples]
        for i, scores in enumerate(triples):
            stage, = [r for r in table if r[0] == f"{label} G{i+1}"]
            require(len(scores) == n and all(0 <= v <= count for v in scores)
                    and row[i+1] == f"{sum(scores)}/{n*count}"
                    and stage[-2:] == [f"{n*count}/{n*count}", "0"], name + " denominators")
        delta = 100 * (totals[1] - totals[0]) / (n * count)
        require(abs(delta - float(row[5])) < 1e-6, "score delta")
        inside = min(triples[0]) <= stats.mean(triples[1]) <= max(triples[0])
        require(inside == (name == "gsm8k") and row[6] == ("PASS" if inside else "REJECT_OR_QUALIFY"),
                "r19 aggregate range and frozen verdict disagree")
        output[name] = dict(correct=totals, responses_per_arm=n*count, delta_pp=round(delta, 6),
                            aggregate_within_range=inside, recorded_verdict=row[6])
    q = d["questions"]
    better, worse, tied = [int(extract(r"三次合计得分" + word + r" \| (\d+) \|", q))
                           for word in ("提高", "降低", "相同")]
    losses, gains = map(int, extract(r"(\d+)次对→错、(\d+)次错→对", q))
    control, treatment = output["longbench"]["correct"]
    require(better + worse + tied == lb["longbench"]["samples"] and
            losses - gains == control - treatment, "question vs response accounting")
    hot = int(extract(r"唯一关联到(\d+)条计分响应", d["quality"]))
    require(hot == d["lessons"]["outcomes"]["quality"]["hot_proved"]
            and 0 < hot < output["longbench"]["responses_per_arm"], "hot subset")
    return dict(**output, heat_proofs=hot, changed_questions=better+worse, response_losses=losses,
                response_gains=gains, raw_rescored=False)


def performance(d):
    planned, measured = d["plan"], d["perf"]
    order = re.findall(r"(?:no-cache|hypic-only)/(?:screen|repeat2|repeat3)", planned)
    records = [r for r in rows(measured) if len(r) == 3 and "/" in r[0]]
    require([r[0] for r in records] == order and set(order) ==
            {f"{arm}/{phase}" for phase in PHASES for arm in d["lb"]["arm_order"]},
            "paired arm order")
    require(len(records) == len({r[2] for r in records}) == 6 and
            all(int(n) > 0 and re.fullmatch("[a-f0-9]{64}", digest) for _, n, digest in records),
            "missing or duplicated release-phase evidence")
    require(all(word in measured and word in planned for word in
                ("[16384,32768]", "concurrency16", "ignoreEOS", "40 ", "1024")),
            "performance workload drift")
    scored, warm, ids = map(int, extract(r"(\d+) scored responses and(\d+) warmups,(\d+) unique", measured))
    hot = int(extract(r"All(\d+) candidate scored requests have boundary joins and four-worker hot proof", measured))
    require((scored, warm, ids, hot) == (40 * len(records), 2 * len(records), 42, 40 * len(PHASES)),
            "score, warmup or hot coverage")
    pairs = [r for r in rows(measured) if len(r) == 7 and r[0] in PHASES]
    require(tuple(r[0] for r in pairs) == PHASES, "missing measured round")
    metrics = {"tpot": [], "ttft_p95": [], "throughput": []}
    for _, x, y, pct, a, b, rates in pairs:
        metrics["tpot"].append((float(x), float(y)))
        metrics["ttft_p95"].append((float(a), float(b)))
        metrics["throughput"].append(tuple(map(float, rates.split("/"))))
        require(abs(100*(float(y)/float(x)-1) - float(pct.rstrip("%"))) < .001, "per-round reduction")
    reported = d["lessons"]["outcomes"]["performance"]
    summary = {}
    for key, values in metrics.items():
        require(all(len(row) == 2 and all(math.isfinite(x) and x > 0 for x in row) for row in values),
                "invalid latency or rate")
        left, right = zip(*values)
        x, y = stats.median(left), stats.median(right)
        change = 100 * (y / x - 1)
        expected = (reported["throughput_median_increase_pct"] if key == "throughput"
                    else -reported[key + "_median_reduction_pct"])
        # The individual published readings have four decimals.
        require(abs(change - expected) < .001, key + " median disagreement")
        summary[key] = dict(medians=[x, y], change_pct=round(change, 4),
                            sample_sd=[round(stats.stdev(col), 4) for col in (left, right)])
    return dict(metrics=summary, scored=scored, hot=hot, guards=sum(int(r[1]) for r in records),
                phase_order=order, raw_responses_rehashed=False)


def profiling(d):
    attempts = d["prof"]["attempts"]
    successful = {}
    failures = []
    for item in attempts:
        outcome, phase = item["outcome"], item["phase"]
        valid = outcome == "capture-valid"
        require(item["result_valid"] == item["capture_present"] == valid, "capture validity")
        if outcome != "admission-rejected":
            require(all(item["release"][k] for k in ("container_removed", "owned_workers_released",
                                                      "port_released")), "profile release")
        if valid:
            require(phase not in successful and {"capture.json", "artifact-audit.json"} <=
                    item["receipts"].keys(), "capture joins")
            successful[phase] = Path(item["root"]).name
        else:
            failures.append(outcome)
    require(failures.count("isolation-invalid") == 4 and failures.count("admission-rejected") == 1
            and set(successful) == {"prefill", "decode"}, "missing attempt")
    samples = d["gap"]["rows"]
    require(len(samples) == 8 and {(r["phase"], r["rank"]) for r in samples} ==
            {(phase, rank) for phase in successful for rank in range(4)}, "rank coverage")
    for row in samples:
        start, end = int(row["gap_start_ns"]), int(row["gap_end_ns"])
        capture = successful[row["phase"]].rsplit("-", 1)[-1]
        require(f"-{capture}-{row['phase']}" in row["trace_path"]
                and f"/rank{row['rank']}_" in row["trace_path"], "trace identity")
        gap = (end - start) / 1e6
        require(gap > 0 and abs(gap - row["gap_ms"]) < 1e-6 and
                0 <= row["host_union_ms"] <= gap and
                abs(gap - row["host_union_ms"] - row["no_exported_host_event_ms"]) < 1e-6,
                "time accounting")
        for event in row["top_host_events"]:
            overlap = max(0, min(end, int(event["end_ns"])) - max(start, int(event["start_ns"])))
            require(overlap == event["overlap_ns"], "wrong event interval")
        require(not row["causality_proven"] and not row["cpu_numa_attribution_proven"], "unsupported cause")
    return dict(captures=successful, rejected=failures, ranks_per_phase=4, cause="unresolved",
                largest_gaps_ms={p: max(r["gap_ms"] for r in samples if r["phase"] == p) for p in successful})


def isolation(d):
    controller, audit, snapshot = (d["ops"][k] for k in ("controller", "audit", "release_snapshot"))
    require(all(r["state"] == "completed" and not r["cancelled"] for r in (controller, audit, snapshot))
            and [r["exitCode"] for r in (controller, audit, snapshot)] == [1, 0, 0], "controller status")
    release, terminal = map(json.loads, controller["stdout"].splitlines())
    report = json.loads(audit["stdout"])
    owned = release["container_id"]
    foreign = report["foreign_observations"]
    require(terminal["mode"] == "disabled" and not terminal["completed"]
            and release["stage"] == "release-with-lane-conflict" and report["exact_owned_release"]
            and owned in str(snapshot["args"]) and owned[:12] not in snapshot["stdout"], "owned release")
    require(0 < len(foreign) <= report["guard_samples"] and all(
        v["container_id"] != owned and v["container_id"] in snapshot["stdout"]
        and v["physical_npu"] in d["native"]["runtime"]["physical_npus"] and v["pid"] > 0
        for v in foreign), "foreign ownership")
    require(report["scored_requests"] == report["operational_responses"] == 0 and
            not any(report[k] for k in ("source_at_health_proven", "quality_or_performance_claim",
                                        "uninstalled_started", "lifecycle_pass")), "unsafe promotion")
    return dict(guard_samples=report["guard_samples"], conflicts=len(foreign),
                physical_devices=sorted({v["physical_npu"] for v in foreign}),
                owned_released=True, service_ready=False, action="abort; preserve foreign work")


def canary(d):
    native = d["native"]
    pairs = {r[0]: r[1:] for r in rows(d["off"])}
    answer, reference = extract(r"extracted (\w); reference (\w)", d["on"])
    require(reference == native["sample"]["reference"] and answer != reference and
            pairs["Target prediction/reference"] == [answer + "/" + reference]*2, "semantic control")
    require(pairs["Requests completed"] == ["3/3"]*2 and len(native["requests_per_phase"]) == 3
            and pairs["Target output/end"] == [str(native["requests_per_phase"][-1]["max_tokens"]) +
                                               "/length"]*2, "completion and stopping")
    enabled, disabled = pairs["HYPIC evidence events"]
    require("four-worker" in enabled and disabled == "0" and
            len(set(extract(r"Host PIDs([0-9/]+) map", d["on"]).split("/"))) == 4 and
            all(int(x) > 0 for x in pairs["Clean isolation samples"]), "enabled/disabled treatment")
    return dict(sample_index=native["sample"]["index"], enabled=answer, disabled=answer,
                reference=reference, activated=True, scale=False, decision="FAILED_SEMANTIC_GUARD")


def optimization(d):
    plan, decision = d["initial"], d["decision"]
    require(plan["status"] == "planned" and decision["status"] == "partial_component" and
            all(plan[k] == decision[k] for k in ("scope", "candidate", "progression", "baseline_reuse")),
            "CPU experiment contract drift")
    flag = constants(d["launcher"])["FLAG"].strip()
    require(flag in plan["candidate"]["primary_variable"] and "enable_cpu_binding False" in
            decision["smoke_20261007"]["activation"], "binding switch")
    baseline = list(map(float, extract(r"weighted TPOT ([\d.]+), ([\d.]+), and ([\d.]+) ms",
                                       plan["symptom"]["frozen_formal_baseline"])))
    runs = [decision[phase + "_20261007"] for phase in PHASES]
    require(all("40/40" in r["validity"] and "zero failed" in r["validity"] for r in runs),
            "candidate completeness")
    hashes = [plan["baseline_reuse"][f"run{i}_sha256"] for i in range(1, 4)]
    hashes.extend(r["artifacts"]["performance_sha256"] for r in runs)
    require(len(set(hashes)) == 6 and all(re.fullmatch("[0-9a-f]{64}", x) for x in hashes),
            "six distinct measurements")
    candidate = [float(extract(r"Weighted TPOT ([\d.]+) ms", r["candidate"])) for r in runs]
    screen = 100 * (1 - candidate[0] / stats.mean(baseline))
    median = 100 * (1 - stats.median(candidate) / stats.median(baseline))
    expected = float(extract(r"TPOT ([\d.]+) percent lower", decision["three_run_decision_20261007"]["effect"]))
    require("at least 20 percent" in plan["progression"]["fail_fast"], "screen threshold")
    require(screen >= 20 and abs(median - expected) < .005, "baseline statistic or effect")
    return dict(treatment=flag, screen_vs_mean_pct=round(screen, 3), median_reduction_pct=round(median, 3),
                classification=decision["status"], hypic_effect=False)


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT).decode().strip()


def iteration(d):
    previous, current = d["before"], d["after"]
    active = current["active_attempt"]
    handle = active["controller_operation"]
    require(previous["active_attempt"] is None and handle not in previous["next_action"]
            and handle in d["handoff"] and handle in current["next_action"]
            and current["next_action"].startswith("Poll") and active["campaign"] in active["root"]
            and "never restart" in active["status"], "stale controller handoff")
    require(set(current["goal_horizons"]) == {"long_term", "medium_term", "short_term"}
            and all(current["goal_horizons"].values()), "missing goal horizon")
    return dict(repair=LOOP, historical_action="poll", historical_handle=handle, relaunch=False)


def learning(d):
    repair = d["repairs"]
    receipt = json.loads((ROOT / ".agents/workstreams/skill-repairs-20261013/integration-evidence.json")
                         .read_text(encoding="utf-8"))
    revision = repair["main_commit"]
    require(git("rev-list", "--parents", "-1", revision).split()[1:] ==
            [receipt["target_parent"], receipt["validated_source"]], "repair integration parents")
    notes = repair["lessons"]
    require({n["id"] for n in notes} == {"planning-schema", "runtime-template", "documented-direct-cli"},
            "missing recorded repair")
    paths = set()
    for note in notes:
        require(note["checkpoint"] == receipt["validated_content_commit"] and note["trigger"]
                and note["different_action"] and note["verification"] and 1 <= note["classification"] <= 10,
                "unbound proposal")
        paths.update(note["files_changed"])
    require(len(paths) == receipt["validation"]["selected_repair_files"], "repair file count")
    revisions = (receipt["validated_content_commit"], revision)
    blobs = archive.batch(rev + ":" + f for rev in revisions for f in paths)
    drift = []
    for path in sorted(paths):
        source, integrated = (blobs[r + ":" + path] for r in revisions)
        require(source == integrated, "unintegrated repair: " + path)
        if integrated[1] != (ROOT / path).read_bytes().replace(b"\r\n", b"\n"):
            drift.append(path)
    require(git("ls-files", "-s", "scripts/validate_monkeypatch_package.py").startswith("100755 "),
            "recorded executable mode lost")
    planning = next(n for n in notes if n["id"] == "planning-schema")
    plan = (ROOT / planning["destination"]).read_text(encoding="utf-8")
    example = yaml.safe_load(extract(r"\x60{3}yaml\n([\s\S]*?)\n\x60{3}", plan))
    require(example["schema"] == "mst-practice-iteration/v1" and example["validated_commit"],
            "planning defect returned")
    return dict(proposals=len(notes), integrated_files=len(paths), subsequent_changes=drift)


def chronology(d):
    commits = git("rev-list", "--first-parent", STAGES[-1], "^" + STAGES[0] + "^").splitlines()
    require(tuple(reversed(commits)) == STAGES, "experiment chronology")
    require(git("diff", "--name-only", *STAGES[:2]) == WORK + "binding_off_service.py",
            "launcher scope changed")
    fields = ("smoke_20261007", "screen_20261007", "repeat2_20261007", "repeat3_20261007")
    files = archive.batch(rev + ":" + CPU for rev in STAGES[2:])
    for index, rev in enumerate(STAGES[2:]):
        state = yaml.safe_load(files[rev + ":" + CPU][1])
        require([k in state for k in fields] == [i <= index for i in range(len(fields))],
                "unexpected stage order")
    require("matched all response token IDs" in d["decision"][fields[0]]["semantic_canary"]
            and "port 8223 released" in d["decision"][fields[0]]["cleanup"]
            and "Removing the opt-in" in d["initial"]["rollback"], "missing smoke or rollback plan")
    return dict(source_commits=STAGES, treatment="binding-off", disposition="partial_component",
                historical_push_timing_verified=False)


def lifecycle(d, probe, guard):
    require(d["native"]["phases"] == ["enabled", "disabled", "uninstalled"] and
            d["native"]["source_commit"] in d["on"] and "No uninstall" in d["off"],
            "unverified lifecycle")
    require(probe["activated"] and not probe["scale"] and not guard["service_ready"],
            "incompatible lifecycle outcomes")
    return dict(native_switch="enabled and disabled observed", native_semantics="failed",
                operational_retry="aborted before health", native_uninstall_restart="unproven",
                deploy=False)


def replay(d):
    env = environment(d)
    fit = architecture(d)
    mapping = source_map(d)
    speed = performance(d)
    quality_result = quality(d)
    guard = isolation(d)
    probe = canary(d)
    change = optimization(d)
    require(d["decision"]["scope"]["source_commit"] != env["source"], "binding trial mixed with HYPIC")
    require(d["lb"]["longbench"]["explicit_segment_ends"] and
            d["lb"]["longbench"]["score_all_requests_including_cold_or_fallback"],
            "quality sample selection changed")
    report = d["lessons"]["outcomes"]
    lb = quality_result["longbench"]
    require(lb["correct"] == [report["quality"]["baseline"], report["quality"]["candidate"]]
            and report["quality"]["decision"] == lb["recorded_verdict"]
            and report["performance"]["scored_responses"] == speed["scored"]
            and report["performance"]["candidate_hot_requests"] == speed["hot"], "summary mismatch")
    output = {
        "chicaihong01-host-maintenance": guard,
        "ascend-npu-environment-orientation": env,
        "ascend-architecture-fit": fit,
        "ascend-source-map": mapping,
        "ascend-canary-implementation": probe,
        "ascend-cannbot-profiler": profiling(d),
        "ascend-benchmark-evidence": speed,
        "ascend-model-quality-evaluation": quality_result,
        "ascend-performance-optimization": change,
        "ascend-inference-tuning-loop": chronology(d),
        "runtime-monkeypatch-delivery": lifecycle(d, probe, guard),
        "paper-to-ascend-reproduction": dict(source=env["source"], order=speed["phase_order"],
                                              exact_colleague_reproduction=False, raw_hash_review=False),
        "paper-to-ascend-reporting": dict(source=env["source"], metrics=speed["metrics"],
                                         negative_quality=lb, warmup_excluded=True),
        "paper-to-ascend": dict(methods=fit["applicable"], C3=fit["C3"], performance="descriptive",
                                quality=lb["recorded_verdict"], deployment=False),
        "mst-experience-ingestion": learning(d),
        "mst-loop-engineering-framework": iteration(d),
    }
    entries = archive.catalog()
    cases = archive.batch(f"{archive.HISTORY}:{archive.PREFIX}{key}.json"
                          for key in entries if key != archive.OPERATOR)
    records = [json.loads(v[1]) for v in cases.values()]
    require(set(output) == {case["skill"] for case in records
                            if case["long_term_acceptance"] == "partial-evidence"}, "coverage mismatch")
    for key, result in output.items():
        doc = ROOT / entries[key]["path"] / "SKILL.md"
        result["skill_sha256"] = sha(doc.read_text(encoding="utf-8").encode())
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    outputs = replay(load())
    if args.json:
        print(json.dumps(dict(archive=archive.HISTORY, files=FILES,
                              scope="historical record replay only", results=outputs),
                         ensure_ascii=False, indent=2))
    else:
        for name, result in outputs.items():
            print(name, json.dumps(result, ensure_ascii=False))
        print(f"PASS: {len(outputs)} scoped workflow replays. No new device or deployment approval.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"FAIL: {error}")
