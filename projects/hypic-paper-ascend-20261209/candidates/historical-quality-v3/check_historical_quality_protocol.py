"""CPU controls for AIS stopping/scoring and rejection of unrelated byte proof."""

from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from hypic_historical_scoring import DATASETS, EVALUATOR_SHA256
from run_vllm_hypic_activation import qualified_task_source, runtime_profile, verify_task_activation
from validate_tp4_hypic import completion, read_quality, score_answer
from vllm_hypic_plugin import source_hash


def rejected(function):
    try:
        function()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("invalid evidence was accepted")


def main():
    body = list(range(100, 112))
    cases = [{"id": f"software-only-{index}", "dataset": "gsm8k", "expected": "42",
              "prompt_token_ids": [11] * (index + 1) + body + [44],
              "segment_start": index + 1, "segment_length": len(body),
              "prime_token_ids": [11] * (index + 2) + body + [44], "prime_segment_start": index + 2}
             for index in range(2)]
    manifest = {"schema": "hypic-quality/v1", "scope": "bounded_smoke", "model": "qwen36-27b",
                "model_revision": "c53c4820996523bb6413f1002e24c5dfb0bad548",
                "tokenizer_revision": "c53c4820996523bb6413f1002e24c5dfb0bad548",
                "normal_eos": True, "thinking": False, "max_tokens": 1024,
                "datasets": {"gsm8k": {"revision": "sha256:" + DATASETS["gsm8k"]["source_sha256"],
                                         "split": "test", "scorer": "ais-gsm8k", "stop": ["Question"],
                                         "evaluator_sha256": EVALUATOR_SHA256}}, "cases": cases}
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        path = root / "manifest.json"
        path.write_text(json.dumps(manifest))
        read_quality(path)
        for field, value in (("stop", []), ("revision", "sha256:" + "0" * 64),
                             ("evaluator_sha256", "0" * 64)):
            bad = deepcopy(manifest)
            bad["datasets"]["gsm8k"][field] = value
            path.write_text(json.dumps(bad))
            rejected(lambda: read_quality(path))
        assert score_answer("ais-gsm8k", "<think>wrong99</think>answer:42.0", "42")
        assert not score_answer("ais-gsm8k", "answer:41", "42")
        assert score_answer("ais-longbenchv2", "The correct answer is (B)", "B")

        sent = []

        def fake_http(request, **_kwargs):
            sent.append(json.loads(request.data))
            chunks = [{"choices": [{"index": 0, "text": "answer:42.0", "token_ids": [201, 202],
                                     "finish_reason": "stop"}]},
                      {"choices": [], "usage": {"prompt_tokens": len(cases[0]["prompt_token_ids"]),
                                                  "completion_tokens": 2,
                                                  "prompt_tokens_details": {"cached_tokens": 0}}}]
            return io.BytesIO(b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
                              + b"data: [DONE]\n\n")

        with patch("urllib.request.urlopen", fake_http):
            for arm in ("native", "candidate"):
                result = completion(SimpleNamespace(arm=arm, url="http://software.invalid", timeout=1),
                                    manifest, cases[0], arm + "-software")
                assert result["cached_prompt_tokens"] == 0 and result["finish_reason"] == "stop"
        assert all(row["stop"] == ["Question"] and row["ignore_eos"] is False
                   and row["max_tokens"] == 1024 and row["seed"] == 0 and row["temperature"] == 0
                   and "expected" not in row for row in sent)
        assert "vllm_xargs" not in sent[0] and sent[1]["vllm_xargs"]["hypic_mode"] == "hit"

        args = SimpleNamespace(batch_probe=False, batch_worker=True, worker_concurrency=16,
                               max_num_batched_tokens=30000, max_model_len=41984,
                               gpu_memory_utilization=0.9, native_decode_graphs=False,
                               native_prefix_cache=True, max_cached_segment_tokens=16384,
                               max_capsules=16, capsule_cache_mib=1536, model=root, runtime=root,
                               quality_activation_proof=root, correctness_proof={"scope": "software-only"})
        (root / "exit_code").write_text("0")
        (root / "worker_config.json").write_text("{}")
        (root / "screen-comparison.json").write_text(json.dumps({"protocol": runtime_profile(args)}))
        (root / "screen-activation.json").write_text(json.dumps({"source_sha256": "0" * 64}))
        rejected(lambda: qualified_task_source(args, root))
        (root / "screen-activation.json").write_text(json.dumps({"source_sha256": source_hash()}))
        profile = runtime_profile(args)
        profile["max_num_batched_tokens"] = 32768
        (root / "screen-comparison.json").write_text(json.dumps({"protocol": profile}))
        rejected(lambda: qualified_task_source(args, root))
        (root / "exit_code").write_text("1")
        rejected(lambda: qualified_task_source(args, root))

        kinds = ["gdn", "gdn", "gdn", "fa"] * 16
        config = {"text_config": {"layer_types": ["linear_attention" if kind == "gdn"
                                                  else "full_attention" for kind in kinds]}}
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config))
        activation = {"source_sha256": source_hash(), "model_config_sha256": sha256(config_path.read_bytes()).hexdigest(),
                      "layer_kinds": kinds}
        for rank in range(4):
            (root / f"worker-{rank}.json").write_text(json.dumps({"rank": rank, "physical_npu": rank + 2,
                                                                  "source_sha256": source_hash(), "serving_pid": 100 + rank}))
        current = {"verified": True, "serving_pids_by_rank": {rank: 100 + rank for rank in range(4)}}
        with patch("validate_tp4_hypic.verify_hit_routes", lambda *_: deepcopy(current)):
            assert verify_task_activation(args, activation, None, config_path, root)["verified"]
            current["serving_pids_by_rank"][3] = 999
            assert not verify_task_activation(args, activation, None, config_path, root)["verified"]
            bad = {**activation, "model_config_sha256": "0" * 64}
            assert not verify_task_activation(args, bad, None, config_path, root)["verified"]
    print(json.dumps({"scope": "software_quality_protocol_only", "historical_numeric_tolerance": True,
                      "eos_and_question_stop_sent_to_both_arms": True, "wrong_source_profile_failed_proof_rejected": True,
                      "current_worker_pid_and_model_hash_bound": True, "npu_quality_gate": "not_run"}))


if __name__ == "__main__":
    main()
