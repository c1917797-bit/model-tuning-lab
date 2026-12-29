"""Private trace counterexamples. All synthetic identities are local test data."""

from copy import deepcopy
import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_visual_tokens_cases as grids

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_visual_trace as visual
    from switch_trial import digest


def _processor(v, frames):
    settings = dict(
        patch_size=v["patch_size"],
        temporal_patch_size=v["temporal_patch_size"],
        merge_size=v["spatial_merge_size"],
    )
    names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    )
    return dict(
        source_sha256=visual.PROCESSOR_SHA256,
        tokenizer_files={name: digest(["test", name]) for name in names},
        special_ids=[
            dict(
                vision_start_token_id=2, vision_end_token_id=3, image_token_id=4, video_token_id=5
            ),
            {},
        ],
        vocab_size=max(4096, 7 + frames),
        image_processor=settings.copy(),
        video_processor=settings.copy(),
        timestamp_pieces={str(i + 6): f"<{i + 0.25:.1f} seconds>" for i in range(frames)},
    )


def _request(model, w, j):
    items, ids, positions = [], [], []
    v = model["vision_config"]
    layers = [-1, *v["deepstack_visual_indexes"]]
    target = [dict(layer=i - 1, rows=[]) for i in range(len(layers))]
    for i, spec in enumerate(w["vision"]["items"]):
        kind, grid = spec["kind"], spec["grid_thw"]
        tag = [digest(w), j, i]
        item = dict(
            index=i,
            kind=kind,
            grid_thw=list(grid),
            features=[],
            media_sha256=digest(["media", tag]),
            pixels_sha256=digest(["pixels", tag]),
        )
        if kind == "video":
            n = grid[0] * 2
            item.update(
                fps=2.0, frames_indices=list(range(n)), sampled_frames=n, total_num_frames=n
            )
        for frame in range(grid[0]):
            if kind == "video":
                ids.append(frame + 6)
            ids.append(2)
            for _ in range(spec["tokens"] // grid[0]):
                positions.append(len(ids))
                ids.append(4 if kind == "image" else 5)
            ids.append(3)
        for layer, destination in zip(layers, target):
            rows = [digest([tag, layer, k]) for k in range(spec["tokens"])]
            item["features"].append(
                dict(layer=layer, dtype=model["dtype"], width=v["out_hidden_size"], rows=rows)
            )
            destination["rows"].extend(rows)
        items.append(item)
    if len(ids) > w["input_tokens"]:
        raise ValueError("fixture cannot fit timestamp and boundary tokens")
    ids.extend([1] * (w["input_tokens"] - len(ids)))
    return dict(
        index=j, input_ids=ids, items=items, inserted=dict(positions=positions, features=target)
    )


def trace_for(case):
    """Create illustrative private input, setting the visual processor pin on this fixture."""
    m = case["model"]
    v = m["vision_config"]
    loads = case["workloads"]
    frames = max(
        (
            x["grid_thw"][0]
            for w in loads
            for x in w.get("vision", {}).get("items", [])
            if x["kind"] == "video"
        ),
        default=0,
    )
    processor = _processor(v, frames)
    m["visual_processor_sha256"] = digest(processor)
    groups = []
    for i, w in enumerate(loads):
        if "vision" not in w:
            continue
        n = case["traffic"][i]["concurrency"] if case.get("traffic") is not None else w["batch"]
        groups.append(
            dict(workload_sha256=digest(w), requests=[_request(m, w, j) for j in range(n)])
        )
    return dict(
        schema="switch-visual-trace/v1",
        config_sha256=m["config_sha256"],
        weight_index_sha256=m["weight_index_sha256"],
        vision_config_sha256=digest(v),
        processor=processor,
        workloads=groups,
    )


def _case():
    case = grids.fixture()
    model = case["model"]
    model.update(config_sha256=digest("config"), weight_index_sha256=digest("weights"))
    model["structure"]["num_hidden_layers"] = 2
    model["vision_config"]["deepstack_visual_indexes"] = [0, 1]
    return case


class VisualTrace(unittest.TestCase):
    def setUp(self):
        self.case = _case()
        self.trace = trace_for(self.case)
        self.group = self.trace["workloads"][0]
        self.first = self.group["requests"][0]

    def test_request_pins_separate_inputs_from_visual_outputs(self):
        s = visual.verify(self.case, self.trace)
        self.assertEqual((s["requests"], s["workloads"], s["visual_tokens"]), (2, 1, 32))
        self.assertIs(s["service_evidence"], False)
        self.assertNotIn("input_ids", str(s))
        self.assertNotIn(self.first["items"][0]["media_sha256"], str(s))
        prompts = s["prompts"][self.group["workload_sha256"]]
        self.assertNotEqual(*prompts)
        for change in (
            lambda r: r["input_ids"].__setitem__(-1, 0),
            lambda r: r["items"][0].update(media_sha256=digest("new media")),
            lambda r: r["items"][1].update(pixels_sha256=digest("different pixels")),
            lambda r: r["items"][1].update(grid_thw=[2, 6, 4]),
            lambda r: r["items"][1].update(fps=2.1),
        ):
            request = deepcopy(self.first)
            change(request)
            self.assertNotEqual(visual.prompt_sha256(self.trace["processor"], request), prompts[0])
        request = deepcopy(self.first)
        request.update(index=1, inserted={})
        request["items"][0]["features"].clear()
        self.assertEqual(visual.prompt_sha256(self.trace["processor"], request), prompts[0])

    def test_same_size_corruptions_do_not_pass(self):
        def swap(rows, a, b):
            rows[a], rows[b] = rows[b], rows[a]

        for name, change in (
            ("placeholder", lambda r: swap(r["input_ids"], 1, 8)),
            ("boundaries", lambda r: swap(r["input_ids"], 0, 5)),
            ("timestamps", lambda r: swap(r["input_ids"], 6, 15)),
            ("extra", lambda r: r["input_ids"].__setitem__(-1, 4)),
            ("special as bool", lambda r: r["input_ids"].__setitem__(-1, True)),
            ("out of range", lambda r: r["input_ids"].__setitem__(-1, 4096)),
            ("media", lambda r: r["items"].reverse()),
            ("grid", lambda r: r["items"][1].update(grid_thw=[2, 6, 4])),
            ("sample lost", lambda r: r["items"][1]["frames_indices"].pop()),
            ("sample order", lambda r: r["items"][1].update(frames_indices=[1, 0, 2, 3])),
            ("sample duplicate", lambda r: r["items"][1].update(frames_indices=[0, 1, 1, 3])),
            ("wrong fps", lambda r: r["items"][1].update(fps=24.0)),
            (
                "video groups",
                lambda r: r["items"][1].update(sampled_frames=2, frames_indices=[0, 1]),
            ),
            ("main rows", lambda r: swap(r["inserted"]["features"][0]["rows"], 0, 4)),
            ("deep rows", lambda r: swap(r["inserted"]["features"][2]["rows"], 4, 10)),
            ("deep source", lambda r: r["items"][1]["features"][1]["rows"].reverse()),
            ("missing source", lambda r: r["items"][0]["features"].pop()),
            ("missing layer", lambda r: r["inserted"]["features"].pop()),
            ("layer order", lambda r: swap(r["inserted"]["features"], 1, 2)),
            ("width", lambda r: r["items"][0]["features"][0].update(width=25)),
            ("precision", lambda r: r["items"][0]["features"][0].update(dtype="BF16")),
            ("wrong slots", lambda r: r["inserted"]["positions"].reverse()),
        ):
            trace = deepcopy(self.trace)
            change(trace["workloads"][0]["requests"][1])
            with self.subTest(name=name), self.assertRaises(ValueError):
                visual.verify(self.case, trace)

    def test_trace_identity_and_checkpoint_bundle(self):
        for field in ("vision_config_sha256", "config_sha256", "weight_index_sha256"):
            with self.assertRaises(ValueError):
                visual.verify(self.case, dict(self.trace, **{field: digest("drift")}))
        p = self.trace["processor"]
        bundle = digest([p["tokenizer_files"], p["special_ids"]])
        self.case["checkpoints"] = dict(target=dict(tokenizer_bundle_sha256=bundle))
        self.assertEqual(visual.verify(self.case, self.trace)["tokenizer_bundle_sha256"], bundle)
        for change in (
            lambda p: p.update(source_sha256=digest("other source")),
            lambda p: p["tokenizer_files"].pop("tokenizer.json"),
            lambda p: p["image_processor"].update(patch_size=4),
            lambda p: p["video_processor"].update(merge_size=4),
            lambda p: p["special_ids"][0].update(video_token_id=4),
            lambda p: p["special_ids"][1].update(image_token_id=6),
            lambda p: p["timestamp_pieces"].update({"6": "<0.7 seconds>"}),
            lambda p: p["timestamp_pieces"].update({"4": "<0.2 seconds>"}),
        ):
            case, trace = deepcopy(self.case), deepcopy(self.trace)
            change(trace["processor"])
            case["model"]["visual_processor_sha256"] = digest(trace["processor"])
            with self.assertRaises(ValueError):
                visual.verify(case, trace)
        p["tokenizer_files"]["tokenizer.json"] = digest("new tokenizer")
        with self.assertRaisesRegex(ValueError, "processor identity"):
            visual.verify(self.case, self.trace)
        self.case["model"]["visual_processor_sha256"] = digest(p)
        with self.assertRaisesRegex(ValueError, "target tokenizer bundle"):
            visual.verify(self.case, self.trace)

    def test_visual_cohorts_and_arrival_concurrency(self):
        loaded = self.case["workloads"]
        loaded.append(deepcopy(loaded[1]))
        loaded[2].update(batch=1)
        self.case["traffic"] = [
            dict(
                concurrency=n,
                arrivals_ms=list(range(n)),
                cache_hit_rate=0.0,
                workload_sha256=digest(w),
            )
            for w, n in zip(loaded, (2, 4, 3))
        ]
        trace = trace_for(self.case)
        self.assertEqual(visual.verify(self.case, trace)["requests"], 7)
        for change in (
            lambda g: g.pop(),
            lambda g: g.reverse(),
            lambda g: g[1]["requests"].pop(),
            lambda g: g[0]["requests"].reverse(),
            lambda g: g[1]["requests"].append(g[0]["requests"][0]),
        ):
            modified = deepcopy(trace)
            change(modified["workloads"])
            with self.assertRaises(ValueError):
                visual.verify(self.case, modified)
        self.case["traffic"][2]["arrivals_ms"].pop()
        with self.assertRaises(ValueError):
            visual.verify(self.case, trace)

    def test_tower_indices_are_not_text_indices(self):
        tower = self.case["model"]["vision_config"]
        tower.update(depth=5, deepstack_visual_indexes=[2, 4])
        trace = trace_for(self.case)
        visual.verify(self.case, trace)
        target = trace["workloads"][0]["requests"][0]["inserted"]["features"]
        self.assertEqual([x["layer"] for x in target], [-1, 0, 1])
        target[1]["layer"] = 2
        with self.assertRaisesRegex(ValueError, "insertion order"):
            visual.verify(self.case, trace)
        tower.update(deepstack_visual_indexes=[])
        visual.verify(self.case, trace_for(self.case))

    def test_repeated_modality_grid_order_and_text_only_rejection(self):
        w = self.case["workloads"][1]
        w["vision"]["items"] = [
            dict(kind="image", grid_thw=[1, 4, 8], tokens=8),
            dict(kind="image", grid_thw=[1, 8, 4], tokens=8),
        ]
        trace = trace_for(self.case)
        visual.verify(self.case, trace)
        a, b = trace["workloads"][0]["requests"][0]["items"]
        a["grid_thw"], b["grid_thw"] = b["grid_thw"], a["grid_thw"]
        with self.assertRaisesRegex(ValueError, "grid order"):
            visual.verify(self.case, trace)
        self.case["workloads"].pop()
        with self.assertRaisesRegex(ValueError, "no visual workloads"):
            visual.verify(self.case, trace)

    def test_multi_token_timestamp_and_explicit_tail_padding(self):
        # Two sampled groups, the last has only frame index 2 and is padded by the processor.
        p = self.trace["processor"]
        p["timestamp_pieces"] = {"6": "<0.2", "7": "<1.0", "8": " seconds>"}
        self.case["model"]["visual_processor_sha256"] = digest(p)
        for req in self.group["requests"]:
            req["items"][1].update(sampled_frames=3, frames_indices=[0, 1, 2])
            ids = req["input_ids"]
            ids.insert(16, 8)
            ids.insert(7, 8)
            del ids[-2:]
            req["inserted"]["positions"] = [i for i, x in enumerate(ids) if x in (4, 5)]
        visual.verify(self.case, self.trace)
        self.first["input_ids"][17] = 1
        with self.assertRaises(ValueError):
            visual.verify(self.case, self.trace)

    def test_local_processor_and_full_visual_ingress(self):
        try:
            package = importlib.metadata.distribution("transformers")
            for dependency in ("torch", "torchvision", "pillow", "tokenizers"):
                importlib.metadata.version(dependency)
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("local CPU processor and model dependencies required")
        if package.version != "4.57.6":
            self.skipTest("pinned to Transformers 4.57.6")
        source = package.locate_file("transformers/models/qwen3_vl")
        for file, target in (
            ("modeling_qwen3_vl.py", grids.visual.layout.MODEL_SHA256),
            ("configuration_qwen3_vl.py", grids.visual.layout.CONFIG_SHA256),
            ("processing_qwen3_vl.py", visual.PROCESSOR_SHA256),
        ):
            self.assertEqual(hashlib.sha256((source / file).read_bytes()).hexdigest(), target)
        with patch.dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            HF_HUB_DISABLE_TELEMETRY="1",
            USE_TF="0",
            USE_FLAX="0",
        ):
            import torch

            self.addCleanup(torch.set_rng_state, torch.get_rng_state())
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            torch.default_generator.manual_seed(7)
            with torch.device("cpu"), torch.inference_mode():
                self._exercise(torch, source)

    def _exercise(self, torch, source):
        from tokenizers import Tokenizer, models
        from transformers import (
            Qwen2TokenizerFast,
            Qwen3VLProcessor,
            Qwen3VLVideoProcessor,
            Qwen2VLImageProcessor,
            Qwen3VLConfig,
            Qwen3VLModel,
        )

        for cls in (Qwen3VLProcessor, Qwen3VLConfig, Qwen3VLModel):
            self.assertEqual(
                Path(sys.modules[cls.__module__].__file__).resolve().parent, source.resolve()
            )
        words = [
            "?",
            "x",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<0.2 seconds>",
            "<1.2 seconds>",
        ]
        tokenizer = Qwen2TokenizerFast(
            tokenizer_object=Tokenizer(
                models.WordLevel({s: i for i, s in enumerate(words)}, unk_token="?")
            ),
            unk_token="?",
            additional_special_tokens=words[2:],
        )
        dims = dict(patch_size=2, temporal_patch_size=2, merge_size=2, do_resize=False)
        proc = Qwen3VLProcessor(
            image_processor=Qwen2VLImageProcessor(**dims),
            video_processor=Qwen3VLVideoProcessor(**dims, do_sample_frames=False),
            tokenizer=tokenizer,
        )
        image = torch.randint(256, (3, 8, 8), dtype=torch.uint8)
        video = torch.randint(256, (4, 3, 8, 12), dtype=torch.uint8)
        text = "x<|vision_start|><|video_pad|><|vision_end|>x<|vision_start|><|image_pad|><|vision_end|>x"
        data = proc(
            images=[image],
            videos=[video],
            text=[text],
            video_metadata=[dict(total_num_frames=4, fps=2.0, frames_indices=list(range(4)))],
            return_tensors="pt",
        )
        case = self.case
        w = case["workloads"][1]
        w.update(batch=1, input_tokens=27)
        w["vision"]["items"].reverse()
        w["vision"]["text_tokens"] = 11
        trace = trace_for(case)
        req = trace["workloads"][0]["requests"][0]
        p = trace["processor"]
        p["vocab_size"] = len(tokenizer)
        self.assertEqual(p["vocab_size"], 9)
        self.assertEqual(p["special_ids"][0], {key: getattr(proc, key) for key in visual.SPECIAL})
        p["tokenizer_files"] = {
            "tokenizer.json": hashlib.sha256(
                tokenizer.backend_tokenizer.to_str().encode()
            ).hexdigest(),
            "tokenizer_config.json": digest(tokenizer.special_tokens_map),
            "preprocessor_config.json": hashlib.sha256(
                proc.image_processor.to_json_string().encode()
            ).hexdigest(),
            "video_preprocessor_config.json": hashlib.sha256(
                proc.video_processor.to_json_string().encode()
            ).hexdigest(),
        }
        for token_id, text in p["timestamp_pieces"].items():
            self.assertEqual(tokenizer.decode([int(token_id)]), text)
        case["model"]["visual_processor_sha256"] = digest(p)
        req["input_ids"] = data.input_ids[0].tolist()
        self.assertEqual(len(req["input_ids"]), 27)
        tc = dict(
            vocab_size=len(tokenizer),
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=3,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=128,
            use_cache=False,
            rope_scaling=dict(rope_type="default", mrope_section=[2, 1, 1]),
        )
        config = Qwen3VLConfig(
            vision_config=case["model"]["vision_config"],
            text_config=tc,
            **p["special_ids"][0],
            attn_implementation="eager",
        )
        model = Qwen3VLModel(config).eval()
        # These in-memory test identities never stand for external checkpoint files.
        trace["config_sha256"] = digest(config.to_dict())
        trace["weight_index_sha256"] = digest(
            {
                name: hashlib.sha256(t.numpy().tobytes()).hexdigest()
                for name, t in model.state_dict().items()
            }
        )
        for key in ("config_sha256", "weight_index_sha256"):
            case["model"][key] = trace[key]
        tower, entered, before, after = [], {}, [], []

        def capture(_, args, kwargs):
            mask = kwargs["visual_pos_masks"]
            entered.update(
                mask=mask,
                main=kwargs["inputs_embeds"][mask],
                deep=kwargs["deepstack_visual_embeds"],
            )

        def watch(handle):
            self.addCleanup(handle.remove)

        watch(model.visual.register_forward_hook(lambda m, a, o: tower.append(o)))
        decoder = model.language_model
        watch(decoder.register_forward_pre_hook(capture, with_kwargs=True))
        for block, following in zip(decoder.layers, [decoder.layers[1], decoder.norm]):
            watch(block.register_forward_hook(lambda m, a, o: before.append(o.clone())))
            watch(following.register_forward_pre_hook(lambda m, a: after.append(a[0].clone())))
        output = model(**data)
        self.assertEqual(list(output.last_hidden_state.shape), [1, 27, 24])
        self.assertTrue(torch.isfinite(output.last_hidden_state).all().item())
        self.assertEqual((len(tower), len(before), len(after), len(entered["deep"])), (2, 2, 2, 2))

        def rows(x):
            self.assertEqual(x.dtype, torch.float32)
            self.assertEqual(x.shape[1], 24)
            self.assertTrue(torch.isfinite(x).all().item())
            return visual.row_hashes(x.contiguous().numpy().tobytes(), "FP32", 24)

        # Tower execution is image then video, the request and its decoder masks are reversed.
        for item, raw, packed, grid, (main, deep) in zip(
            req["items"],
            (video, image),
            (data.pixel_values_videos, data.pixel_values),
            (data.video_grid_thw, data.image_grid_thw),
            reversed(tower),
        ):
            item.update(
                media_sha256=hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
                pixels_sha256=hashlib.sha256(packed.numpy().tobytes()).hexdigest(),
                grid_thw=grid[0].tolist(),
            )
            self.assertEqual(len(deep), 2)
            for f, x in zip(item["features"], [main, *deep]):
                f["rows"] = rows(x)
        mask = entered["mask"]
        req["inserted"]["positions"] = torch.where(mask[0])[0].tolist()
        for f, x in zip(req["inserted"]["features"], [entered["main"], *entered["deep"]]):
            f["rows"] = rows(x)
        for i, deep in enumerate(entered["deep"]):
            expected = before[i].clone()
            expected[mask] += deep
            self.assertTrue(torch.equal(expected, after[i]))
        self.assertEqual(visual.verify(case, trace)["visual_tokens"], 16)
        req["inserted"]["features"][2]["rows"].reverse()
        with self.assertRaisesRegex(ValueError, "insertion order"):
            visual.verify(case, trace)
