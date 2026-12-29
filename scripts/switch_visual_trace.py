"""Verify private Qwen3-VL input and feature ordering. No model loads or service claims."""

import hashlib
import re

from switch_auxiliary import PROCESSORS, SPECIAL
import switch_traffic
from switch_trial import digest, require
import switch_visual_tokens


PROCESSOR_SHA256 = "efd8d64aaf608aad1ffb3e6d503d6a99e5227d007df95c1d9fa905d998cda4a9"
_SIZE = {"BF16": 2, "FP16": 2, "FP32": 4}
_LIMIT = 1 << 31


def _sha(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}", s) and s != "0" * 64


def _keys(obj, fields):
    require(type(obj) is dict and obj.keys() == set(fields.split()), "visual trace fields")


def _count(i, upper=_LIMIT):
    return type(i) is int and 0 <= i < upper


def _list(items, n, message):
    require(type(items) is list and len(items) == n, message)


def row_hashes(data, dtype, width):
    """CPU contiguous row-major little-endian bytes of post-cast floating-point features."""
    require(type(dtype) is str and dtype in _SIZE and _count(width) and width, "visual format")
    stride = width * _SIZE[dtype]
    require(type(data) is bytes and data and not len(data) % stride, "visual row length")
    return [hashlib.sha256(data[i : i + stride]).hexdigest() for i in range(0, len(data), stride)]


def prompt_sha256(processor, request):
    """Keep ordered processor inputs independent of downstream hidden states and run IDs."""
    items = [
        {k: v for k, v in item.items() if k not in ("features", "index")}
        for item in request["items"]
    ]
    return digest([digest(processor), request["input_ids"], items])


def _processor(case, p):
    model = case["model"]
    vision = model["vision_config"]
    _keys(
        p,
        "source_sha256 tokenizer_files special_ids vocab_size image_processor video_processor "
        "timestamp_pieces",
    )
    require(
        p["source_sha256"] == PROCESSOR_SHA256
        and model.get("visual_processor_sha256") == digest(p),
        "visual processor identity",
    )
    for kind in ("image", "video"):
        settings = p[kind + "_processor"]
        _keys(settings, "patch_size temporal_patch_size merge_size")
        for key in settings:
            dim = "spatial_merge_size" if key == "merge_size" else key
            require(_count(settings[key]) and settings[key] == vision[dim], "processor geometry")
    files = p["tokenizer_files"]
    require(
        type(files) is dict
        and {"tokenizer.json", "tokenizer_config.json"} <= files.keys()
        and files.keys() & set(PROCESSORS)
        and all(type(k) is str and _sha(v) for k, v in files.items()),
        "visual tokenizer files",
    )
    if "tokenizer_sha256" in model:
        require(model["tokenizer_sha256"] == files["tokenizer.json"], "tokenizer drift")
    ids, n = p["special_ids"], p["vocab_size"]
    _list(ids, 2, "root and text special IDs")
    require(
        all(type(obj) is dict for obj in ids)
        and _count(n)
        and n > 4
        and model.get("vocab_size", n) == n,
        "visual vocabulary",
    )
    special = {}
    for name in SPECIAL:
        number = ids[0].get(name, ids[1].get(name))
        require(
            _count(number, n)
            and number not in special.values()
            and all(
                type(src.get(name, number)) is int and src.get(name, number) == number
                for src in (*ids, model)
            ),
            "visual special token identity",
        )
        special[name] = number
    table = p["timestamp_pieces"]
    require(
        type(table) is dict
        and len(table) <= n
        and all(
            type(k) is str
            and re.fullmatch(r"0|[1-9][0-9]{0,9}", k)
            and int(k) < n
            and int(k) not in special.values()
            and type(v) is str
            and re.fullmatch(r"[<>0-9. seconds]{1,48}", v)
            for k, v in table.items()
        ),
        "timestamp vocabulary",
    )
    bundle = digest([files, ids])
    if "checkpoints" in case:
        pair = case["checkpoints"]
        require(
            type(pair) is dict
            and type(pair.get("target")) is dict
            and pair["target"].get("tokenizer_bundle_sha256") == bundle,
            "target tokenizer bundle",
        )
    require(model.get("tokenizer_bundle_sha256", bundle) == bundle, "model tokenizer bundle")
    return special, bundle


def _timestamps(item, frames, merge):
    # Transformers 4.57.6 Qwen3VLProcessor._calculate_timestamps groups by merge_size.
    # Only the matching two-frame temporal patch convention is covered here.
    fps, indices = item["fps"], item["frames_indices"]
    require(type(fps) in (float, int) and 1e-6 <= fps <= 1e6, "video fps")
    total, sampled = item["total_num_frames"], item["sampled_frames"]
    require(
        _count(total) and _count(sampled) and sampled in (frames * merge - 1, frames * merge),
        "video temporal grid",
    )
    _list(indices, sampled, "video samples")
    require(
        all(_count(i, total) and (not j or i > indices[j - 1]) for j, i in enumerate(indices)),
        "video frame order",
    )
    for start in range(0, sampled, merge):
        first, last = indices[start], indices[min(start + merge, sampled) - 1]
        yield f"<{(first / fps + last / fps) / 2:.1f} seconds>"


def _positions(request, row, vision, p, special):
    ids = request["input_ids"]
    _list(ids, row["visual_tokens"] + row["text_tokens"], "expanded input length")
    require(all(_count(i, p["vocab_size"]) for i in ids), "input token range")
    _list(request["items"], len(row["items"]), "media coverage")
    reserved = set(special.values())
    cursor, positions = 0, []
    for index, (item, expected) in enumerate(zip(request["items"], row["items"])):
        kind = expected["kind"]
        extra = " fps frames_indices total_num_frames sampled_frames" if kind == "video" else ""
        _keys(item, "index kind grid_thw media_sha256 pixels_sha256 features" + extra)
        require(
            _count(item["index"])
            and item["index"] == index
            and item["kind"] == kind
            and digest(item["grid_thw"]) == digest(expected["grid_thw"])
            and _sha(item["media_sha256"])
            and _sha(item["pixels_sha256"]),
            "media identity or grid order",
        )
        frames = expected["frames"]
        width = expected["tokens"] // frames
        times = [""]
        if kind == "video":
            require(
                vision["temporal_patch_size"] == vision["spatial_merge_size"] == 2,
                "unsupported timestamp grouping",
            )
            times = _timestamps(item, frames, 2)
        for frame, stamp in enumerate(times):
            start = cursor
            while start < len(ids) and ids[start] not in reserved:
                start += 1
            require(
                start + width + 1 < len(ids)
                and ids[start] == special["vision_start_token_id"]
                and ids[start + width + 1] == special["vision_end_token_id"],
                "visual boundaries",
            )
            # A video emits consecutive timestamp + wrapped frame blocks without text gaps.
            if stamp:
                left, text = start, ""
                while len(text) < len(stamp) and left > cursor:
                    left -= 1
                    piece = p["timestamp_pieces"].get(str(ids[left]))
                    require(piece, "unknown timestamp token")
                    text = piece + text
                require(text == stamp and (not frame or left == cursor), "video timestamp")
            for pos in range(start + 1, start + width + 1):
                require(ids[pos] == special[kind + "_token_id"], "visual placeholder order")
                positions.append(pos)
            cursor = start + width + 2
    require(not any(i in reserved for i in ids[cursor:]), "unexpected visual token")
    return positions


def _features(request, row, model, positions):
    # The tower selects absolute block indices. The text decoder consumes them at
    # consecutive layers starting at 0. -1 denotes the main input embedding.
    layers = [-1, *model["vision_config"]["deepstack_visual_indexes"]]
    structure = model["structure"]
    if "num_hidden_layers" in structure:
        require(
            _count(structure["num_hidden_layers"])
            and len(layers) - 1 <= structure["num_hidden_layers"],
            "decoder lacks DeepStack layers",
        )
    target = request["inserted"]
    _keys(target, "positions features")
    require(digest(target["positions"]) == digest(positions), "visual insertion positions")
    _list(target["features"], len(layers), "missing visual destination")
    for item in request["items"]:
        _list(item["features"], len(layers), "missing visual source")
    for offset, source in enumerate(layers):
        expected = []
        for item, grid in zip(request["items"], row["items"]):
            feature = item["features"][offset]
            _keys(feature, "layer dtype width rows")
            require(
                type(feature["layer"]) is int
                and feature["layer"] == source
                and _count(feature["width"])
                and feature["width"] == structure["hidden_size"]
                and feature["dtype"] == model["dtype"],
                "tower feature layout",
            )
            _list(feature["rows"], grid["tokens"], "tower feature count")
            require(all(_sha(s) for s in feature["rows"]), "tower feature fingerprint")
            expected.extend(feature["rows"])
        inserted = target["features"][offset]
        _keys(inserted, "layer rows")
        require(
            type(inserted["layer"]) is int
            and inserted["layer"] == offset - 1
            and inserted["rows"] == expected,
            "visual insertion order",
        )


def verify(case, trace):
    """Check all declared visual requests. Only private trace consistency is established."""
    rows = switch_visual_tokens.inspect(case)
    require(rows is not None, "no visual workloads")
    _keys(
        trace, "schema config_sha256 weight_index_sha256 vision_config_sha256 processor workloads"
    )
    model = case["model"]
    require(
        trace["schema"] == "switch-visual-trace/v1"
        and trace["vision_config_sha256"] == digest(model["vision_config"])
        and all(
            _sha(trace[k]) and trace[k] == model.get(k)
            for k in ("config_sha256", "weight_index_sha256")
        ),
        "visual model identity",
    )
    processor = trace["processor"]
    special, bundle = _processor(case, processor)
    loads = case["workloads"]
    if case.get("traffic") is not None:
        counts = [r["concurrency"] for r in switch_traffic.distribution(case)]
    else:
        counts = [w.get("batch") for w in loads]
    indices = [i for i, row in enumerate(rows) if row is not None]
    _list(trace["workloads"], len(indices), "visual workload coverage")
    prompts, total = {}, 0
    for group, i in zip(trace["workloads"], indices):
        _keys(group, "workload_sha256 requests")
        key = digest(loads[i])
        require(group["workload_sha256"] == key and key not in prompts, "visual workload order")
        _list(group["requests"], counts[i], "visual request coverage")
        prompts[key] = []
        for j, request in enumerate(group["requests"]):
            _keys(request, "index input_ids items inserted")
            require(_count(request["index"]) and request["index"] == j, "visual request order")
            positions = _positions(request, rows[i], model["vision_config"], processor, special)
            _features(request, rows[i], model, positions)
            prompts[key].append(prompt_sha256(processor, request))
            total += len(positions)
    return dict(
        schema="switch-visual-summary/v1",
        trace_sha256=digest(trace),
        processor_sha256=digest(processor),
        tokenizer_bundle_sha256=bundle,
        workloads=len(indices),
        requests=sum(map(len, prompts.values())),
        visual_tokens=total,
        prompts=prompts,
        service_evidence=False,
    )
