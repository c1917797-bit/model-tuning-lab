"""Use the same per-model encoding and capacity controls for intake and metered calibration."""

import switch_ascend_cohort_source as source
from switch_rewrite_capacity import _group
import switch_space
from switch_trial import digest, require


def encode(root, profile, ref, side, cohort, slots, settings, caps):
    """Fill an independent copy of the reviewed slots, never modify the original cohort."""
    tok, pin, _, _ = source._encoder(root, dict(model=profile["model"]), None)
    require(
        pin["tokenizer_bundle_sha256"] == ref["tokenizer_bundle_sha256"]
        and (side == "source" or pin == cohort["tokenizer"]),
        "changed calibration tokenizer",
    )
    for group, texts, cap in zip(slots, cohort["prompts"], caps):
        for slot, text in zip(group, texts):
            encoded = tok.encode(text, add_special_tokens=False)
            ids = encoded.ids
            require(
                ids
                and not encoded.overflowing
                and all(encoded.attention_mask)
                and not any(encoded.special_tokens_mask)
                and tok.decode(ids, skip_special_tokens=False) == text
                and (side == "source" or digest(ids) == slot["input_ids_sha256"])
                and len(ids) + cap + settings["mtp"] <= settings["max_model_len"],
                "lossy, changed or oversized calibration input",
            )
            slot.update(input_ids_sha256=digest(ids), input_tokens=len(ids))


def fits(settings, chunk, slots, caps, *, routed_dp=None):
    require(
        routed_dp is None or type(routed_dp) is int and routed_dp == settings["dp"] > 1,
        "different calibration replica count",
    )
    for group, cap in zip(slots, caps):
        lanes = (len(group) + settings["dp"] - 1) // settings["dp"]
        lengths = [r["input_tokens"] for r in group]
        peak = _group(
            lengths,
            lanes,
            settings["prefill_chunk"] if chunk else max(lengths),
            settings["mtp"],
            cap,
            routed_dp=routed_dp,
        )
        if not (
            lanes <= min(settings["batch"], settings["max_num_seqs"])
            and max(peak["step_tokens"], lanes * (1 + settings["mtp"]))
            <= settings["max_num_batched_tokens"]
        ):
            return False
    return True


def estimate(profile, settings, chunk, slots, caps, *, routed_dp=None):
    require(
        fits(settings, chunk, slots, caps, routed_dp=routed_dp), "insufficient calibration capacity"
    )
    # Keep infeasible layouts inspectable before authorization. They cannot launch.
    measured = [
        dict(
            batch=len(group),
            input_tokens=max(slot["input_tokens"] for slot in group),
            output_tokens=cap,
            weight=1,
        )
        for group, cap in zip(slots, caps)
    ]
    return switch_space.estimate(dict(profile, workloads=measured, chunked_prefill=chunk), settings)
