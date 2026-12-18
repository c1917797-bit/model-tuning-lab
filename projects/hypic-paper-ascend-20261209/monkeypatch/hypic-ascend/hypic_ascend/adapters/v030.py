"""0.30 V1 runner with eager MTP1 or native decode-only graphs without MTP."""
VERSION = "0.30.0"
MAX_BATCH = 32
GRAPH = "8e1c269e331d005f1361acc5cec24402bff7ae39b75e952ea890da7812804955"
PINS = {
    "runner": "7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e",
    "worker": "9d938de914cb6a8c6366a11ec63b3d3487204bf3d216884e307650e2e2d0c608",
    "gdn": "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
    "builder": "66c1475836292660b6502cfcfc08f8a0dcd3e25f4941dcec11d6db0baa96987a",
}


def check(runner):
    spec = runner.speculative_config
    if getattr(runner, "use_aux_hidden_state_outputs", False):
        raise RuntimeError("0.30 requires ordinary hidden states")
    if not runner.model_config.enforce_eager:
        compilation = getattr(runner, "compilation_config", None)
        if (spec is not None or compilation is None or runner.vllm_config.scheduler_config.max_num_seqs != 16
                or str(compilation.cudagraph_mode) != "FULL_DECODE_ONLY"
                or sorted(compilation.cudagraph_capture_sizes or ()) != [1, 2, 4, 8, 16]
                or compilation.mode != 3 or compilation.pass_config.enable_sp
                or not runner.use_aclgraph):
            raise RuntimeError("0.30 graphs require C16, FULL_DECODE_ONLY, no MTP and no SP")
    if spec is not None and (spec.method not in ("mtp", "qwen3_5_mtp") or spec.num_speculative_tokens != 1):
        raise RuntimeError("Only native MTP1 or speculation disabled is supported")
    return spec is not None


def native_slot(meta, index):
    """First continuation only. No draft from the preceding prefill has been accepted."""
    mask = meta.spec_sequence_masks
    if mask is None:
        slot = meta.non_spec_state_indices_tensor[index]
    else:
        spec = int(mask[:index].sum().item())
        if bool(mask[index].item()):
            # On the first decode after a pure prompt the committed row is first.
            accepted = int(meta.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens[spec].item())
            if accepted != 1:
                raise RuntimeError(f"unexpected accepted depth at first native verification: {accepted}")
            slot = meta.spec_state_indices_tensor[spec, 0]
        else:
            slot = meta.non_spec_state_indices_tensor[index - spec]
    number = int(slot.item())
    if number < 0:
        raise RuntimeError("invalid native state slot")
    return number
