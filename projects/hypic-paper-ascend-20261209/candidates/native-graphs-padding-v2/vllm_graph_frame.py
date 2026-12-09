"""Read-only real-row admission for a padded native decode graph handoff.

This follows the inspected native builders. Served NPU observations and a new
64-layer HYPIC handoff qualification remain mandatory before performance use.
"""


NULL_BLOCK_ID = 0


def _values(tensor, count):
    if tensor is None or tensor.ndim != 1 or tensor.numel() < count:
        raise ValueError("native graph metadata lacks the required one-dimensional rows")
    return tuple(tensor[:count].tolist())


def _conv_indices(tensor, count):
    if tensor is None or tuple(tensor.shape) not in ((count,), (count, 1)):
        raise ValueError("native Conv state indices must retain their exact padded rows")
    return tuple(tensor.reshape(-1).tolist())


def padded_graph_decodes(worker, count, actual, positions, metadata):
    """Return real decode count only for the already-admitted native graph.

    Parent metadata, native padded inputs, graph descriptors and sampling rows
    are not rewritten. This guard is reached only while handoff tracking (or
    an unfinished tagged prompt) requires the otherwise-native frame.
    """
    admission = getattr(worker, "graph_frame_admission", None)
    if admission is None or count == actual:
        return None
    if not getattr(worker, "native_decode_graphs", False) or not 0 < actual < count <= 16:
        raise ValueError("padding is permitted only by an admitted native decode graph")
    model, descriptor, entry, graph, real, padded, output_ptr = admission
    context = worker.forward_context()
    schedule = worker.schedule
    if (schedule is None or real != actual or padded != count or model is not worker.runner.model
            or model.concrete_aclgraph_entries.get(descriptor) is not entry or entry.aclgraph is not graph
            or entry.output.data_ptr() != output_ptr or output_ptr == 0
            or context.batch_descriptor is not descriptor or str(context.cudagraph_runtime_mode) != "FULL"
            or getattr(context, "capturing", False) or context.attn_metadata is not metadata
            or len(schedule.num_scheduled_tokens) != actual
            or any(value != 1 for value in schedule.num_scheduled_tokens.values())
            or positions is None or positions.shape[-1] != count):
        raise ValueError("native graph padding differs from this exact served forward")
    expected_prefix = tuple(range(actual + 1))
    reference_lengths = None
    for index in worker.fa_layers:
        item = worker.fa_meta(index, metadata)
        prefix = _values(item.query_start_loc, actual + 1)
        lengths = _values(item.seq_lens, actual)
        if (item.num_actual_tokens != actual or prefix != expected_prefix
                or not actual <= item.num_decodes <= count
                or not actual <= item.num_decode_tokens <= count
                or item.slot_mapping is None or item.slot_mapping.numel() < actual):
            raise ValueError("real FA graph rows differ from the actual decode requests")
        if reference_lengths is None:
            reference_lengths = lengths
        elif lengths != reference_lengths:
            raise ValueError("FA layers disagree about the real native graph sequence lengths")
    expected_offsets = expected_prefix + (actual,) * (count - actual)
    for index, layer in worker.gdn_layers.items():
        item = worker.gdn_meta(index, metadata)
        state = _values(item.non_spec_state_indices_tensor, count)
        offsets = _values(item.non_spec_query_start_loc, count + 1)
        helper = item.non_spec_decode_metadata
        conv = helper.causal_conv1d if helper is not None else None
        capacity = min(layer.kv_cache[0].shape[0], layer.kv_cache[1].shape[0])
        if (item.num_actual_tokens != actual or item.num_prefills != 0
                or item.num_prefill_tokens != 0 or item.num_decodes != count
                or item.num_decode_tokens != actual or item.spec_sequence_masks is not None
                or item.num_spec_decodes != 0 or item.num_spec_decode_tokens != 0
                or item.non_spec_state_indices_tensor.numel() != count
                or item.non_spec_query_start_loc.numel() != count + 1
                or offsets != expected_offsets or any(value != NULL_BLOCK_ID for value in state[actual:])
                or any(not NULL_BLOCK_ID < value < capacity for value in state[:actual])
                or conv is None or _conv_indices(conv.cache_indices, count) != state
                or conv.query_start_loc.numel() != count + 1
                or _values(conv.query_start_loc, count + 1) != expected_offsets):
            raise ValueError("GDN graph rows do not preserve real state slots and null zero-length padding")
    return actual
